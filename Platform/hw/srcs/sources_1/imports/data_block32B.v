`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:57:22 PM
// Design Name: 
// Module Name: data_block32B
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module data_block32B(
    input clk,
    input cpu_wr,
    input mem_wr,
    input [3:0]mask,
    input [8:0]index,
    input [2:0]word_offset, 
    input [2:0]rd_offset,      // (timing) copy of word_offset for the read mux
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
    output [31:0]cpu_data_o,
    output [255:0]mem_data_o,
    // (Final Project, timing, v84 / v100) cpu_data_o in parts, so that the block RAM outputs reach
    // the word select without the bypass mux in front of it:
    //   cpu_data_o[8b+7:8b] == (cpu_bwe_o[b] ? cpu_bdi_o[8b+7:8b] : (word rd_offset of raw_all_o)[8b+7:8b])
    output [255:0]raw_all_o,    // the block RAM outputs of the eight words (word / way select: dcache_pro)
    output [3:0]cpu_bwe_o,      // bypass registers of that word (registers -> one mux, early)
    output [31:0]cpu_bdi_o
    );
    
    // parameter definition //
    wire [31:0] word_o [0:7];
    wire [31:0] raw_w [0:7];
    wire [3:0]  bwe_w [0:7];
    wire [31:0] bdi_w [0:7];
    reg  [3:0] wea [0:7];
    reg [31:0] data_i[0:7];
    
    // write policy //
    // (Final Project, timing) CPU stores are written one cycle late: cpu_wr (from the tag-compare
    // hit) only loads the dw_* registers, which drive the block RAM write port next cycle. A read
    // of the same set in that cycle gets the new bytes through SDPBRAMD's read-during-write
    // bypass (waddr == raddr); line fills (mem_wr, RMEND) are never in the cycle after a store.
    reg dw_v = 1'b0;
    reg [8:0] dw_idx;
    reg [2:0] dw_ofs;
    reg [3:0] dw_mask;
    reg [31:0] dw_data;
    always @(posedge clk) begin
        dw_v <= cpu_wr;
        dw_idx <= index;
        dw_ofs <= word_offset;
        dw_mask <= mask;
        dw_data <= cpu_data_i;
    end
    wire [7:0] dw_ena = (8'd1 << dw_ofs);
    wire [8:0] w_index = mem_wr ? index : dw_idx;
    // (timing) w_index == index for the read-during-write bypass of the eight banks, without the
    // write-index mux in front of the comparator (a line fill writes the set that is being read)
    wire w_same = mem_wr | (dw_idx == index);
    integer i;
    always@(*)begin
        for(i = 0; i < 8 ; i = i + 1)begin
            data_i[i] = mem_wr ? mem_data_i[i*32 + 31 -: 32] : dw_data;
            wea[i] = mem_wr ? 4'hf : ((dw_v & dw_ena[i]) ? dw_mask : 4'b0000);
        end
    end

    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            SDPBRAMD #(
                .ADDR_WIDTH(9)
            ) b (
                .clk(clk), 
                .we(wea[j]), 
                .waddr(w_index), 
                .din(data_i[j]), 
                .raddr(index), 
                .same(w_same),
                .dout(word_o[j]),
                .raw_o(raw_w[j]), .byp_we_o(bwe_w[j]), .byp_din_o(bdi_w[j])
            );
        end
    endgenerate
    
    // read policy //
    assign cpu_data_o = word_o[rd_offset];
    assign raw_all_o = {raw_w[7], raw_w[6], raw_w[5], raw_w[4], raw_w[3], raw_w[2], raw_w[1], raw_w[0]};
    assign cpu_bwe_o = bwe_w[rd_offset];
    assign cpu_bdi_o = bdi_w[rd_offset];
    assign mem_data_o = {word_o[7],word_o[6],word_o[5],word_o[4],word_o[3],word_o[2],word_o[1],word_o[0]};
    
    
endmodule

