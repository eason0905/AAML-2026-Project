`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:56:36 PM
// Design Name: 
// Module Name: tag_block18b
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


module tag_block18b(
    input clk,
    input write,
    input [8:0]index,
    input [8:0]index_b,      // (Final Project, timing) same value as index: a separate copy of the
                             // set-index mux drives the upper half (halves the address fanout)
    input [17:0]tag_i,
    output [17:0]tag_o,
    // (Final Project, timing) the two 256-entry halves of the array, before the select by
    // index bit 8: tag_o = index[8] ? tag_hi_o : tag_lo_o. dcache_pro compares against both
    // halves with the select folded into the compare (dc_tagmatch).
    output [17:0]tag_lo_o,
    output [17:0]tag_hi_o
);

    dc_tagram2 tag_arr   (.clk(clk), .we(write), .a(index),   .d(tag_i[8:0]),  .q_lo(tag_lo_o[8:0]),  .q_hi(tag_hi_o[8:0]));
    dc_tagram2 tag_arr_b (.clk(clk), .we(write), .a(index_b), .d(tag_i[17:9]), .q_lo(tag_lo_o[17:9]), .q_hi(tag_hi_o[17:9]));
    assign tag_o[8:0]  = index[8]   ? tag_hi_o[8:0]  : tag_lo_o[8:0];
    assign tag_o[17:9] = index_b[8] ? tag_hi_o[17:9] : tag_lo_o[17:9];

endmodule

// 512 x 9 single-port LUT RAM (read address = write address) kept as its two 256-entry halves:
// the same contents as one 512-entry array, with both halves of the read visible
module dc_tagram2(
    input clk,
    input we,
    input [8:0] a,
    input [8:0] d,
    output [8:0] q_lo,
    output [8:0] q_hi
);
    (* ram_style = "distributed" *) reg [8:0] lo [0:255];
    (* ram_style = "distributed" *) reg [8:0] hi [0:255];
    integer i;
    initial begin
        for (i = 0; i < 256; i = i + 1) begin
            lo[i] = 0;
            hi[i] = 0;
        end
    end
    always @(posedge clk) begin
        if (we & ~a[8]) lo[a[7:0]] <= d;
        if (we & a[8]) hi[a[7:0]] <= d;
    end
    assign q_lo = lo[a[7:0]];
    assign q_hi = hi[a[7:0]];
endmodule
