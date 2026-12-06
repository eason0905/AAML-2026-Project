`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:41:09 PM
// Design Name: 
// Module Name: vld_block1bx256
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
//////////////////////////////////////////////////////////////////////////////////

module vld_block1bx256(
    input clk,
    input rst_n,       
    input invalidate, 
    input write,
    input vld_i,
    input [7:0] index,     // read index: vld_o belongs to the index given in the cycle before
    input [7:0] index_w,   // write index (Final Project, timing: see icache_plus.v)
    output vld_o
);
    
    reg [255:0] valid_array;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_array <= 256'b0;      
        end else if (invalidate) begin
            valid_array <= 256'b0;
        end else if (write) begin
            valid_array[index_w] <= vld_i; 
        end
    end

    // (Final Project, timing, v72) registered read. vld_q is the present value of the entry that
    // `index` pointed at in the cycle before: what happens to that entry above happens to vld_q too
    reg vld_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vld_q <= 1'b0;
        end else if (invalidate) begin
            vld_q <= 1'b0;
        end else if (write && index_w == index) begin
            vld_q <= vld_i;
        end else begin
            vld_q <= valid_array[index];
        end
    end

    assign vld_o = vld_q;

endmodule