`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:55:42 PM
// Design Name: 
// Module Name: way_32Bx512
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



module way_32Bx512(
    input clk,
    input cpu_wr,
    input mem_wr,
	input wr_vld,
	input wr_dty,
    input [3:0]mask, //
    input [17:0]tag_i,
    input [8:0]index,        // data array
    input [8:0]index_ta,     // tag array, lower half   (Final Project, timing: separate copies of
    input [8:0]index_tb,     // tag array, upper half    the set-index mux, same value as index)
    input [8:0]index_v,      // valid / dirty arrays (read)
    input [8:0]index_k,      // valid / dirty arrays, second read port (whole-cache walk)
    input [8:0]index_w,      // valid / dirty arrays (write, one cycle after the decision: see dcache_pro)
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [2:0]rd_offset,   // (timing) same value, separate copy for the read-data mux
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
	input vld_i,
	input dty_i,
    
    output [31:0]cpu_data_o,
    output [255:0]raw_all_o,   // (Final Project, timing, v84 / v100) cpu_data_o in parts, see data_block32B
    output [3:0]cpu_bwe_o,
    output [31:0]cpu_bdi_o,
    output [255:0]mem_data_o,
    output vld_o,
    output dty_o,
    output vld_k,
    output dty_k,
    output [17:0]tag_o,
    output [17:0]tag_lo_o,   // (Final Project, timing) the two halves of the tag array, see tag_block18b
    output [17:0]tag_hi_o
);
    // parameter definition //
    // wire write = cpu_wr | mem_wr;
    
    // instance struction //
    dc_dpram1 vld_arr (.clk(clk), .we(wr_vld), .wa(index_w), .d(vld_i), .ra(index_v), .q(vld_o));
    dc_dpram1 dty_arr (.clk(clk), .we(wr_dty), .wa(index_w), .d(dty_i), .ra(index_v), .q(dty_o));

    // second read port for the walk (same write port, so the same contents)
    dc_dpram1 vld_arr_k (.clk(clk), .we(wr_vld), .wa(index_w), .d(vld_i), .ra(index_k), .q(vld_k));
    dc_dpram1 dty_arr_k (.clk(clk), .we(wr_dty), .wa(index_w), .d(dty_i), .ra(index_k), .q(dty_k));

    tag_block18b t_arr (.clk(clk), .write(mem_wr), .index(index_ta), .index_b(index_tb), .tag_i(tag_i), .tag_o(tag_o), .tag_lo_o(tag_lo_o), .tag_hi_o(tag_hi_o));
    data_block32B d_arr (.clk(clk), .cpu_wr(cpu_wr), .mem_wr(mem_wr), .mask(mask), .index(index), .word_offset(word_offset), .rd_offset(rd_offset), .cpu_data_i(cpu_data_i), .mem_data_i(mem_data_i), .cpu_data_o(cpu_data_o), .mem_data_o(mem_data_o),
        .raw_all_o(raw_all_o), .cpu_bwe_o(cpu_bwe_o), .cpu_bdi_o(cpu_bdi_o));
    
    // input logic //
    
    
    // output logic //
    
endmodule