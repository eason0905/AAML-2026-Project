`timescale 1ns / 1ps
// Pipelined TFLM requantization (gemmlowp double rounding, TFLITE_SINGLE_ROUNDING off):
//   y = clamp(RoundingDivideByPOT(SaturatingRoundingDoublingHighMul((acc + bias) << ls, mult), rs) + out_off)
// with ls = max(shift, 0), rs = max(-shift, 0). mult is always >= 0 in TFLM.
// One value per cycle, fixed latency LAT; tag travels with the value.
module fp_requant #(parameter TAGW = 12) (
    input clk,
    input in_valid,
    input [TAGW-1:0] in_tag,
    input signed [31:0] acc,
    input signed [31:0] bias,
    input signed [31:0] mult,
    input [4:0] lshift,               // max(shift, 0)
    input [5:0] rshift,               // max(-shift, 0), 0..31; given one cycle before the s6 stage (timing)
    input signed [31:0] out_off,
    input signed [31:0] act_min,
    input signed [31:0] act_max,
    output reg out_valid,
    output reg [TAGW-1:0] out_tag,
    output reg [7:0] out_q,
    output reg [31:0] out_full,       // clamped 32-bit result (table generation)
    output [TAGW-1:0] pre_tag,        // out_tag of the next cycle (the tag pipeline is unconditional)
    output [TAGW-1:0] pre2_tag        // out_tag of the cycle after the next one
);
    localparam LAT = 7;
    reg [LAT-1:0] v;
    reg [TAGW-1:0] tag [0:LAT-1];
    assign pre_tag = tag[LAT-2];
    assign pre2_tag = tag[LAT-3];
    integer i;

    // s1: bias and left shift (32-bit wrap, like the C code)
    // ((timing, v71) kept as fabric registers next to the adder and the shifter: when it is
    // merged into the multiplier as a second input register, the adder / shifter outputs have
    // to reach the DSP column within their own cycle; x2 is the DSP input register)
    (* dont_touch = "true" *) reg signed [31:0] x1;
    // s2..s3: 32x32 signed multiply (two register stages for DSP inference)
    reg signed [31:0] x2, m2;
    reg signed [63:0] p3, p4;
    // s5: doubling high mul with nudge, truncating division by 2^31
    reg signed [31:0] hi5;
    // s6: rounding divide by power of two
    reg signed [31:0] r6;
    // s7: offset and clamp
    // (timing / area, v88) (p4 + nudge) / 2^31 with the nudge 2^30 (p4 >= 0) or 1 - 2^30 (p4 < 0) and
    // the division truncating towards zero is floor((p4 + 2^30) / 2^31) for both signs:
    //   p4 <  0:  -((2^30 - 1 - p4) >> 31) = ceil((p4 + 1 - 2^30) / 2^31) = floor((p4 + 2^30) / 2^31)
    // so the result is bits 62..31 of p4 + 2^30: one increment of p4[63:30] (p4 is a product of two
    // 32-bit values, the sum does not overflow)
    wire [33:0] hi_inc = p4[63:30] + 34'd1;
`ifdef VERILATOR
    // shadow check: the two-sided formula, in every cycle
    wire signed [63:0] nudged = p4 + (p4 >= 0 ? 64'sd1073741824 : (64'sd1 - 64'sd1073741824));
    wire signed [63:0] trunc = nudged >= 0 ? (nudged >>> 31) : -((-nudged) >>> 31);
    always @(posedge clk) if (hi_inc[32:1] !== trunc[31:0]) begin
        $display("SHADOW MISMATCH requant high mul: p4 %h -> %h != %h", p4, hi_inc[32:1], trunc[31:0]); $stop;
    end
`endif
    // RoundingDivideByPOT(x, e) = (x >> e) + ((x & mask) > (mask >> 1) + [x < 0]), mask = 2^e - 1,
    // computed as one 33-bit add and a shift (timing; equal for all x and 0 <= e <= 31):
    //   (x + add) >>> e,  add = 0 (e = 0), 2^(e-1) (x >= 0), 2^(e-1) - 1 (x < 0)
    // (the shift amount and the two rounding terms are registered: rshift arrives a cycle early)
    wire [5:0] rs_m1 = rshift - 6'd1;
    reg [5:0] rs_q;
    reg [31:0] addp_q, addn_q;
    always @(posedge clk) begin
        rs_q <= rshift;
        addp_q <= rshift == 6'd0 ? 32'd0 : 32'd1 << rs_m1;
        addn_q <= rshift == 6'd0 ? 32'd0 : ~(32'hFFFFFFFF << rs_m1);
    end
    wire [31:0] add_r = hi5[31] ? addn_q : addp_q;
    wire signed [32:0] sum_r = $signed({hi5[31], hi5}) + $signed({1'b0, add_r});
    wire signed [32:0] div_r = sum_r >>> rs_q;
    wire signed [31:0] rdiv = div_r[31:0];
    wire signed [31:0] y = r6 + out_off;
    wire signed [31:0] yc = y < act_min ? act_min : (y > act_max ? act_max : y);

    always @(posedge clk) begin
        v <= {v[LAT-2:0], in_valid};
        tag[0] <= in_tag;
        for (i = 1; i < LAT; i = i + 1) tag[i] <= tag[i-1];
        x1 <= (acc + bias) <<< lshift;
        x2 <= x1; m2 <= mult;
        p3 <= x2 * m2;
        p4 <= p3;
        hi5 <= hi_inc[32:1];
        r6 <= rdiv;
        out_q <= yc[7:0];
        out_full <= yc;
        out_valid <= v[LAT-2];
        out_tag <= tag[LAT-2];
    end
endmodule
