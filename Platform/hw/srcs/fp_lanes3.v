`timescale 1ns / 1ps
// 128 MAC lanes x 3 weight rows. Lane t keeps row t of the stationary matrix A (up to 2048 raw
// int8 values) in its own 512 x 32 block RAM. Every compute cycle three streamed raw values
// w_j = W[n+j][k] are broadcast and each lane accumulates the raw products
//   s_j[t] += A[t][k] * w_j,  j = 0, 1, 2
// (the zero point terms are added by the caller). Two int8 x int8 products share one DSP48:
// |a * w| <= 2^14, so x = lo + hi * 2^16 (25-bit signed) times y gives lo * y in the low 16 bits
// (signed) and hi * y = P[31:16] + P[15].
//   lane t:            (w0 + w1 * 2^16) * A[t]       -> s0, s1
//   lanes 2i, 2i + 1:  (A[2i] + A[2i+1] * 2^16) * w2 -> s2 of both
// 128 + 64 = 192 DSPs. (Final Project, area, v107) The sums (27 bits: |sum| <= 2048 * 2^14) are
// accumulated in the P register of the DSPs: P = sum(hi * y) * 2^16 + sum(lo * y). The low sum
// leaves its 16-bit field, so an 11-bit counter per DSP keeps T = floor(low sum / 2^16): one value
// moves the field by at most 2^14 (a quarter), so P[15:14] going 3 -> 0 is a carry and 0 -> 3 a
// borrow. Then
//   low sum = {T, P[15:0]},   high sum = P[42:16] - T
// The snapshot holds P[42:0] and T; the read port gives {T, P[15:0]} or P[42:16] in sh* and the T
// to subtract in st* (0 for a low sum): the reader subtracts it in the adder it already has.
// Before, 3 x 27-bit adders per lane in fabric (10368 LUTs, a fifth of the logic of the design).
// When a "last" value has been accumulated, the 3 x 128 sums are copied into snapshot registers
// that the drain reads four at a time.
// Fold (c_fold): lanes 64 .. 127 hold copies of rows 0 .. 63 (ld_dup: a load into lane t < 64 is
// also written into lane t + 64) and use three other rows w3, w4, w5 (6 rows per cycle).
//
// Physical structure: the lanes cover a large part of the die, so nothing is broadcast to all of
// them in one cycle. The lanes form 8 groups of 16; the snapshot read first selects inside the
// group (12:1, entry (group, u) among the lanes 16 g + 4 j + u), then over the groups (8:1), with
// a register after each level. The snapshot read and the pair multipliers (lanes 2 i, 2 i + 1)
// make the placer put the eight lanes of a cluster
//   H(g, h) = { 16 g + 4 j + 2 h + e : j = 0..3, e = 0..1 },  index 2 g + h
// next to each other, so every shared signal (read address, byte select, weights, load address,
// byte enables and write decode, control) has one registered copy per cluster (the load data: one
// bus per (group, u)).
(* use_dsp = "no" *)
module fp_lanes3 #(parameter LANES = 128) (
    input clk,
    // load port (written into the lane RAM three clock edges after the inputs)
    input ld_we_i,
    input ld_col_i,                    // column mode: byte i of ld_data -> lane (ld_lane + i)
    input [6:0] ld_lane_i,
    input [8:0] ld_addr_i,
    input [3:0] ld_be_i,
    input [31:0] ld_data_i,
    // compute stream (the lane RAM is read two clock edges after c_valid)
    input c_valid,
    input [10:0] c_k,
    input c_first,
    input c_last,
    input c_inj,                       // this value uses w0 = w_inj, w1 = w2 = 0
    input [7:0] w_inj,
    input [31:0] wq0, input [31:0] wq1, input [31:0] wq2,   // one cycle after c_valid
    input [31:0] wq3, input [31:0] wq4, input [31:0] wq5,   // fold: rows of lanes 64 .. 127
    input c_fold,                      // fold run (stable during the run)
    input ld_dup_i,                    // load: also into lane ld_lane + 64
    // snapshot read port: entry e = row e[6:5] of lanes u + 4 * e[4:0], u = 0..3; sh* three
    // cycles after rd_e. snap: 9 cycles after the last c_valid
    output reg snap,
    input [6:0] rd_e,
    output reg [31:0] sh0, output reg [31:0] sh1, output reg [31:0] sh2, output reg [31:0] sh3,
    // (v107) the sum of entry u is sh<u> - st<u> (st sign extended; 0 for the low sums)
    output reg [10:0] st0, output reg [10:0] st1, output reg [10:0] st2, output reg [10:0] st3
);
    localparam NG = LANES / 16;        // groups of 16 lanes
    localparam NH = LANES / 8;         // clusters H(g, h) of 8 lanes; lane t is in 2 * (t / 16) + (t % 4) / 2

    // stage 1: read address per group; 2: RAM read, shared weights; 3: RAM output register, shared
    // weights (second stage); 4: byte select, weights per group; 5, 6: DSP inputs (D/A ->
    // pre-adder, B1/B2); 7: M; 8: P = the sums. ((v107) one stage more in front of the DSPs, none
    // behind them: the sums change in the same cycles as before.)
    reg v1, f1, l1, i1;
    reg [1:0] b1;
    reg v2, f2, l2;
    reg v3, f3, l3;
    reg v4, f4, l4;
    reg v5, f5, l5;
    reg l6, l7, l8;
    // control tree: one copy per cluster, then one per lane
    (* dont_touch = "true" *) reg [NH-1:0] v6_g, z6_g, l7_g;      // z: first value (the sums restart)
    (* dont_touch = "true" *) reg [LANES-1:0] v7_l, z7_l, l8_l;
    integer i;
    always @(posedge clk) begin
        v1 <= c_valid; f1 <= c_first; l1 <= c_valid & c_last; b1 <= c_k[1:0]; i1 <= c_inj;
        v2 <= v1; f2 <= f1; l2 <= l1;
        v3 <= v2; f3 <= f2; l3 <= l2;
        v4 <= v3; f4 <= f3; l4 <= l3;
        v5 <= v4; f5 <= f4; l5 <= l4;
        l6 <= l5; l7 <= l6; l8 <= l7;
        v6_g <= {NH{v5}}; z6_g <= {NH{v5 & f5}}; l7_g <= {NH{l6}};
        for (i = 0; i < LANES; i = i + 1) begin
            v7_l[i] <= v6_g[2 * (i / 16) + (i % 4) / 2]; z7_l[i] <= z6_g[2 * (i / 16) + (i % 4) / 2];
            l8_l[i] <= l7_g[2 * (i / 16) + (i % 4) / 2];
        end
        snap <= l8;
    end
    function [7:0] sel_byte(input [31:0] w, input [1:0] b);
        sel_byte = b == 2'd0 ? w[7:0] : b == 2'd1 ? w[15:8] : b == 2'd2 ? w[23:16] : w[31:24];
    endfunction
    // (timing, v102) the two weights of DSP 1 are packed (lo + hi * 2^16, 25-bit two's complement)
    // by the pre-adder of the lane DSP (fp_l3_mulp, as for DSP 2), no longer by an adder between
    // the weight RAM byte selects and w01_m / w01_mh (-0.260 ns in the 130 MHz build of v100): the
    // shared weight registers hold the bytes {hi, lo}. Same register stages in front of the product.

    // shared weight values, stage 2 (lanes 0 .. 63, lanes 64 .. 127), then one copy per cluster
    reg fd;
    always @(posedge clk) fd <= c_fold;
    reg [15:0] w01_m, w01_mh;         // {hi, lo}
    reg [7:0] w2_m, w2_mh;
    always @(posedge clk) begin
        w01_m <= i1 ? {8'd0, w_inj} : {sel_byte(wq1, b1), sel_byte(wq0, b1)};
        w2_m <= i1 ? 8'd0 : sel_byte(wq2, b1);
        w01_mh <= i1 ? {8'd0, w_inj} :
                  fd ? {sel_byte(wq4, b1), sel_byte(wq3, b1)} : {sel_byte(wq1, b1), sel_byte(wq0, b1)};
        w2_mh <= i1 ? 8'd0 : fd ? sel_byte(wq5, b1) : sel_byte(wq2, b1);
    end
    reg [15:0] w01_n, w01_nh;         // (v107) stage 3
    reg [7:0] w2_n, w2_nh;
    always @(posedge clk) begin
        w01_n <= w01_m; w01_nh <= w01_mh; w2_n <= w2_m; w2_nh <= w2_mh;
    end
    (* dont_touch = "true" *) reg [16 * NH - 1:0] w01_g;
    (* dont_touch = "true" *) reg [8 * NH - 1:0] w2_g;
    always @(posedge clk) begin
        for (i = 0; i < NH; i = i + 1) begin
            w01_g[16 * i +: 16] <= i < NH / 2 ? w01_n : w01_nh;
            w2_g[8 * i +: 8] <= i < NH / 2 ? w2_n : w2_nh;
        end
    end

    // lane RAM read: address (stage 1) and byte select (stage 3, (v107) was 2), one copy per cluster
    (* dont_touch = "true" *) reg [9 * NH - 1:0] ka_g;
    (* dont_touch = "true" *) reg [2 * NH - 1:0] b2_h;
    // (timing) the b2_h copies sit next to their lanes all over the die, while b1 is held by the
    // weight byte selects above: they take the value from copies of b1 of their own (one per 4
    // clusters) instead of from b1 itself
    (* dont_touch = "true" *) reg [2 * (NH / 4) - 1:0] b1_c;
    reg [1:0] b0_c;                   // (v107) one stage more
    always @(posedge clk) begin
        ka_g <= {NH{c_k[10:2]}};
        b0_c <= c_k[1:0];
        b1_c <= {(NH / 4){b0_c}};
        for (i = 0; i < NH; i = i + 1) b2_h[2 * i +: 2] <= b1_c[2 * (i / 4) +: 2];
    end

    // load port: registered once, then once per cluster with the group decoded. Column mode writes
    // one byte position (ld_be) of four lanes; lane class u = t % 4 takes byte u of the data,
    // which is copied to all four byte positions of bus u
    reg ld_we, ld_col, ld_dup;
    reg [6:0] ld_lane;
    reg [8:0] ld_addr;
    reg [3:0] ld_be;
    reg [31:0] ld_data;
    always @(posedge clk) begin
        ld_we <= ld_we_i; ld_col <= ld_col_i; ld_lane <= ld_lane_i; ld_dup <= ld_dup_i;
        ld_addr <= ld_addr_i; ld_be <= ld_be_i; ld_data <= ld_data_i;
    end
    wire [127:0] ld_bus;
    genvar bu;
    generate for (bu = 0; bu < 4; bu = bu + 1) begin : lbus
        assign ld_bus[32 * bu +: 32] = ld_col ? {4{ld_data[8 * bu +: 8]}} : ld_data;
    end endgenerate
    (* dont_touch = "true" *) reg [NH-1:0] lg_we, lg_col;        // cluster i: group i / 2
    (* dont_touch = "true" *) reg [4 * NH - 1:0] lg_lane, lg_be;
    (* dont_touch = "true" *) reg [9 * NH - 1:0] lg_addr;
    (* dont_touch = "true" *) reg [128 * NG - 1:0] lg_bus;       // per group: one bus per u
    always @(posedge clk) begin
        for (i = 0; i < NH; i = i + 1) begin
            lg_we[i] <= ld_we && (ld_col ? ld_lane[6:4] == i / 2 :
                                  (ld_lane[5:4] == (i / 2) % 4 && (i < NH / 2 ? !ld_lane[6] : (ld_lane[6] || ld_dup))));
            lg_col[i] <= ld_col;
            lg_lane[4 * i +: 4] <= ld_lane[3:0];
            lg_be[4 * i +: 4] <= ld_be;
            lg_addr[9 * i +: 9] <= ld_addr;
        end
        for (i = 0; i < NG; i = i + 1) lg_bus[128 * i +: 128] <= ld_bus;
    end

    wire [7:0] a2 [0:LANES-1];             // A[t][k], stage 3
    wire [47:0] p1 [0:LANES-1];            // stage 8: the sums of lane t (P of DSP 1)
    wire [47:0] p2 [0:LANES/2-1];          // stage 8: the sums of lane pair i (P of DSP 2)
    genvar t;
    generate for (t = 0; t < LANES; t = t + 1) begin : lane
        (* ram_style = "block" *) reg [31:0] mem [0:511];
        reg [31:0] rd, rd_q;
        localparam HC = 2 * (t / 16) + (t % 4) / 2;      // the cluster of this lane
        wire hit = lg_we[HC] && (lg_col[HC] ? lg_lane[4 * HC + 2 +: 2] == (t % 16) / 4 :
                                              lg_lane[4 * HC +: 4] == t % 16);
        wire [8:0] wa = lg_addr[9 * HC +: 9];
        wire [3:0] wb = lg_be[4 * HC +: 4];
        wire [31:0] wd = lg_bus[128 * (t / 16) + 32 * (t % 4) +: 32];
        always @(posedge clk) begin
            if (hit) begin
                if (wb[0]) mem[wa][7:0]   <= wd[7:0];
                if (wb[1]) mem[wa][15:8]  <= wd[15:8];
                if (wb[2]) mem[wa][23:16] <= wd[23:16];
                if (wb[3]) mem[wa][31:24] <= wd[31:24];
            end
            // (read every cycle: the products of the cycles without a value are gated at the sums)
            rd <= mem[ka_g[9 * HC +: 9]];
            rd_q <= rd;                // (v107) the output register of the block RAM
        end
        reg [7:0] a_r;
        always @(posedge clk) a_r <= sel_byte(rd_q, b2_h[2 * HC +: 2]);
        assign a2[t] = a_r;
        // DSP 1: sums of (w0 + w1 * 2^16) * A[t], the packing in the DSP pre-adder (v102), the
        // accumulation in its P register (v107)
        fp_l3_macc mul (.clk(clk), .d(w01_g[16 * HC + 8 +: 8]), .a(w01_g[16 * HC +: 8]), .y(a_r),
                        .v(v7_l[t]), .z(z7_l[t]), .p(p1[t]));
    end endgenerate

    genvar pi;
    generate for (pi = 0; pi < LANES / 2; pi = pi + 1) begin : pair
        // DSP 2: sums of (A[2i] + A[2i+1] * 2^16) * w2, the packing in the DSP pre-adder
        // (lanes 2 pi and 2 pi + 1 are in cluster 2 * (pi / 8) + pi % 2: the same control copies)
        fp_l3_macc mul (.clk(clk), .d(a2[2 * pi + 1]), .a(a2[2 * pi]),
                        .y(w2_g[8 * (2 * (pi / 8) + pi % 2) +: 8]),
                        .v(v7_l[2 * pi]), .z(z7_l[2 * pi]), .p(p2[pi]));
    end endgenerate

    // the sums (P of the DSPs, stage 8), T, and the snapshot
    wire [26:0] sn0 [0:LANES-1];           // row 0: low sum of DSP 1
    wire [26:0] sn1 [0:LANES-1];           // row 1: high sum of DSP 1, + T
    wire [26:0] sn2 [0:LANES-1];           // row 2: DSP 2, low sum (even lane) / high sum + T (odd)
    wire [10:0] tn1 [0:LANES-1];           // T under row 1
    wire [10:0] tn2 [0:LANES-1];           // T under row 2 (odd lanes)
    genvar ga;
    generate for (ga = 0; ga < LANES; ga = ga + 1) begin : acc_g
        wire [10:0] tw;
        fp_l3_wrap wrap (.clk(clk), .z(z7_l[ga]), .q(p1[ga][15:14]), .tn(tw));
        reg [42:0] rp;
        reg [10:0] rt;
        always @(posedge clk) if (l8_l[ga]) begin rp <= p1[ga][42:0]; rt <= tw; end
        assign sn0[ga] = {rt, rp[15:0]};
        assign sn1[ga] = rp[42:16];
        assign tn1[ga] = rt;
    end endgenerate
    generate for (pi = 0; pi < LANES / 2; pi = pi + 1) begin : acc_p
        wire [10:0] tw;
        fp_l3_wrap wrap (.clk(clk), .z(z7_l[2 * pi]), .q(p2[pi][15:14]), .tn(tw));
        reg [42:0] rp;
        reg [10:0] rt;
        always @(posedge clk) if (l8_l[2 * pi]) begin rp <= p2[pi][42:0]; rt <= tw; end
        assign sn2[2 * pi] = {rt, rp[15:0]};
        assign sn2[2 * pi + 1] = rp[42:16];
        assign tn2[2 * pi] = 11'd0;
        assign tn2[2 * pi + 1] = rt;
    end endgenerate
`ifdef VERILATOR
    // simulation only (v107): what the DSP form relies on. The restart flag comes with a value (CEP
    // gates the restart too), and a run has at most 2048 values (T has 11 bits, P[42:16] holds
    // high sum + T without overflow: both are good for 4090 values).
    reg [12:0] run_n;
    always @(posedge clk) begin
        if (v5 & f5) run_n <= 13'd1;
        else if (v5 && !run_n[12]) run_n <= run_n + 1'b1;
        if (run_n > 13'd2048) begin $display("SHADOW MISMATCH lanes (v107): a run of more than 2048 values"); $stop; end
        if ((z7_l & ~v7_l) != 0) begin $display("SHADOW MISMATCH lanes (v107): restart without a value"); $stop; end
    end
`endif

    // snapshot read, three registered stages: (1) the select per (group, u); (2) 12:1 inside the
    // group (3 rows x 4 entries); (3) 8:1 over the groups
    (* dont_touch = "true" *) reg [4 * 4 * NG - 1:0] rs;          // {row, e[1:0]}
    reg [2:0] eg1;                                                // e[4:2]
    (* dont_touch = "true" *) reg [3 * 4 - 1:0] eg2;              // one copy per u
    always @(posedge clk) begin
        rs <= {(4 * NG){rd_e[6:5], rd_e[1:0]}};
        eg1 <= rd_e[4:2];
        eg2 <= {4{eg1}};
    end
    wire [26:0] gm [0:4*NG-1];
    wire [10:0] gt [0:4*NG-1];         // (v107) T under the selected sum
    genvar dg, du;
    generate for (dg = 0; dg < NG; dg = dg + 1) begin : dgrp
        for (du = 0; du < 4; du = du + 1) begin : du_g
            wire [3:0] s = rs[4 * (4 * dg + du) +: 4];
            wire [26:0] m0 = s[1:0] == 2'd0 ? sn0[16 * dg + du] : s[1:0] == 2'd1 ? sn0[16 * dg + 4 + du] :
                             s[1:0] == 2'd2 ? sn0[16 * dg + 8 + du] : sn0[16 * dg + 12 + du];
            wire [26:0] m1 = s[1:0] == 2'd0 ? sn1[16 * dg + du] : s[1:0] == 2'd1 ? sn1[16 * dg + 4 + du] :
                             s[1:0] == 2'd2 ? sn1[16 * dg + 8 + du] : sn1[16 * dg + 12 + du];
            wire [26:0] m2 = s[1:0] == 2'd0 ? sn2[16 * dg + du] : s[1:0] == 2'd1 ? sn2[16 * dg + 4 + du] :
                             s[1:0] == 2'd2 ? sn2[16 * dg + 8 + du] : sn2[16 * dg + 12 + du];
            reg [26:0] m;
            always @(posedge clk) m <= s[3] ? m2 : s[2] ? m1 : m0;
            assign gm[4 * dg + du] = m;
            wire [10:0] t1 = s[1:0] == 2'd0 ? tn1[16 * dg + du] : s[1:0] == 2'd1 ? tn1[16 * dg + 4 + du] :
                             s[1:0] == 2'd2 ? tn1[16 * dg + 8 + du] : tn1[16 * dg + 12 + du];
            wire [10:0] t2 = s[1:0] == 2'd0 ? tn2[16 * dg + du] : s[1:0] == 2'd1 ? tn2[16 * dg + 4 + du] :
                             s[1:0] == 2'd2 ? tn2[16 * dg + 8 + du] : tn2[16 * dg + 12 + du];
            reg [10:0] mt;
            always @(posedge clk) mt <= s[3] ? t2 : s[2] ? t1 : 11'd0;
            assign gt[4 * dg + du] = mt;
        end
    end endgenerate
    function [31:0] sx(input [26:0] v);
        sx = {{5{v[26]}}, v};
    endfunction
    always @(posedge clk) begin
        sh0 <= sx(gm[{eg2[2:0], 2'd0}]);
        sh1 <= sx(gm[{eg2[5:3], 2'd1}]);
        sh2 <= sx(gm[{eg2[8:6], 2'd2}]);
        sh3 <= sx(gm[{eg2[11:9], 2'd3}]);
        st0 <= gt[{eg2[2:0], 2'd0}];
        st1 <= gt[{eg2[5:3], 2'd1}];
        st2 <= gt[{eg2[8:6], 2'd2}];
        st3 <= gt[{eg2[11:9], 2'd3}];
    end
endmodule

// one DSP48 with the pre-adder and the accumulator: P = (z ? 0 : P) + (d * 2^16 + a) * y for every
// value (v; z comes only with v); DREG / AREG, ADREG, B1/B2, MREG, PREG (CEP = v, Z mux = z ? 0 : P)
(* use_dsp = "yes" *)
module fp_l3_macc (input clk, input signed [7:0] d, input signed [7:0] a, input signed [7:0] y,
                   input v, input z, output [47:0] p);
    reg signed [24:0] dr, ar, ad;
    reg signed [7:0] y1, y2;
    reg signed [32:0] m;
    reg signed [47:0] acc;
    always @(posedge clk) begin
        dr <= {d[7], d, 16'd0}; ar <= {{17{a[7]}}, a};
        ad <= dr + ar;
        y1 <= y; y2 <= y1;
        m <= ad * y2;
        if (v) acc <= (z ? 48'sd0 : acc) + m;
    end
    assign p = acc;
endmodule

// T = floor(low sum / 2^16) for the P of fp_l3_macc that is visible now (tn), from q = P[15:14]:
// the low field moves by |lo * y| <= 2^14 per value, so the quarter q changes by at most one step;
// 3 -> 0 is a carry out of the field (T + 1), 0 -> 3 a borrow (T - 1). A restart (z) sets P to the
// first product: the field starts from 0 (quarter 0, T = 0) in the cycle after it.
(* use_dsp = "no" *)
module fp_l3_wrap (input clk, input z, input [1:0] q, output [10:0] tn);
    reg [1:0] qo;                      // the quarter of the P before
    reg [10:0] t;
    (* keep = "true" *) wire up = qo == 2'd3 && q == 2'd0;
    (* keep = "true" *) wire dn = qo == 2'd0 && q == 2'd3;
    wire [10:0] tn_i = t + {11{dn}} + {10'd0, up};
    assign tn = tn_i;
    always @(posedge clk) begin
        if (z) begin qo <= 2'd0; t <= 11'd0; end
        else begin qo <= q; t <= tn_i; end
    end
endmodule

`ifdef VERILATOR
// simulation only (v107): the lanes before v107 (sums in fabric adders), the reference that the
// GEMM controller runs next to fp_lanes3
(* use_dsp = "no" *)
module fp_lanes3_ref #(parameter LANES = 128) (
    input clk,
    // load port (written into the lane RAM three clock edges after the inputs)
    input ld_we_i,
    input ld_col_i,                    // column mode: byte i of ld_data -> lane (ld_lane + i)
    input [6:0] ld_lane_i,
    input [8:0] ld_addr_i,
    input [3:0] ld_be_i,
    input [31:0] ld_data_i,
    // compute stream (the lane RAM is read two clock edges after c_valid)
    input c_valid,
    input [10:0] c_k,
    input c_first,
    input c_last,
    input c_inj,                       // this value uses w0 = w_inj, w1 = w2 = 0
    input [7:0] w_inj,
    input [31:0] wq0, input [31:0] wq1, input [31:0] wq2,   // one cycle after c_valid
    input [31:0] wq3, input [31:0] wq4, input [31:0] wq5,   // fold: rows of lanes 64 .. 127
    input c_fold,                      // fold run (stable during the run)
    input ld_dup_i,                    // load: also into lane ld_lane + 64
    // snapshot read port: entry e = row e[6:5] of lanes u + 4 * e[4:0], u = 0..3; sh* three
    // cycles after rd_e. snap: 9 cycles after the last c_valid
    output reg snap,
    input [6:0] rd_e,
    output reg [31:0] sh0, output reg [31:0] sh1, output reg [31:0] sh2, output reg [31:0] sh3
);
    localparam NG = LANES / 16;        // groups of 16 lanes
    localparam NH = LANES / 8;         // clusters H(g, h) of 8 lanes; lane t is in 2 * (t / 16) + (t % 4) / 2

    // stage 1: read address per group; 2: RAM outputs, shared weights; 3: byte select, weights
    // per group; 4, 5: DSP inputs (A1/A2, B1/B2, or D/A -> pre-adder); 6: M; 7: P; 8: accumulate
    reg v1, f1, l1, i1;
    reg [1:0] b1;
    reg v2, f2, l2;
    reg v3, f3, l3;
    reg v4, f4, l4;
    reg v5, f5, l5;
    reg l6, l7, l8;
    // control tree: one copy per cluster, then one per lane
    (* dont_touch = "true" *) reg [NH-1:0] v6_g, z6_g, l7_g;      // z: first value (the sums restart)
    (* dont_touch = "true" *) reg [LANES-1:0] v7_l, z7_l, l8_l;
    integer i;
    always @(posedge clk) begin
        v1 <= c_valid; f1 <= c_first; l1 <= c_valid & c_last; b1 <= c_k[1:0]; i1 <= c_inj;
        v2 <= v1; f2 <= f1; l2 <= l1;
        v3 <= v2; f3 <= f2; l3 <= l2;
        v4 <= v3; f4 <= f3; l4 <= l3;
        v5 <= v4; f5 <= f4; l5 <= l4;
        l6 <= l5; l7 <= l6; l8 <= l7;
        v6_g <= {NH{v5}}; z6_g <= {NH{v5 & f5}}; l7_g <= {NH{l6}};
        for (i = 0; i < LANES; i = i + 1) begin
            v7_l[i] <= v6_g[2 * (i / 16) + (i % 4) / 2]; z7_l[i] <= z6_g[2 * (i / 16) + (i % 4) / 2];
            l8_l[i] <= l7_g[2 * (i / 16) + (i % 4) / 2];
        end
        snap <= l8;
    end
    function [7:0] sel_byte(input [31:0] w, input [1:0] b);
        sel_byte = b == 2'd0 ? w[7:0] : b == 2'd1 ? w[15:8] : b == 2'd2 ? w[23:16] : w[31:24];
    endfunction
    // (timing, v102) the two weights of DSP 1 are packed (lo + hi * 2^16, 25-bit two's complement)
    // by the pre-adder of the lane DSP (fp_l3_mulp, as for DSP 2), no longer by an adder between
    // the weight RAM byte selects and w01_m / w01_mh (-0.260 ns in the 130 MHz build of v100): the
    // shared weight registers hold the bytes {hi, lo}. Same register stages in front of the product.

    // shared weight values, stage 2 (lanes 0 .. 63, lanes 64 .. 127), then one copy per cluster
    reg fd;
    always @(posedge clk) fd <= c_fold;
    reg [15:0] w01_m, w01_mh;         // {hi, lo}
    reg [7:0] w2_m, w2_mh;
    always @(posedge clk) begin
        w01_m <= i1 ? {8'd0, w_inj} : {sel_byte(wq1, b1), sel_byte(wq0, b1)};
        w2_m <= i1 ? 8'd0 : sel_byte(wq2, b1);
        w01_mh <= i1 ? {8'd0, w_inj} :
                  fd ? {sel_byte(wq4, b1), sel_byte(wq3, b1)} : {sel_byte(wq1, b1), sel_byte(wq0, b1)};
        w2_mh <= i1 ? 8'd0 : fd ? sel_byte(wq5, b1) : sel_byte(wq2, b1);
    end
    (* dont_touch = "true" *) reg [16 * NH - 1:0] w01_g;
    (* dont_touch = "true" *) reg [8 * NH - 1:0] w2_g;
    always @(posedge clk) begin
        for (i = 0; i < NH; i = i + 1) begin
            w01_g[16 * i +: 16] <= i < NH / 2 ? w01_m : w01_mh;
            w2_g[8 * i +: 8] <= i < NH / 2 ? w2_m : w2_mh;
        end
    end

    // lane RAM read: address (stage 1) and byte select (stage 2), one copy per cluster
    (* dont_touch = "true" *) reg [9 * NH - 1:0] ka_g;
    (* dont_touch = "true" *) reg [2 * NH - 1:0] b2_h;
    // (timing) the b2_h copies sit next to their lanes all over the die, while b1 is held by the
    // weight byte selects above: they take the value from copies of b1 of their own (one per 4
    // clusters) instead of from b1 itself
    (* dont_touch = "true" *) reg [2 * (NH / 4) - 1:0] b1_c;
    always @(posedge clk) begin
        ka_g <= {NH{c_k[10:2]}};
        b1_c <= {(NH / 4){c_k[1:0]}};
        for (i = 0; i < NH; i = i + 1) b2_h[2 * i +: 2] <= b1_c[2 * (i / 4) +: 2];
    end

    // load port: registered once, then once per cluster with the group decoded. Column mode writes
    // one byte position (ld_be) of four lanes; lane class u = t % 4 takes byte u of the data,
    // which is copied to all four byte positions of bus u
    reg ld_we, ld_col, ld_dup;
    reg [6:0] ld_lane;
    reg [8:0] ld_addr;
    reg [3:0] ld_be;
    reg [31:0] ld_data;
    always @(posedge clk) begin
        ld_we <= ld_we_i; ld_col <= ld_col_i; ld_lane <= ld_lane_i; ld_dup <= ld_dup_i;
        ld_addr <= ld_addr_i; ld_be <= ld_be_i; ld_data <= ld_data_i;
    end
    wire [127:0] ld_bus;
    genvar bu;
    generate for (bu = 0; bu < 4; bu = bu + 1) begin : lbus
        assign ld_bus[32 * bu +: 32] = ld_col ? {4{ld_data[8 * bu +: 8]}} : ld_data;
    end endgenerate
    (* dont_touch = "true" *) reg [NH-1:0] lg_we, lg_col;        // cluster i: group i / 2
    (* dont_touch = "true" *) reg [4 * NH - 1:0] lg_lane, lg_be;
    (* dont_touch = "true" *) reg [9 * NH - 1:0] lg_addr;
    (* dont_touch = "true" *) reg [128 * NG - 1:0] lg_bus;       // per group: one bus per u
    always @(posedge clk) begin
        for (i = 0; i < NH; i = i + 1) begin
            lg_we[i] <= ld_we && (ld_col ? ld_lane[6:4] == i / 2 :
                                  (ld_lane[5:4] == (i / 2) % 4 && (i < NH / 2 ? !ld_lane[6] : (ld_lane[6] || ld_dup))));
            lg_col[i] <= ld_col;
            lg_lane[4 * i +: 4] <= ld_lane[3:0];
            lg_be[4 * i +: 4] <= ld_be;
            lg_addr[9 * i +: 9] <= ld_addr;
        end
        for (i = 0; i < NG; i = i + 1) lg_bus[128 * i +: 128] <= ld_bus;
    end

    wire [7:0] a2 [0:LANES-1];             // A[t][k], stage 3
    wire signed [31:0] p1 [0:LANES-1];     // stage 7 products of lane t
    wire signed [31:0] p2 [0:LANES/2-1];   // stage 7 products of lane pair i
    genvar t;
    generate for (t = 0; t < LANES; t = t + 1) begin : lane
        (* ram_style = "block" *) reg [31:0] mem [0:511];
        reg [31:0] rd;
        localparam HC = 2 * (t / 16) + (t % 4) / 2;      // the cluster of this lane
        wire hit = lg_we[HC] && (lg_col[HC] ? lg_lane[4 * HC + 2 +: 2] == (t % 16) / 4 :
                                              lg_lane[4 * HC +: 4] == t % 16);
        wire [8:0] wa = lg_addr[9 * HC +: 9];
        wire [3:0] wb = lg_be[4 * HC +: 4];
        wire [31:0] wd = lg_bus[128 * (t / 16) + 32 * (t % 4) +: 32];
        always @(posedge clk) begin
            if (hit) begin
                if (wb[0]) mem[wa][7:0]   <= wd[7:0];
                if (wb[1]) mem[wa][15:8]  <= wd[15:8];
                if (wb[2]) mem[wa][23:16] <= wd[23:16];
                if (wb[3]) mem[wa][31:24] <= wd[31:24];
            end
            // (read every cycle: the products of the cycles without a value are gated at the sums)
            rd <= mem[ka_g[9 * HC +: 9]];
        end
        reg [7:0] a_r;
        always @(posedge clk) a_r <= sel_byte(rd, b2_h[2 * HC +: 2]);
        assign a2[t] = a_r;
        // DSP 1: (w0 + w1 * 2^16) * A[t], the packing in the DSP pre-adder (v102)
        fp_l3_mulp mul (.clk(clk), .d(w01_g[16 * HC + 8 +: 8]), .a(w01_g[16 * HC +: 8]), .y(a_r), .p(p1[t]));
    end endgenerate

    genvar pi;
    generate for (pi = 0; pi < LANES / 2; pi = pi + 1) begin : pair
        // DSP 2: (A[2i] + A[2i+1] * 2^16) * w2, the packing in the DSP pre-adder
        // (lanes 2 pi and 2 pi + 1 are in cluster 2 * (pi / 8) + pi % 2)
        fp_l3_mulp mul (.clk(clk), .d(a2[2 * pi + 1]), .a(a2[2 * pi]),
                        .y(w2_g[8 * (2 * (pi / 8) + pi % 2) +: 8]), .p(p2[pi]));
    end endgenerate

    // accumulate (stage 7) and snapshot
    wire [26:0] sn0 [0:LANES-1];
    wire [26:0] sn1 [0:LANES-1];
    wire [26:0] sn2 [0:LANES-1];
    genvar ga;
    generate for (ga = 0; ga < LANES; ga = ga + 1) begin : acc_g
        wire signed [31:0] q1 = p1[ga];
        wire signed [31:0] q2 = p2[ga / 2];
        wire signed [26:0] lo1 = {{11{q1[15]}}, q1[15:0]};
        wire signed [26:0] hi1 = {{11{q1[31]}}, q1[31:16]};
        wire signed [26:0] e2 = (ga % 2 == 0) ? {{11{q2[15]}}, q2[15:0]} : {{11{q2[31]}}, q2[31:16]};
        wire c2 = (ga % 2 == 0) ? 1'b0 : q2[15];
        wire vv = v7_l[ga];
        wire zz = z7_l[ga];
        // no clock enable (the products are gated instead): these flip-flops share slices freely
        (* extract_enable = "no" *) reg signed [26:0] s0, s1, s2;
        always @(posedge clk) begin
            s0 <= (zz ? 27'sd0 : s0) + (vv ? lo1 : 27'sd0);
            s1 <= (zz ? 27'sd0 : s1) + (vv ? hi1 : 27'sd0) + {26'd0, vv & q1[15]};
            s2 <= (zz ? 27'sd0 : s2) + (vv ? e2 : 27'sd0) + {26'd0, vv & c2};
        end
        reg [26:0] r0, r1, r2;
        always @(posedge clk) if (l8_l[ga]) begin r0 <= s0; r1 <= s1; r2 <= s2; end
        assign sn0[ga] = r0;
        assign sn1[ga] = r1;
        assign sn2[ga] = r2;
    end endgenerate

    // snapshot read, three registered stages: (1) the select per (group, u); (2) 12:1 inside the
    // group (3 rows x 4 entries); (3) 8:1 over the groups
    (* dont_touch = "true" *) reg [4 * 4 * NG - 1:0] rs;          // {row, e[1:0]}
    reg [2:0] eg1;                                                // e[4:2]
    (* dont_touch = "true" *) reg [3 * 4 - 1:0] eg2;              // one copy per u
    always @(posedge clk) begin
        rs <= {(4 * NG){rd_e[6:5], rd_e[1:0]}};
        eg1 <= rd_e[4:2];
        eg2 <= {4{eg1}};
    end
    wire [26:0] gm [0:4*NG-1];
    genvar dg, du;
    generate for (dg = 0; dg < NG; dg = dg + 1) begin : dgrp
        for (du = 0; du < 4; du = du + 1) begin : du_g
            wire [3:0] s = rs[4 * (4 * dg + du) +: 4];
            wire [26:0] m0 = s[1:0] == 2'd0 ? sn0[16 * dg + du] : s[1:0] == 2'd1 ? sn0[16 * dg + 4 + du] :
                             s[1:0] == 2'd2 ? sn0[16 * dg + 8 + du] : sn0[16 * dg + 12 + du];
            wire [26:0] m1 = s[1:0] == 2'd0 ? sn1[16 * dg + du] : s[1:0] == 2'd1 ? sn1[16 * dg + 4 + du] :
                             s[1:0] == 2'd2 ? sn1[16 * dg + 8 + du] : sn1[16 * dg + 12 + du];
            wire [26:0] m2 = s[1:0] == 2'd0 ? sn2[16 * dg + du] : s[1:0] == 2'd1 ? sn2[16 * dg + 4 + du] :
                             s[1:0] == 2'd2 ? sn2[16 * dg + 8 + du] : sn2[16 * dg + 12 + du];
            reg [26:0] m;
            always @(posedge clk) m <= s[3] ? m2 : s[2] ? m1 : m0;
            assign gm[4 * dg + du] = m;
        end
    end endgenerate
    function [31:0] sx(input [26:0] v);
        sx = {{5{v[26]}}, v};
    endfunction
    always @(posedge clk) begin
        sh0 <= sx(gm[{eg2[2:0], 2'd0}]);
        sh1 <= sx(gm[{eg2[5:3], 2'd1}]);
        sh2 <= sx(gm[{eg2[8:6], 2'd2}]);
        sh3 <= sx(gm[{eg2[11:9], 2'd3}]);
    end
endmodule

// one DSP48 with the pre-adder: (d * 2^16 + a) * y; DREG / AREG, ADREG, B1/B2, MREG, PREG
(* use_dsp = "yes" *)
module fp_l3_mulp (input clk, input signed [7:0] d, input signed [7:0] a, input signed [7:0] y,
                   output reg signed [31:0] p);
    reg signed [24:0] dr, ar, ad;
    reg signed [7:0] y1, y2;
    reg signed [31:0] m;
    always @(posedge clk) begin
        dr <= {d[7], d, 16'd0}; ar <= {{17{a[7]}}, a};
        ad <= dr + ar;
        y1 <= y; y2 <= y1;
        m <= ad * y2;
        p <= m;
    end
endmodule
`endif
