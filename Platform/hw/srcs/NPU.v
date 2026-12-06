`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/09/21 19:38:15
// Design Name: 
// Module Name: NPU (BERT GEMM accelerator)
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


module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    //output  [3:0] M_AXI_AWID,
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
    output [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY,

    // D-cache coherence (Final Project): whole-cache write back + invalidate before a run
    output cache_flush_req,
    input  cache_flush_ack
);
    // =====================================================================================
    // BERT accelerator. One custom instruction family per engine, all sharing one AXI master:
    //   funct3 = 3: GEMM (fp_gemm2)   out[t][n] = rq( sum_k (A[t][k]+a_off)(W[n][k]+w_off) + bias[n] )
    //   funct3 = 4: (elementwise engine removed; commands complete immediately)
    //   funct3 = 5: strided block copy for TRANSPOSE / RESHAPE (fp_dma)
    //   funct3 = 6: softmax (fp_sm)
    //   funct3 = 7: LayerNorm, ten int8 ops in one pass (fp_ln)
    //   funct3 = 0: platform test op (rs1 + rs2 + funct7)
    // funct7 0..6 (and 8, 9) load configuration registers, funct7 7 runs the engine; rs2[0] = 1 on a run
    // first writes back and invalidates the whole CPU D-cache (hardware coherence).
    // =====================================================================================
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_BREADY  = 1'b1;
    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    localparam E_NONE = 3'd0, E_GEMM = 3'd1, E_EW = 3'd2, E_DMA = 3'd3, E_SM = 3'd4, E_LN = 3'd5;
    // E_SMG: GEMM output streamed into the softmax engine (softmax run with rs1[0] = 1): the softmax
    // reads its tables, then the GEMM owns the AXI read channel; the softmax writes the results
    localparam E_SMG = 3'd6;
    localparam S_IDLE = 2'd0, S_FLUSH = 2'd1, S_RUN = 2'd2, S_DONE = 2'd3;
    reg [1:0] state;
    reg [2:0] eng;                     // engine that owns the AXI bus
    assign cache_flush_req = state == S_FLUSH;

    // ---------------- configuration registers ----------------
    // GEMM
    reg [31:0] g_a, g_w, g_bias, g_out, g_ostride, g_mult;
    reg [31:0] g_lda, g_ldw;           // row strides (funct7 = 8), 0 = contiguous
    reg [31:0] g_post;                 // post table block (funct7 = 9)
    reg g_post_en;
    reg g_keep;                        // run: the lanes still hold this A (no reload)
    reg g_post_lane;                   // post table class per lane (funct7 = 9 rs2[1])
    reg g_post_keep;                   // post table still loaded from the last run (funct7 = 9 rs2[2])
    reg g_nowr;                        // run: no output writes (results only forwarded into the lanes)
    reg g_fold;                        // run: fold (T <= 64, K <= 1024: six W rows per pass, rs1[5])
    reg g_csum, g_csrc;                // run: keep the column sums (rs1[6]) / column sum source run (rs1[7])
    reg g_split;                       // run: split (T <= 64, K = 2048: the two halves of A in lanes t / 64 + t, rs1[8])
    reg [31:0] g_nb_addr;              // bias of the next GEMM (prefetch; funct7 = 16)
    reg [11:0] g_nb_n;
    reg run_fl;                        // the run started after a D-cache flush (the CPU wrote data)
    reg g_pend, g_go, g_fin, x_fin;    // E_SMG sequencing
    reg x_keept;                       // softmax run: keep the loaded tables (rs1[1])
    reg x_lanes;                       // softmax run: output rows also into the GEMM lanes (rs1[2])
    reg x_nowr;                        // softmax run: no output writes (rs1[4], with lanes)
    reg [8:0] x_lbase;                 // ... from lane word x_lbase on, padded with x_lpad (funct7 = 3)
    reg [7:0] x_lpad;
    reg [11:0] g_fwl, g_fwb, g_kl;     // forwarding into the lanes (funct7 = 10 / 11)
    reg g_fwnw;                        // funct7 = 10 rs1[12]: no memory writes of fully forwarded blocks
    reg [10:0] g_rot;
    reg [7:0] g_T;
    reg [19:0] g_tkl;                  // T * (kload ? kload : K) and N * K (funct7 = 2, upper bits)
    reg [23:0] g_nk;
    reg [11:0] g_K, g_N;
    reg signed [8:0] g_aoff, g_woff;
    reg [4:0] g_ls;
    reg [5:0] g_rs;
    reg signed [31:0] g_ooff, g_amin, g_amax;
    reg g_cmode, g_tmode;              // transposed A load / transposed output (run rs1[1], rs1[2])
    // elementwise
    reg [31:0] e_a, e_b, e_out, e_lut, e_om;
    reg [11:0] e_R, e_C;
    reg [1:0] e_amode, e_bmode, e_kind;
    reg e_rowsum;
    reg [4:0] e_ols;
    reg [5:0] e_ors;
    reg signed [31:0] e_ooff, e_amin, e_amax;
    reg e_gen;                         // generate the input tables in hardware
    reg [4:0] e_gls;
    reg [5:0] e_grsA, e_grsB;
    reg signed [8:0] e_goffA, e_goffB;
    reg [31:0] e_gmA, e_gmB;
    // DMA
    reg [31:0] m_src, m_dst, m_ss0, m_ss1, m_ds0, m_ds1;
    reg [19:0] m_L;
    reg [11:0] m_n0, m_n1;
    // softmax
    reg [31:0] x_in, x_out, x_lut;
    reg [11:0] x_rows, x_depth;
    // LayerNorm
    reg [31:0] l_x, l_b, l_y, l_desc;
    reg [11:0] l_R, l_C;
    reg l_addm;
    reg l_bbc;                         // LN: b is broadcast (one row, rs1[3])
    reg [7:0] l_pw;                    // LN: pair mode words (rs1[15:8])
    reg ln_pf;                         // LN descriptor prefetch pulse (f3 = 7, f7 = 4)
    reg l_lanes;                       // LayerNorm: y rows also into the GEMM lanes
    reg l_gm;                          // LayerNorm: rows of a gathered by index (embedding)
    reg [3:0] l_gsh;                   // ... rows of 2^l_gsh bytes

    reg start_pulse;                   // starts engine `eng`
    // (timing, v90) the start of each engine as a register of its own, written together with
    // start_pulse / eng (and g_go for the GEMM):
    //   sp_s = start_pulse && is_s,  sp_l = start_pulse && is_l,
    //   sp_g = (start_pulse && eng == E_GEMM) || g_go
    // The decode of eng used to sit in front of the start inputs: eng -> is_c -> start -> the
    // enables of the softmax engine was the worst path of the 110 MHz build of v87.
    reg sp_s, sp_l, sp_g;
    wire g_done, e_done, m_done, x_done, l_done;
    // LayerNorm / softmax output rows into the GEMM lanes (only one of them runs at a time)
    wire ln_we, sw_we;
    wire [6:0] ln_lane, sw_lane;
    wire [8:0] ln_addr, sw_addr;
    wire [31:0] ln_data, sw_data;
    wire lw_we = ln_we | sw_we;
    wire [6:0] lw_lane = ln_we ? ln_lane : sw_lane;
    wire [8:0] lw_addr = ln_we ? ln_addr : sw_addr;
    wire [31:0] lw_data = ln_we ? ln_data : sw_data;
    wire eng_done = (eng == E_GEMM && g_done) || (eng == E_EW && e_done) ||
                    (eng == E_DMA && m_done) || (eng == E_SM && x_done) || (eng == E_LN && l_done) ||
                    (eng == E_SMG && (g_fin || g_done) && (x_fin || x_done));
    wire sm_lut_done;
    // Final Project (timing): a local reset (asserted at once, released synchronously) and the read
    // data registered once before it fans out to the engines (all engines always accept R beats)
    // (kept active high up to the loads, so that no inverter sits behind the buffer; the ~4.6K
    // asynchronous loads are reached over a global net instead of the general routing)
    reg rst_s1;
    reg rst_h;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rst_s1 <= 1'b0; rst_h <= 1'b1; end
        else begin rst_s1 <= 1'b1; rst_h <= ~rst_s1; end
    end
    wire rst_hg;
`ifdef VERILATOR
    assign rst_hg = rst_h;
`else
    BUFG rst_buf (.I(rst_h), .O(rst_hg));
`endif
    wire rst_e = ~rst_hg;
    (* max_fanout = 40 *) reg [31:0] r_data_q;
    reg r_valid_q;
    always @(posedge clk or negedge rst_e) begin
        if (!rst_e) r_valid_q <= 1'b0;
        else r_valid_q <= M_AXI_RVALID;
    end
    always @(posedge clk) r_data_q <= M_AXI_RDATA;
    // (read burst owners: see the AXI master mux below)
    reg own_q;                         // owner of the beat in r_valid_q / r_data_q (1 = LN prefetch)
    wire l_pfrd;
    wire pick_pf;                      // the AR channel is given to the LN descriptor prefetch
    reg hold_pf, hold_n;               // a presented AR request keeps the channel until accepted
    wire of_full;                      // 16 read bursts in flight: no new request
    wire ar_ok = M_AXI_ARREADY && !of_full;
    wire g_so_valid;
    wire [31:0] g_so_data;
    wire [8:0] sm_room;
    wire sm_low;                       // (timing, v95) sm_room < 120, a register of the softmax engine

    // ---------------- per-engine AXI wires ----------------
    wire [31:0] g_araddr, g_awaddr, g_wdata, e_araddr, e_awaddr, e_wdata, d_araddr, d_awaddr, d_wdata, s_araddr, s_awaddr, s_wdata;
    wire [7:0] g_arlen, g_awlen, e_arlen, e_awlen, d_arlen, d_awlen, s_arlen, s_awlen;
    wire g_arvalid, g_rready, g_awvalid, g_wvalid, g_wlast;
    wire e_arvalid, e_rready, e_awvalid, e_wvalid, e_wlast;
    wire d_arvalid, d_rready, d_awvalid, d_wvalid, d_wlast;
    wire s_arvalid, s_rready, s_awvalid, s_wvalid, s_wlast;
    wire [31:0] l_araddr, l_awaddr, l_wdata;
    wire [7:0] l_arlen, l_awlen;
    wire l_arvalid, l_rready, l_awvalid, l_wvalid, l_wlast;
    wire [3:0] g_wstrb;
    wire is_c = eng == E_SMG;
    wire is_g = eng == E_GEMM || is_c, is_e = eng == E_EW, is_d = eng == E_DMA, is_s = eng == E_SM || is_c, is_l = eng == E_LN;
    // (timing, v95) is_c as a register, written together with eng in every place eng is written
    // (1 only with E_SMG). It selects the stream back-pressure of the GEMM engine (so_low below):
    // eng -> is_c -> "room of the softmax FIFO < 120" -> the issue of the engine -> the clock
    // enables of 200 registers was the worst path of the 110 MHz build of v92.
    reg is_c_q;
    // (timing, v104) eng == E_SM as a register as well (written next to is_c_q): the softmax read
    // valid (r_valid_q && ar_s && !own_q) was behind two decode LUTs of eng with 106 / 41 loads
    // (-0.227 ns at the softmax FIFO write enables in the 130 MHz build of v103)
    reg is_sm_q;
`ifdef VERILATOR
    always @(posedge clk) if (rst_e && is_c_q !== is_c) begin
        $display("SHADOW MISMATCH is_c: %b eng %d", is_c_q, eng);
        $stop;
    end
    always @(posedge clk) if (rst_e && is_sm_q !== (eng == E_SM)) begin
        $display("SHADOW MISMATCH is_sm: %b eng %d", is_sm_q, eng);
        $stop;
    end
`endif
`ifdef VERILATOR
    always @(posedge clk) if (rst_e && (sp_s !== (start_pulse && is_s) || sp_l !== (start_pulse && is_l) ||
                                        sp_g !== ((start_pulse && eng == E_GEMM) || g_go))) begin
        $display("SHADOW MISMATCH engine start: s %b l %b g %b start_pulse %b eng %d g_go %b", sp_s, sp_l, sp_g, start_pulse, eng, g_go);
        $stop;
    end
`endif
    // AXI channel owners (E_SMG splits them)
    wire ar_s = eng == E_SM || (is_c && !sm_lut_done);
    wire ar_g = eng == E_GEMM || (is_c && sm_lut_done);
    wire w_g = eng == E_GEMM;

    // ---------------- shared requantizers (GEMM drain / elementwise pipeline) ----------------
    wire g_rq_iv, e_rq_iv;
    wire [10:0] g_rq_itag;
    wire [9:0] e_rq_itag;
    wire [31:0] e_rq_mult, e_rq_ooff, e_rq_amin, e_rq_amax;
    wire [4:0] e_rq_ls;
    wire [5:0] e_rq_rs;
    wire [31:0] rq_full;
    wire [127:0] g_rq_acc, e_rq_acc;
    wire [31:0] g_rq_bias;
    wire l_rq_iv;
    wire [127:0] l_rq_acc;
    wire [10:0] l_rq_itag;
    wire [31:0] l_rq_mult, l_rq_ooff, l_rq_amin, l_rq_amax;
    wire [4:0] l_rq_ls;
    wire [5:0] l_rq_rs;
    // (timing) the selects of these muxes are registers of their own, written together with eng:
    // rq_l[i] = (eng == E_LN), rq_e[i] = (eng == E_EW); copies 0 .. 3 for the accumulators of the four
    // requantizers, 4 for the input-side parameters, 5 for the output-side ones
    (* dont_touch = "true" *) reg [5:0] rq_l;
    (* dont_touch = "true" *) reg [5:0] rq_e;
`ifdef VERILATOR
    always @(posedge clk) if (rst_e && (rq_l !== {6{eng == E_LN}} || rq_e !== {6{eng == E_EW}})) begin
        $display("SHADOW MISMATCH rq engine select: %b %b eng %d", rq_l, rq_e, eng); $stop;
    end
`endif
    wire rq_iv = rq_e[4] ? e_rq_iv : rq_l[4] ? l_rq_iv : g_rq_iv;
    wire [127:0] rq_acc;
    genvar ka;
    generate for (ka = 0; ka < 4; ka = ka + 1) begin : rq_am
        assign rq_acc[32 * ka +: 32] = rq_e[ka] ? e_rq_acc[32 * ka +: 32] : rq_l[ka] ? l_rq_acc[32 * ka +: 32] :
                                       g_rq_acc[32 * ka +: 32];
    end endgenerate
    wire [31:0] rq_bias = (rq_e[4] || rq_l[4]) ? 32'd0 : g_rq_bias;
    wire [10:0] rq_itag = rq_e[4] ? {1'b0, e_rq_itag} : rq_l[4] ? l_rq_itag : g_rq_itag;
    wire [31:0] rq_mult = rq_e[4] ? e_rq_mult : rq_l[4] ? l_rq_mult : g_mult;
    wire [4:0] rq_ls = rq_e[4] ? e_rq_ls : rq_l[4] ? l_rq_ls : g_ls;
    wire [5:0] rq_rs = rq_e[5] ? e_rq_rs : rq_l[5] ? l_rq_rs : g_rs;
    wire [31:0] rq_ooff = rq_e[5] ? e_rq_ooff : rq_l[5] ? l_rq_ooff : g_ooff;
    wire [31:0] rq_amin = rq_e[5] ? e_rq_amin : rq_l[5] ? l_rq_amin : g_amin;
    wire [31:0] rq_amax = rq_e[5] ? e_rq_amax : rq_l[5] ? l_rq_amax : g_amax;
    wire [3:0] rq_ov4;
    wire [10:0] rq_otag;
    wire [10:0] rq_ptag;               // rq_otag of the next cycle
    wire [10:0] rq_p2tag;              // rq_otag of the cycle after the next one
    wire [31:0] rq_q;
    genvar k;
    generate for (k = 0; k < 4; k = k + 1) begin : rq
        wire [10:0] tag_o, tag_p, tag_p2;
        wire [31:0] full_o;
        fp_requant #(.TAGW(11)) unit (
            .clk(clk), .in_valid(rq_iv), .in_tag(rq_itag), .acc(rq_acc[32 * k +: 32]), .bias(rq_bias),
            .mult(rq_mult), .lshift(rq_ls), .rshift(rq_rs), .out_off(rq_ooff), .act_min(rq_amin), .act_max(rq_amax),
            .out_valid(rq_ov4[k]), .out_tag(tag_o), .out_q(rq_q[8 * k +: 8]), .out_full(full_o),
            .pre_tag(tag_p), .pre2_tag(tag_p2));
        if (k == 0) begin : t0
            assign rq_otag = tag_o;
            assign rq_ptag = tag_p;
            assign rq_p2tag = tag_p2;
            assign rq_full = full_o;
        end
    end endgenerate
    wire rq_ov = rq_ov4[0];

    // ---------------- engines ----------------
    fp_gemm3 gemm (
        .clk(clk), .rst_n(rst_e), .start(sp_g),
        .a_addr(g_a), .w_addr(g_w), .bias_addr(g_bias), .out_addr(g_out), .ostride(g_ostride),
        .T(g_T), .K(g_K), .N(g_N), .tkl(g_tkl), .nk(g_nk), .a_off(g_aoff), .w_off(g_woff), .cmode(g_cmode), .tmode(g_tmode),
        .lda(g_lda), .ldw(g_ldw), .post_en(g_post_en), .post_addr(g_post), .keep_a(g_keep),
        .fwd_lim(g_fwl), .fwd_base(g_fwb), .rot(g_rot), .kload(g_kl), .fwd_nowr(g_fwnw),
        .ext_we(lw_we), .ext_lane(lw_lane), .ext_addr(lw_addr), .ext_data(lw_data),
        // no-write runs use the stream path with nothing downstream
        .post_lane(g_post_lane), .post_keep(g_post_keep), .fold(g_fold), .csum(g_csum), .csrc(g_csrc), .split(g_split), .nb_addr(g_nb_addr), .nb_n(g_nb_n), .nb_inval(run_fl), .stream(is_c || g_nowr), .so_valid(g_so_valid), .so_data(g_so_data),
        .so_room(is_c ? sm_room : 9'd256),
        .so_low(is_c_q && sm_low),
        .done(g_done),
        .araddr(g_araddr), .arlen(g_arlen), .arvalid(g_arvalid), .arready(ar_ok && ar_g && !pick_pf),
        .rdata(r_data_q), .rvalid(r_valid_q && ar_g && !own_q), .rready(g_rready),
        .awaddr(g_awaddr), .awlen(g_awlen), .awvalid(g_awvalid), .awready(M_AXI_AWREADY && w_g),
        .wdata(g_wdata), .wstrb(g_wstrb), .wlast(g_wlast), .wvalid(g_wvalid), .wready(M_AXI_WREADY && w_g),
        .bvalid(M_AXI_BVALID && w_g),
        .rq_iv(g_rq_iv), .rq_itag(g_rq_itag), .rq_acc(g_rq_acc), .rq_bias(g_rq_bias),
        .rq_ov(rq_ov && is_g), .rq_otag(rq_otag), .rq_p2tag(rq_p2tag), .rq_q(rq_q));

    // The elementwise engine is no longer instantiated (every elementwise op of the model is
    // fused into the LayerNorm / attention paths or runs on the CPU); its commands complete at once.
    assign e_done = 1'b1;
    assign e_araddr = 32'd0; assign e_arlen = 8'd0; assign e_arvalid = 1'b0; assign e_rready = 1'b1;
    assign e_awaddr = 32'd0; assign e_awlen = 8'd0; assign e_awvalid = 1'b0;
    assign e_wdata = 32'd0; assign e_wlast = 1'b0; assign e_wvalid = 1'b0;
    assign e_rq_iv = 1'b0; assign e_rq_acc = 128'd0; assign e_rq_itag = 10'd0;
    assign e_rq_mult = 32'd0; assign e_rq_ls = 5'd0; assign e_rq_rs = 6'd0;
    assign e_rq_ooff = 32'd0; assign e_rq_amin = 32'd0; assign e_rq_amax = 32'd0;

    // the block copy engine (funct3 = 5) was removed in v34: the only remaining user (GATHER of the
    // embedding rows) is done by the LayerNorm engine's gather mode; a copy command completes at once
    // (the firmware does not issue it: FP_DMA_NPU = 0)
    assign m_done = 1'b1;
    assign d_araddr = 32'd0; assign d_arlen = 8'd0; assign d_arvalid = 1'b0; assign d_rready = 1'b1;
    assign d_awaddr = 32'd0; assign d_awlen = 8'd0; assign d_awvalid = 1'b0;
    assign d_wdata = 32'd0; assign d_wlast = 1'b0; assign d_wvalid = 1'b0;

    fp_sm sm (
        .clk(clk), .rst_n(rst_e), .start(sp_s), .in_addr(x_in), .out_addr(x_out), .lut_addr(x_lut),
        .rows(x_rows), .depth(x_depth), .done(x_done),
        .stream(is_c), .s_in_valid(g_so_valid && is_c), .s_in_data(g_so_data), .s_room(sm_room), .s_low(sm_low), .lut_done(sm_lut_done),
        .keep_tab(x_keept), .nowrite(x_nowr), .lanes(x_lanes), .lbase(x_lbase), .lpad(x_lpad),
        .lw_we(sw_we), .lw_lane(sw_lane), .lw_addr(sw_addr), .lw_data(sw_data),
        .araddr(s_araddr), .arlen(s_arlen), .arvalid(s_arvalid), .arready(ar_ok && ar_s && !pick_pf),
        .rdata(r_data_q), .rvalid(r_valid_q && (is_sm_q || (is_c_q && !sm_lut_done)) && !own_q), .rready(s_rready),
        .awaddr(s_awaddr), .awlen(s_awlen), .awvalid(s_awvalid), .awready(M_AXI_AWREADY && is_s),
        .wdata(s_wdata), .wlast(s_wlast), .wvalid(s_wvalid), .wready(M_AXI_WREADY && is_s),
        .bvalid(M_AXI_BVALID && is_s));

    // ---------------- AXI master mux ----------------
    fp_ln ln (
        .clk(clk), .rst_n(rst_e), .start(sp_l), .addm(l_addm), .bbc(l_bbc), .pw_i(l_pw), .pf_start(ln_pf), .pf_rd(l_pfrd), .a_addr(l_x), .b_addr(l_b),
        .lanes(l_lanes), .gmode(l_gm), .gsh(l_gsh), .lw_we(ln_we), .lw_lane(ln_lane), .lw_addr(ln_addr), .lw_data(ln_data),
        .y_addr(l_y), .desc_addr(l_desc),
        .R(l_R), .C(l_C), .done(l_done),
        .araddr(l_araddr), .arlen(l_arlen), .arvalid(l_arvalid), .arready(ar_ok && (is_l || pick_pf)),
        .rdata(r_data_q), .rvalid(r_valid_q && (is_l || own_q)), .rready(l_rready),
        .awaddr(l_awaddr), .awlen(l_awlen), .awvalid(l_awvalid), .awready(M_AXI_AWREADY && is_l),
        .wdata(l_wdata), .wlast(l_wlast), .wvalid(l_wvalid), .wready(M_AXI_WREADY && is_l),
        .bvalid(M_AXI_BVALID && is_l),
        .rq_iv(l_rq_iv), .rq_acc(l_rq_acc), .rq_itag(l_rq_itag), .rq_mult(l_rq_mult), .rq_ls(l_rq_ls),
        .rq_rs(l_rq_rs), .rq_ooff(l_rq_ooff), .rq_amin(l_rq_amin), .rq_amax(l_rq_amax),
        .rq_ov(rq_ov && is_l), .rq_q(rq_q), .rq_otag(rq_otag), .rq_ptag(rq_ptag));

    // the engine of the command owns AR; the LN descriptor prefetch gets the channel when that engine
    // presents no request (a presented request keeps the channel until accepted)
    wire [31:0] n_araddr = is_e ? e_araddr  : is_d ? d_araddr  : ar_s ? s_araddr  : is_l ? l_araddr  : g_araddr;
    wire [7:0] n_arlen   = is_e ? e_arlen   : is_d ? d_arlen   : ar_s ? s_arlen   : is_l ? l_arlen   : g_arlen;
    wire n_arvalid       = is_e ? e_arvalid : is_d ? d_arvalid : ar_s ? s_arvalid : is_l ? l_arvalid : ar_g ? g_arvalid : 1'b0;
    // (a presented prefetch request stays until accepted, also when the LN run starts meanwhile)
    wire pf_req = l_pfrd && l_arvalid && (!is_l || hold_pf);
    assign pick_pf = hold_pf || (!hold_n && !n_arvalid && pf_req);
    // owner of every read burst in flight (1 = the LN descriptor prefetch): R beats return in the
    // order of their AR requests, the last beat of a burst ends it
    reg ofifo [0:15];
    reg [3:0] o_wp, o_rp;
    assign of_full = o_wp + 4'd1 == o_rp;
    always @(posedge clk) if (M_AXI_ARVALID && M_AXI_ARREADY) ofifo[o_wp] <= pick_pf;
    always @(posedge clk or negedge rst_e) begin
        if (!rst_e) begin o_wp <= 0; o_rp <= 0; own_q <= 0; hold_pf <= 0; hold_n <= 0; end
        else begin
            if (M_AXI_ARVALID && M_AXI_ARREADY) o_wp <= o_wp + 1'b1;
            if (M_AXI_RVALID && M_AXI_RLAST) o_rp <= o_rp + 1'b1;
            own_q <= ofifo[o_rp];
            hold_pf <= pick_pf && M_AXI_ARVALID && !M_AXI_ARREADY;
            hold_n <= !pick_pf && M_AXI_ARVALID && !M_AXI_ARREADY;
        end
    end
    assign M_AXI_ARADDR  = pick_pf ? l_araddr : n_araddr;
    assign M_AXI_ARLEN   = pick_pf ? l_arlen : n_arlen;
    assign M_AXI_ARVALID = (pick_pf ? pf_req : n_arvalid) && !of_full;
    assign M_AXI_RREADY  = 1'b1;   // every engine accepts R beats at once (registered above)
    assign M_AXI_AWADDR  = is_e ? e_awaddr  : is_d ? d_awaddr  : is_s ? s_awaddr  : is_l ? l_awaddr  : g_awaddr;
    assign M_AXI_AWLEN   = is_e ? e_awlen   : is_d ? d_awlen   : is_s ? s_awlen   : is_l ? l_awlen   : g_awlen;
    assign M_AXI_AWVALID = is_e ? e_awvalid : is_d ? d_awvalid : is_s ? s_awvalid : is_l ? l_awvalid : w_g ? g_awvalid : 1'b0;
    assign M_AXI_WDATA   = is_e ? e_wdata   : is_d ? d_wdata   : is_s ? s_wdata   : is_l ? l_wdata   : g_wdata;
    assign M_AXI_WSTRB   = w_g ? g_wstrb : 4'hF;
    assign M_AXI_WLAST   = is_e ? e_wlast   : is_d ? d_wlast   : is_s ? s_wlast   : is_l ? l_wlast   : g_wlast;
    assign M_AXI_WVALID  = is_e ? e_wvalid  : is_d ? d_wvalid  : is_s ? s_wvalid  : is_l ? l_wvalid  : w_g ? g_wvalid : 1'b0;

    // ---------------- command decode ----------------
    always @(posedge clk or negedge rst_e) begin
        if (!rst_e) begin
            state <= S_IDLE; eng <= E_NONE; is_c_q <= 1'b0; is_sm_q <= 1'b0; rq_l <= 6'h00; rq_e <= 6'h00; start_pulse <= 0; sp_s <= 0; sp_l <= 0; sp_g <= 0; NPU_out <= 0; NPU_done <= 0; ln_pf <= 0; run_fl <= 0;
            g_a <= 0; g_w <= 0; g_bias <= 0; g_out <= 0; g_ostride <= 0; g_mult <= 0; g_T <= 0; g_K <= 0; g_N <= 0; g_tkl <= 0; g_nk <= 0;
            g_lda <= 0; g_ldw <= 0; g_post <= 0; g_post_en <= 0; g_keep <= 0; g_post_lane <= 0; g_nowr <= 0; g_post_keep <= 0; g_fold <= 0; g_csum <= 0; g_csrc <= 0; g_split <= 0; g_nb_addr <= 0; g_nb_n <= 0;
            g_pend <= 0; g_go <= 0; g_fin <= 0; x_fin <= 0; x_keept <= 0; x_lanes <= 0; x_nowr <= 0; x_lbase <= 0; x_lpad <= 0;
            g_fwl <= 0; g_fwb <= 0; g_kl <= 0; g_rot <= 0; g_fwnw <= 0;
            l_x <= 0; l_b <= 0; l_y <= 0; l_desc <= 0; l_R <= 0; l_C <= 0; l_addm <= 0; l_bbc <= 0; l_pw <= 0; l_lanes <= 0; l_gm <= 0; l_gsh <= 0;
            g_aoff <= 0; g_woff <= 0; g_cmode <= 0; g_tmode <= 0; g_ls <= 0; g_rs <= 0; g_ooff <= 0; g_amin <= -128; g_amax <= 127;
            e_a <= 0; e_b <= 0; e_out <= 0; e_lut <= 0; e_om <= 0; e_R <= 0; e_C <= 0; e_amode <= 0; e_bmode <= 0;
            e_kind <= 0; e_rowsum <= 0; e_ols <= 0; e_ors <= 0; e_ooff <= 0; e_amin <= -128; e_amax <= 127;
            e_gen <= 0; e_gls <= 0; e_grsA <= 0; e_grsB <= 0; e_goffA <= 0; e_goffB <= 0; e_gmA <= 0; e_gmB <= 0;
            m_src <= 0; m_dst <= 0; m_ss0 <= 0; m_ss1 <= 0; m_ds0 <= 0; m_ds1 <= 0; m_L <= 0; m_n0 <= 0; m_n1 <= 0;
            x_in <= 0; x_out <= 0; x_lut <= 0; x_rows <= 0; x_depth <= 0;
        end else begin
            NPU_done <= 0;
            start_pulse <= 0;
            sp_s <= 0; sp_l <= 0; sp_g <= 0;
            ln_pf <= 0;
            // E_SMG: the GEMM starts once the softmax engine has its tables
            g_go <= 0;
            if (start_pulse && eng == E_SMG) g_pend <= 1;
            else if (g_pend && sm_lut_done && !g_go) begin g_go <= 1; sp_g <= 1; g_pend <= 0; end
            if (eng == E_SMG && g_done) g_fin <= 1;
            if (eng == E_SMG && x_done) x_fin <= 1;
            case (state)
                S_IDLE: if (NPU_start) begin
                    state <= S_DONE;   // configuration writes finish in one cycle
                    NPU_out <= 32'd0;
                    case (funct3_i[2:0])
                        // funct7 = 16: bias of the next GEMM (prefetched once this one has read its W)
                        3'd3: if (funct7_i[4]) begin g_nb_addr <= rs1_i; g_nb_n <= rs2_i[11:0]; end
                        else if (funct7_i[3]) begin
                            case (funct7_i[1:0])
                                2'd0: begin g_lda <= rs1_i; g_ldw <= rs2_i; end                       // funct7 = 8
                                2'd1: begin g_post <= rs1_i; g_post_en <= rs2_i[0]; g_post_lane <= rs2_i[1]; g_post_keep <= rs2_i[2]; end   // funct7 = 9
                                2'd2: begin g_fwl <= rs1_i[11:0]; g_fwb <= rs2_i[11:0]; g_fwnw <= rs1_i[12]; end   // funct7 = 10
                                default: begin g_rot <= rs1_i[10:0]; g_kl <= rs2_i[11:0]; end         // funct7 = 11
                            endcase
                        end
                        else case (funct7_i[2:0])
                            3'd0: begin g_a <= rs1_i; g_w <= rs2_i; end
                            3'd1: begin g_bias <= rs1_i; g_out <= rs2_i; end
                            3'd2: begin g_T <= rs1_i[7:0]; g_K <= rs2_i[11:0]; g_nk <= rs1_i[31:8]; g_tkl <= rs2_i[31:12]; end
                            3'd3: begin g_N <= rs1_i[11:0]; g_ostride <= rs2_i; end
                            3'd4: begin g_aoff <= rs1_i[8:0]; g_woff <= rs2_i[8:0]; end
                            3'd5: begin
                                g_mult <= rs1_i;
                                g_ls <= $signed(rs2_i) > 0 ? rs2_i[4:0] : 5'd0;
                                g_rs <= $signed(rs2_i) < 0 ? (6'd0 - rs2_i[5:0]) : 6'd0;
                            end
                            3'd6: begin
                                g_ooff <= rs1_i;
                                g_amin <= {{16{rs2_i[15]}}, rs2_i[15:0]};
                                g_amax <= {{16{rs2_i[31]}}, rs2_i[31:16]};
                            end
                            default: begin
                                g_cmode <= rs1_i[1]; g_tmode <= rs1_i[2]; g_keep <= rs1_i[3]; g_nowr <= rs1_i[4];
                                g_fold <= rs1_i[5]; g_csum <= rs1_i[6]; g_csrc <= rs1_i[7]; g_split <= rs1_i[8];
                                eng <= E_GEMM; is_c_q <= 1'b0; is_sm_q <= 1'b0; rq_l <= 6'h00; rq_e <= 6'h00; state <= rs2_i[0] ? S_FLUSH : S_RUN; start_pulse <= !rs2_i[0];
                                sp_g <= !rs2_i[0];
                                run_fl <= rs2_i[0];
                            end
                        endcase
                        3'd4: if (funct7_i[3]) begin e_gmA <= rs1_i; e_gmB <= rs2_i; end   // funct7 = 8
                        else case (funct7_i[2:0])
                            3'd0: begin e_a <= rs1_i; e_b <= rs2_i; end
                            3'd1: begin e_out <= rs1_i; e_lut <= rs2_i; end
                            3'd2: begin e_R <= rs1_i[11:0]; e_C <= rs2_i[11:0]; end
                            3'd3: begin
                                e_amode <= rs1_i[1:0]; e_bmode <= rs1_i[3:2]; e_kind <= rs1_i[9:8]; e_rowsum <= rs1_i[12];
                                e_om <= rs2_i;
                            end
                            3'd4: begin e_ols <= rs1_i[12:8]; e_ors <= rs1_i[5:0]; e_ooff <= rs2_i; end
                            3'd5: begin e_amin <= rs1_i; e_amax <= rs2_i; end
                            3'd6: begin   // rs1 = {gen[31], ls[20:16], rsA[13:8], rsB[5:0]}, rs2 = {offA[24:16], offB[8:0]}
                                e_gen <= rs1_i[31]; e_gls <= rs1_i[20:16]; e_grsA <= rs1_i[13:8]; e_grsB <= rs1_i[5:0];
                                e_goffA <= rs2_i[24:16]; e_goffB <= rs2_i[8:0];
                            end
                            default: begin eng <= E_EW; is_c_q <= 1'b0; is_sm_q <= 1'b0; rq_l <= 6'h00; rq_e <= 6'h3F; state <= rs2_i[0] ? S_FLUSH : S_RUN; start_pulse <= !rs2_i[0]; end
                        endcase
                        3'd5: case (funct7_i[2:0])
                            3'd0: begin m_src <= rs1_i; m_dst <= rs2_i; end
                            3'd1: begin m_L <= rs1_i[19:0]; m_n0 <= rs2_i[11:0]; end
                            3'd2: m_n1 <= rs1_i[11:0];
                            3'd3: begin m_ss0 <= rs1_i; m_ss1 <= rs2_i; end
                            3'd4: begin m_ds0 <= rs1_i; m_ds1 <= rs2_i; end
                            default: begin eng <= E_DMA; is_c_q <= 1'b0; is_sm_q <= 1'b0; rq_l <= 6'h00; rq_e <= 6'h00; state <= rs2_i[0] ? S_FLUSH : S_RUN; start_pulse <= !rs2_i[0]; end
                        endcase
                        3'd6: case (funct7_i[2:0])
                            3'd0: begin x_in <= rs1_i; x_out <= rs2_i; end
                            3'd1: x_lut <= rs1_i;
                            3'd2: begin x_rows <= rs1_i[11:0]; x_depth <= rs2_i[11:0]; end
                            3'd3: begin x_lbase <= rs1_i[8:0]; x_lpad <= rs2_i[7:0]; end
                            default: begin
                                eng <= rs1_i[0] ? E_SMG : E_SM; is_c_q <= rs1_i[0]; is_sm_q <= !rs1_i[0]; rq_l <= 6'h00; rq_e <= 6'h00; state <= rs2_i[0] ? S_FLUSH : S_RUN; start_pulse <= !rs2_i[0];
                                sp_s <= !rs2_i[0];
                                x_keept <= rs1_i[1]; x_lanes <= rs1_i[2]; x_nowr <= rs1_i[4];
                                // stream mode: the GEMM may keep its A (rs1[3], with funct7 = 11 rot)
                                if (rs1_i[0]) begin g_cmode <= 0; g_tmode <= 0; g_keep <= rs1_i[3]; g_nowr <= 0; g_fold <= 0; g_csum <= 0; g_csrc <= 0; g_split <= 0; end
                                g_fin <= 0; x_fin <= 0; g_pend <= 0;
                            end
                        endcase
                        3'd7: case (funct7_i[2:0])
                            3'd0: begin l_x <= rs1_i; l_y <= rs2_i; end
                            3'd1: begin l_desc <= rs1_i; l_b <= rs2_i; end
                            3'd2: begin l_R <= rs1_i[11:0]; l_C <= rs2_i[11:0]; end
                            3'd3: begin l_addm <= rs1_i[0]; l_lanes <= rs1_i[1]; l_gm <= rs1_i[2]; l_bbc <= rs1_i[3]; l_gsh <= rs1_i[7:4]; l_pw <= rs1_i[15:8]; end
                            // descriptor prefetch of the next LayerNorm (returns at once; rs1 = descriptor,
                            // rs2 = {pw[23:16], C[11:0]}): read while the following engines run
                            3'd4: begin l_desc <= rs1_i; l_C <= rs2_i[11:0]; l_pw <= rs2_i[23:16]; l_gm <= 1'b0; ln_pf <= 1'b1; end
                            default: begin eng <= E_LN; is_c_q <= 1'b0; is_sm_q <= 1'b0; rq_l <= 6'h3F; rq_e <= 6'h00; state <= rs2_i[0] ? S_FLUSH : S_RUN; start_pulse <= !rs2_i[0]; sp_l <= !rs2_i[0]; end
                        endcase
                        3'd0: NPU_out <= rs1_i + rs2_i + funct7_i;
                        default: ;
                    endcase
                end
                S_FLUSH: if (cache_flush_ack) begin
                    start_pulse <= 1; sp_s <= is_s; sp_l <= is_l; sp_g <= eng == E_GEMM; state <= S_RUN;
                end
                S_RUN: if (eng_done) begin eng <= E_NONE; is_c_q <= 1'b0; is_sm_q <= 1'b0; rq_l <= 6'h00; rq_e <= 6'h00; state <= S_DONE; end
                S_DONE: begin NPU_done <= 1; state <= S_IDLE; end
            endcase
        end
    end
endmodule
