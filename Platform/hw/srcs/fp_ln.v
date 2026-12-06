`timescale 1ns / 1ps
// LayerNorm engine (funct3 = 7): the residual ADD and the BERT LayerNorm behind it in one pass,
// bit-exact with the CPU kernels:
//   x   = ADD(a, b)
//   mu  = MEAN(x)                 per row, via thresholds over the row sum (exact float formula)
//   d   = SQUARED_DIFFERENCE(x, mu)
//   var = MEAN(d)                 thresholds over the row sum of d
//   rs  = RSQ[var]                ADD(var, eps) followed by RSQRT, one 256-entry table
//   g   = MUL(rs, gamma[c])
//   a'  = MUL(x, g)
//   b'  = MUL(mu, g)
//   cc  = SUB(beta[c], b')
//   y   = ADD(a', cc)
// Descriptor (word offsets):
//   0x000 TA: LA8, LA15, LA16, LA0   input tables of the first operands (int32, 256 each)
//   0x400 TB: LB8, LB15, LB16, LB0   ... of the second operands
//   0x800 T1, 0x900 T2               MEAN thresholds: v = #{i in 1..255 : T[i] <= sum} - 128
//   0xA00 RSQ (256 bytes)
//   0xA40 7 requant sets {mult, {rs[13:8], ls[4:0]}, ooff, {amax[31:16], amin[15:0]}} for
//         SQD, M12, M13, M14, S15, A16, A0, then 3 MUL offset words {off2[24:16], off1[8:0]}
//         (M12: rs, gamma; M13: x, g; M14: mu, g)
//   0xA5F number of gamma list words (1 .. 64)
//   0xA60 Z table of the ADD engine (32 words, see fp_ln_add)
//   0xA80 gamma as list index ^ 0x80 (C bytes), then beta (C bytes), then the gamma list (64 words:
//         byte k = the gamma value of index k). T12 / T14 are indexed by the gamma index:
//         T12[i] = MUL(rs, glist[i]), T14[i] = MUL(mu, T12[i]); only the list entries are computed
//   (gather mode) R row indices (one per word, low 16 bits): row r of a is read from
//   a_addr + (idx[r] << gsh), i.e. a GATHER of embedding rows of C = 2^gsh bytes (R <= 128)
// Tensors are [R][C] int8, word aligned, C % 4 == 0, 64 <= C <= 2048, R <= 2048.
// The ADD runs on its own engine (two elements per cycle on two dedicated 2-DSP requantizers, see
// fp_ln_add; its parameters are restricted, the firmware checks them): rows are added as soon as
// they are loaded, up to two rows ahead of the LayerNorm passes, which run four elements per cycle
// on the shared requantizers:
//   TSQ(0) M12(0) M14(0) M13(0) | TSQ(1) S15(0) A16(0) M12(1) M14(1) M13(1) | TSQ(2) S15(1) ...
// TSQ is the table pass T_sqd[v] = SQD(v, mu) over the x range of the row; the row sum of
// SQD(x, mu) is then looked up (four elements per cycle, no requantizer) and the variance
// searched while S15 / A16 of the row before run. M12 / M14 are table passes too (see below).
(* use_dsp = "no" *)
module fp_ln (
    input clk, input rst_n,
    input start,
    // descriptor prefetch (bitstream v49+): pf_start reads the descriptor at desc_addr (C, pw_i as
    // the coming run) while other engines run; a run with the same descriptor then skips it
    input pf_start,
    output pf_rd,                                 // the prefetch is reading (its AR requests)
    input addm,                                   // 1: x = ADD(a, b)
    input bbc,                                    // b is one row for all rows (broadcast)
    input [7:0] pw_i,                             // pair mode: pair words (0 = off), known at start
    input lanes,                                  // 1: y rows also go to the GEMM lanes (R <= 128)
    input gmode, input [3:0] gsh,                 // gather mode: rows of a by index (R <= 128)
    output reg lw_we, output reg [6:0] lw_lane, output reg [8:0] lw_addr, output reg [31:0] lw_data,
    input [31:0] a_addr, input [31:0] b_addr, input [31:0] y_addr, input [31:0] desc_addr,
    input [11:0] R, input [11:0] C,
    output reg done,
    output reg [31:0] araddr, output reg [7:0] arlen, output reg arvalid, input arready,
    input [31:0] rdata, input rvalid, output rready,
    output reg [31:0] awaddr, output reg [7:0] awlen, output reg awvalid, input awready,
    output [31:0] wdata, output wlast, output wvalid, input wready,
    input bvalid,
    // shared requantizers
    output rq_iv, output [127:0] rq_acc, output [10:0] rq_itag,
    output [31:0] rq_mult, output [4:0] rq_ls, output [5:0] rq_rs,
    output [31:0] rq_ooff, output [31:0] rq_amin, output [31:0] rq_amax,
    input rq_ov, input [31:0] rq_q, input [10:0] rq_otag,
    input [10:0] rq_ptag                          // rq_otag of the next cycle
);
    localparam DESC_W = 13'hA80;
    wire [9:0] CW = C[11:2];                      // words per row
    // pair mode: S15 runs over the distinct (beta, gamma) pairs of the row (PW words):
    // after gamma come the pair betas (PW words), the pair gamma indices (PW words) and the pair
    // index of every column (16 bit, 2 CW words) instead of beta (CW words)
    reg [7:0] pwn;                                // pair words (0: no pair mode)
    reg pm;                                       // pwn != 0 ((timing, v71) latched with pwn)
    // (timing, v94) The five layout values were a chain of five adders (bet_end_c -> pg_end_c ->
    // gl_start_c -> + 64 -> + R, the *_r wires of the simulation check below). Each value is now
    // its own sum of the same terms (14 bit, so the grouping does not matter), two adders deep:
    //   bet_end   = DESC_W + CW + (pm ? PW : CW)
    //   pg_end    = DESC_W + CW + (pm ? 2 PW : CW)
    //   gl_start  = DESC_W + 2 CW + (pm ? 2 PW + CW : 0)
    //   idx_start = gl_start + 64,  desc_words = idx_start + (gmode ? R : 0)
    wire [13:0] lay_b = {1'b0, DESC_W} + {4'd0, CW};
    wire [13:0] lay_px = pm ? {5'd0, pwn, 1'b0} + {4'd0, CW} : 14'd0;
    wire [13:0] lay_g = {1'b0, DESC_W} + {3'd0, CW, 1'b0};
    wire [13:0] lay_i = {1'b0, DESC_W} + 14'd64 + {3'd0, CW, 1'b0};
    wire [13:0] lay_ig = lay_i + (gmode ? {6'd0, R[7:0]} : 14'd0);
    wire [13:0] bet_end_c = lay_b + (pm ? {6'd0, pwn} : {4'd0, CW});
    wire [13:0] pg_end_c = lay_b + (pm ? {5'd0, pwn, 1'b0} : {4'd0, CW});
    wire [13:0] gl_start_c = lay_g + lay_px;
    // (timing: registered; they are constant during a run, the descriptor arrives later than a cycle)
    reg [13:0] bet_end, pg_end, gl_start, idx_start, desc_words;
    always @(posedge clk) begin
        bet_end <= bet_end_c; pg_end <= pg_end_c; gl_start <= gl_start_c;
        idx_start <= lay_i + lay_px;
        desc_words <= lay_ig + lay_px;
    end
`ifdef VERILATOR
    // simulation only, every cycle: the D values against the chained sums
    wire [13:0] bet_end_r = {1'b0, DESC_W} + {4'd0, CW} + (pm ? {6'd0, pwn} : {4'd0, CW});
    wire [13:0] pg_end_r = bet_end_r + (pm ? {6'd0, pwn} : 14'd0);
    wire [13:0] gl_start_r = pg_end_r + (pm ? {3'd0, CW, 1'b0} : 14'd0);
    wire [13:0] idx_start_r = gl_start_r + 14'd64;
    wire [13:0] desc_words_r = gl_start_r + 14'd64 + (gmode ? {6'd0, R[7:0]} : 14'd0);
    wire [13:0] idx_start_c = lay_i + lay_px;
    wire [13:0] desc_words_c = lay_ig + lay_px;
    always @(posedge clk) if (bet_end_c !== bet_end_r || pg_end_c !== pg_end_r || gl_start_c !== gl_start_r ||
                              idx_start_c !== idx_start_r || desc_words_c !== desc_words_r) begin
        $display("SHADOW MISMATCH ln layout: %h %h | %h %h | %h %h | %h %h | %h %h (pm %b pwn %d CW %d gmode %b R %d)",
                 bet_end_c, bet_end_r, pg_end_c, pg_end_r, gl_start_c, gl_start_r, idx_start_c, idx_start_r,
                 desc_words_c, desc_words_r, pm, pwn, CW, gmode, R);
        $stop;
    end
`endif
    // the same at the start (pwn is latched in that cycle): pair mode adds 2 PW + CW words
    wire [13:0] desc_words_s = {1'b0, DESC_W} + {3'd0, CW, 1'b0} + 14'd64 + (gmode ? {6'd0, R[7:0]} : 14'd0) +
                               (pw_i != 8'd0 ? {5'd0, pw_i, 1'b0} + {4'd0, CW} : 14'd0);
    // total output words R * CW (shift-add, used once per run)
    wire [21:0] rcw = (R[0] ? {12'd0, CW} : 22'd0) + (R[1] ? {11'd0, CW, 1'd0} : 22'd0) +
                      (R[2] ? {10'd0, CW, 2'd0} : 22'd0) + (R[3] ? {9'd0, CW, 3'd0} : 22'd0) +
                      (R[4] ? {8'd0, CW, 4'd0} : 22'd0) + (R[5] ? {7'd0, CW, 5'd0} : 22'd0) +
                      (R[6] ? {6'd0, CW, 6'd0} : 22'd0) + (R[7] ? {5'd0, CW, 7'd0} : 22'd0) +
                      (R[8] ? {4'd0, CW, 8'd0} : 22'd0) + (R[9] ? {3'd0, CW, 9'd0} : 22'd0) +
                      (R[10] ? {2'd0, CW, 10'd0} : 22'd0) + (R[11] ? {1'd0, CW, 11'd0} : 22'd0);
    // (timing: registered. R and C are set by commands of their own, cycles before the start)
    reg [21:0] rcw_q;
    always @(posedge clk) rcw_q <= rcw;
`ifdef VERILATOR
    always @(posedge clk) if (start && rcw_q !== rcw) begin
        $display("SHADOW MISMATCH ln rcw: %h != %h", rcw_q, rcw); $stop;
    end
`endif

    // ======================= read side =======================
    localparam F_IDLE = 3'd0, F_DESC = 3'd1, F_LOAD = 3'd2, F_HAND = 3'd4, F_END = 3'd5,
               F_WAIT = 3'd6, F_PF = 3'd7;
    reg pf_ok;                                    // the descriptor at pf_addr is loaded
    reg [31:0] pf_addr;
    reg pf_run;                                   // a run started while its descriptor was prefetched
    reg pf_miss;                                  // ... with another descriptor (read it afterwards)
    assign pf_rd = fs == F_PF;
    reg [2:0] fs;
    // requests: descriptor, then per row two segments (a, b)
    reg rd_phase;                                 // 0 descriptor, 1 rows
    reg [31:0] rd_addr;
    reg [19:0] rd_left;                           // words left in the current request run
    reg [11:0] q_row;                             // row being requested
    reg q_seg;                                    // 0 = a / x, 1 = b
    reg [8:0] cred;
    reg [13:0] di;                                // descriptor word index (arrival order)
    assign rready = 1'b1;
    wire r_fire = rvalid;
    wire to_desc = di != desc_words;
    wire [10:0] rd_page = 11'd1024 - {1'b0, rd_addr[11:2]};
    wire [19:0] rd_room = rd_page < 11'd32 ? {9'd0, rd_page} : 20'd32;
    wire [19:0] rd_beats_c = rd_left < rd_room ? rd_left : rd_room;
    // the burst length is taken from a register: rk_b belongs to (rk_a, rk_l), a request only goes
    // when these are the current address / count (a cycle after they changed; arvalid is still
    // high then when the change came from a request)
    reg [9:0] rk_a;
    reg [19:0] rk_l;
    reg [5:0] rk_b;
    reg rk_last;                                  // the burst is the last one of the run
    always @(posedge clk) begin
        rk_a <= rd_addr[11:2]; rk_l <= rd_left; rk_b <= rd_beats_c[5:0]; rk_last <= rd_left == rd_beats_c;
    end
    wire rk_ok = rk_a == rd_addr[11:2] && rk_l == rd_left;
    wire [19:0] rd_beats = {14'd0, rk_b};
    wire ar_go = !arvalid && rd_left != 0 && fs != F_IDLE && rk_ok &&
                 (rd_phase == 1'b0 || ({1'b0, cred} + {4'd0, rk_b}) <= 10'd256);
    reg [31:0] a_row, b_row;                      // base addresses of the row being requested
    // FIFO of row words
    (* ram_style = "distributed" *) reg [31:0] f [0:255];
    reg [7:0] f_wp, f_rp;
    reg [8:0] f_n;
    always @(posedge clk) if (r_fire && !to_desc) f[f_wp] <= rdata;
    wire [31:0] f_q = f[f_rp];

    // descriptor destinations
    wire we_ta  = r_fire && to_desc && di < 14'h400;
    wire we_tb  = r_fire && to_desc && di >= 14'h400 && di < 14'h800;
    wire we_t1  = r_fire && to_desc && di >= 14'h800 && di < 14'h900;
    wire we_t2  = r_fire && to_desc && di >= 14'h900 && di < 14'hA00;
    wire we_rsq = r_fire && to_desc && di >= 14'hA00 && di < 14'hA40;
    wire we_par = r_fire && to_desc && di >= 14'hA40 && di < 14'hA60;
    wire we_z   = r_fire && to_desc && di >= 14'hA60 && di < 14'hA80;
    wire we_gam = r_fire && to_desc && di >= 14'hA80 && di < 14'hA80 + {4'd0, CW};
    wire we_bet = r_fire && to_desc && di >= 14'hA80 + {4'd0, CW} && di < bet_end;
    wire we_pg = r_fire && to_desc && di >= bet_end && di < pg_end;
    wire we_pid = r_fire && to_desc && di >= pg_end && di < gl_start;
    wire [13:0] pg_wa = di - bet_end;
    wire [13:0] pid_wa = di - pg_end;
    wire we_gl = r_fire && to_desc && di >= gl_start && di < idx_start;
    wire [13:0] gl_wa = di - gl_start;
    (* ram_style = "block" *) reg [31:0] glm [0:63];   // (block: no LUTRAM sites left)
    always @(posedge clk) if (we_gl) glm[gl_wa[5:0]] <= rdata;
    wire we_gix = r_fire && to_desc && di >= idx_start;
    wire [13:0] gi_wa = di - idx_start;
    // (one read port only, so that this is a LUT RAM and not 2048 flip-flops with 128:1 multiplexers:
    // entry 0, the row the run starts with, is kept in a register of its own)
    (* ram_style = "distributed" *) reg [15:0] gix [0:127];
    always @(posedge clk) if (we_gix) gix[gi_wa[6:0]] <= rdata[15:0];
    reg [15:0] gix0;
    always @(posedge clk) if (we_gix && gi_wa[6:0] == 7'd0) gix0 <= rdata[15:0];
    reg g_wait;                                   // gather mode: rows requested once the indices are in
    reg [6:0] gq;                                 // q_row[6:0] + 1 (kept as a register next to q_row)
`ifdef VERILATOR
    always @(posedge clk) if (fs != F_IDLE && gq !== q_row[6:0] + 7'd1) begin
        $display("SHADOW MISMATCH ln gq: %h != %h + 1", gq, q_row); $stop;
    end
`endif
    wire [31:0] g_next = a_addr + ({16'd0, gix[gq]} << gsh);
    // (timing, v94) g_next (index RAM -> shift -> 32-bit add) sat in front of the rd_addr select. It
    // is registered: it is only used when the last request of a row is issued, and its inputs do
    // not change in the cycles before that -- gq changes together with such a request and the
    // next request is at least two cycles later (arvalid is high in between); gix is written while
    // the descriptor is loaded, before the rows are requested; a_addr / gsh are run arguments.
    reg [31:0] g_next_q;
    always @(posedge clk) g_next_q <= g_next;
`ifdef VERILATOR
    // simulation only: at every last request of a row segment in gather mode
    always @(posedge clk) if (rst_n && gmode && ar_go && rk_last && rd_phase && g_next_q !== g_next) begin
        $display("SHADOW MISMATCH ln gather address: %h %h (gq %d q_seg %b)", g_next_q, g_next, gq, q_seg);
        $stop;
    end
`endif
    wire [31:0] g_first = a_addr + ({16'd0, gix0} << gsh);
    wire [13:0] g_wd = di - 14'hA80;
    wire [13:0] b_wd = di - 14'hA80 - {4'd0, CW};

    // parameters (sets 0 .. 5: the passes on the shared requantizers; set 6, A0: the ADD engine)
    reg [31:0] p_mult [0:5];
    reg [4:0] p_ls [0:5];
    reg [5:0] p_rs [0:5];
    reg [31:0] p_ooff [0:5];
    reg [31:0] p_amin [0:5];
    reg [31:0] p_amax [0:5];
    reg [30:0] a0_m;                              // 2^30 <= mult < 2^31
    reg [1:0] a0_rs;                              // right shift - 16 (16 .. 19; no left shift)
    reg signed [8:0] a0_off;                      // output offset (the clamps are -128 / 127)
    reg signed [9:0] off1 [0:2];
    reg signed [9:0] off2 [0:2];
    reg [6:0] gwn;                                // gamma list words (T12 / T14 pass length)
    wire [4:0] pw = di[4:0];                      // word inside the parameter block
    integer pi;
    // (the descriptor length depends on it: latched at the start, before the descriptor is requested)
    always @(posedge clk) if (start || pf_start) begin pwn <= pw_i; pm <= pw_i != 8'd0; end
`ifdef VERILATOR
    always @(posedge clk) if (pm !== (pwn != 8'd0)) begin
        $display("SHADOW MISMATCH ln pair mode flag: %b, pwn %d", pm, pwn); $stop;
    end
`endif
    always @(posedge clk) if (we_par) begin
        for (pi = 0; pi < 6; pi = pi + 1) begin
            if (pw == 4 * pi) p_mult[pi] <= rdata;
            if (pw == 4 * pi + 1) begin p_ls[pi] <= rdata[4:0]; p_rs[pi] <= rdata[13:8]; end
            if (pw == 4 * pi + 2) p_ooff[pi] <= rdata;
            if (pw == 4 * pi + 3) begin
                p_amin[pi] <= $signed(rdata[15:0]);
                p_amax[pi] <= $signed(rdata[31:16]);
            end
        end
        if (pw == 5'd24) a0_m <= rdata[30:0];
        if (pw == 5'd25) a0_rs <= rdata[9:8];
        if (pw == 5'd26) a0_off <= rdata[8:0];
        for (pi = 0; pi < 3; pi = pi + 1)
            if (pw == 28 + pi) begin
                off1[pi] <= $signed(rdata[8:0]);
                off2[pi] <= $signed(rdata[24:16]);
            end
        if (pw == 5'd31) gwn <= rdata[6:0] == 7'd0 ? 7'd1 : rdata[6:0];
    end

    // ======================= on-chip memories (simple dual port) =======================
    (* ram_style = "block" *) reg [31:0] t1m [0:255];
    (* ram_style = "block" *) reg [31:0] t2m [0:255];
    reg [7:0] t1a, t2a;
    reg [31:0] t1q, t2q;
    always @(posedge clk) begin
        if (we_t1) t1m[di[7:0]] <= rdata;
        t1q <= t1m[t1a];
    end
    always @(posedge clk) begin
        if (we_t2) t2m[di[7:0]] <= rdata;
        t2q <= t2m[t2a];
    end
    (* ram_style = "distributed" *) reg [31:0] rsqm [0:63];
    always @(posedge clk) if (we_rsq) rsqm[di[5:0]] <= rdata;
    (* ram_style = "block" *) reg [31:0] gam [0:511];
    (* ram_style = "block" *) reg [31:0] bet [0:511];
    // rows: the two ADD operands and x (two buffers each), intermediates
    (* ram_style = "block" *) reg [31:0] xm [0:1023];
    (* ram_style = "block" *) reg [31:0] xam [0:1023];
    (* ram_style = "block" *) reg [31:0] xbm [0:1023];
    (* ram_style = "block" *) reg [31:0] amm [0:511];
    (* ram_style = "block" *) reg [31:0] cm [0:511];
    // pair mode: pair gamma indices, column pair indices (two copies: even / odd words), the pair
    // results cc (four copies: one lookup each per cycle)
    (* ram_style = "block" *) reg [31:0] pgm [0:127];
    (* ram_style = "block" *) reg [31:0] pida [0:255];
    (* ram_style = "block" *) reg [31:0] pidb [0:255];
    // (one write port each, in its own process: block RAM inference)
    wire we_pida = we_pid && !pid_wa[0];
    wire we_pidb = we_pid && pid_wa[0];
    wire [7:0] pid_a = pid_wa[8:1];
    always @(posedge clk) if (we_pg) pgm[pg_wa[6:0]] <= rdata;
    always @(posedge clk) if (we_pida) pida[pid_a] <= rdata;
    always @(posedge clk) if (we_pidb) pidb[pid_a] <= rdata;

    // ======================= front end: load rows =======================
    reg [11:0] fr;                                // row being loaded
    reg [9:0] fw;                                 // word in the row segment
    reg fseg;                                     // 0 = a, 1 = b
    reg fxb;                                      // buffer being filled
    wire take = fs == F_LOAD && f_n != 0;
    reg h_full;                                   // a loaded row waits for the ADD engine
    reg h_xb;
    always @(posedge clk) if (take && !fseg) xam[{fxb, fw[8:0]}] <= f_q;
    always @(posedge clk) if (take && fseg) xbm[{fxb, fw[8:0]}] <= f_q;

    // ======================= ADD engine =======================
    // Half a word (two elements) per cycle: E0 row word from xam / xbm, E1 its two bytes address
    // LA0 / LB0 through the second ports of the table RAMs of lanes 0 / 1, E2 raw = LA0 + LB0,
    // E2 .. E7 fp_ln_add, E7 x into xm (a word every other cycle); the row sum and the x range
    // follow one and two cycles behind. A row starts when it is loaded and its x buffer is free
    // (row e uses the buffer of row e - 2: free once M13 of that row has started, its reads stay
    // ahead of the engine's writes). The finished row waits in the engine until the mean search
    // (e1) of the row before has been taken by the passes.
    localparam E_IDLE = 2'd0, E_RUN = 2'd1, E_FLUSH = 2'd2, E_HAND = 2'd3;
    reg [1:0] es;
    reg [9:0] ec;                                 // {word, half}
    reg e_xb;                                     // buffer of the row
    reg [1:0] xfree;                              // free x buffers
    reg eh1;                                      // half in E1
    reg [7:1] evp;                                // valid in E1 .. E7
    reg eoh;                                      // half in E7
    reg [8:0] eow;                                // word in E7
    reg [15:0] ewl;                               // low half of the word
    reg [31:0] ewq;
    reg ewv, a4v;
    reg signed [19:0] esum;                       // row sum of x
    reg signed [7:0] emin, emax, a4min, a4max;    // x range of the row (its TSQ pass covers only that)
    reg [31:0] xaq, xbq;
    always @(posedge clk) begin
        xaq <= xam[{e_xb, ec[9:1]}];
        xbq <= xbm[{e_xb, ec[9:1]}];
        eh1 <= ec[0];
    end
    wire [7:0] ea [0:1];
    wire [7:0] eb [0:1];
    assign ea[0] = eh1 ? xaq[23:16] : xaq[7:0];
    assign ea[1] = eh1 ? xaq[31:24] : xaq[15:8];
    assign eb[0] = eh1 ? xbq[23:16] : xbq[7:0];
    assign eb[1] = eh1 ? xbq[31:24] : xbq[15:8];
    wire signed [28:0] e_raw [0:1];
    wire [7:0] e_y [0:1];
    // Z table: one copy per requantizer. (timing, v97) It was a block RAM read with
    // {raw[28], raw[3:0]}: table RAM output (2.45 ns clock-to-out) -> 29-bit adder -> its sign bit ->
    // block RAM address (0.57 ns setup) was the failing NPU path of the 125 MHz build of v96. The
    // table now sits in LUT RAM in two halves (sign 0 / 1). Both are read with raw[3:0] (out of the
    // first carry cell) into registers, the sign is registered beside them and selects in the next
    // stage, in front of the C register of the requantizer's DSP. zq0 / zq1 have the same value in
    // every cycle as the block RAM output had.
    (* ram_style = "distributed" *) reg [31:0] ztab0l [0:15];
    (* ram_style = "distributed" *) reg [31:0] ztab0h [0:15];
    (* ram_style = "distributed" *) reg [31:0] ztab1l [0:15];
    (* ram_style = "distributed" *) reg [31:0] ztab1h [0:15];
    reg [31:0] zq0l, zq0h, zq1l, zq1h;
    reg zs0, zs1;
    wire we_zl = we_z && !di[4], we_zh = we_z && di[4];
    always @(posedge clk) begin
        if (we_zl) ztab0l[di[3:0]] <= rdata;
        if (we_zh) ztab0h[di[3:0]] <= rdata;
        zq0l <= ztab0l[e_raw[0][3:0]]; zq0h <= ztab0h[e_raw[0][3:0]]; zs0 <= e_raw[0][28];
    end
    always @(posedge clk) begin
        if (we_zl) ztab1l[di[3:0]] <= rdata;
        if (we_zh) ztab1h[di[3:0]] <= rdata;
        zq1l <= ztab1l[e_raw[1][3:0]]; zq1h <= ztab1h[e_raw[1][3:0]]; zs1 <= e_raw[1][28];
    end
    wire [31:0] zq0 = zs0 ? zq0h : zq0l;
    wire [31:0] zq1 = zs1 ? zq1h : zq1l;
`ifdef VERILATOR
    // simulation only, every cycle: the two outputs against the table as it was (one memory, read
    // with the sign and the low bits of the same cycle)
    reg [31:0] ztab_ref [0:31];
    reg [31:0] zq0_ref, zq1_ref;
    always @(posedge clk) begin
        if (we_z) ztab_ref[di[4:0]] <= rdata;
        zq0_ref <= ztab_ref[{e_raw[0][28], e_raw[0][3:0]}];
        zq1_ref <= ztab_ref[{e_raw[1][28], e_raw[1][3:0]}];
        if (zq0 !== zq0_ref || zq1 !== zq1_ref) begin
            $display("SHADOW MISMATCH ln z table: %h ref %h / %h ref %h", zq0, zq0_ref, zq1, zq1_ref);
            $stop;
        end
    end
`endif
    fp_ln_add u_add0 (.clk(clk), .raw(e_raw[0]), .zq(zq0), .m(a0_m), .rs(a0_rs), .ooff(a0_off), .y(e_y[0]));
    fp_ln_add u_add1 (.clk(clk), .raw(e_raw[1]), .zq(zq1), .m(a0_m), .rs(a0_rs), .ooff(a0_off), .y(e_y[1]));
    wire [31:0] e_word = {e_y[1], e_y[0], ewl};
    always @(posedge clk) if (evp[7] && eoh) xm[{e_xb, eow}] <= e_word;
    always @(posedge clk) begin
        if (evp[7] && !eoh) ewl <= {e_y[1], e_y[0]};
        ewq <= e_word;
    end
    wire signed [9:0] esum4 = $signed(ewq[7:0]) + $signed(ewq[15:8]) + $signed(ewq[23:16]) + $signed(ewq[31:24]);
    wire e_go = es == E_IDLE && h_full && xfree != 2'd0;

    // ======================= back end =======================
    localparam B_IDLE = 3'd0, B_E1W = 3'd1, B_PASS = 3'd2, B_E2W = 3'd3, B_M12W = 3'd4;
    // P_M12 / P_M14 are table passes: g = MUL(rs, v) and b' = MUL(mu, v) for all 256 int8 v
    // (64 words; rs and mu are fixed in a row), looked up per element in M13 / S15:
    //   g_c = T12[gamma_c], b'_c = T14[g_c]
    // P_TSQ (requantizer set 0, SQD) is the table pass T_sqd[v] = SQD(v, mu)
    localparam P_TSQ = 3'd0, P_M12 = 3'd1, P_M13 = 3'd2, P_M14 = 3'd3, P_S15 = 3'd4, P_A16 = 3'd5;
    reg [2:0] bs;
    reg [2:0] pass;
    // pass of the value in each pipeline stage (issue = 0, requantizer in = 5, out = 12): the
    // requantizer parameters and the result routing follow the value, so dependent passes need no
    // drain in between (the next pass reads word w a row length later than it was produced)
    reg [2:0] ps1, ps2, ps3, ps4, ps5, ps6, ps7, ps8, ps9, ps10, ps11, ps12;
    always @(posedge clk) begin
        ps1 <= pass; ps2 <= ps1; ps3 <= ps2; ps4 <= ps3; ps5 <= ps4;
        ps6 <= ps5; ps7 <= ps6; ps8 <= ps7; ps9 <= ps8; ps10 <= ps9; ps11 <= ps10; ps12 <= ps11;
    end
    reg bxb;                                      // x buffer of the row in the TSQ .. M13 passes
    reg first;                                    // row 0 (no S15 / A16 of a row before it)
    reg signed [7:0] b_mu, b_rs;
    // background searches
    reg [9:0] sqret;                              // x words of the SQD row sum looked up
    reg sqp;                                      // the variance search is pending
    reg [1:0] e1s;                                // mean search of the ADD row: 0 idle, 1 search, 2 LB8, 3 LB8 read
    reg [8:0] e1lo, e1hi;
    reg [1:0] e1ph;
    reg e1_done, e2_done;
    reg [1:0] e2s;                                // variance search: 0 idle, 1 search, 2 RSQ
    reg [8:0] e2lo, e2hi;
    reg [1:0] e2ph;
    // the ADD row whose mean is searched / found: mean, LB8[mean], x range, x buffer
    reg signed [7:0] mu_n, nmin, nmax;
    reg nxb;
    reg signed [31:0] lb8_n;
    reg signed [31:0] lb8mu;
    reg signed [19:0] sumd, sumx_b;
    // binary searches take two cycles per step: compare and next address in one cycle, RAM read
    wire [8:0] e1mid = (e1lo + e1hi) >> 1;
    wire e1ge = $signed(t1q) <= sumx_b;
    wire [8:0] e1lo_n = e1ge ? e1mid + 1'b1 : e1lo;
    wire [8:0] e1hi_n = e1ge ? e1hi : e1mid;
    // (timing, v90) the next address for both outcomes of the compare, from the registers, and the
    // compare picks one (was the adder behind the compare: table RAM -> compare -> lo / hi ->
    // adder -> address of the table RAM, 11 logic levels behind the RAM output)
    (* keep = "true" *) wire [8:0] e1mid_g = (e1mid + 1'b1 + e1hi) >> 1;       // e1ge: lo = mid + 1, hi stays
    (* keep = "true" *) wire [8:0] e1mid_l = (e1lo + e1mid) >> 1;              // else: hi = mid, lo stays
    wire [8:0] e1mid_n = e1ge ? e1mid_g : e1mid_l;
`ifdef VERILATOR
    wire [8:0] e1mid_ref = (e1lo_n + e1hi_n) >> 1;
    always @(posedge clk) if (e1mid_n !== e1mid_ref) begin
        $display("SHADOW MISMATCH ln search 1 address: %d != %d (lo %d hi %d ge %b)", e1mid_n, e1mid_ref, e1lo, e1hi, e1ge);
        $stop;
    end
`endif
    wire [8:0] e2mid = (e2lo + e2hi) >> 1;
    wire e2ge = $signed(t2q) <= sumd;
    wire [8:0] e2lo_n = e2ge ? e2mid + 1'b1 : e2lo;
    wire [8:0] e2hi_n = e2ge ? e2hi : e2mid;
    // (timing, v90) the next address for both outcomes of the compare, from the registers, and the
    // compare picks one (was the adder behind the compare: table RAM -> compare -> lo / hi ->
    // adder -> address of the table RAM, 11 logic levels behind the RAM output)
    (* keep = "true" *) wire [8:0] e2mid_g = (e2mid + 1'b1 + e2hi) >> 1;       // e2ge: lo = mid + 1, hi stays
    (* keep = "true" *) wire [8:0] e2mid_l = (e2lo + e2mid) >> 1;              // else: hi = mid, lo stays
    wire [8:0] e2mid_n = e2ge ? e2mid_g : e2mid_l;
`ifdef VERILATOR
    wire [8:0] e2mid_ref = (e2lo_n + e2hi_n) >> 1;
    always @(posedge clk) if (e2mid_n !== e2mid_ref) begin
        $display("SHADOW MISMATCH ln search 2 address: %d != %d (lo %d hi %d ge %b)", e2mid_n, e2mid_ref, e2lo, e2hi, e2ge);
        $stop;
    end
`endif
    reg [11:0] br;                                // rows whose A16 pass has been issued
    reg [9:0] bw;
    reg [9:0] bret;
    reg [11:0] a16r;                              // row of the A16 pass (its results may follow br)
    reg [7:0] rsq_i;
    // T_sqd lookup of the row sum of SQD
    reg ls_on;                                    // lookup of the row sum of SQD running
    reg [9:0] ls_w;                               // x word being read
    reg ls_v1, ls_v2;
    reg signed [9:0] ls_s4;
    reg [6:0] tsq_ret;                            // TSQ results returned
    reg [5:0] tsq_wlo, tsq_whi;
    reg tsq_p;                                    // lookup pending (after the TSQ pass)

    wire issue;
    reg v1, v2, v3, v4, v5;
    // TB lane 0 is free for the background LB8 read when the value in stage 1 does not use TB
    wire lb8_rd = e1s == 2'd2 && !(v1 && (ps1 == P_S15 || ps1 == P_A16));
    reg [9:0] w1, w2, w3, w4, w5;
    reg [31:0] xq, aq, cq, gamq, betq, glq, pgq;
    // (timing) The gamma words (gam, pair mode S15: pgm) are read one cycle ahead of the other
    // operands: gamq / pgq hold the word of the value being issued (stage 0), so the T12 / T14
    // lookup that they index runs in stage 0 and its result is registered (opQt), instead of block
    // RAM -> table -> block RAM address (TB) in one cycle. Only M13 and S15 use them. Both issue
    // a word every cycle from bw = 0, and both are entered from the end of another pass
    // (bw == plen, then bw <= 0), so the address of the next cycle's word is simply:
    wire [8:0] g_ra;
    always @(posedge clk) begin
        xq <= xm[{bxb, ls_on ? ls_w[8:0] : bw[8:0]}];
        aq <= amm[bw[8:0]];
        cq <= cm[bw[8:0]];
        gamq <= gam[g_ra];
        glq <= glm[bw[5:0]];
        betq <= bet[bw[8:0]];
        pgq <= pgm[g_ra[6:0]];
    end
    always @(posedge clk) begin
        if (we_gam) gam[g_wd[8:0]] <= rdata;
        if (we_bet) bet[b_wd[8:0]] <= rdata;
    end
    // the 256-entry tables T12 / T14 (one distributed copy per byte lane, 64 words) and the
    // operand words of the table passes (v = 4 w + k - 128) and of M13 / S15 (looked up)
    reg [9:0] wt1;
    always @(posedge clk) wt1 <= bw;
    wire [31:0] vword = {wt1[5:0], 2'd3, wt1[5:0], 2'd2, wt1[5:0], 2'd1, wt1[5:0], 2'd0} ^ 32'h80808080;
    wire [31:0] gword, bword, t12w;
    genvar tl;
    generate for (tl = 0; tl < 4; tl = tl + 1) begin : tab_g
        (* ram_style = "distributed" *) reg [31:0] t12 [0:63];
        (* ram_style = "distributed" *) reg [31:0] t14 [0:63];
        // (local copy of the requantizer tag: registers next to the tables)
        (* dont_touch = "true" *) reg [5:0] otg;
        always @(posedge clk) otg <= rq_ptag[5:0];
        always @(posedge clk) if (rq_ov && ps12 == P_M12) t12[otg] <= rq_q;
        always @(posedge clk) if (rq_ov && ps12 == P_M14) t14[otg] <= rq_q;
        wire [7:0] gi = gamq[8 * tl +: 8] ^ 8'h80;     // gamma index of the column (stage 0)
        wire [31:0] gw = t12[gi[7:2]];
        wire [7:0] g = gw[8 * gi[1:0] +: 8];
        wire [7:0] pgi = pgq[8 * tl +: 8] ^ 8'h80;    // pair mode S15: gamma index of the pair
        wire [7:0] bi = pm && pass == P_S15 ? pgi : gi;  // T14 is indexed by the gamma index too
        wire [31:0] bw2 = t14[bi[7:2]];
        // T14 pass operand: T12 word bw, from a block RAM copy of T12 (registered read)
        if (tl == 0) begin : rd0
            (* ram_style = "block" *) reg [31:0] t12b [0:63];
            reg [31:0] t12w_r;
            always @(posedge clk) begin
                if (rq_ov && ps12 == P_M12) t12b[otg] <= rq_q;
                t12w_r <= t12b[bw[5:0]];
            end
            assign t12w = t12w_r;
        end
        assign gword[8 * tl +: 8] = g;
        assign bword[8 * tl +: 8] = bw2[8 * bi[1:0] +: 8];
    end endgenerate
    // T_sqd: one distributed copy per byte lane, looked up with the x words
    wire signed [9:0] tsq_s4;
    wire [7:0] tsq_b [0:3];
    genvar tq;
    generate for (tq = 0; tq < 4; tq = tq + 1) begin : tab_s
        (* ram_style = "distributed" *) reg [31:0] tsq [0:63];
        (* dont_touch = "true" *) reg [5:0] ots;
        always @(posedge clk) ots <= rq_ptag[5:0];
        always @(posedge clk) if (rq_ov && ps12 == P_TSQ) tsq[ots] <= rq_q;
        wire [7:0] xi = xq[8 * tq +: 8] ^ 8'h80;
        wire [31:0] tw = tsq[xi[7:2]];
        assign tsq_b[tq] = tw[8 * xi[1:0] +: 8];
    end endgenerate
    assign tsq_s4 = $signed(tsq_b[0]) + $signed(tsq_b[1]) + $signed(tsq_b[2]) + $signed(tsq_b[3]);
    // (timing, v85) the four table bytes are registered as they come out of the tables and summed
    // in the accumulate cycle (was: summed here, behind x block RAM -> table -> byte select, and the
    // sum registered). Same sumd in every cycle.
    reg [7:0] ls_b0, ls_b1, ls_b2, ls_b3;
    wire signed [9:0] ls_s4n = $signed(ls_b0) + $signed(ls_b1) + $signed(ls_b2) + $signed(ls_b3);
    wire [31:0] opP = ps1 == P_M13 ? xq : ps1 == P_M12 ? glq : ps1 == P_M14 ? t12w : ps1 == P_TSQ ? vword :
                      ps1 == P_S15 ? betq : aq;
    // (the tables are complete long before the pass that looks them up starts, see B_PASS below,
    // so the lookup of stage 0 returns what the lookup of stage 1 used to)
    reg [31:0] opQt;
    always @(posedge clk) opQt <= pass == P_M13 ? gword : bword;
    wire [31:0] opQ = (ps1 == P_M13 || ps1 == P_S15) ? opQt : cq;
    wire [1:0] tsel = ps1 == P_TSQ ? 2'd0 : ps1 == P_S15 ? 2'd1 : ps1 == P_A16 ? 2'd2 : 2'd3;
    wire signed [31:0] ta_q [0:3];
    wire signed [31:0] tb_q [0:3];
    reg [31:0] p2, q2;
    genvar k;
    generate for (k = 0; k < 4; k = k + 1) begin : lane
        (* ram_style = "block" *) reg [31:0] ta [0:1023];
        (* ram_style = "block" *) reg [31:0] tb [0:1023];
        reg [31:0] taq, tbq;
        wire [9:0] taa = {tsel, opP[8 * k +: 8]};
        wire [9:0] tba = (k == 0 && lb8_rd) ? {2'd0, mu_n} : {tsel, opQ[8 * k +: 8]};
        always @(posedge clk) taq <= ta[taa];
        always @(posedge clk) tbq <= tb[tba];
        if (k < 2) begin : eng
            // second port: the descriptor write (the ADD engine is idle then), else LA0 / LB0 of the
            // ADD engine's element k
            reg [31:0] taqb, tbqb;
            wire [9:0] ea_a = es != E_IDLE ? {2'd3, ea[k]} : di[9:0];
            wire [9:0] eb_a = es != E_IDLE ? {2'd3, eb[k]} : di[9:0];
            always @(posedge clk) if (we_ta) ta[ea_a] <= rdata; else taqb <= ta[ea_a];
            always @(posedge clk) if (we_tb) tb[eb_a] <= rdata; else tbqb <= tb[eb_a];
            assign e_raw[k] = $signed(taqb[28:0]) + $signed(tbqb[28:0]);
        end else begin : wr
            always @(posedge clk) if (we_ta) ta[di[9:0]] <= rdata;
            always @(posedge clk) if (we_tb) tb[di[9:0]] <= rdata;
        end
        assign ta_q[k] = taq;
        assign tb_q[k] = tbq;
    end endgenerate

    // stage 2 -> 4: the 17 x 17 products, or the raw S15 / A16 values, in DSPs: p = a b + c with the
    // DSP's input registers (stage 3) and its P register (stage 4); a = b = 0 in S15 / A16, c = 0 else
    reg signed [16:0] mda [0:3];
    reg signed [16:0] mdb [0:3];
    reg signed [31:0] mdc [0:3];
    wire signed [33:0] prod [0:3];
    integer q;
    reg signed [9:0] pb, qb;
    always @(*) begin
        for (q = 0; q < 4; q = q + 1) begin
            pb = $signed(p2[8 * q +: 8]);
            qb = $signed(q2[8 * q +: 8]);
            mdc[q] = ps2 == P_A16 ? ta_q[q] + tb_q[q] : ps2 == P_S15 ? ta_q[q] - tb_q[q] : 32'sd0;
            case (ps2)
                P_TSQ: begin mda[q] = ta_q[q] - lb8mu; mdb[q] = ta_q[q] - lb8mu; end
                P_M12: begin mda[q] = $signed(b_rs) + off1[0]; mdb[q] = pb + off2[0]; end
                P_M13: begin mda[q] = pb + off1[1]; mdb[q] = qb + off2[1]; end
                P_M14: begin mda[q] = $signed(b_mu) + off1[2]; mdb[q] = pb + off2[2]; end
                default: begin mda[q] = 17'sd0; mdb[q] = 17'sd0; end
            endcase
        end
    end
    genvar m;
    generate for (m = 0; m < 4; m = m + 1) begin : mul_g
        fp_ln_mul u (.clk(clk), .a(mda[m]), .b(mdb[m]), .c(mdc[m]), .p(prod[m]));
    end endgenerate
    // stage 5: the requantizer input, registered once more (the DSPs above are not next to the
    // requantizers' DSPs)
    reg [127:0] acc5;
    always @(posedge clk) begin
        acc5 <= {prod[3][31:0], prod[2][31:0], prod[1][31:0], prod[0][31:0]};
        v1 <= issue; w1 <= bw;
        v2 <= v1; w2 <= w1; p2 <= opP; q2 <= opQ;
        v3 <= v2; w3 <= w2;
        v4 <= v3; w4 <= w3;
        v5 <= v4; w5 <= w4;
    end
    assign rq_iv = v5;
    assign rq_acc = acc5;
    assign rq_itag = {1'b0, w5};
    // fp_requant uses lshift in its input cycle (5), mult one cycle later (6), rshift in cycle 10
    // (registered there: given in cycle 9) and offset / clamps in cycle 11
    assign rq_mult = p_mult[ps6];
    assign rq_ls = p_ls[ps5];
    assign rq_rs = p_rs[ps9];
    // (timing, v94) were p_ooff[ps11] / p_amin[ps11] / p_amax[ps11]: the 6:1 select by the pass sat in
    // front of the requantizers' offset adder and clamp compares (14 logic levels to out_q). The
    // select is done one stage earlier and registered: ps11 of the next cycle is ps10 (the stage
    // registers have no enable), and the parameter registers are only written while a descriptor
    // is loaded, when no value is in the stages that still need them.
    reg [31:0] ooff_q, amin_q, amax_q;
    always @(posedge clk) begin
        ooff_q <= p_ooff[ps10];
        amin_q <= p_amin[ps10];
        amax_q <= p_amax[ps10];
    end
    assign rq_ooff = ooff_q;
    assign rq_amin = amin_q;
    assign rq_amax = amax_q;
`ifdef VERILATOR
    // simulation only: in every cycle with a value in stage 11 (the requantizers' offset / clamp
    // stage) the registered parameters are the ones of that value's pass
    reg v6s, v7s, v8s, v9s, v10s, v11s;
    always @(posedge clk) begin v6s <= v5; v7s <= v6s; v8s <= v7s; v9s <= v8s; v10s <= v9s; v11s <= v10s; end
    always @(posedge clk) if (v11s === 1'b1 && (ooff_q !== p_ooff[ps11] || amin_q !== p_amin[ps11] ||
                                                amax_q !== p_amax[ps11])) begin
        $display("SHADOW MISMATCH ln offset / clamp: pass %d ooff %h %h amin %h %h amax %h %h", ps11, ooff_q, p_ooff[ps11],
                 amin_q, p_amin[ps11], amax_q, p_amax[ps11]);
        $stop;
    end
`endif

    (* dont_touch = "true" *) reg [8:0] otl;        // local copy of the requantizer tag
    always @(posedge clk) otl <= rq_ptag[8:0];
`ifdef VERILATOR
    always @(posedge clk) if (rq_ov && otl !== rq_otag[8:0]) begin
        $display("SHADOW MISMATCH ln tag: %h != %h", otl, rq_otag); $stop;
    end
`endif
    always @(posedge clk) if (rq_ov) begin
        if (ps12 == P_M13) amm[otl] <= rq_q;
    end
    // pair mode: S15 results (cc of the pairs) into the four copies, then expanded per column into
    // cm (the A16 operand) in the background: e0 column pair indices, e1 cc lookups, e2 write;
    // A16 follows the expansion word by word (exw0: its first word is written)
    wire [31:0] ccq [0:3];
    reg [1:0] ex_sel [0:3];
    reg ex_pend, ex_on, e1v, e2v;
    reg exw0;
    reg [9:0] ex_w, e1w, e2w;
    reg [7:0] s15n;                               // pair S15 results returned
    reg [31:0] pidaq, pidbq;
    always @(posedge clk) pidaq <= pida[ex_w[7:0]];
    always @(posedge clk) pidbq <= pidb[ex_w[7:0]];
    wire [8:0] exi [0:3];
    assign exi[0] = pidaq[8:0]; assign exi[1] = pidaq[24:16];
    assign exi[2] = pidbq[8:0]; assign exi[3] = pidbq[24:16];
    genvar cc;
    generate for (cc = 0; cc < 4; cc = cc + 1) begin : ccp_g
        (* ram_style = "block" *) reg [31:0] ccm [0:127];
        reg [31:0] q;
        always @(posedge clk) begin
            if (rq_ov && ps12 == P_S15 && pm) ccm[otl[6:0]] <= rq_q;
            q <= ccm[exi[cc][8:2]];
            ex_sel[cc] <= exi[cc][1:0];
        end
        assign ccq[cc] = q;
    end endgenerate
    wire [31:0] ex_d = {ccq[3][8 * ex_sel[3] +: 8], ccq[2][8 * ex_sel[2] +: 8], ccq[1][8 * ex_sel[1] +: 8],
                        ccq[0][8 * ex_sel[0] +: 8]};
    // cm: one write port (the expansion or, without pairs, the S15 results)
    wire cm_we = e2v || (rq_ov && ps12 == P_S15 && !pm);
    wire [8:0] cm_wa = e2v ? e2w[8:0] : otl;
    wire [31:0] cm_wd = e2v ? ex_d : rq_q;
    always @(posedge clk) if (cm_we) cm[cm_wa] <= cm_wd;
    wire s15_start = bs == B_PASS && !eq_q && pass == P_S15 && bw == 10'd0 && pm;   // = issue && ...
`ifdef VERILATOR
    always @(posedge clk) if (rst_n && s15_start !== (issue && pass == P_S15 && bw == 10'd0 && pm)) begin
        $display("SHADOW MISMATCH ln s15_start: %b", s15_start); $stop;
    end
`endif
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ex_pend <= 0; ex_on <= 0; e1v <= 0; e2v <= 0; ex_w <= 0; e1w <= 0; e2w <= 0; s15n <= 0; exw0 <= 0;
        end else begin
            e1v <= ex_on; e1w <= ex_w; e2v <= e1v; e2w <= e1w;
            if (s15_start) begin s15n <= 8'd0; ex_pend <= 1'b1; exw0 <= 1'b0; end
            else begin
                if (rq_ov && ps12 == P_S15 && pm) s15n <= s15n + 1'b1;
                if (ex_pend && s15n == pwn) begin ex_pend <= 1'b0; ex_on <= 1'b1; ex_w <= 10'd0; end
                if (e2v && e2w == 10'd0) exw0 <= 1'b1;
            end
            if (ex_on) begin ex_w <= ex_w + 1'b1; if (ex_w == CW - 1'b1) ex_on <= 1'b0; end
        end
    end

    // ======================= write side =======================
    (* ram_style = "distributed" *) reg [31:0] of [0:255];
    reg [7:0] of_wp, of_rp;
    reg [8:0] of_n;
    reg [31:0] w_addr;
    reg [21:0] w_left;
    reg [6:0] w_bl;
    reg [15:0] b_pend;
    wire [10:0] w_page = 11'd1024 - {1'b0, w_addr[11:2]};
    wire [21:0] w_room = w_page < 11'd64 ? {11'd0, w_page} : 22'd64;
    wire [21:0] w_beats_c = w_left < w_room ? w_left : w_room;
    // (registered burst length like the reader's: wk_b belongs to (wk_a, wk_l))
    reg [9:0] wk_a;
    reg [21:0] wk_l;
    reg [6:0] wk_b;
    always @(posedge clk) begin wk_a <= w_addr[11:2]; wk_l <= w_left; wk_b <= w_beats_c[6:0]; end
    wire wk_ok = wk_a == w_addr[11:2] && wk_l == w_left;
    wire [21:0] w_beats = {15'd0, wk_b};
    assign wvalid = w_bl != 0 && of_n != 0;
    assign wdata = of[of_rp];
    assign wlast = w_bl == 7'd1;
    wire w_fire = wvalid && wready;
    wire aw_fire = awvalid && awready;
    wire out_v = rq_ov && ps12 == P_A16;
    always @(posedge clk) if (out_v) of[of_wp] <= rq_q;
    // y word (row br, word rq_otag) into the GEMM lanes' load port (row mode)
    reg lanes_q;
    always @(posedge clk) begin
        if (start) lanes_q <= lanes;
        if (bs == B_PASS && pass == P_A16 && bw == 10'd0) a16r <= br;
        lw_we <= out_v && lanes_q && a16r < 12'd128;
        lw_lane <= a16r[6:0]; lw_addr <= otl; lw_data <= rq_q;
    end
`ifdef LN_TRACE
    integer tr_st [0:7];
    integer tr_es [0:3];
    integer tr_noiss [0:7];
    integer tr_iss [0:7];
    integer tri_i;
    initial begin
        for (tri_i = 0; tri_i < 8; tri_i = tri_i + 1) begin tr_st[tri_i] = 0; tr_noiss[tri_i] = 0; tr_iss[tri_i] = 0; end
        for (tri_i = 0; tri_i < 4; tri_i = tri_i + 1) tr_es[tri_i] = 0;
    end
`endif
    wire [9:0] inflight = bw - bret;
    wire tpass = pass == P_M12 || pass == P_M14 || pass == P_TSQ;
    wire [9:0] plen = pass == P_TSQ ? {3'd0, tsq_whi} + 10'd1 : tpass ? {3'd0, gwn} :
                      (pm && pass == P_S15) ? {2'd0, pwn} : CW;   // words of the pass being issued
    // (pair mode: A16 reads cm behind the expansion of its row)
    // (timing) eq_q == (bw == plen), registered: the compare (pass -> plen mux -> 10-bit compare)
    // used to sit in front of issue / pass_end and so of most clock enables of the back end.
    // It is written with the values that bw and plen take in the next cycle: bw + issue against
    // the unchanged plen in a running pass, and bw / plen of the new pass where a pass starts
    // (the statements that assign pass or bw, see the back end). plen otherwise only depends on
    // gwn / pwn / pm / C, which do not change while a pass is issued; after such a change eq_q
    // follows one cycle later (the default assignment compares again every cycle). Checked against
    // the compare in every cycle of B_PASS in simulation.
    reg eq_q;
    wire len0_c = CW == 10'd0;                           // a pass of CW words, at bw = 0
    wire len0_g = {3'd0, gwn} == 10'd0;                  // a pass of gwn words (T12 / T14)
    wire len0_s = (pm ? {2'd0, pwn} : CW) == 10'd0;      // S15
    // (timing) A16 flow control. In an A16 pass of_n + inflight is the number of A16 values that
    // are issued and not yet written out: a return moves a value from inflight (bret + 1) to the
    // output FIFO (of_n + 1), so the sum only changes with an A16 issue (+1) and a write beat (-1);
    // the values of the A16 pass before have all returned (five passes lie in between). occ counts
    // exactly that, and ok_q is (occ < 240) of the next cycle, chosen from three compares of the
    // register. Both are checked against the original expression in every A16 cycle in simulation.
    reg [9:0] occ;
    reg ok_q;
    wire occ_inc = issue && pass == P_A16;
    wire occ_dec = wvalid && wready;                     // = w_fire
    wire occ_lt239 = occ < 10'd239, occ_lt240 = occ < 10'd240, occ_lt241 = occ < 10'd241;
    wire ok_d = occ_inc == occ_dec ? occ_lt240 : occ_inc ? occ_lt239 : occ_lt241;
    assign issue = bs == B_PASS && !eq_q &&
                   (pass != P_A16 || (ok_q && (!pm || exw0)));
`ifdef VERILATOR
    always @(posedge clk) if (rst_n && bs == B_PASS && pass == P_A16 &&
                              (occ !== {1'b0, of_n} + inflight || ok_q !== (({1'b0, of_n} + inflight) < 10'd240))) begin
        $display("SHADOW MISMATCH ln occ: %d ok %b, of_n %d inflight %d", occ, ok_q, of_n, inflight); $stop;
    end
    integer occ_hi = 0, occ_blk = 0;
    always @(posedge clk) if (rst_n) begin
        if (occ > occ_hi) occ_hi <= occ;
        if (bs == B_PASS && pass == P_A16 && !eq_q && !ok_q) occ_blk <= occ_blk + 1;
    end
`ifdef LN_OCC_STAT
    final $display("LN occ: highest %0d, A16 cycles held by the flow control %0d", occ_hi, occ_blk);
`endif
`endif
    wire pass_end = bs == B_PASS && eq_q;
    assign g_ra = eq_q ? 9'd0 : bs == B_PASS ? bw[8:0] + 1'b1 : bw[8:0];
`ifdef VERILATOR
    always @(posedge clk) if (rst_n && bs == B_PASS && eq_q !== (bw == plen)) begin
        $display("SHADOW MISMATCH ln eq: %b, bw %d plen %d pass %d", eq_q, bw, plen, pass); $stop;
    end
    // outside B_PASS the flag is not used (issue / pass_end are gated by bs; gamq / pgq are only
    // used by a value issued in B_PASS, read in the B_PASS cycle before): counted, not required
    integer eq_lag = 0;
    always @(posedge clk) if (rst_n && bs != B_PASS && bs != B_IDLE && eq_q !== (bw == plen)) eq_lag <= eq_lag + 1;
    final if (eq_lag != 0) $display("LN eq_q lagged the compare in %0d waiting cycles", eq_lag);
`endif
    wire m13_go = pass_end && pass == P_M14;      // M13 starts: its x buffer is free for the engine
    wire run_start = start && (fs == F_IDLE || fs == F_PF);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            done <= 0; fs <= F_IDLE; bs <= B_IDLE; pf_ok <= 0; pf_run <= 0; pf_addr <= 0; pf_miss <= 0;
            araddr <= 0; arlen <= 0; arvalid <= 0; rd_phase <= 0; rd_addr <= 0; rd_left <= 0; cred <= 0; di <= 0;
            q_row <= 0; gq <= 7'd1; q_seg <= 0; a_row <= 0; b_row <= 0; g_wait <= 0;
            f_wp <= 0; f_rp <= 0; f_n <= 0;
            fr <= 0; fw <= 0; fseg <= 0; fxb <= 0; t1a <= 0;
            h_full <= 0; h_xb <= 0;
            es <= E_IDLE; ec <= 0; e_xb <= 0; xfree <= 0; evp <= 0; eoh <= 0; eow <= 0; ewv <= 0; a4v <= 0;
            esum <= 0; emin <= 0; emax <= 0; a4min <= 0; a4max <= 0;
            pass <= 0; bxb <= 0; first <= 0; nmin <= 0; nmax <= 0; nxb <= 0;
            tsq_wlo <= 0; tsq_whi <= 0; sqret <= 0; sqp <= 0;
            e1s <= 0; e1lo <= 0; e1hi <= 0; e1ph <= 0; e1_done <= 0; e2s <= 0; e2_done <= 0;
            e2lo <= 0; e2hi <= 0; e2ph <= 0; mu_n <= 0; lb8_n <= 0;
            ls_on <= 0; ls_w <= 0; ls_v1 <= 0; ls_v2 <= 0; ls_s4 <= 0; tsq_ret <= 0; tsq_p <= 0;
            b_mu <= 0; b_rs <= 0; lb8mu <= 0; sumd <= 0; sumx_b <= 0; br <= 0; bw <= 0; bret <= 0;
            eq_q <= 0;                                    // pass TSQ, bw 0, plen 1
            t2a <= 0; rsq_i <= 0;
            of_wp <= 0; of_rp <= 0; of_n <= 0; occ <= 0; ok_q <= 1'b1;
            w_addr <= 0; w_left <= 0; w_bl <= 0; b_pend <= 0; awaddr <= 0; awlen <= 0; awvalid <= 0;
        end else begin
            done <= 0;
            if (arvalid && arready) arvalid <= 0;
            if (aw_fire) awvalid <= 0;
            b_pend <= b_pend + (aw_fire ? 16'd1 : 16'd0) - (bvalid ? 16'd1 : 16'd0);

            // ---- read requests: descriptor, then row segments in consumption order ----
            if (ar_go) begin
                araddr <= rd_addr; arlen <= rd_beats[7:0] - 8'd1; arvalid <= 1;
                rd_addr <= rd_addr + {10'd0, rd_beats, 2'b00};
                rd_left <= rd_left - rd_beats;
                if (rk_last) begin
                    if (rd_phase == 1'b0) begin
                        rd_phase <= 1'b1;
                        if (fs == F_PF) rd_left <= 20'd0;   // prefetch: the rows follow once it is complete
                        else if (gmode) begin rd_left <= 20'd0; g_wait <= 1'b1; end
                        else begin rd_addr <= a_row; rd_left <= {10'd0, CW}; end
                    end else if (!q_seg) begin
                        q_seg <= 1'b1; rd_addr <= b_row; rd_left <= {10'd0, CW};
                    end else if (q_row + 1'b1 != R) begin
                        q_row <= q_row + 1'b1; gq <= gq + 1'b1; q_seg <= 1'b0;
                        a_row <= a_row + {20'd0, C}; b_row <= b_row + (bbc ? 32'd0 : {20'd0, C});
                        rd_addr <= gmode ? g_next_q : a_row + {20'd0, C}; rd_left <= {10'd0, CW};
                    end
                end
            end
            if (g_wait && !to_desc) begin g_wait <= 1'b0; rd_addr <= g_first; rd_left <= {10'd0, CW}; end
            if (r_fire && to_desc) di <= di + 1'b1;
            if (r_fire && !to_desc) f_wp <= f_wp + 1'b1;
            if (take) f_rp <= f_rp + 1'b1;
            f_n <= f_n + ((r_fire && !to_desc) ? 9'd1 : 9'd0) - (take ? 9'd1 : 9'd0);
            cred <= cred + ((ar_go && rd_phase) ? {3'd0, rd_beats[5:0]} : 9'd0) - (take ? 9'd1 : 9'd0);

            // ---- front end ----
            case (fs)
                F_IDLE: if (start) begin
                    // (a prefetched descriptor: straight to the rows)
                    if (pf_ok && pf_addr == desc_addr && !gmode) begin
                        rd_phase <= 1; rd_addr <= a_addr; rd_left <= {10'd0, CW}; di <= desc_words;
                    end else begin
                        rd_phase <= 0; rd_addr <= desc_addr; rd_left <= {6'd0, desc_words_s}; di <= 0;
                    end
                    pf_ok <= 0; pf_run <= 0;
                    cred <= 0; g_wait <= 0;
                    q_row <= 0; gq <= 7'd1; q_seg <= 0; a_row <= a_addr; b_row <= b_addr;
                    f_wp <= 0; f_rp <= 0; f_n <= 0;
                    fr <= 0; fw <= 0; fseg <= 0; fxb <= 0; h_full <= 0;
                    of_wp <= 0; of_rp <= 0; of_n <= 0;
                    w_addr <= y_addr; w_left <= rcw_q;
                    fs <= (pf_ok && pf_addr == desc_addr && !gmode) ? F_LOAD : F_DESC;
                end else if (pf_start) begin
                    rd_phase <= 0; rd_addr <= desc_addr; rd_left <= {6'd0, desc_words_s}; di <= 0;
                    cred <= 0; g_wait <= 0; pf_ok <= 0; pf_run <= 0; pf_addr <= desc_addr;
                    fs <= F_PF;
                end
                // prefetch: the descriptor is read; a run of this descriptor may start meanwhile
                F_PF: begin
                    if (start) begin
                        pf_run <= 1; pf_miss <= desc_addr != pf_addr;
                        q_row <= 0; gq <= 7'd1; q_seg <= 0; a_row <= a_addr; b_row <= b_addr;
                        f_wp <= 0; f_rp <= 0; f_n <= 0;
                        fr <= 0; fw <= 0; fseg <= 0; fxb <= 0; h_full <= 0;
                        of_wp <= 0; of_rp <= 0; of_n <= 0;
                        w_addr <= y_addr; w_left <= rcw_q;
                    end
                    if (!to_desc) begin
                        if ((pf_run && pf_miss) || (start && desc_addr != pf_addr)) begin
                            // another descriptor: read it now
                            rd_phase <= 0; rd_addr <= desc_addr; rd_left <= {6'd0, desc_words_s}; di <= 0;
                            pf_run <= 0; fs <= F_DESC;
                        end else if (pf_run || start) begin
                            // the rows of the run (the descriptor requests are all issued)
                            rd_phase <= 1; rd_addr <= start ? a_addr : a_row; rd_left <= {10'd0, CW};
                            pf_run <= 0; fs <= F_LOAD;
                        end else begin
                            pf_ok <= 1; fs <= F_IDLE;
                        end
                    end
                end
                F_DESC: if (!to_desc) fs <= F_LOAD;
                F_LOAD: if (take) begin
                    if (fw + 1'b1 == CW) begin
                        fw <= 0;
                        if (!fseg) fseg <= 1'b1;
                        else begin fseg <= 1'b0; fs <= F_HAND; end
                    end else fw <= fw + 1'b1;
                end
                F_HAND: if (!h_full) begin
                    h_full <= 1; h_xb <= fxb;
                    fxb <= ~fxb;
                    if (fr + 1'b1 == R) fs <= F_END;
                    else begin fr <= fr + 1'b1; fs <= F_WAIT; end
                end
                // (the buffer of the row before is free once the engine has taken this row)
                F_WAIT: if (!h_full) fs <= F_LOAD;
                F_END: ;
                default: fs <= F_IDLE;
            endcase

            // ---- mean search (T1) + LB8 of the ADD row ----
            case (e1s)
                2'd0: ;                           // (started by the ADD engine)
                2'd1: begin
                    if (e1lo == e1hi) begin
                        mu_n <= e1lo[7:0] - 8'd129;
                        e1s <= 2'd2;
                    end else if (e1ph == 2'd0) begin
                        t1a <= e1mid[7:0]; e1ph <= 2'd1;
                    end else if (e1ph == 2'd1) begin
                        e1ph <= 2'd2;
                    end else begin
                        e1lo <= e1lo_n; e1hi <= e1hi_n; t1a <= e1mid_n[7:0]; e1ph <= 2'd1;
                    end
                end
                2'd2: if (lb8_rd) e1s <= 2'd3;
                default: begin lb8_n <= tb_q[0]; e1_done <= 1; e1s <= 2'd0; end
            endcase

            // ---- ADD engine ----
            evp <= {evp[6:1], es == E_RUN};
            if (evp[7]) begin
                eoh <= ~eoh;
                if (eoh) eow <= eow + 1'b1;
            end
            ewv <= evp[7] && eoh;
            a4v <= ewv;
            begin : mm4
                reg signed [7:0] b0, b1, b2, b3, l01, l23, h01, h23;
                b0 = ewq[7:0]; b1 = ewq[15:8]; b2 = ewq[23:16]; b3 = ewq[31:24];
                l01 = b0 < b1 ? b0 : b1; l23 = b2 < b3 ? b2 : b3;
                h01 = b0 > b1 ? b0 : b1; h23 = b2 > b3 ? b2 : b3;
                a4min <= l01 < l23 ? l01 : l23; a4max <= h01 > h23 ? h01 : h23;
            end
            if (ewv) esum <= esum + {{10{esum4[9]}}, esum4};
            if (a4v) begin
                if (a4min < emin) emin <= a4min;
                if (a4max > emax) emax <= a4max;
            end
            case (es)
                E_IDLE: if (e_go) begin
                    h_full <= 0; e_xb <= h_xb;
                    ec <= 0; eow <= 0; eoh <= 0; esum <= 0; emin <= 8'sd127; emax <= -8'sd128;
                    es <= E_RUN;
                end
                E_RUN: begin
                    ec <= ec + 1'b1;
                    if (ec == {CW[8:0] - 1'b1, 1'b1}) es <= E_FLUSH;
                end
                E_FLUSH: if (evp == 7'd0 && !ewv && !a4v) es <= E_HAND;
                // the row sum into the mean search, once the result of the row before is taken
                default: if (e1s == 2'd0 && !e1_done) begin
                    sumx_b <= esum; nmin <= emin; nmax <= emax; nxb <= e_xb;
                    e1lo <= 9'd1; e1hi <= 9'd256; e1ph <= 0; e1s <= 2'd1;
                    es <= E_IDLE;
                end
            endcase
            xfree <= xfree - {1'b0, e_go} + {1'b0, m13_go};

            // ---- back end ----
            if (rq_ov) begin
                if (ps12 == pass) bret <= bret + 1'b1;   // returns of the pass being issued
                if (ps12 == P_TSQ) tsq_ret <= tsq_ret + 1'b1;
            end
            if (issue) bw <= bw + 1'b1;
            eq_q <= issue ? (bw + 1'b1 == plen) : (bw == plen);   // same pass: bw + issue
            case (bs)
                B_IDLE: ;
                // the next row (its mean and LB8 found in the background) into its table pass TSQ
                B_E1W: if (e1_done) begin
                    e1_done <= 0;
                    b_mu <= mu_n; lb8mu <= lb8_n; bxb <= nxb;
                    pass <= P_TSQ; bret <= 0; sumd <= 0; sqret <= 0; sqp <= 1; e2_done <= 0;
                    tsq_ret <= 0; tsq_p <= 1;
                    // T_sqd words of the row's x range only: word w holds v = 4w .. 4w+3 (^ 0x80)
                    bw <= {4'd0, nmin[7:2] ^ 6'h20}; tsq_wlo <= nmin[7:2] ^ 6'h20; tsq_whi <= nmax[7:2] ^ 6'h20;
                    eq_q <= {4'd0, nmin[7:2] ^ 6'h20} == {4'd0, nmax[7:2] ^ 6'h20} + 10'd1;
                    bs <= B_PASS;
                end
                // the variance search of the row done, rs known
                B_E2W: if (e2_done) begin
                    pass <= P_M12; bw <= 0; bret <= 0; eq_q <= len0_g;
                    bs <= B_PASS;
                end
                B_M12W: if (bret != 10'd0) begin   // T12 word w is written before M14 reads it
                    pass <= P_M14; bw <= 0; bret <= 0; eq_q <= len0_g;
                    bs <= B_PASS;
                end
                // Passes follow each other without a drain (rows of >= 16 words; the requantizer
                // parameters and result routing follow the values): row r runs TSQ(r), then S15 and
                // A16 of row r - 1 (they only use T14 / the M13 results of that row, both complete),
                // then M12(r), M14(r), M13(r). M13 starts a whole T14 pass after T12 ended, S15
                // reads T14 at least a row later, A16 reads word w of M13 / S15 at least a row later
                // (pair mode: behind the expansion). The last row ends with its own S15 and A16.
                B_PASS: if (pass_end) begin
                    case (pass)
                        P_TSQ: begin
                            if (first) bs <= B_E2W;
                            else begin pass <= P_S15; bw <= 0; bret <= 0; eq_q <= len0_s; end
                        end
                        P_S15: begin pass <= P_A16; bw <= 0; bret <= 0; eq_q <= len0_c; end
                        // A16: the results go to the output FIFO / lanes in order, no need to wait
                        P_A16: begin
                            br <= br + 1'b1;
                            bs <= (br + 1'b1 == R) ? B_IDLE : B_E2W;
                        end
                        P_M12: bs <= B_M12W;
                        P_M14: begin pass <= P_M13; bw <= 0; bret <= 0; eq_q <= len0_c; end
                        default: begin            // M13
                            first <= 0;
                            if (br + 1'b1 == R) begin pass <= P_S15; bw <= 0; bret <= 0; eq_q <= len0_s; end
                            else bs <= B_E1W;
                        end
                    endcase
                end
                default: bs <= B_IDLE;
            endcase

            // ---- row sum of SQD(x, mu) from T_sqd, four x per cycle; variance search (T2) + RSQ ----
            ls_v1 <= 0;
            if (tsq_p && tsq_ret == {1'b0, tsq_whi} - {1'b0, tsq_wlo} + 7'd1) begin tsq_p <= 0; ls_on <= 1; ls_w <= 0; end
            else if (ls_on) begin
                if (ls_w == CW) ls_on <= 0;
                else begin ls_w <= ls_w + 1'b1; ls_v1 <= 1; end
            end
            ls_v2 <= ls_v1;
            ls_s4 <= tsq_s4;
            ls_b0 <= tsq_b[0]; ls_b1 <= tsq_b[1]; ls_b2 <= tsq_b[2]; ls_b3 <= tsq_b[3];
`ifdef VERILATOR
            if (ls_v2 && ls_s4n !== ls_s4) begin
                $display("SHADOW MISMATCH ln tsq sum: %d != %d", ls_s4n, ls_s4); $stop;
            end
`endif
            if (ls_v2) begin sumd <= sumd + {{10{ls_s4n[9]}}, ls_s4n}; sqret <= sqret + 1'b1; end
            if (e2s == 2'd0) begin
                if (sqp && sqret == CW) begin
                    sqp <= 0; e2lo <= 9'd1; e2hi <= 9'd256; e2ph <= 0; e2s <= 2'd1;
                end
            end else if (e2s == 2'd2) begin
                b_rs <= rsqm[rsq_i[7:2]][8 * rsq_i[1:0] +: 8];
                e2_done <= 1; e2s <= 2'd0;
            end else begin
                if (e2lo == e2hi) begin
                    rsq_i <= e2lo[7:0] - 8'd129;
                    e2s <= 2'd2;
                end else if (e2ph == 2'd0) begin
                    t2a <= e2mid[7:0]; e2ph <= 2'd1;
                end else if (e2ph == 2'd1) begin
                    e2ph <= 2'd2;
                end else begin
                    e2lo <= e2lo_n; e2hi <= e2hi_n; t2a <= e2mid_n[7:0]; e2ph <= 2'd1;
                end
            end
            // ---- a run starts ----
            if (run_start) begin
                bs <= B_E1W; br <= 0; first <= 1; es <= E_IDLE; xfree <= 2'd2;
            end

`ifdef LN_TRACE
            if (fs != F_IDLE) begin
                tr_st[bs] <= tr_st[bs] + 1;
                tr_es[es] <= tr_es[es] + 1;
                if (bs == B_PASS && !issue) tr_noiss[pass] <= tr_noiss[pass] + 1;
                if (bs == B_PASS && issue) tr_iss[pass] <= tr_iss[pass] + 1;
            end
            if (done) begin
                $display("LNTRACE bs idle=%0d e1w=%0d pass=%0d e2w=%0d m12w=%0d | es idle=%0d run=%0d flush=%0d hand=%0d",
                         tr_st[0], tr_st[1], tr_st[2], tr_st[3], tr_st[4], tr_es[0], tr_es[1], tr_es[2], tr_es[3]);
                $display("LNTRACE2 iss TSQ %0d M12 %0d M13 %0d M14 %0d S15 %0d A16 %0d",
                         tr_iss[0], tr_iss[1], tr_iss[2], tr_iss[3], tr_iss[4], tr_iss[5]);
                $display("LNTRACE2 noi TSQ %0d M12 %0d M13 %0d M14 %0d S15 %0d A16 %0d",
                         tr_noiss[0], tr_noiss[1], tr_noiss[2], tr_noiss[3], tr_noiss[4], tr_noiss[5]);
                for (tri_i = 0; tri_i < 8; tri_i = tri_i + 1) begin tr_st[tri_i] <= 0; tr_noiss[tri_i] <= 0; tr_iss[tri_i] <= 0; end
                for (tri_i = 0; tri_i < 4; tri_i = tri_i + 1) tr_es[tri_i] <= 0;
            end
`endif
            // ---- output FIFO / writes ----
            of_n <= of_n + (out_v ? 9'd1 : 9'd0) - (w_fire ? 9'd1 : 9'd0);
            occ <= occ + {9'd0, occ_inc} - {9'd0, occ_dec};
            ok_q <= ok_d;
            if (out_v) of_wp <= of_wp + 1'b1;
            if (w_fire) begin of_rp <= of_rp + 1'b1; w_bl <= w_bl - 1'b1; end
            if (!awvalid && w_bl == 0 && w_left != 0 && fs != F_IDLE && wk_ok) begin
                awaddr <= w_addr; awlen <= w_beats[7:0] - 8'd1; awvalid <= 1;
                w_bl <= w_beats[6:0];
                w_addr <= w_addr + {8'd0, w_beats, 2'b00};
                w_left <= w_left - w_beats;
            end
            if (fs == F_END && bs == B_IDLE && es == E_IDLE && !h_full && br == R && w_left == 0 && w_bl == 0 &&
                of_n == 0 && !awvalid && b_pend == 0 && !bvalid) begin
                done <= 1; fs <= F_IDLE;
            end
        end
    end
endmodule

// p = a * b + c (17 x 17 signed product, 32-bit addend), two cycles later: one DSP with its A / B / C
// input registers and its P register
(* use_dsp = "yes" *)
module fp_ln_mul (input clk, input signed [16:0] a, input signed [16:0] b, input signed [31:0] c,
                  output reg signed [33:0] p);
    reg signed [16:0] a_q, b_q;
    reg signed [31:0] c_q;
    always @(posedge clk) begin
        a_q <= a; b_q <= b; c_q <= c;
        p <= a_q * b_q + c_q;
    end
endmodule

// One requantizer of the ADD engine: y = clamp(MBQM(raw, m, -rs) + ooff, -128, 127), bit-exact with
// SaturatingRoundingDoublingHighMul + RoundingDivideByPOT for |raw| < 2^28, 2^30 <= m < 2^31 and
// 16 <= rs <= 19 (rs input: rs - 16). Both roundings are folded into one floor:
//   y1 = floor((raw m + 2^30) / 2^31),  out = floor((y1 + 2^(rs-1) - [raw < 0]) / 2^rs)
//      = floor((raw m + 2^30 + 2^(rs+30) - [raw < 0] 2^31) / 2^(31+rs))
// With raw = 16 rh + rl the terms that do not depend on rh come from the firmware's Z table
//   Z[{raw < 0, rl}] = floor((rl m + 2^30 - [raw < 0] 2^31) / 16)       (32 int32 words)
// so that out = floor((rh m + Z + 2^(rs+26)) / 2^(27+rs)): a 25 x 31 multiply-add in two DSPs
//   s = rh m[16:0] + Z + 2^(rs+26),  p = rh m[30:17] + (s >> 17),  out = p >> (10 + rs)
// raw is valid in cycle 2, zq (the Z entry) in cycle 3, y in cycle 7.
(* use_dsp = "no" *)
module fp_ln_add (
    input clk,
    input signed [28:0] raw, input [31:0] zq,
    input [30:0] m, input [1:0] rs, input signed [8:0] ooff,
    output [7:0] y
);
    wire signed [24:0] rh = raw[28:4];
    reg signed [24:0] rhd;
    always @(posedge clk) rhd <= rh;
    // sext(Z) + 2^(rs+26), bits 47 .. 32
    wire [15:0] one = 16'd1 << (4'd10 + {2'd0, rs});
    wire [47:0] c = {zq[31] ? one - 16'd1 : one, zq};
    wire signed [47:0] s, p;
    fp_ln_mac #(.CREG(1)) u_lo (.clk(clk), .a(rh), .b({1'b0, m[16:0]}), .c(c), .p(s));
    fp_ln_mac #(.CREG(0)) u_hi (.clk(clk), .a(rhd), .b({4'd0, m[30:17]}), .c({{17{s[47]}}, s[47:17]}), .p(p));
    reg signed [13:0] vq;
    always @(posedge clk)
        vq <= rs == 2'd0 ? p[39:26] : rs == 2'd1 ? p[40:27] : rs == 2'd2 ? p[41:28] : p[42:29];
    wire signed [14:0] vs = vq + ooff;
    assign y = vs > 15'sd127 ? 8'h7F : vs < -15'sd128 ? 8'h80 : vs[7:0];
endmodule

// p = a * b + c in one DSP (registers: a, the product, c if CREG, p; c is used a cycle after a)
(* use_dsp = "yes" *)
module fp_ln_mac #(parameter CREG = 1) (
    input clk, input signed [24:0] a, input signed [17:0] b, input signed [47:0] c,
    output reg signed [47:0] p
);
    reg signed [24:0] a_r;
    reg signed [42:0] m_r;
    reg signed [47:0] c_r;
    always @(posedge clk) begin
        a_r <= a; c_r <= c;
        m_r <= a_r * b;
        p <= m_r + (CREG != 0 ? c_r : c);
    end
endmodule
