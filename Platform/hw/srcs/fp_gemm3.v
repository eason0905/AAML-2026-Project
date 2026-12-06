`timescale 1ns / 1ps
// GEMM engine, 128 lanes x 3 weight rows per cycle (funct3 = 3):
//   out[t][n] = requant( sum_k (A[t][k] + a_off) * (W[n][k] + w_off) + bias[n] )
// All T <= 128 rows of A stay in the lane RAMs (one pass). W rows are streamed from DDR once into
// a double-buffered set of three row slots; each compute cycle uses byte k of three consecutive
// rows. The lanes accumulate raw products S = sum_k A * W; the zero point terms are added when
// the sums are drained:
//   R[t] = w_off * sum_k A[t][k]                 one extra first pass with w = w_off (w_off != 0)
//   C[n] = bias[n] + a_off * sum_k (W[n][k] + w_off)   column sums taken while W streams in
//   acc  = S + R[t] + C[n]  (= sum_k (A + a_off)(W + w_off) + bias exactly)
// Results are requantized by the shared requantizers (outside) into a double-buffered output
// buffer, 60 output columns (20 row triples) per block; an independent writer stores block b
// while block b + 1 is being computed.
module fp_gemm3 (
    input clk, input rst_n,
    input start,
    input [31:0] a_addr, input [31:0] w_addr, input [31:0] bias_addr, input [31:0] out_addr,
    input [31:0] ostride, input [7:0] T, input [11:0] K, input [11:0] N,
    // the products T * (kload ? kload : K) and N * K come from the firmware (bitstream v50+: no multipliers)
    input [19:0] tkl, input [23:0] nk,
    input signed [8:0] a_off, input signed [8:0] w_off,
    // cmode: A is stored transposed, row k of K at a_addr + k*T (T % 4 == 0, aligned):
    //        lane t gets A[k][t]. tmode: write out[n][t] at out_addr + n*ostride + t (aligned).
    input cmode, input tmode,
    // row strides in bytes (0 = contiguous): A rows (T rows of K, or K rows of T in cmode) and
    // W rows; strided operands must be word aligned with row lengths a multiple of 4
    input [31:0] lda, input [31:0] ldw,
    // post table (funct7 = 9): out byte y of column n becomes P[cls[n]][y]. The table block at
    // post_addr holds P (4 classes x 256 bytes) followed by cls (one byte per column, 0..3).
    input post_en, input [31:0] post_addr,
    // keep_a: the lanes still hold this A from the previous run (same A, T, K): no reload
    input keep_a,
    // forwarding (funct7 = 10 / 11): output columns n < fwd_lim are also written into the lanes
    // at byte fwd_base + n (the A of a following GEMM); rot: lane byte of k is (k + rot) mod 2048
    // (rot % 4 == 0); kload != 0: only kload values per lane are loaded (row length kload)
    input [11:0] fwd_lim, input [11:0] fwd_base, input [10:0] rot, input [11:0] kload,
    input fwd_nowr,                    // skip the memory writes of blocks whose columns are all < fwd_lim
    // external writes into the lanes while the engine is idle (LayerNorm output rows, row mode)
    input ext_we, input [6:0] ext_lane, input [8:0] ext_addr, input [31:0] ext_data,
    // post_lane: the post table class is per lane (byte per lane, 128 bytes) instead of per column.
    // stream: no output buffer / writes; each output column (T bytes, lanes 0 .. T - 1) is
    // appended to a word stream (so_*) in column order, the last word padded; so_room = free
    // words downstream (a triple needs at most 96 plus what is in flight).
    input post_lane, input stream,
    input post_keep,                   // the post table / classes of the last run are still loaded
    // fold (T <= 64, K <= 1024, plain runs): lanes 64 + t hold A row t too and compute three more
    // output columns, so each W pass covers six rows (bandwidth bound instead of compute bound)
    input fold,
    // column sums (dead-QK attention, bitstream v47+): csum = the sum over the rows t < T of every
    // output column is kept (output values, N <= 512); csrc = a run without W: column term
    // C[n] = bias[n] + a_off * (kept sum of column n) and S = 0 (T = 1, K = 1, w_off = 0)
    input csum, input csrc,
    // split (bitstream v50+; T <= 64, K = 2048, w_off = 0, plain runs with A loaded from memory):
    // lane t holds A[t][0 .. 1023] and lane 64 + t holds A[t][1024 .. 2047]; the two halves of a
    // W row go to the two slot buffers, so a pass over a row triple takes 1024 cycles (six MACs
    // per row and cycle: bandwidth bound) and the two half sums are added when they are drained
    input split,
    // bias prefetch (bitstream v49+): once its W is read, the run reads the bias of the next run
    // (nb_addr, nb_n words) into the other bias buffer; a run with that bias skips its bias load
    input [31:0] nb_addr, input [11:0] nb_n,
    input nb_inval,                    // the CPU wrote data before this run: no prefetched bias
    output so_valid, output [31:0] so_data, input [8:0] so_room,
    input so_low,                      // (timing, v95) so_room < 120, from registers (NPU.v)
    output reg done,
    // AXI
    output [31:0] araddr, output [7:0] arlen, output arvalid, input arready,
    input [31:0] rdata, input rvalid, output rready,
    output [31:0] awaddr, output [7:0] awlen, output awvalid, input awready,
    output [31:0] wdata, output [3:0] wstrb, output wlast, output wvalid, input wready,
    input bvalid,
    // shared requantizers (4 units): value + bias in, bytes out (tag travels with them)
    output rq_iv, output [10:0] rq_itag, output [127:0] rq_acc, output [31:0] rq_bias,
    input rq_ov, input [10:0] rq_otag, input [31:0] rq_q,
    input [10:0] rq_p2tag              // rq_otag of the cycle after the next one
);
    localparam NBLK = 12'd60;          // output columns per block (20 row triples)
    localparam S_IDLE = 4'd0, S_LDA0 = 4'd1, S_LDA = 4'd2, S_LDB0 = 4'd3, S_LDB = 4'd4,
               S_W0 = 4'd5, S_CMP = 4'd6, S_DRAIN = 4'd7, S_END = 4'd10, S_FIN = 4'd11,
               S_PL0 = 4'd12, S_PL = 4'd13;
    localparam W_IDLE = 2'd0, W_SEG = 2'd1, W_WR = 2'd2;
    reg [3:0] state;
    reg km;

    // ---------------- read engine ----------------
    reg rd_start;
    reg [31:0] rd_addr, rd_nwords, rd_stride;
    reg [11:0] rd_rw;
    wire rd_idle, rd_empty;
    wire [31:0] rd_q;
    wire rd_pop;
    fp_reader #(.DEPTH_LOG(8), .MAX_BURST(64)) reader (
        .clk(clk), .rst_n(rst_n), .start(rd_start), .addr(rd_addr), .nwords(rd_nwords),
        .rw(rd_rw), .stride(rd_stride),
        .idle(rd_idle), .empty(rd_empty), .q(rd_q), .pop(rd_pop),
        .araddr(araddr), .arlen(arlen), .arvalid(arvalid), .arready(arready),
        .rdata(rdata), .rvalid(rvalid), .rready(rready));
    reg [1:0] bp;
    reg [31:0] bleft;
    reg word_mode;
    wire [7:0] cur_byte = rd_q[8 * bp +: 8];
    // (timing, v71) bl_far: bleft was >= 16 one cycle ago, or was loaded with a value >= 16.
    // bleft decreases by at most 4 per cycle, so bl_far means bleft >= 12 and !bl_far means
    // bleft < 16: the tests of bleft against small values look at bl_far and bleft[3:0] only
    // (no wide zero detect in front of the fill decisions)
    reg bl_far;
    wire bl_nz = bl_far || bleft[3:0] != 4'd0;      // bleft != 0
    wire bl_one = !bl_far && bleft[3:0] == 4'd1;    // bleft == 1
    wire byte_ok = (crq || !rd_empty) && bl_nz;   // (csrc: no W, zero bytes)

    // bytes of a triple (fold: of six rows) with rem rows left (no multipliers)
    reg [13:0] K2, K3, K4, K5, K6;
    reg foldq;                         // fold run
    reg splq;                          // split run
    reg fsq;                           // fold or split: both slot buffers are read (K <= 1024 each)
    reg [10:0] kcl;                    // last k of a pass
    reg csq, crq;                      // column sum run / column sum source run
    function [13:0] rows3K(input [11:0] rem);
        rows3K = rem >= 12'd3 ? K3 : rem == 12'd2 ? K2 : {2'd0, K};
    endfunction
    function [13:0] rowsXK(input [11:0] rem);
        rowsXK = !foldq ? rows3K(rem) : rem >= 12'd6 ? K6 : rem == 12'd5 ? K5 : rem == 12'd4 ? K4 :
                 rem == 12'd3 ? K3 : rem == 12'd2 ? K2 : {2'd0, K};
    endfunction

    // ---------------- lanes ----------------
    reg ld_we;
    reg ld_col;
    reg ld_dup;
    reg [6:0] ld_lane;
    reg [8:0] ld_addr;
    reg [3:0] ld_be;
    reg [31:0] ld_data;
    wire c_valid;
    wire [10:0] c_k;
    wire c_first, c_last;
    wire [31:0] wq0, wq1, wq2, wq3, wq4, wq5;
    wire snap;
    wire [31:0] sh0, sh1, sh2, sh3;
    wire [10:0] st0, st1, st2, st3;    // (v107) the sum of entry u is sh<u> - st<u>
    function [31:0] sx11(input [10:0] v);
        sx11 = {{21{v[10]}}, v};
    endfunction
    wire [6:0] rd_e;
    reg ci;                            // the inject pass (w = w_off) is being issued
    reg [7:0] w_inj;
    fp_lanes3 #(.LANES(128)) lanes (
        .clk(clk), .ld_we_i(ld_we), .ld_col_i(ld_col), .ld_lane_i(ld_lane), .ld_addr_i(ld_addr), .ld_be_i(ld_be), .ld_data_i(ld_data),
        .c_valid(c_valid), .c_k(c_k), .c_first(c_first), .c_last(c_last), .c_inj(ci), .w_inj(w_inj),
        .wq0(wq0), .wq1(wq1), .wq2(wq2), .wq3(wq3), .wq4(wq4), .wq5(wq5), .c_fold(fsq), .ld_dup_i(ld_dup),
        .snap(snap), .rd_e(rd_e), .sh0(sh0), .sh1(sh1), .sh2(sh2), .sh3(sh3),
        .st0(st0), .st1(st1), .st2(st2), .st3(st3));
`ifdef VERILATOR
    // simulation only (v107): the lanes before v107 run next to the new ones, and the read port is
    // compared in every cycle
    wire snap_ref;
    wire [31:0] shr0, shr1, shr2, shr3;
    fp_lanes3_ref #(.LANES(128)) lanes_ref (
        .clk(clk), .ld_we_i(ld_we), .ld_col_i(ld_col), .ld_lane_i(ld_lane), .ld_addr_i(ld_addr), .ld_be_i(ld_be), .ld_data_i(ld_data),
        .c_valid(c_valid), .c_k(c_k), .c_first(c_first), .c_last(c_last), .c_inj(ci), .w_inj(w_inj),
        .wq0(wq0), .wq1(wq1), .wq2(wq2), .wq3(wq3), .wq4(wq4), .wq5(wq5), .c_fold(fsq), .ld_dup_i(ld_dup),
        .snap(snap_ref), .rd_e(rd_e), .sh0(shr0), .sh1(shr1), .sh2(shr2), .sh3(shr3));
    wire [31:0] shd0 = sh0 - sx11(st0), shd1 = sh1 - sx11(st1), shd2 = sh2 - sx11(st2), shd3 = sh3 - sx11(st3);
    always @(posedge clk) if (snap !== snap_ref || shd0 !== shr0 || shd1 !== shr1 || shd2 !== shr2 || shd3 !== shr3) begin
        $display("SHADOW MISMATCH lanes (v107) snap %b ref %b sums %h %h %h %h ref %h %h %h %h",
                 snap, snap_ref, shd0, shd1, shd2, shd3, shr0, shr1, shr2, shr3);
        $stop;
    end
`endif

    // ---------------- weight row slots: 2 buffers x 3 rows x 4 byte banks ----------------
    // Byte k of a row lives in bank k % 4 at address k / 4, so up to four consecutive stream
    // bytes (even across a row boundary) go to distinct memories: 4 bytes per cycle for any K.
    reg [1:0] full;                    // buffer holds a complete triple and its column terms
    reg [11:0] fcol;                   // first column of the triple being filled
    reg [2:0] fj;                      // row slot of the next stream byte (fold: row 0 .. 5 of the set)
    reg [11:0] fk;                     // byte index of the next stream byte inside its row
    reg [13:0] ftrem;                  // bytes of the current triple not yet written
    reg fb;                            // buffer being filled
    reg fill_on;
    reg cs_busy;                       // column term sequencer
    reg s_v, s_tri;                    // column sum stage (one cycle after the stream bytes)
    wire fill_room = fill_on && fcol < N && !full[fb] && byte_ok && !cs_busy && !(s_v && s_tri);
    wire [2:0] avail_w = 3'd4 - {1'b0, bp};
    // (timing) the compares against the small limits test the high bits for zero separately
    // instead of running full-width carry chains after n_lim0 / n_lim1 (same values)
    // (timing, v86) K < 4 as a register: K is a configuration register, written by a command before
    // the one that starts the run (as N for nm3_q below)
    reg k_lt4_q;
    always @(posedge clk) k_lt4_q <= K[11:2] == 10'd0;
    wire [2:0] n_lim0 = k_lt4_q ? 3'd1 : avail_w;
    wire bl_small = !bl_far && !bleft[3];          // bleft < 8 (see bl_far)
    wire [2:0] n_lim1 = (bl_small && bleft[2:0] < n_lim0) ? bleft[2:0] : n_lim0;
    wire ft_small = ftrem[13:3] == 11'd0;
    // (timing, v104) fn = min(ftrem, n_lim1) = min(ftrem, bleft, n_lim0) (n_lim1 = min(bleft, n_lim0):
    // bleft >= 8 > n_lim0 when !bl_small) from compares of the registers side by side instead of the
    // chain n_lim0 -> n_lim1 -> fn (bleft -> fn -> s_val / bleft: -0.078 / -0.019 ns in the 130 MHz
    // build of v103):
    //   n_lim1 is bleft  <=>  bl_lt_l0 = bleft < n_lim0
    //   ftrem < n_lim1   <=>  bl_lt_l0 ? ftrem < bleft : ftrem < n_lim0
    wire bl_lt_l0 = bl_small && bleft[2:0] < n_lim0;
    wire ft_lt_bl = ft_small && (!bl_small || ftrem[2:0] < bleft[2:0]);
    wire ft_lt_l0 = ft_small && ftrem[2:0] < n_lim0;
    wire fn_ft = bl_lt_l0 ? ft_lt_bl : ft_lt_l0;
    wire [2:0] fn = fn_ft ? ftrem[2:0] : bl_lt_l0 ? bleft[2:0] : n_lim0;
    // (timing, v86) the triple is complete with the bytes of this cycle: ftrem == fn. fn is
    // min(ftrem, n_lim1), so that is ftrem <= n_lim1 -- next to fn instead of behind it
    // (v104) ftrem <= n_lim1 = ftrem <= n_lim0 && (bleft >= 8 || ftrem <= bleft)
    wire ft_done = ft_small && ftrem[2:0] <= n_lim0 && (!bl_small || ftrem[2:0] <= bleft[2:0]);
`ifdef VERILATOR
    // simulation only, every cycle: fn and ft_done against the chain they replace
    wire [2:0] fn_o = (ft_small && ftrem[2:0] < n_lim1) ? ftrem[2:0] : n_lim1;
    always @(posedge clk) if (rst_n && (fn !== fn_o || ft_done !== (ft_small && ftrem[2:0] <= n_lim1))) begin
        $display("SHADOW MISMATCH gemm fn: %d %d done %b bp %d bleft %d ftrem %d k4 %b", fn, fn_o, ft_done, bp, bleft, ftrem, k_lt4_q);
        $stop;
    end
`endif
    wire take_w = fill_room;
    wire [11:0] fki [0:3];
    wire [2:0] fji [0:3];
    wire [1:0] fsl [0:3];              // slot of stream byte i
    wire fbu [0:3];                    // buffer of stream byte i (fold: rows 3 .. 5 in buffer 1)
    wire fwr [0:3];                    // stream byte i belongs to the next row
    wire signed [9:0] fval [0:3];      // stream byte i + w_off (0 when not taken)
    wire [7:0] fby [0:3];              // stream byte i
    wire [8:0] fwa [0:3];              // its bank address
    genvar gi;
    generate for (gi = 0; gi < 4; gi = gi + 1) begin : pos_g
        wire [12:0] kk = {1'b0, fk} + gi;
        wire wrap = kk >= {1'b0, K};
        assign fki[gi] = wrap ? kk[11:0] - K : kk[11:0];
        assign fji[gi] = wrap ? fj + 3'd1 : fj;
        wire up = foldq && fji[gi] >= 3'd3;
        assign fsl[gi] = up ? fji[gi][1:0] - 2'd3 : fji[gi][1:0];
        assign fbu[gi] = splq ? fki[gi][10] : foldq ? up : fb;
        assign fwr[gi] = wrap;
        wire [1:0] bs = bp + gi;
        wire [7:0] by = rd_q[8 * bs +: 8];
        // (timing, v104) fn > gi <=> ftrem > gi && bleft > gi && n_lim0 > gi (fn is their minimum)
        wire fgt = (!ft_small || ftrem[2:0] > gi) && (!bl_small || bleft[2:0] > gi) && n_lim0 > gi;
        assign fval[gi] = (fgt && !crq) ? $signed({{2{by[7]}}, by}) + $signed({w_off[8], w_off}) : 10'sd0;
`ifdef VERILATOR
        always @(posedge clk) if (rst_n && fgt !== (fn > gi)) begin
            $display("SHADOW MISMATCH gemm fn > %0d: %b fn %d", gi, fgt, fn);
            $stop;
        end
`endif
        assign fby[gi] = by;
        assign fwa[gi] = fsq ? {fb, fki[gi][9:2]} : fki[gi][10:2];
    end endgenerate
    // the slot writes are registered (one stage after the stream bytes). A triple becomes "full"
    // only after its column terms, several cycles later, so the compute never sees a pending write
    reg [3:0] w1_v, w1_bu;
    reg [8:0] w1_a [0:3];
    reg [1:0] w1_bk [0:3];
    reg [1:0] w1_sl [0:3];
    reg [7:0] w1_d [0:3];
    integer wi;
    always @(posedge clk) begin
        for (wi = 0; wi < 4; wi = wi + 1) begin
            w1_v[wi] <= take_w && fn > wi;
            w1_bu[wi] <= fbu[wi];
            w1_a[wi] <= fwa[wi]; w1_bk[wi] <= fki[wi][1:0]; w1_sl[wi] <= fsl[wi]; w1_d[wi] <= fby[wi];
        end
    end
    // (timing, v71) row position after the fn bytes of this cycle: the candidates for 0 .. 3 bytes
    // are fki / fwr above, the one for 4 bytes is added here. They all come from registers; fn
    // (late) only selects among them (fn <= 4), instead of an adder, a compare and a subtractor
    // after fn.
    wire [12:0] kk4 = {1'b0, fk} + 13'd4;
    wire wrap4 = kk4 >= {1'b0, K};
    wire [11:0] fki4 = wrap4 ? kk4[11:0] - K : kk4[11:0];
    wire fk_wrap = fn[2] ? wrap4 : fn[1:0] == 2'd3 ? fwr[3] : fn[1:0] == 2'd2 ? fwr[2] :
                   fn[1:0] == 2'd1 ? fwr[1] : fwr[0];
    wire [11:0] fk_nx = fn[2] ? fki4 : fn[1:0] == 2'd3 ? fki[3] : fn[1:0] == 2'd2 ? fki[2] :
                        fn[1:0] == 2'd1 ? fki[1] : fki[0];
`ifdef VERILATOR
    // shadow check: the direct forms
    wire [12:0] fk_next_s = {1'b0, fk} + {10'd0, fn};
    wire fk_wrap_s = fk_next_s >= {1'b0, K};
    wire [11:0] fk_nx_s = fk_wrap_s ? fk_next_s[11:0] - K : fk_next_s[11:0];
    always @(posedge clk) if (rst_n && (fn > 3'd4 || fk_wrap !== fk_wrap_s || fk_nx !== fk_nx_s ||
                                        bl_small !== (bleft[31:3] == 29'd0) || bl_nz !== (bleft != 32'd0) ||
                                        bl_one !== (bleft == 32'd1))) begin
        $display("SHADOW MISMATCH gemm fill: fn %d fk %d K %d wrap %b %b nx %d %d bleft %h far %b",
                 fn, fk, K, fk_wrap, fk_wrap_s, fk_nx, fk_nx_s, bleft, bl_far);
        $stop;
    end
`endif
    reg [11:0] ccol;                   // first column of the triple being computed
    reg [10:0] ck;
    reg cb;                            // buffer being computed
    // fold: the two halves of every bank hold the two sets (K <= 1024), both buffers are read
    wire [8:0] slot_ra = fsq ? {cb, ck[9:2]} : ck[10:2];
    wire [7:0] bq [0:23];              // registered bank outputs, index (buffer*3 + slot)*4 + bank
    genvar gb, gj, gk;
    generate for (gb = 0; gb < 2; gb = gb + 1) begin : buf_g
        for (gj = 0; gj < 3; gj = gj + 1) begin : slot_g
            for (gk = 0; gk < 4; gk = gk + 1) begin : bank_g
                (* ram_style = "block" *) reg [7:0] m [0:511];
                reg [7:0] q;
                wire h0 = w1_v[0] && w1_bu[0] == gb && w1_sl[0] == gj && w1_bk[0] == gk;
                wire h1 = w1_v[1] && w1_bu[1] == gb && w1_sl[1] == gj && w1_bk[1] == gk;
                wire h2 = w1_v[2] && w1_bu[2] == gb && w1_sl[2] == gj && w1_bk[2] == gk;
                wire h3 = w1_v[3] && w1_bu[3] == gb && w1_sl[3] == gj && w1_bk[3] == gk;
                wire we = h0 || h1 || h2 || h3;
                wire [1:0] sel = h0 ? 2'd0 : h1 ? 2'd1 : h2 ? 2'd2 : 2'd3;
                wire [8:0] wa = w1_a[sel];
                wire [7:0] d = w1_d[sel];
                always @(posedge clk) begin
                    if (we) m[wa] <= d;
                    q <= m[slot_ra];
                end
                assign bq[(gb * 3 + gj) * 4 + gk] = q;
            end
        end
    end endgenerate
    reg cbq;
    always @(posedge clk) cbq <= cb;
    wire b1sel = cbq && !fsq;
    assign wq0 = b1sel ? {bq[15], bq[14], bq[13], bq[12]} : {bq[3], bq[2], bq[1], bq[0]};
    assign wq1 = b1sel ? {bq[19], bq[18], bq[17], bq[16]} : {bq[7], bq[6], bq[5], bq[4]};
    assign wq2 = b1sel ? {bq[23], bq[22], bq[21], bq[20]} : {bq[11], bq[10], bq[9], bq[8]};
    assign wq3 = {bq[15], bq[14], bq[13], bq[12]};
    assign wq4 = {bq[19], bq[18], bq[17], bq[16]};
    assign wq5 = {bq[23], bq[22], bq[21], bq[20]};

    // ---------------- column sums sum_k (W[n][k] + w_off), one stage after the stream ----------------
    reg signed [9:0] s_val [0:3];
    reg [3:0] s_wr;
    reg s_rowend;
    reg s_fb;
    reg [2:0] s_fj;
    reg [11:0] s_fcol;
    reg signed [20:0] sw_acc;
    reg signed [20:0] swv [0:15];      // {buffer, slot} (fold: {set, row})
    wire signed [11:0] s_pre = (s_wr[0] ? 12'sd0 : s_val[0]) + (s_wr[1] ? 12'sd0 : s_val[1]) +
                               (s_wr[2] ? 12'sd0 : s_val[2]) + (s_wr[3] ? 12'sd0 : s_val[3]);
    wire signed [11:0] s_post = (s_wr[0] ? s_val[0] : 12'sd0) + (s_wr[1] ? s_val[1] : 12'sd0) +
                                (s_wr[2] ? s_val[2] : 12'sd0) + (s_wr[3] ? s_val[3] : 12'sd0);
    // (timing, v97) s_wr / s_val -> the two masked 4-operand sums -> + sw_acc -> swv write data was
    // 9 logic levels in one cycle (a failing path of the 125 MHz build of v96). The sums get a
    // register stage of their own (s_pre_q / s_post_q, with the valid, row end, clear and write
    // address of the same cycle beside them), so sw_acc and the swv writes are exactly one cycle
    // later than before. The one reader of swv (cs_ma below) takes the write of the current cycle
    // straight from the adder (sw_fwd), so it reads the same value in every cycle as before.
    reg signed [11:0] s_pre_q, s_post_q;
    reg s_v_q, s_re_q, s_clr_q;
    reg [3:0] s_wa_q;
    wire signed [20:0] sw_sum = sw_acc + s_pre_q;
    wire sw_wr = !s_clr_q && s_v_q && s_re_q;
    always @(posedge clk) begin
        s_val[0] <= fval[0]; s_val[1] <= fval[1]; s_val[2] <= fval[2]; s_val[3] <= fval[3];
        s_wr <= {fwr[3] && fn > 3'd3, fwr[2] && fn > 3'd2, fwr[1] && fn > 3'd1, fwr[0] && fn > 3'd0};
        s_rowend <= fk_wrap;
        s_fb <= fb; s_fj <= fj; s_fcol <= fcol;
        s_pre_q <= s_pre; s_post_q <= s_post;
        s_v_q <= s_v; s_re_q <= s_rowend; s_clr_q <= state == S_W0; s_wa_q <= {s_fb, s_fj};
        if (s_clr_q) sw_acc <= 21'sd0;
        else if (s_v_q) begin
            if (s_re_q) begin swv[s_wa_q] <= sw_sum; sw_acc <= s_post_q; end
            else sw_acc <= sw_sum;
        end
    end
`ifdef VERILATOR
    // simulation only: the accumulator and the memory as they were (not delayed)
    reg signed [20:0] sw_acc0;
    reg signed [20:0] swv0 [0:15];
    always @(posedge clk) begin
        if (state == S_W0) sw_acc0 <= 21'sd0;
        else if (s_v) begin
            if (s_rowend) begin swv0[{s_fb, s_fj}] <= sw_acc0 + s_pre; sw_acc0 <= s_post; end
            else sw_acc0 <= sw_acc0 + s_pre;
        end
    end
`endif

    // ---------------- bias ----------------
    (* ram_style = "block" *) reg [31:0] bias_mem [0:4095];   // two buffers
    reg bcur;                          // buffer of this run
    reg bias_wb;                       // buffer written
    reg [1:0] bp_st;                   // prefetch: 0 none, 1 reading, 2 loaded
    reg [31:0] bp_addr;
    reg [11:0] bp_n, bp_cnt;
    reg bp_hit;                        // this run's bias was prefetched
    reg bias_we;
    reg [10:0] bias_wa;
    reg [11:0] bias_cnt;
    reg [31:0] bias_wd;
    // column terms C[n] = bias[n] + a_off * colsum[n] of a filled triple, then it is "full"
    reg cs_b;
    reg [11:0] cs_col;
    reg [2:0] cs_i;
    // (timing) the bias word and the kept column sum are read with the address taken straight from
    // the sequencer registers (the value the address registers used to take at the same clock edge),
    // so both words are out one cycle earlier and get a register stage of their own (cs_c, cs_ma)
    // in front of the column term multiplier / adder: the block RAM output no longer runs through
    // the select and the DSP into the cv write in one cycle. Same values in the same cycles (the
    // tables are not written while a triple of the same buffer / run is sequenced).
    wire [10:0] bias_ra = cs_col[10:0] + {8'd0, cs_i};
    reg [31:0] bias_rd;
    always @(posedge clk) begin
        if (bias_we) bias_mem[{bias_wb, bias_wa}] <= bias_wd;
        bias_rd <= bias_mem[{bcur, bias_ra}];
    end
    reg cs_v1, cs_v2;
    reg [2:0] cs_j1, cs_j2;
    reg signed [20:0] cs_ma;
    (* use_dsp = "yes" *) reg signed [31:0] cs_mp;
    reg signed [31:0] cv [0:15];       // {buffer, slot} (fold: {set, row})
    // kept column sums (csum writes them, csrc reads them in the column term sequencer)
    (* ram_style = "block" *) reg [19:0] csm [0:511];
    wire [8:0] csm_ra = cs_col[8:0] + {6'd0, cs_i};
    reg [19:0] csm_rd;
    always @(posedge clk) csm_rd <= csm[csm_ra];
    reg cs_v3;
    reg [2:0] cs_j3;
    reg signed [31:0] bias_rd2;
    reg signed [31:0] cs_c;            // the bias term of the cv write of the next cycle
    reg has_bias;
    // (v97) the column sum of slot cs_i: the entry of swv, or the write that reaches it at this clock
    // edge (the swv writes are one cycle later than they were, see sw_sum above)
    wire sw_fwd = sw_wr && s_wa_q == {cs_b, cs_i};
    wire signed [20:0] sw_rd = sw_fwd ? sw_sum : swv[{cs_b, cs_i}];
`ifdef VERILATOR
    // simulation only, every cycle (any read address): the value read against the memory as it was
    always @(posedge clk) if (rst_n && sw_rd !== swv0[{cs_b, cs_i}]) begin
        $display("SHADOW MISMATCH gemm column sum: %h ref %h (slot %d fwd %b)", sw_rd, swv0[{cs_b, cs_i}],
                 {cs_b, cs_i}, sw_fwd);
        $stop;
    end
`endif
    always @(posedge clk) begin
        // the multiplicand: the column sum of slot cs_i (sequencer step), or (csrc) the kept column
        // sum of the step one cycle ago (block RAM read: one stage later)
        cs_ma <= crq ? $signed({csm_rd[19], csm_rd}) : sw_rd;     // (v97) was swv[{cs_b, cs_i}]
        cs_mp <= a_off * cs_ma;
        bias_rd2 <= bias_rd;
        cs_c <= has_bias ? (crq ? bias_rd2 : bias_rd) : 32'd0;
        if (crq ? cs_v3 : cs_v2) cv[{cs_b, crq ? cs_j3 : cs_j2}] <= cs_c + cs_mp;
    end

    // ---------------- compute issue ----------------
    reg last_pending;
    reg [11:0] n_last;                 // first column of the triple whose last value was issued
    reg [1:0] r_last;                  // valid rows of that triple
    reg linj;                          // it was the inject pass
    reg [11:0] n0;                     // first column of the current block
    wire [11:0] nrem = N - n0;
    // tail split: the last block is small (its drain and write follow the compute: they are not
    // hidden), the block before it takes the rest. Block sizes stay multiples of 3 (n0 + 60 k keeps
    // nrem = N mod 3): the last block has tl = 6 + N mod 3 columns (3 + N mod 3 for K >= 1024)
    reg [11:0] tl;
    // (Final Project, timing, v67) N % 3 one cycle early: N is a configuration register of the
    // NPU, written by a command before the one that starts the run, so it is stable in the cycle
    // before start (the start pulse itself is a register set by the later command).
    // (v71) computed as a tree over the base-4 digits (4 = 1 mod 3: N mod 3 is the digit sum
    // mod 3) instead of a 12-bit constant division
    function [1:0] m3a(input [1:0] a, input [1:0] b);   // (a + b) mod 3
        case ({a, b})
            4'b0000, 4'b0011, 4'b0110, 4'b1001, 4'b1100, 4'b1111: m3a = 2'd0;
            4'b0001, 4'b0100, 4'b0111, 4'b1010, 4'b1101: m3a = 2'd1;
            default: m3a = 2'd2;
        endcase
    endfunction
    reg [1:0] nm3_q;
    always @(posedge clk) nm3_q <= m3a(m3a(m3a(N[1:0], N[3:2]), m3a(N[5:4], N[7:6])), m3a(N[9:8], N[11:10]));
`ifdef VERILATOR
    reg [1:0] nm3_s;
    always @(posedge clk) begin
        nm3_s <= N % 3;
        if (rst_n && state != S_IDLE && nm3_q !== nm3_s) begin
            $display("SHADOW MISMATCH gemm N mod 3: %d != %d (N %d)", nm3_q, nm3_s, N); $stop;
        end
    end
`endif
    reg cm, tm;                        // (cmode / tmode of this run)
    reg smq, plq;                      // stream / per-lane class mode of this run
    // (not in tmode: its block base advances by 60 columns)
    wire [11:0] nb_full = nrem > NBLK ? NBLK : (!smq && !foldq && !tm && nrem > tl) ? nrem - tl : nrem;
    reg [6:0] drain_cnt;
    reg drain_active;
    // block switch pending: the last triple of a block is draining while the first triple of the
    // next block is computed; its last value waits for the switch (n0 / cob are used by the drain)
    reg bsw;
    // registered block bounds (timing): they follow n0 one cycle late, the last value of a triple
    // (the only user of the bounds that can come right after a block switch) waits that cycle (nst)
    reg [11:0] nbf_q;                  // nb_full
    reg [11:0] nend_q;                 // end of the block (stream mode: N)
    reg nlast_q;                       // it is the last block
    reg nst;                           // n0 changed in the last cycle
    // (timing, v86) n0 + nb_full by the case of nb_full (nrem = N - n0): n0 + NBLK, N - tl or N,
    // each straight from registers, instead of an adder and a compare behind nb_full
    wire nb_c1 = nrem > NBLK;
    wire nb_c2 = !smq && !foldq && !tm && nrem > tl;
    wire [11:0] nend_a = n0 + NBLK;
    wire [11:0] nend_b = N - tl;
    wire [11:0] nend_w = nb_c1 ? nend_a : nb_c2 ? nend_b : N;
    wire nlast_w = nb_c1 ? nend_a >= N : nb_c2 ? nend_b >= N : 1'b1;
    always @(posedge clk) begin
        nbf_q <= nb_full;
        nend_q <= smq ? N : nend_w;
        nlast_q <= nlast_w;
    end
`ifdef VERILATOR
    wire [11:0] nend_s = n0 + nb_full;
    always @(posedge clk) begin
        if (rst_n && (nend_w !== nend_s || nlast_w !== (nend_s >= N))) begin
            $display("SHADOW MISMATCH gemm block end: n0 %d N %d tl %d nend %d %d last %b", n0, N, tl, nend_w, nend_s, nlast_w);
            $stop;
        end
        if (rst_n && ft_done !== (ftrem == {11'd0, fn})) begin
            $display("SHADOW MISMATCH gemm ft_done: ftrem %d fn %d n_lim1 %d", ftrem, fn, n_lim1); $stop;
        end
        if (rst_n && (state != S_IDLE || fill_on) && k_lt4_q !== (K[11:2] == 10'd0)) begin
            $display("SHADOW MISMATCH gemm K < 4: %b (K %d)", k_lt4_q, K); $stop;
        end
        if (rst_n && state == S_LDB0 && has_bias !== (bias_addr != 0)) begin
            $display("SHADOW MISMATCH gemm has_bias: %b (bias_addr %h)", has_bias, bias_addr); $stop;
        end
    end
`endif
    wire last_blocked = ck == kcl && (last_pending || drain_cnt != 0 || snap || bsw || nst ||
                                           (smq && so_low));     // (v95) was so_room < 9'd120
`ifdef VERILATOR
    // simulation only, every cycle: the registered flag against the compare it replaces
    always @(posedge clk) if (rst_n && so_low !== (so_room < 9'd120)) begin
        $display("SHADOW MISMATCH gemm stream room: low %b room %d", so_low, so_room);
        $stop;
    end
`endif
    wire issue = state == S_CMP && (ci || (full[cb] && ccol < N)) && !last_blocked;
    assign c_valid = issue;
    reg [10:0] ckr;                    // ck + rot (lane RAM position)
    assign c_k = ckr;
    assign c_first = ck == 0;
    assign c_last = ck == kcl;
    wire pair_end = issue && ck == kcl;
    wire [11:0] next_col = ccol + (foldq ? 12'd6 : 12'd3);
    wire [11:0] c_rem = N - ccol;

    // ---------------- drain to the shared requantizers ----------------
    reg [6:0] drain_e;                 // entry: row = e[6:5], token group = e[4:0]
    reg [11:0] drain_n;
    reg drain_inj;                     // inject pass: capture R instead of requantizing
    reg signed [31:0] dq0, dq1, dq2, dq3, dq4, dq5;
    reg [3:0] rq_tail;
    wire [1:0] dj = drain_e[6:5];
    wire dup = foldq && drain_e[4];    // fold: lanes 64 .. 127 hold columns 3 .. 5 of the set
    wire [11:0] dcol = drain_n + {10'd0, dj} + (dup ? 12'd3 : 12'd0) - n0;
    // the snapshot read takes three cycles (da, db, d1), then R[t] is added (d2 = requantizer inputs)
    assign rd_e = drain_e;
    reg inj_en, rneg;
    reg [127:0] rmem [0:31];           // R of lanes 4g .. 4g + 3
    reg [127:0] rr;
    reg d1_v, d1_inj;
    reg [10:0] d1_tag;
    reg [31:0] d1_bias;
    reg [4:0] d1_g;
    reg da_v, da_inj, db_v, db_inj;
    reg [10:0] da_tag, db_tag;
    reg [31:0] da_bias, db_bias;
    reg [4:0] da_g, db_g;
    reg rq_iv_r;
    reg [10:0] rq_itag_r;
    reg [31:0] rq_bias_r;
    reg [31:0] acc0, acc1, acc2, acc3;
    always @(posedge clk) begin
        // (split: the sums of lanes 4g .. 4g + 3 (g < 16) are kept in entry 16 + g and added to
        // the sums of lanes 64 + 4g ..)
        rr <= (inj_en || splq) ? rmem[db_g] : 128'd0;
        // (csrc: no products, only the column term)
        // ((v107) the sums are sh - st: the subtraction is part of these adders)
        acc0 <= (crq ? 32'd0 : sh0) - (crq ? 32'd0 : sx11(st0)) + rr[31:0];
        acc1 <= (crq ? 32'd0 : sh1) - (crq ? 32'd0 : sx11(st1)) + rr[63:32];
        acc2 <= (crq ? 32'd0 : sh2) - (crq ? 32'd0 : sx11(st2)) + rr[95:64];
        acc3 <= (crq ? 32'd0 : sh3) - (crq ? 32'd0 : sx11(st3)) + rr[127:96];
        if (d1_inj || (splq && !d1_g[4])) rmem[{d1_g[4] | splq, d1_g[3:0]}] <=
            rneg ? {sx11(st3) - sh3, sx11(st2) - sh2, sx11(st1) - sh1, sx11(st0) - sh0} :
                   {sh3 - sx11(st3), sh2 - sx11(st2), sh1 - sx11(st1), sh0 - sx11(st0)};
    end
    assign rq_iv = rq_iv_r;
    assign rq_itag = rq_itag_r;
    assign rq_acc = {acc3, acc2, acc1, acc0};
    assign rq_bias = rq_bias_r;
    wire drained = !last_pending && drain_cnt == 0 && rq_tail == 0;

    // output buffer: 2 blocks; bank u = token % 4; 32 tokens x 64 columns per bank and block
    reg [6:0] wt;                      // token (normal) or column (tmode) being written
    reg [5:0] wbeat;
    wire [31:0] obr [0:3];
    wire [7:0] obt [0:3];
    reg cob;                           // buffer the requantized values go to
    reg wob;                           // buffer the writer reads
    // block RAM, registered read: the address is that of the beat sent next
    wire w_fire;
    wire [5:0] wbeat_n = wbeat + (w_fire ? 6'd1 : 6'd0);
    // ---------------- post table stage (one cycle, also when disabled) ----------------
    reg pe;                            // post table enabled for this run
    reg [11:0] pl_cnt;                 // post words loaded
    wire [11:0] pl_total = 12'd256 + (plq ? 12'd32 : {2'd0, N[11:2]} + (N[1:0] != 0 ? 12'd1 : 12'd0));
    // (timing, v102) pl_cnt != pl_total is a register (pl_more) and pl_total of the run a register
    // (pl_tot_q), both loaded in S_PL0 where the read of pl_total words starts (pl_total >= 256):
    // before, the adder of pl_total and the 12-bit compare were in front of take_pl, the write
    // enables of the class and post tables (-0.364 ns in the 130 MHz build of v100). N and plq do
    // not change during a run.
    reg pl_more;
    reg [11:0] pl_tot_q;
    wire take_pl = state == S_PL && !rd_empty && pl_more;
`ifdef VERILATOR
    // simulation only, every cycle of S_PL: the registers against the compare they replace
    always @(posedge clk) if (rst_n && state == S_PL && (pl_more !== (pl_cnt != pl_total) || pl_tot_q !== pl_total)) begin
        $display("SHADOW MISMATCH gemm post load: more %b cnt %d total %d %d", pl_more, pl_cnt, pl_total, pl_tot_q);
        $stop;
    end
`endif
    (* ram_style = "distributed" *) reg [7:0] clsm [0:511];   // 4 x 2-bit classes per entry
    always @(posedge clk) if (take_pl && pl_cnt[11:8] != 4'd0)
        clsm[pl_cnt[8:0] - 9'd256 + 9'd0] <= {rd_q[25:24], rd_q[17:16], rd_q[9:8], rd_q[1:0]};
    // the class lookup runs ahead of the requantizer output: the table address is computed two
    // cycles ahead (rq_p2tag is rq_otag in two cycles) and registered ((timing, v88) the adder and
    // the table read used to share a cycle), the table is read one cycle ahead. n0 only changes
    // when nothing is in the requantizer (drained: 15 cycles after its last input) or at the start
    // of a run, the class table is written in S_PL only and plq is constant during a run, so cl4_q
    // is what the lookup at the output cycle would give
    wire [11:0] col_abs = n0 + {6'd0, rq_p2tag[10:5]};
    reg [8:0] cla_q;                   // table entry
    reg [1:0] cll_q;                   // class within the entry (one column per value)
    always @(posedge clk) begin
        cla_q <= plq ? {4'd0, rq_p2tag[4:0]} : col_abs[10:2];
        cll_q <= col_abs[1:0];
    end
    wire [7:0] cls_e = clsm[cla_q];
    wire [1:0] cls = cls_e[2 * cll_q +: 2];
    reg [7:0] cl4_q;                   // classes of the four lanes of the value at the requantizer output
    always @(posedge clk) cl4_q <= plq ? cls_e : {4{cls}};
`ifdef VERILATOR
    // shadow check: the lookup done at the output cycle
    wire [11:0] col_abs_s = n0 + {6'd0, rq_otag[10:5]};
    wire [7:0] cls_e_s = clsm[plq ? {4'd0, rq_otag[4:0]} : col_abs_s[10:2]];
    wire [1:0] cls_s = cls_e_s[2 * col_abs_s[1:0] +: 2];
    wire [7:0] cl4_s = plq ? cls_e_s : {4{cls_s}};
    always @(posedge clk) if (rq_ov && cl4_s !== cl4_q) begin
        $display("SHADOW MISMATCH gemm class: %h (early) != %h, tag %h n0 %d", cl4_q, cl4_s, rq_otag, n0);
        $stop;
    end
`endif
    reg pv;
    reg [10:0] ptag;
    reg [31:0] pq;
    reg [7:0] psel;                    // byte select of the 4 table words
    // one simple dual-port block RAM per lookup (a write port shared with a read port in true
    // dual-port style was not synthesized like the RTL simulates)
    wire [31:0] pw [0:3];
    wire wpl = take_pl && pl_cnt[11:8] == 4'd0;
    genvar gp;
    generate for (gp = 0; gp < 4; gp = gp + 1) begin : pt_g
        (* ram_style = "block" *) reg [31:0] pt [0:255];
        wire [1:0] cl = cl4_q[2 * gp +: 2];               // per lane: lane 4g + gp
        wire [9:0] e = {cl, rq_q[8 * gp +: 8]};
        reg [31:0] q;
        always @(posedge clk) begin
            if (wpl) pt[pl_cnt[7:0]] <= rd_q;
            q <= pt[e[9:2]];
        end
        assign pw[gp] = q;
    end endgenerate
    always @(posedge clk) begin
        pv <= rq_ov; ptag <= rq_otag; pq <= rq_q;
        psel <= {rq_q[25:24], rq_q[17:16], rq_q[9:8], rq_q[1:0]};
    end
    wire [7:0] obq [0:3];              // the four output bytes (tokens 4g .. 4g + 3) of pv / ptag
    reg [11:0] fwl, fwb, klq;
    reg fwnw;                          // (fwd_nowr of this run)
    reg [10:0] rotq;
    wire [11:0] KL = klq != 12'd0 ? klq : K;   // values loaded per lane
    wire [11:0] fw_col = n0 + {6'd0, ptag[10:5]};
    // csum: the four output bytes of tokens 4 g .. 4 g + 3 (< T) summed, the 32 groups of a column
    // arrive one after another (row j of a triple, groups 0 .. 31)
    wire [4:0] cgp = ptag[4:0];
    wire [7:0] tb4 = {1'b0, cgp, 2'b00};
    // (timing) the four bytes (table block RAM output -> byte select) are gated and registered
    // first (cg*), their sum is taken in the next stage (cs4_q), the running sum and the table
    // write follow one more cycle later. A feed-forward pipeline: only the table write is one cycle
    // later than before; the table is not read before the next (csrc) run has started and reached
    // its first column term, many cycles after the last output of this run.
    reg [7:0] cg0, cg1, cg2, cg3;
    reg cs_va, cs_fa, cs_la;
    reg [8:0] cs_aa;
    always @(posedge clk) begin
        cg0 <= tb4 < T ? obq[0] : 8'd0;
        cg1 <= tb4 + 8'd1 < T ? obq[1] : 8'd0;
        cg2 <= tb4 + 8'd2 < T ? obq[2] : 8'd0;
        cg3 <= tb4 + 8'd3 < T ? obq[3] : 8'd0;
        cs_va <= pv && csq; cs_fa <= cgp == 5'd0; cs_la <= cgp == 5'd31; cs_aa <= fw_col[8:0];
    end
    wire signed [9:0] csum4 = $signed({{2{cg0[7]}}, cg0}) + $signed({{2{cg1[7]}}, cg1}) +
                              $signed({{2{cg2[7]}}, cg2}) + $signed({{2{cg3[7]}}, cg3});
    reg signed [19:0] cs_run;
    reg signed [9:0] cs4_q;
    reg cs_vq, cs_fq, cs_lq;
    reg [8:0] cs_aq;
    always @(posedge clk) begin
        cs4_q <= csum4; cs_vq <= cs_va; cs_fq <= cs_fa; cs_lq <= cs_la; cs_aq <= cs_aa;
    end
`ifdef VERILATOR
    // shadow check: nothing is left in the column sum pipeline when a csrc run reads the table
    always @(posedge clk) if (crq && !csq && cs_busy && (cs_va || cs_vq)) begin
        $display("SHADOW MISMATCH gemm column sum pipeline not empty at a csrc read");
        $stop;
    end
`endif
    wire csm_we = cs_vq && cs_lq;
    wire [19:0] csm_wd = cs_run + {{10{cs4_q[9]}}, cs4_q};
    always @(posedge clk) if (csm_we) csm[cs_aq] <= csm_wd;
    always @(posedge clk) if (cs_vq) cs_run <= cs_fq ? {{10{cs4_q[9]}}, cs4_q} : csm_wd;
    wire [11:0] fw_pos = fwb + fw_col;
    wire fw_go = pv && fw_col < fwl;
    genvar u;
    generate for (u = 0; u < 4; u = u + 1) begin : ob_g
        (* ram_style = "block" *) reg [31:0] om [0:1023];   // byte j = column % 4
        reg [31:0] w4;
        wire [7:0] q = pe ? pw[u][8 * psel[2 * u +: 2] +: 8] : pq[8 * u +: 8];
        assign obq[u] = q;
        wire [9:0] wa = {cob, ptag[4:0], ptag[10:7]};        // {buffer, token/4, column/4}
        wire [9:0] ra = {wob, tm ? {wbeat_n[4:0], wt[5:2]} : {wt[6:2], wbeat_n[3:0]}};
        always @(posedge clk) begin
            if (pv && ptag[6:5] == 2'd0) om[wa][7:0] <= q;
            if (pv && ptag[6:5] == 2'd1) om[wa][15:8] <= q;
            if (pv && ptag[6:5] == 2'd2) om[wa][23:16] <= q;
            if (pv && ptag[6:5] == 2'd3) om[wa][31:24] <= q;
            w4 <= om[ra];
        end
        assign obr[u] = w4;
        assign obt[u] = w4[8 * wt[1:0] +: 8];        // tmode: column wt's byte of token 4*wbeat+u
    end endgenerate

    // ---------------- output stream (stream mode) ----------------
    reg [63:0] so_pk;
    reg [2:0] so_pkc;
    // bytes of group g (tokens 4 g .. 4 g + 3) below T: T - 4 g limited to 0 .. 4
    function [2:0] so_nvf(input [7:0] t, input [4:0] g);
        reg [8:0] l;
        begin
            l = {1'b0, t} - {2'd0, g, 2'b00};          // T - 4g
            so_nvf = (l[8] || l == 9'd0) ? 3'd0 : (l >= 9'd4 ? 3'd4 : l[2:0]);
        end
    endfunction
    // (timing, v102) the count of the group in ptag is a register loaded with ptag (from rq_otag):
    // the subtraction and the compares were between g_T / ptag and the mask of so_wq (-0.218 ns in
    // the 130 MHz build of v100). T only changes between runs; ptag is used while pv is set.
    reg [2:0] so_nv;
    always @(posedge clk) so_nv <= so_nvf(T, rq_otag[4:0]);
`ifdef VERILATOR
    // simulation only, every cycle with a group: the register against the count of ptag
    always @(posedge clk) if (rst_n && pv && so_nv !== so_nvf(T, ptag[4:0])) begin
        $display("SHADOW MISMATCH gemm stream count: %d != %d (T %d tag %h)", so_nv, so_nvf(T, ptag[4:0]), T, ptag);
        $stop;
    end
`endif
    wire [31:0] so_w = {obq[3], obq[2], obq[1], obq[0]};
    wire [31:0] so_msk = so_nv == 3'd4 ? 32'hFFFFFFFF : so_nv == 3'd3 ? 32'h00FFFFFF :
                         so_nv == 3'd2 ? 32'h0000FFFF : so_nv == 3'd1 ? 32'h000000FF : 32'd0;
    // (Final Project, timing, v67) one register stage between the output bytes and the packer.
    // The bytes come from the post table BRAM outputs through the byte mux; from there to the
    // softmax input FIFO (mask, packer shift, OR, push select, FIFO write data) was one path.
    // The group (masked bytes, byte count, valid) is registered first: the stream is the same
    // words in the same order, one cycle later. The flush of the last partial word and the end
    // of the run wait for the extra stage (so_tq, and pv in front of it).
    reg [31:0] so_wq;
    reg [2:0] so_nvq;
    reg so_tq;
    always @(posedge clk) begin so_wq <= so_w & so_msk; so_nvq <= so_nv; end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) so_tq <= 0;
        else so_tq <= smq && pv;
    end
    wire [63:0] so_cat = so_pk | ({32'd0, so_wq} << {so_pkc, 3'b000});
    wire [3:0] so_cnt = {1'b0, so_pkc} + {1'b0, so_nvq};
    wire so_take = so_tq;
    wire so_push = so_take && so_cnt >= 4'd4;
    // the last partial word when everything is drained
    wire so_flush = smq && state == S_END && !so_take && !pv && so_pkc != 3'd0;
    assign so_valid = so_push || so_flush;
    assign so_data = so_push ? so_cat[31:0] : so_pk[31:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin so_pk <= 0; so_pkc <= 0; end
        else if (state == S_IDLE) begin so_pk <= 0; so_pkc <= 0; end
        else if (so_take) begin
            if (so_push) begin so_pk <= so_cat >> 32; so_pkc <= so_cnt[2:0] - 3'd4; end
            else begin so_pk <= so_cat; so_pkc <= so_cnt[2:0]; end
        end else if (so_flush) begin so_pk <= 0; so_pkc <= 0; end
    end

    // ---------------- writer ----------------
    reg [1:0] wst;
    wire wbusy = wst != W_IDLE;
    reg wgo;                           // block handed to the writer
    reg [11:0] w_n0;                   // its first column
    reg [5:0] w_nbf;                   // and number of columns
    reg [31:0] blk_t;                  // tmode: out_addr + n0 * ostride of the next block
    reg [31:0] seg_base, wdst, wprev;
    reg [5:0] wbeats_left, bl;
    reg [1:0] ws;
    reg [7:0] nb;
    reg [15:0] b_pending;
    reg wv;
    reg [31:0] awaddr_r;
    reg [7:0] awlen_r;
    reg awvalid_r;
    wire [31:0] wcur = tm ? {obt[3], obt[2], obt[1], obt[0]} : (wbeat[5:4] != 0 ? 32'd0 : obr[wt[1:0]]);
    assign wdata = ws == 2'd0 ? wcur :
                   ws == 2'd1 ? {wcur[23:0], wprev[31:24]} :
                   ws == 2'd2 ? {wcur[15:0], wprev[31:16]} : {wcur[7:0], wprev[31:8]};
    genvar l;
    generate for (l = 0; l < 4; l = l + 1) begin : strb
        wire [8:0] jj = {1'b0, wbeat, 2'b00} + l;
        assign wstrb[l] = jj >= {7'd0, ws} && jj < ({1'b0, nb} + {7'd0, ws});
    end endgenerate
    assign wvalid = wv;
    assign wlast = bl == 6'd1;
    assign awaddr = awaddr_r;
    assign awlen = awlen_r;
    assign awvalid = awvalid_r;
    assign w_fire = wv && wready;
    wire aw_fire = awvalid_r && awready;
    wire [10:0] wpage = 11'd1024 - {1'b0, wdst[11:2]};
    wire [5:0] wburst = {5'd0, wbeats_left} < wpage ? wbeats_left : wpage[5:0];

    // ---------------- A / bias loading ----------------
    reg [7:0] lt;
    reg [11:0] lk;
    wire take_lda_word = state == S_LDA && (word_mode || cm) && !rd_empty && bl_nz;
    wire take_lda_byte = state == S_LDA && !word_mode && !cm && byte_ok;
    wire take_bias = state == S_LDB && !rd_empty && bias_cnt != N;
    wire take_bp = bp_st == 2'd1 && !rd_empty && bp_cnt != bp_n;
    wire take_byte = take_lda_byte;
    wire take_word = take_lda_word || take_bias;
    // (timing, v103) the word of a stream fill is used up when bp + fn == 4 or bleft == fn. With
    // fn = min(ftrem, bleft, n_lim0) and n_lim0 <= avail_w = 4 - bp (see n_lim1 / fn above):
    //   bp + fn == 4  <=>  n_lim0 == avail_w && ftrem >= avail_w && bleft >= avail_w
    //   bleft == fn   <=>  bleft < 8 && bleft <= n_lim0 && bleft <= ftrem
    // compares of the registers side by side instead of the chain bp -> n_lim0 -> n_lim1 -> fn ->
    // compare -> rd_pop (-0.042 ns at the reader pointer in the 130 MHz build of v102)
    wire w_end_av = (!k_lt4_q || bp == 2'd3) && (!ft_small || ftrem[2:0] >= avail_w) && (!bl_small || bleft[2:0] >= avail_w);
    wire w_end_bl = bl_small && bleft[2:0] <= n_lim0 && (!ft_small || bleft[2:0] <= ftrem[2:0]);
    assign rd_pop = take_word || take_pl || take_bp || (take_byte && (bp == 2'd3 || bl_one)) ||
                    (take_w && !crq && (w_end_av || w_end_bl));
`ifdef VERILATOR
    // simulation only, every cycle: the two conditions against the compares of fn they replace
    always @(posedge clk) if (rst_n && (w_end_av !== ({1'b0, bp} + fn == 3'd4) ||
                                        w_end_bl !== (bl_small && bleft[2:0] == fn))) begin
        $display("SHADOW MISMATCH gemm word end: av %b bl %b bp %d fn %d bleft %d ftrem %d k4 %b", w_end_av, w_end_bl,
                 bp, fn, bleft, ftrem, k_lt4_q);
        $stop;
    end
`endif

`ifdef GEMM_TRACE
    reg [31:0] tr_cyc;
    reg [3:0] tr_st;
    reg [1:0] tr_w;
    always @(posedge clk) begin
        tr_cyc <= tr_cyc + 1; tr_st <= state; tr_w <= wst;
        if (state != tr_st) $display("GT %0d state %0d -> %0d (ccol %0d fcol %0d)", tr_cyc, tr_st, state, ccol, fcol);
        if (wst != tr_w && wst == W_IDLE) $display("GT %0d writer idle", tr_cyc);
        if (wgo && wst == W_IDLE) $display("GT %0d writer go n0 %0d", tr_cyc, w_n0);
    end
`endif
`ifdef GEMM_STALL
    integer gs_st [0:15];
    integer gs_nofull, gs_lastb, gs_iss, gs_i;
    initial begin for (gs_i = 0; gs_i < 16; gs_i = gs_i + 1) gs_st[gs_i] = 0; gs_nofull = 0; gs_lastb = 0; gs_iss = 0; end
    always @(posedge clk) begin
        if (state != S_IDLE) gs_st[state] <= gs_st[state] + 1;
        if (state == S_CMP && !issue && !(ci || (full[cb] && ccol < N))) gs_nofull <= gs_nofull + 1;
        if (state == S_CMP && !issue && (ci || (full[cb] && ccol < N)) && last_blocked) gs_lastb <= gs_lastb + 1;
        if (issue) gs_iss <= gs_iss + 1;
        if (done) begin
            $display("GSTALL pl=%0d lda=%0d ldb=%0d w0=%0d cmp=%0d drain=%0d end=%0d fin=%0d | issue=%0d nofull=%0d lastblk=%0d",
                     gs_st[S_PL0] + gs_st[S_PL], gs_st[S_LDA0] + gs_st[S_LDA], gs_st[S_LDB0] + gs_st[S_LDB], gs_st[S_W0],
                     gs_st[S_CMP], gs_st[S_DRAIN], gs_st[S_END], gs_st[S_FIN], gs_iss, gs_nofull, gs_lastb);
            for (gs_i = 0; gs_i < 16; gs_i = gs_i + 1) gs_st[gs_i] <= 0;
            gs_nofull <= 0; gs_lastb <= 0; gs_iss <= 0;
        end
    end
`endif
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 0; km <= 0; smq <= 0; plq <= 0;
            rd_start <= 0; rd_addr <= 0; rd_nwords <= 0; rd_stride <= 0; rd_rw <= 0; bp <= 0; bleft <= 0; bl_far <= 0; word_mode <= 0;
            ld_we <= 0; ld_col <= 0; cm <= 0; tm <= 0; ld_lane <= 0; ld_addr <= 0; ld_be <= 0; ld_data <= 0;
            full <= 0; fcol <= 0; fb <= 0; fj <= 0; fk <= 0; ftrem <= 0; fill_on <= 0; ccol <= 0; cb <= 0; ck <= 0; ckr <= 0;
            fwl <= 0; fwb <= 0; klq <= 0; rotq <= 0; fwnw <= 0;
            bias_we <= 0; bias_wa <= 0; bias_cnt <= 0; bias_wd <= 0;
            cs_busy <= 0; cs_b <= 0; cs_col <= 0; cs_i <= 0; cs_v1 <= 0; cs_v2 <= 0; cs_j1 <= 0; cs_j2 <= 0;
            bcur <= 0; bias_wb <= 0; bp_st <= 0; bp_addr <= 0; bp_n <= 0; bp_cnt <= 0; bp_hit <= 0;
            K4 <= 0; K5 <= 0; K6 <= 0; foldq <= 0; splq <= 0; fsq <= 0; kcl <= 0; csq <= 0; crq <= 0; cs_v3 <= 0; cs_j3 <= 0; tl <= 12'd6; ld_dup <= 0; dq3 <= 0; dq4 <= 0; dq5 <= 0;
            has_bias <= 0;
            s_v <= 0; s_tri <= 0; K2 <= 0; K3 <= 0; ci <= 0; w_inj <= 0; inj_en <= 0; rneg <= 0;
            last_pending <= 0; n_last <= 0; r_last <= 0; linj <= 0; n0 <= 0; bsw <= 0; nst <= 0;
            drain_cnt <= 0; drain_active <= 0; drain_e <= 0; drain_n <= 0; drain_inj <= 0;
            dq0 <= 0; dq1 <= 0; dq2 <= 0; rq_tail <= 0;
            d1_v <= 0; d1_inj <= 0; d1_tag <= 0; d1_bias <= 0; d1_g <= 0;
            da_v <= 0; da_inj <= 0; da_tag <= 0; da_bias <= 0; da_g <= 0;
            db_v <= 0; db_inj <= 0; db_tag <= 0; db_bias <= 0; db_g <= 0;
            wt <= 0; wbeat <= 0; seg_base <= 0; wdst <= 0; wprev <= 0; wbeats_left <= 0; bl <= 0;
            wst <= W_IDLE; wgo <= 0; w_n0 <= 0; w_nbf <= 0; blk_t <= 0; cob <= 0; wob <= 0;
            pe <= 0; pl_cnt <= 0; pl_more <= 0; pl_tot_q <= 0;
            rq_iv_r <= 0; rq_itag_r <= 0; rq_bias_r <= 0;
            ws <= 0; nb <= 0; b_pending <= 0; wv <= 0; awaddr_r <= 0; awlen_r <= 0; awvalid_r <= 0;
            lt <= 0; lk <= 0;
        end else begin
            done <= 0;
            rd_start <= 0;
            ld_we <= 0;
            ld_dup <= 0;
            bias_we <= 0;
            nst <= 0;
            if (ext_we && state != S_LDA && !fw_go) begin
                ld_we <= 1; ld_col <= 0; ld_lane <= ext_lane; ld_addr <= ext_addr; ld_be <= 4'hF; ld_data <= ext_data;
            end
            // forwarding: the four bytes of one output column go to lanes 4g .. 4g + 3 (column mode)
            if (fw_go) begin
                ld_we <= 1; ld_col <= 1; ld_lane <= {ptag[4:0], 2'b00}; ld_addr <= fw_pos[10:2];
                ld_be <= 4'b0001 << fw_pos[1:0]; ld_data <= {obq[3], obq[2], obq[1], obq[0]};
            end
            b_pending <= b_pending + (aw_fire ? 16'd1 : 16'd0) - (bvalid ? 16'd1 : 16'd0);
            if (aw_fire) awvalid_r <= 0;
            da_v <= drain_active && !drain_inj && !(splq && !drain_e[4]);
            da_inj <= drain_active && drain_inj;
            da_tag <= {dcol[5:0], drain_e[4] && !fsq, drain_e[3:0]};
            da_bias <= dup ? (dj == 2'd0 ? dq3 : dj == 2'd1 ? dq4 : dq5) : (dj == 2'd0 ? dq0 : dj == 2'd1 ? dq1 : dq2);
            da_g <= drain_e[4:0];
            db_v <= da_v; db_inj <= da_inj; db_tag <= da_tag; db_bias <= da_bias; db_g <= da_g;
            d1_v <= db_v; d1_inj <= db_inj; d1_tag <= db_tag; d1_bias <= db_bias; d1_g <= db_g;
            rq_iv_r <= d1_v; rq_itag_r <= d1_tag; rq_bias_r <= d1_bias;
            bl_far <= bleft[31:4] != 28'd0;    // (the loads of bleft below set it from the new value)
            if (take_byte) begin bp <= bp + 1'b1; bleft <= bleft - 1'b1; end
            if (take_word && !take_bias) bleft <= bleft - 32'd4;
            if (take_w) begin bp <= bp + fn[1:0]; bleft <= bleft - {29'd0, fn}; end

            // ---- bias prefetch of the next run, once this run has taken all of its W ----
            if (bp_st == 2'd0 && fill_on && !bl_nz && rd_idle && !rd_start && nb_n != 0 && nb_addr != 0 &&
                (state == S_CMP || state == S_DRAIN)) begin
                rd_start <= 1; rd_addr <= nb_addr; rd_nwords <= {20'd0, nb_n}; rd_stride <= 0;
                bp_st <= 2'd1; bp_cnt <= 0; bp_addr <= nb_addr; bp_n <= nb_n;
            end
            if (take_bp) begin
                bias_we <= 1; bias_wb <= ~bcur; bias_wa <= bp_cnt[10:0]; bias_wd <= rd_q; bp_cnt <= bp_cnt + 1'b1;
            end
            if (bp_st == 2'd1 && bp_cnt == bp_n && rd_idle && !rd_start) bp_st <= 2'd2;

            // ---- weight slot filling ----
            s_v <= take_w; s_tri <= take_w && ft_done;
            if (take_w) begin
                if (ft_done) begin
                    fb <= ~fb; fcol <= fcol + (foldq ? 12'd6 : 12'd3); fj <= 0; fk <= 0;
                    ftrem <= rowsXK(N - fcol - (foldq ? 12'd6 : 12'd3));
                end else begin
                    ftrem <= ftrem - {11'd0, fn};
                    fk <= fk_nx;
                    if (fk_wrap) fj <= fj + 3'd1;
                end
            end
            // column term sequencer: starts when the column sums of a filled triple are complete
            cs_v1 <= 0;
            if (s_v && s_tri) begin cs_busy <= 1; cs_b <= s_fb; cs_col <= s_fcol; cs_i <= 0; end
            else if (cs_busy && cs_i != (foldq ? 3'd6 : 3'd3)) begin
                // (the bias / column sum reads and the multiplicand of slot cs_i: see bias_ra, cs_ma)
                cs_v1 <= 1; cs_j1 <= cs_i; cs_i <= cs_i + 1'b1;
            end
            cs_v2 <= cs_v1; cs_j2 <= cs_j1; cs_v3 <= cs_v2; cs_j3 <= cs_j2;
            if (crq ? (cs_v3 && cs_j3 == 3'd2) : (cs_v2 && cs_j2 == (foldq ? 3'd5 : 3'd2))) begin
                full[cs_b] <= 1'b1; cs_busy <= 0;
            end
            // ---- compute issue ----
            if (issue) begin
                if (pair_end) begin
                    ck <= 0; ckr <= rotq;
                    last_pending <= 1;
                    if (ci) begin ci <= 0; linj <= 1; end
                    else begin
                        linj <= 0;
                        ccol <= next_col; cb <= ~cb;
                        full[cb] <= 1'b0;
                        n_last <= ccol;
                        r_last <= c_rem >= 12'd3 ? 2'd3 : c_rem[1:0];
                        dq0 <= cv[{cb, 3'd0}]; dq1 <= cv[{cb, 3'd1}]; dq2 <= cv[{cb, 3'd2}];
                        dq3 <= cv[{cb, 3'd3}]; dq4 <= cv[{cb, 3'd4}]; dq5 <= cv[{cb, 3'd5}];
                    end
                end else begin ck <= ck + 1'b1; ckr <= ckr + 1'b1; end
            end

            // ---- drain ----
            if (snap) begin
                last_pending <= 0;
                // (csrc: T = 1, only the first token group of each row)
                drain_cnt <= linj ? 7'd32 : crq ? {5'd0, r_last} : {r_last, 5'd0}; drain_active <= 1; drain_e <= 0;
                drain_n <= n_last; drain_inj <= linj;
            end else if (drain_cnt != 0) begin
                drain_cnt <= drain_cnt - 1'b1; drain_e <= drain_e + (crq ? 7'd32 : 7'd1);
                if (drain_cnt == 7'd1) begin rq_tail <= 4'd15; drain_active <= 0; end
            end else if (rq_tail != 0) rq_tail <= rq_tail - 1'b1;

            case (state)
                S_IDLE: if (start) begin
                    cm <= cmode; tm <= tmode; pe <= post_en;
                    cob <= 0;
                    blk_t <= out_addr;
                    K2 <= {1'b0, K, 1'b0}; K3 <= {1'b0, K, 1'b0} + {2'd0, K};
                    K4 <= {K, 2'b00}; K5 <= {K, 2'b00} + {2'd0, K}; K6 <= {K, 2'b00} + {1'b0, K, 1'b0};
                    foldq <= fold; splq <= split; fsq <= fold || split;
                    kcl <= split ? 11'd1023 : K[10:0] - 1'b1;
                    tl <= (K >= 12'd1024 ? 12'd3 : 12'd6) + {10'd0, nm3_q};
                    inj_en <= w_off != 9'd0; w_inj <= w_off[7:0]; rneg <= w_off == 9'h080;
                    has_bias <= bias_addr != 0;
                    km <= keep_a; smq <= stream; plq <= post_lane;
                    fwl <= fwd_lim; fwb <= fwd_base; klq <= kload; rotq <= rot; fwnw <= fwd_nowr;
                    csq <= csum; crq <= csrc;
                    // a prefetched bias: this run uses that buffer and skips its bias load
                    // (runs without a bias keep a prefetched one for a later run)
                    bp_hit <= bias_addr != 0 && bp_st == 2'd2 && bp_addr == bias_addr && bp_n >= N && !nb_inval;
                    if (bias_addr != 0 && bp_st == 2'd2 && bp_addr == bias_addr && bp_n >= N && !nb_inval) bcur <= ~bcur;
                    if (bias_addr != 0) bp_st <= 2'd0;
                    state <= (post_en && !post_keep) ? S_PL0 : (keep_a || csrc) ? S_LDB0 : S_LDA0;
                end
                // ---------- post table and column classes ----------
                S_PL0: if (rd_idle) begin
                    rd_start <= 1; rd_addr <= {post_addr[31:2], 2'b00}; rd_nwords <= {20'd0, pl_total};
                    rd_stride <= 0; pl_cnt <= 0; pl_more <= 1'b1; pl_tot_q <= pl_total;
                    state <= S_PL;
                end
                S_PL: begin
                    if (take_pl) begin pl_cnt <= pl_cnt + 1'b1; pl_more <= pl_cnt + 12'd1 != pl_tot_q; end
                    if (!pl_more && rd_idle && !rd_start) state <= km ? S_LDB0 : S_LDA0;
                end
                // ---------- load A into the lanes ----------
                S_LDA0: if (rd_idle) begin
                    rd_start <= 1;
                    rd_addr <= {a_addr[31:2], 2'b00};
                    rd_nwords <= ({30'd0, a_addr[1:0]} + {12'd0, tkl} + 32'd3) >> 2;
                    rd_stride <= lda; rd_rw <= cm ? {6'd0, T[7:2]} : {2'd0, KL[11:2]};
                    bp <= a_addr[1:0];
                    bleft <= {12'd0, tkl}; bl_far <= tkl[19:4] != 16'd0;
                    word_mode <= a_addr[1:0] == 2'd0 && KL[1:0] == 2'd0;
                    lt <= 0; lk <= 0;
                    state <= S_LDA;
                end
                S_LDA: begin
                    if (take_lda_word && cm) begin
                        // word = A[lk][lt .. lt+3] -> lanes lt .. lt+3, position lk
                        ld_we <= 1; ld_col <= 1; ld_lane <= lt[6:0]; ld_addr <= lk[10:2];
                        ld_be <= 4'b0001 << lk[1:0]; ld_data <= rd_q;
                        if (lt + 8'd4 == T) begin lt <= 0; lk <= lk + 1'b1; end
                        else lt <= lt + 8'd4;
                    end else if (take_lda_word) begin
                        ld_we <= 1; ld_col <= 0; ld_lane <= {lt[6] | (splq & lk[10]), lt[5:0]};
                        ld_addr <= {lk[10] & ~splq, lk[9:2]}; ld_be <= 4'hF; ld_data <= rd_q;
                        ld_dup <= foldq;
                        if (lk + 12'd4 == KL) begin lk <= 0; lt <= lt + 1'b1; end
                        else lk <= lk + 12'd4;
                    end else if (take_lda_byte) begin
                        ld_col <= 0;
                        ld_we <= 1; ld_lane <= {lt[6] | (splq & lk[10]), lt[5:0]}; ld_addr <= {lk[10] & ~splq, lk[9:2]};
                        ld_be <= 4'b0001 << lk[1:0]; ld_data <= {4{cur_byte}}; ld_dup <= foldq;
                        if (lk + 12'd1 == KL) begin lk <= 0; lt <= lt + 1'b1; end
                        else lk <= lk + 12'd1;
                    end
                    if (!bl_nz && rd_idle && !rd_start) state <= S_LDB0;
                end
                // ---------- bias ----------
                S_LDB0: if (rd_idle) begin
                    // (timing, v86) has_bias: bias_addr != 0, registered at the start of the run (the
                    // configuration does not change between the start and this state: rd_addr below
                    // needs that as well)
                    if (has_bias && !bp_hit) begin
                        bias_wb <= bcur;
                        rd_start <= 1; rd_addr <= bias_addr; rd_nwords <= {20'd0, N}; rd_stride <= 0;
                        bias_cnt <= 0;
                        state <= S_LDB;
                    end else state <= S_W0;
                end
                S_LDB: begin
                    if (take_bias) begin
                        bias_we <= 1; bias_wa <= bias_cnt[10:0]; bias_wd <= rd_q; bias_cnt <= bias_cnt + 1'b1;
                    end
                    if (bias_cnt == N && rd_idle && !rd_start) state <= S_W0;
                end
                // ---------- stream W once ----------
                S_W0: if (rd_idle) begin
                    rd_start <= !crq;          // (csrc: no W, the fill takes zero bytes)
                    rd_addr <= {w_addr[31:2], 2'b00};
                    rd_nwords <= ({30'd0, w_addr[1:0]} + {8'd0, nk} + 32'd3) >> 2;
                    rd_stride <= ldw; rd_rw <= {2'd0, K[11:2]};
                    bp <= crq ? 2'd0 : w_addr[1:0];
                    bleft <= {8'd0, nk}; bl_far <= nk[23:4] != 20'd0;
                    full <= 0; fcol <= 0; fb <= 0; fj <= 0; fk <= 0; fill_on <= 1;
                    ftrem <= rowsXK(N);
                    ccol <= 0; cb <= 0; ck <= 0; ckr <= rotq; n0 <= 0; nst <= 1; ci <= inj_en; bsw <= 0;
                    state <= S_CMP;
                end
                S_CMP: begin
                    if (pair_end && !ci && next_col >= nend_q) begin
                        if (smq || next_col >= N) state <= S_DRAIN;
                        else bsw <= 1;
                    end
                    // block complete: hand it to the writer while the next block is computed
                    if (bsw && drained && !snap && !wbusy && !wgo) begin
                        wgo <= 1; w_n0 <= n0; w_nbf <= nbf_q[5:0]; wob <= cob;
                        cob <= ~cob; n0 <= nend_q; nst <= 1; bsw <= 0;
                    end
                end
                // block complete in the output buffer: hand it to the writer, go on computing
                S_DRAIN: if (smq) begin
                    if (drained && !snap) state <= S_END;
                end else if (drained && !snap && !wbusy && !wgo) begin
                    wgo <= 1; w_n0 <= n0; w_nbf <= nbf_q[5:0]; wob <= cob;
                    cob <= ~cob;
                    if (nlast_q) state <= S_END;
                    else begin n0 <= nend_q; nst <= 1; state <= S_CMP; end
                end
                // (and a bias prefetch completed: its words must not stay in the read FIFO)
                // (v67: and the stream packer's input stage is empty)
                S_END: if (rd_idle && !rd_start && bp_st != 2'd1 && !wbusy && !wgo && !so_flush && !(smq && (so_tq || pv))) begin fill_on <= 0; state <= S_FIN; end
                S_FIN: if (b_pending == 0 && !awvalid_r && !bvalid) begin done <= 1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase

            // ---------- writer: one segment per token (normal) or per column (tmode) ----------
            case (wst)
                // a block that went entirely into the lanes (only the next GEMM reads it) is not
                // written to memory when fwd_nowr is set
                W_IDLE: if (wgo && fwnw && !tm && w_n0 + {6'd0, w_nbf} <= fwl) wgo <= 0;
                else if (wgo) begin
                    wgo <= 0;
                    nb <= tm ? T : {2'd0, w_nbf};
                    wt <= 0;
                    seg_base <= tm ? blk_t : out_addr + {20'd0, w_n0};
                    // next tmode block starts 60 rows of ostride further
                    blk_t <= blk_t + {ostride[25:0], 6'd0} - {ostride[29:0], 2'd0};
                    wst <= W_SEG;
                end
                W_SEG: begin
                    wdst <= {seg_base[31:2], 2'b00};
                    ws <= seg_base[1:0];
                    wbeats_left <= ({6'd0, seg_base[1:0]} + nb + 8'd3) >> 2;
                    wbeat <= 0; wprev <= 0; bl <= 0;
                    wst <= W_WR;
                end
                W_WR: begin
                    if (w_fire) begin
                        wprev <= wcur; wbeat <= wbeat + 1'b1; bl <= bl - 1'b1;
                        if (bl == 6'd1) wv <= 0;
                    end
                    if (!awvalid_r && !wv && bl == 0) begin
                        if (wbeats_left != 0) begin
                            awaddr_r <= wdst; awlen_r <= {2'd0, wburst} - 8'd1; awvalid_r <= 1;
                            wv <= 1; bl <= wburst;
                            wbeats_left <= wbeats_left - wburst;
                            wdst <= wdst + {24'd0, wburst, 2'b00};
                        end else if (tm ? ({1'b0, wt} + 8'd1 < {2'b0, w_nbf}) : ({1'b0, wt} + 8'd1 < T)) begin
                            wt <= wt + 1'b1;
                            seg_base <= seg_base + ostride;
                            wst <= W_SEG;
                        end else wst <= W_IDLE;
                    end
                end
                default: wst <= W_IDLE;
            endcase
        end
    end
endmodule
