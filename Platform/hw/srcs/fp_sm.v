`timescale 1ns / 1ps
// int8 softmax over rows (funct3 = 6), bit-exact with TFLM reference_ops::Softmax<int8, int8>.
// The CPU provides two 256-entry tables indexed by d = row_max - x:
//   E[d] = exp_on_negative_values(rescaled -d) (raw Q0.31, or -1 when -d < diff_min)
//   R[d] = Rescale<12>(E[d])                    (Q12 accumulator raw, 0 when unused)
// Per row: max, sum of R, GetReciprocal (gemmlowp Newton-Raphson, sequential), then
//   out = clamp(RoundingDivideByPOT(SRDHM(scale, E[d]), nbits + 23) - 128)   (-128 if E[d] < 0)
// Input and output are contiguous [rows][depth]; base addresses word aligned,
// rows * depth % 4 == 0, depth <= 1020.
// Four row buffers and four stages working on consecutive rows: load + max (up to 4 bytes per
// cycle) of row r + 3, sum of R (4 elements per cycle) of row r + 2, reciprocal of row r + 1,
// outputs (2 elements per cycle) of row r. A row buffer keeps the input stream words that hold
// the row (block RAM, 256 words); the word where one row ends and the next begins is stored in
// both buffers.
module fp_sm (
    input clk, input rst_n,
    input start,
    input [31:0] in_addr, input [31:0] out_addr, input [31:0] lut_addr,
    input [11:0] rows, input [11:0] depth,
    // stream mode: the input words come from s_in (GEMM output stream) instead of AXI reads; only
    // the tables are read. rows * depth need not be a multiple of 4 (the last word is padded).
    input stream, input s_in_valid, input [31:0] s_in_data,
    input keep_tab,                   // the tables of the previous run are still loaded: no table read
    input nowrite,                    // results only into the lanes: no output writes
    // lanes: output row r also goes to GEMM lane r (r < 128) from word lbase on, the last word
    // padded with lpad (registered lane write port)
    input lanes, input [8:0] lbase, input [7:0] lpad,
    output reg lw_we, output reg [6:0] lw_lane, output reg [8:0] lw_addr, output reg [31:0] lw_data,
    output [8:0] s_room,              // free input FIFO words
    output s_low,                     // (timing, v95) s_room < 120, from a register
    output lut_done,                  // tables loaded: the AXI read channel is no longer needed
    output reg done,
    output reg [31:0] araddr, output reg [7:0] arlen, output reg arvalid, input arready,
    input [31:0] rdata, input rvalid, output rready,
    output reg [31:0] awaddr, output reg [7:0] awlen, output reg awvalid, input awready,
    output [31:0] wdata, output wlast, output wvalid, input wready,
    input bvalid
);
    // state: the load stage (S_HAND: hand the loaded row to the sum stage)
    localparam S_IDLE = 4'd0, S_LUT = 4'd1, S_LOAD = 4'd2, S_HAND = 4'd6, S_FIN = 4'd8;
    reg [3:0] state;

    // ---------------- read side ----------------
    // phase 0: tables (512 words), phase 1: input stream
    reg rd_phase;
    reg [31:0] rd_addr;
    reg [19:0] rd_left;
    reg [8:0] cred;                   // FIFO words + requested
    reg [9:0] lut_wi;                 // table write index
    assign rready = 1'b1;
    wire r_fire = rvalid;
    wire [10:0] rd_page = 11'd1024 - {1'b0, rd_addr[11:2]};
    wire [19:0] rd_room = rd_page < 11'd32 ? {9'd0, rd_page} : 20'd32;
    wire [19:0] rd_beats_c = rd_left < rd_room ? rd_left : rd_room;
    // the burst length is taken from a register: rk_b belongs to (rk_a, rk_l), a request only goes
    // when these are the current address / count (a cycle after they changed; arvalid is still
    // high then when the change came from a request)
    reg [9:0] rk_a;
    reg [19:0] rk_l;
    reg [5:0] rk_b;
    reg rk_last;                      // the burst is the last one of the run
    // (timing, v102) 256 - rk_b as a register of its own (the credit limit of the burst): the adder
    // cred + rk_b and the compare with 256 were in front of ar_go (-0.082 ns in the 130 MHz build of
    // v100); now cred <= rk_lim. rd_beats_c[5:0] is rd_left[5:0] (rd_left < rd_room <= 32) or
    // rd_room[5:0]. (initial value: the one that belongs to rk_b = 0)
    reg [8:0] rk_lim = 9'd256;
    always @(posedge clk) begin
        rk_a <= rd_addr[11:2]; rk_l <= rd_left; rk_b <= rd_beats_c[5:0]; rk_last <= rd_left == rd_beats_c;
        rk_lim <= rd_left < rd_room ? 9'd256 - {3'd0, rd_left[5:0]} : 9'd256 - {3'd0, rd_room[5:0]};
    end
`ifdef VERILATOR
    always @(posedge clk) if (rst_n && rk_lim !== 9'd256 - {3'd0, rk_b}) begin
        $display("SHADOW MISMATCH sm credit limit: %d beats %d", rk_lim, rk_b);
        $stop;
    end
`endif
    wire rk_ok = rk_a == rd_addr[11:2] && rk_l == rd_left;
    wire [19:0] rd_beats = {14'd0, rk_b};
    wire ar_go = !arvalid && rd_left != 0 && rk_ok &&
                 (rd_phase == 1'b0 ? 1'b1 : cred <= rk_lim)
                 && state != S_IDLE && state != S_FIN;
    reg [9:0] lut_left;               // table words still to receive
    wire to_lut = lut_left != 0;
    wire we_e = r_fire && to_lut && !lut_wi[8];
    wire we_r = r_fire && to_lut && lut_wi[8];

    (* ram_style = "block" *) reg [31:0] tE [0:255];
    always @(posedge clk) if (we_e) tE[lut_wi[7:0]] <= rdata;

    // input FIFO
    reg [31:0] f [0:255];
    reg [7:0] f_wp;
    reg [7:0] f_rp;                   // (v101) only the simulation checks read it: the RAM is read at f_rp2
    // (timing, v101) the address of the lookahead read: f_rp + 2 in every cycle (also before the
    // first reset: the initial value). It is the address of all 44 LUT RAMs of the FIFO (139 loads):
    // replicated by synthesis
    (* max_fanout = 48 *) reg [7:0] f_rp2 = 8'd2;
    reg [8:0] f_n;
    reg st_q;                         // stream mode of this run
    reg nw_q;                         // no output writes in this run
    wire f_we = st_q ? s_in_valid : (r_fire && !to_lut);
    wire [31:0] f_wd = st_q ? s_in_data : rdata;
    always @(posedge clk) if (f_we) f[f_wp] <= f_wd;
    assign s_room = 9'd256 - f_n;
    // (timing, v95) "fewer than 120 free words" (s_room < 120, that is f_n > 136) as a register. It
    // is written wherever f_n is written, with the compare of the value f_n takes in the next cycle
    // (f_n + f_we - pop). This is the only bit of s_room the GEMM engine uses (the back-pressure of
    // its output stream): f_n -> 256 - f_n -> compare -> the issue of the engine -> the clock
    // enables of 200 registers was the worst path of the 110 MHz build of v92.
    reg s_low_q;
    assign s_low = s_low_q;
`ifdef VERILATOR
    always @(posedge clk) if (rst_n && s_low_q !== (s_room < 9'd120)) begin
        $display("SHADOW MISMATCH sm room low: %b f_n %d room %d", s_low_q, f_n, s_room);
        $stop;
    end
`endif
    assign lut_done = state != S_IDLE && state != S_LUT;
    // (timing, v101) the head word comes from a register (fh0); fh1 holds the word behind it and the
    // RAM is read two words ahead. Before: f_rp -> RAM -> word mux -> byte compares -> win -> wsel ->
    // m03 -> mq in one cycle (the worst path of the 125 MHz builds of v99: -0.090 / +0.033 ns).
    reg [31:0] fh0, fh1;
    wire [31:0] f_q2 = f[f_rp2];
    wire [31:0] f_q = fh0;
    reg [1:0] bp;                     // byte position in the FIFO head word

    // ---------------- front end: load ----------------
    reg [11:0] lc;                    // element index in the row being loaded
    reg [8:0] li;                     // word index in the row buffer
    reg [11:0] r;                     // row index (front end)
    reg [1:0] lb;                     // row buffer being filled
    reg [1:0] lo;                     // byte offset of element 0 in word 0 (row being loaded)
    reg [8:0] lnw;                    // words of the row (after load)
    reg signed [7:0] mx;
    // (timing) depth - lc, the elements of the row still to load, is kept as a register of its own:
    // it follows depth while the engine is idle (lc is 0 there and depth only changes there) and is
    // counted down with lc, so the subtraction is no longer in front of ln / pop / the FIFO counters.
    // Same value as depth - lc in every cycle of a run.
    reg [11:0] lrem;
    // (timing, v102) lrem < 8 is a register (lr_s), written with every write of lrem: the 12-bit
    // compares of lrem with the byte count (two carry chains in front of ln, the row end and the
    // state: -0.101 ns in the 130 MHz build of v100) become 3-bit compares. With l_avail <= 4:
    //   lrem < l_avail  <=>  lr_s && lrem[2:0] < l_avail
    //   ln == lrem      <=>  lrem <= l_avail  <=>  lr_s && lrem[2:0] <= l_avail   (the row end)
    reg lr_s = 1'b1;                  // (initial value: the one that belongs to lrem = 0)
    wire [2:0] l_avail = 3'd4 - {1'b0, bp};
    wire ln1 = lr_s && lrem[2:0] < l_avail;
    wire [2:0] ln = ln1 ? lrem[2:0] : l_avail;   // bytes taken this cycle
    wire l_last = lr_s && lrem[2:0] <= l_avail;
    wire take = state == S_LOAD && f_n != 0;
    wire pop = take && ({1'b0, bp} + ln == 3'd4);
    // (timing, v97) the next value of f_n for both values of pop, from f_n and f_we; pop (bp -> the
    // 12-bit compare of ln -> the byte count) only selects. It used to run through the carry chain
    // of f_n + f_we - pop (10 logic levels, +0.03 ns in the 125 MHz build of v96).
    wire [8:0] f_n_p0 = f_we ? f_n + 9'd1 : f_n;          // no pop
    wire [8:0] f_n_p1 = f_we ? f_n : f_n - 9'd1;          // pop
    wire [8:0] f_n_d = pop ? f_n_p1 : f_n_p0;
    // (v101) head word registers. The FIFO never holds more than 255 words when it is written, so
    // the word being written goes to address f_rp + f_n: it is the head after this cycle when
    // f_n is 0 (no pop) or 1 (pop), and the word behind the head when f_n is 1 (no pop) or 2 (pop).
    always @(posedge clk) begin
        if (pop) begin
            fh0 <= (f_we && f_n == 9'd1) ? f_wd : fh1;
            fh1 <= (f_we && f_n == 9'd2) ? f_wd : f_q2;
        end else begin
            if (f_we && f_n == 9'd0) fh0 <= f_wd;
            if (f_we && f_n == 9'd1) fh1 <= f_wd;
        end
    end
`ifdef VERILATOR
    // simulation only, every cycle: the registers against the RAM, the lookahead address against f_rp
    always @(posedge clk) if (rst_n && ((f_n != 9'd0 && fh0 !== f[f_rp]) ||
                                        (f_n > 9'd1 && fh1 !== f[f_rp + 8'd1]) ||
                                        f_rp2 !== f_rp + 8'd2)) begin
        $display("SHADOW MISMATCH sm head word: n %d rp %d rp2 %d fh0 %h fh1 %h ram %h %h",
                 f_n, f_rp, f_rp2, fh0, fh1, f[f_rp], f[f_rp + 8'd1]);
        $stop;
    end
`endif
`ifdef VERILATOR
    // simulation only, every cycle: against the expression it replaces
    wire [8:0] f_n_ref = f_n + (f_we ? 9'd1 : 9'd0) - (pop ? 9'd1 : 9'd0);
    always @(posedge clk) if (rst_n && f_n_d !== f_n_ref) begin
        $display("SHADOW MISMATCH sm fifo count: %d f_n %d we %b pop %b", f_n_d, f_n, f_we, pop);
        $stop;
    end
`endif
    // max of the bytes taken: bytes bp .. bp + ln - 1 of the head word (ln <= 4 - bp, so the range does
    // not wrap; byte bp always counts).  (timing) the word's bytes are compared in place, all six pairs
    // in parallel, and the first maximum of the valid range is selected: no rotation by bp and no
    // second comparator behind the first one
    wire signed [7:0] fb [0:3];
    wire [3:0] lv;                    // lv[g]: byte bp + g is taken
    wire [3:0] fv;                    // fv[j]: byte j of the word is taken
    genvar gi;
    generate for (gi = 0; gi < 4; gi = gi + 1) begin : lx_g
        assign fb[gi] = f_q[8 * gi +: 8];
        assign lv[gi] = gi < ln;
    end endgenerate
    assign fv[0] = bp == 2'd0;
    assign fv[1] = bp == 2'd1 || (bp == 2'd0 && lv[1]);
    assign fv[2] = bp == 2'd2 || (bp == 2'd1 && lv[1]) || (bp == 2'd0 && lv[2]);
    assign fv[3] = bp == 2'd3 || (bp == 2'd2 && lv[1]) || (bp == 2'd1 && lv[2]) || (bp == 2'd0 && lv[3]);
    wire g01 = fb[1] > fb[0], g02 = fb[2] > fb[0], g03 = fb[3] > fb[0];
    wire g12 = fb[2] > fb[1], g13 = fb[3] > fb[1], g23 = fb[3] > fb[2];
    // byte j wins if it is taken, greater than every taken byte before it and not less than every
    // taken byte after it (exactly one winner: the first maximum)
    wire win1 = fv[1] && (!fv[0] || g01) && (!fv[2] || !g12) && (!fv[3] || !g13);
    wire win2 = fv[2] && (!fv[0] || g02) && (!fv[1] || g12) && (!fv[3] || !g23);
    wire win3 = fv[3] && (!fv[0] || g03) && (!fv[1] || g13) && (!fv[2] || g23);
    wire [1:0] wsel = {win2 || win3, win1 || win3};
    wire signed [7:0] m03 = fb[wsel];
    // (timing) the bytes' maximum is registered (mq) and folded into mx one cycle later; the hand-off
    // to the sum stage takes max(mx, mq) so a row's last word still counts
    reg signed [7:0] mq;
    reg mq_v;
    wire signed [7:0] mx_n = mq > mx ? mq : mx;
    wire signed [7:0] mx_h = mq_v ? mx_n : mx;          // row maximum including the pending word

    // ---------------- row buffers (block RAM, one copy per reader) ----------------
    reg [8:0] sw;                     // sum stage word address
    reg s_busy, s_run;                // sum stage holds a row / issues its words
    reg [1:0] s_buf, s_lo;
    reg [8:0] s_lnw;
    reg signed [7:0] s_mx;
    reg r_busy, r_wait;               // reciprocal stage holds a row / has its result
    reg [1:0] r_buf, r_lo;
    reg signed [7:0] r_mx;
    reg [31:0] r_sum;
    reg [11:0] oc;                    // back end element index
    reg [1:0] ob;                     // row buffer being emitted
    reg [1:0] o_lo;                   // byte offset of the emitted row
    wire [12:0] o_pos = {1'b0, oc} + {11'd0, o_lo};   // byte position in the buffer
    (* ram_style = "block" *) reg [31:0] rb_s [0:1023];
    (* ram_style = "block" *) reg [31:0] rb_o0 [0:1023];
    (* ram_style = "block" *) reg [31:0] rb_o1 [0:1023];
    reg [31:0] s_w, o_w0, o_w1;
    wire [7:0] o_wa = o_pos[9:2];
    always @(posedge clk) begin
        if (take) rb_s[{lb, li[7:0]}] <= f_q;
        s_w <= rb_s[{s_buf, sw[7:0]}];
    end
    // the back end takes two elements per cycle: words wa and wa + 1 (one copy each)
    always @(posedge clk) begin
        if (take) rb_o0[{lb, li[7:0]}] <= f_q;
        o_w0 <= rb_o0[{ob, o_wa}];
    end
    always @(posedge clk) begin
        if (take) rb_o1[{lb, li[7:0]}] <= f_q;
        o_w1 <= rb_o1[{ob, o_wa + 8'd1}];
    end

    // ---------------- front end: sum of R[max - x], 4 per cycle ----------------
    reg [31:0] sum;
    reg s0_v, s1_v, s2_v, s3_v;
    reg [3:0] s0_m, s1_m, s2_m;
    reg [7:0] s1_d [0:3];
    reg [31:0] s2_r [0:3];
    reg [31:0] s3_s;
    wire [12:0] s_p0 = {2'b0, sw, 2'b00};          // byte position of byte 0 of word sw
    // R table: one simple dual-port block RAM per lookup (write port loads the table)
    genvar gr;
    generate for (gr = 0; gr < 4; gr = gr + 1) begin : rt_g
        (* ram_style = "block" *) reg [31:0] tR [0:255];
        always @(posedge clk) begin
            if (we_r) tR[lut_wi[7:0]] <= rdata;
            s2_r[gr] <= tR[s1_d[gr]];
        end
    end endgenerate
    wire s_issue = s_run;
    integer q1, q2;
    always @(posedge clk) begin
        for (q1 = 0; q1 < 4; q1 = q1 + 1) s1_d[q1] <= s_mx - $signed(s_w[8 * q1 +: 8]);
    end

    // ---------------- reciprocal (sequential) ----------------
    // x = 48/17 + hd * (-32/17); 3 x { t = hd*x; om = 1 - t; x = x + satshl2(x*om) }; scale = satshl1(x)
    reg [3:0] rs;
    reg signed [31:0] r_a, r_b;
    reg signed [63:0] r_p;
    reg signed [31:0] hd, xx;
    reg [1:0] it;
    reg [31:0] scale;
    reg [5:0] eshift;
    wire signed [63:0] r_pn = r_p + 64'sd1073741824;
    wire signed [31:0] r_h = r_pn[62:31];
    function signed [31:0] satshl(input signed [31:0] v, input [1:0] e);
        reg signed [31:0] thr;
        begin
            thr = (32'sd1 <<< (31 - e)) - 32'sd1;
            if (v > thr) satshl = 32'sh7FFFFFFF;
            else if (v < -thr) satshl = 32'sh80000000;
            else satshl = v <<< e;
        end
    endfunction
    // count leading zeros: scan upwards, the highest set bit is assigned last (no early-exit flag,
    // which simulators and synthesis did not treat alike)
    function [5:0] clz32(input [31:0] v);
        integer i;
        begin
            clz32 = 6'd32;
            for (i = 0; i < 32; i = i + 1)
                if (v[i]) clz32 = 6'd31 - i[5:0];
        end
    endfunction
    reg [5:0] hp1q;
    reg [31:0] ssm1q;
    reg signed [31:0] r_hq;
    wire [5:0] hp1 = clz32(r_sum);
    // RoundingHalfSum(x, INT32_MAX), x = ssm1q:
    //   s = x + (2^31 - 1);  s' = s + (s >= 0 ? 1 : -1);  result = s' / 2 (toward zero).
    // (Final Project, timing, v67) in closed form (was three 64-bit adds in a row):
    //   x > -2^31: s >= 0, s' = x + 2^31 in [1, 2^32 - 1], so the result is (x + 2^31) >> 1, and
    //              x + 2^31 is x with bit 31 inverted;
    //   x = -2^31: s = -1, s' = -2, result -1.
    // (checked against the original expression for all 2^32 values, see the report)
    wire signed [31:0] hd0 = (ssm1q == 32'h80000000) ? 32'hFFFFFFFF : {1'b0, ~ssm1q[31], ssm1q[30:1]};
    always @(posedge clk) begin r_p <= r_a * r_b; r_hq <= r_h; end

    // ---------------- back end: outputs ----------------
    reg o_busy, o_run;
    reg signed [7:0] o_mx;
    reg [31:0] o_scale;
    reg [5:0] o_eshift;
    reg p0_v, pa_v, pb_v;
    reg p0_v2, pa_v2, pb_v2;          // second element of the triple valid
    reg p0_v3, pa_v3, pb_v3;          // third element valid
    reg pc_v, pc_v2, pc_v3;           // stage pc (the table outputs registered once more)
    reg [1:0] p0_b;                   // byte of the first element in the word read last cycle
    reg [7:0] pa_d, pa_d2, pa_d3;
    reg [31:0] tEq, tEq2, tEq3;
    (* ram_style = "block" *) reg [31:0] tE3 [0:255];   // third copy for the third element
    always @(posedge clk) begin
        if (we_e) tE3[lut_wi[7:0]] <= rdata;
        tEq3 <= tE3[pa_d3];
    end
    (* ram_style = "block" *) reg [31:0] tE2 [0:255];   // second copy for the second element
    always @(posedge clk) tEq <= tE[pa_d];
    always @(posedge clk) begin
        if (we_e) tE2[lut_wi[7:0]] <= rdata;
        tEq2 <= tE2[pa_d2];
    end
    // (Final Project, timing, v67) stage pc: the table outputs are registered once more before
    // the multipliers (block RAM output register): RAM clock-to-out + the 32 x 32 multiplier
    // cascade was one path. Everything that travels with the elements gets the same stage.
    reg [31:0] tEr, tEr2, tEr3;
    always @(posedge clk) begin tEr <= tEq; tEr2 <= tEq2; tEr3 <= tEq3; end
    wire [63:0] o_w2 = {o_w1, o_w0};
    wire [7:0] o_x = o_w2[8 * p0_b +: 8];
    wire [2:0] p0_b1 = {1'b0, p0_b} + 3'd1;
    wire [7:0] o_x2 = o_w2[8 * p0_b1 +: 8];
    wire [2:0] p0_b2 = {1'b0, p0_b} + 3'd2;
    wire [7:0] o_x3 = o_w2[8 * p0_b2 +: 8];

    reg [63:0] pkb;                   // byte packer (up to 6 bytes)
    reg [2:0] pkc;
    reg [31:0] of [0:63];
    reg [5:0] of_wp, of_rp;
    reg [6:0] of_n;
    reg [31:0] w_addr;
    reg [19:0] w_left;
    reg [6:0] w_bl;
    reg [15:0] b_pend;
    wire [10:0] w_page = 11'd1024 - {1'b0, w_addr[11:2]};
    wire [19:0] w_room = w_page < 11'd64 ? {9'd0, w_page} : 20'd64;
    wire [19:0] w_beats = w_left < w_room ? w_left : w_room;
    // (Final Project, timing, v67) w_addr -> page room -> beats -> next w_addr was one path.
    // The burst length is registered (w_bq); w_bok = it was computed from the current w_addr /
    // w_left (0 for the one cycle after they change: at a burst issue and at start). A burst is
    // issued from w_bq only; after an issue the AW channel and the beats keep the writer busy
    // for longer than that cycle, so only the first burst of a run can start one cycle later.
    reg [19:0] w_bq;
    reg w_bok;
    assign wvalid = w_bl != 0 && of_n != 0;
    assign wdata = of[of_rp];
    assign wlast = w_bl == 7'd1;
    wire w_fire = wvalid && wready;
    wire aw_fire = awvalid && awready;

    // E -> SRDHM -> rounding divide -> clamp, three elements
    reg o2_v, o3_v, o4_v, o2_v2, o3_v2, o4_v2, o2_v3, o3_v3, o4_v3;
    reg signed [63:0] o2_p, o2_p2, o2_p3;
    reg o2_bad, o3_bad, o4_bad, o2_bad2, o3_bad2, o4_bad2, o2_bad3, o3_bad3, o4_bad3;
    reg signed [31:0] o3_q, o4_div, o3_q2, o4_div2, o3_q3, o4_div3;
    wire signed [31:0] o_ex = tEr, o_ex2 = tEr2, o_ex3 = tEr3;
    // per-row parameters travel with the elements, so the next row can be issued while the
    // previous one is still in the pipeline
    reg signed [7:0] mx_p0;
    reg [31:0] sc_p0, sc_pa, sc_pb, sc_pc;
    reg [5:0] es_p0, es_pa, es_pb, es_pc, es_o2, es_o3;
    always @(posedge clk) begin
        mx_p0 <= o_mx; sc_p0 <= o_scale; es_p0 <= o_eshift;
        sc_pa <= sc_p0; es_pa <= es_p0;
        sc_pb <= sc_pa; es_pb <= es_pa;
        sc_pc <= sc_pb; es_pc <= es_pb;
        es_o2 <= es_pc; es_o3 <= es_o2;
    end
    // RoundingDivideByPOT as one 33-bit add and a shift (timing; the identity used in fp_requant):
    //   e = 0: x;  1 <= e <= 31: (x + add) >>> e, add = 2^(e-1) (x >= 0) or 2^(e-1) - 1 (x < 0);
    //   e >= 32 (not reached by rows of < 512 elements): 1 (x >= 0) or -1 (x < 0), as the
    //   mask / threshold form gave. The two rounding terms are registered a cycle early.
    wire [5:0] es_o2m1 = es_o2 - 6'd1;
    reg [31:0] oaddp, oaddn;
    always @(posedge clk) begin
        oaddp <= es_o2 == 6'd0 ? 32'd0 : 32'd1 << es_o2m1[4:0];
        oaddn <= es_o2 == 6'd0 ? 32'd0 : ~(32'hFFFFFFFF << es_o2m1[4:0]);
    end
    function signed [31:0] hi31(input signed [63:0] p);
        reg signed [63:0] pn;
        begin pn = p + 64'sd1073741824; hi31 = pn[62:31]; end
    endfunction
    function signed [31:0] rdivf(input signed [31:0] x, input [31:0] addp, input [31:0] addn, input [5:0] e);
        reg signed [32:0] s, d;
        begin
            s = $signed({x[31], x}) + $signed({1'b0, x[31] ? addn : addp});
            d = s >>> e[4:0];
            rdivf = e[5] ? (x[31] ? -32'sd1 : 32'sd1) : d[31:0];
        end
    endfunction
    function [7:0] clampb(input signed [31:0] d, input bad);
        reg signed [31:0] v;
        begin
            v = d - 32'sd128;
            clampb = bad ? 8'h80 : (v > 127 ? 8'h7F : (v < -128 ? 8'h80 : v[7:0]));
        end
    endfunction
    // (timing) the clamped bytes are registered (stage o5) before the packer and the lane writer:
    // offset + clamp + packer shift + FIFO write was one path
    reg o5_v, o5_v2, o5_v3;
    reg [7:0] o5_b, o5_b2, o5_b3;
    wire [7:0] o_byte4 = o5_b;
    wire [7:0] o_byte4b = o5_b2;
    wire [7:0] o_byte4c = o5_b3;
    wire o_emit = o5_v;
    wire o_issue = o_run && of_n < 7'd48;
    wire o_pipe = p0_v || pa_v || pb_v || pc_v || o2_v || o3_v || o4_v || o5_v;
    // packer: append one to three bytes, emit a word when four are there
    wire [2:0] o_n = o5_v3 ? 3'd3 : o5_v2 ? 3'd2 : 3'd1;
    wire [63:0] pk_in = o5_v3 ? {40'd0, o_byte4c, o_byte4b, o_byte4} :
                        o5_v2 ? {48'd0, o_byte4b, o_byte4} : {56'd0, o_byte4};
    wire [63:0] pk_cat = pkb | (pk_in << {pkc, 3'b000});
    wire [3:0] pk_cnt = {1'b0, pkc} + {1'b0, o_n};
    wire pk_push = o_emit && pk_cnt >= 4'd4;

    // the last (partial) output word once every row is out (rows * depth % 4 != 0, stream mode)
    wire pk_flush = state == S_FIN && !s_busy && !r_busy && !o_busy && !o_pipe && !o_run && pkc != 3'd0;
    always @(posedge clk) if (pk_push) of[of_wp] <= pk_cat[31:0]; else if (pk_flush) of[of_wp] <= pkb[31:0];

    // ---- output rows into the GEMM lanes: up to three bytes per cycle; a row end that also
    // completes a word leaves a second (padded) word, written the next cycle ----
    reg lq;
    reg [8:0] lbq;
    reg [7:0] lpq;
    reg [11:0] lrow, lcol;
    reg [31:0] lpk;
    reg [1:0] lpn;
    reg [8:0] lwi;
    reg pd_v;
    reg [6:0] pd_lane;
    reg [8:0] pd_addr;
    reg [31:0] pd_data;
    wire [2:0] l_n = o_n;
    wire [3:0] l_cnt = {2'b0, lpn} + {1'b0, l_n};
    // (timing, v91) was lcol + {9'd0, l_n} == depth: an adder and a 12-bit compare behind the
    // "three bytes" flag of the output stage, in front of the enables of the lane write registers.
    // The columns left in the row (depth - lcol) are kept as a register, together with the three
    // flags "one / two / three left"; the end of the row is then one LUT behind registers:
    //   lcol + l_n == depth  <=>  depth - lcol == l_n,  l_n = o5_v3 ? 3 : o5_v2 ? 2 : 1
    // The registers are written where lcol is written (depth is a configuration register, it does
    // not change during a run: lrem below relies on the same).
    reg [11:0] lrem2;                 // depth - lcol
    reg le1, le2, le3;                // lrem2 == 1 / 2 / 3
    wire le4 = lrem2 == 12'd4;
    wire le5 = lrem2 == 12'd5;
    wire le6 = lrem2 == 12'd6;
    wire l_end = o5_v3 ? le3 : o5_v2 ? le2 : le1;
`ifdef VERILATOR
    always @(posedge clk) if (rst_n && o_emit && lq && !(start && state == S_IDLE) &&
                              (l_end !== (lcol + {9'd0, l_n} == depth) || lrem2 !== depth - lcol ||
                               le1 !== (lrem2 == 12'd1) || le2 !== (lrem2 == 12'd2) || le3 !== (lrem2 == 12'd3))) begin
        $display("SHADOW MISMATCH sm row end: l_end %b lcol %d l_n %d depth %d lrem2 %d le %b%b%b", l_end, lcol, l_n, depth,
                 lrem2, le1, le2, le3);
        $stop;
    end
`endif
    reg [63:0] l_cat;                 // {next word, current word} with the new bytes in place
    integer lb_i;
    always @(*) begin
        for (lb_i = 0; lb_i < 8; lb_i = lb_i + 1)
            l_cat[8 * lb_i +: 8] = (lb_i == lpn) ? o_byte4 :
                                   (o5_v2 && lb_i == lpn + 1) ? o_byte4b :
                                   (o5_v3 && lb_i == lpn + 2) ? o_byte4c :
                                   (lb_i < 4 ? lpk[8 * lb_i +: 8] : lpq);
    end
    wire [31:0] l_new = l_cat[31:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lq <= 0; lbq <= 0; lpq <= 0; lrow <= 0; lcol <= 0; lpk <= 0; lpn <= 0; lwi <= 0;
            lrem2 <= 0; le1 <= 0; le2 <= 0; le3 <= 0;
            lw_we <= 0; lw_lane <= 0; lw_addr <= 0; lw_data <= 0;
            pd_v <= 0; pd_lane <= 0; pd_addr <= 0; pd_data <= 0;
        end else begin
            lw_we <= 0;
            pd_v <= 0;
            if (pd_v) begin lw_we <= 1; lw_lane <= pd_lane; lw_addr <= pd_addr; lw_data <= pd_data; end
            if (start && state == S_IDLE) begin
                lq <= lanes; lbq <= lbase; lpq <= lpad; lrow <= 0; lcol <= 0; lpn <= 0; lwi <= 0;
                lpk <= {4{lpad}};
                lrem2 <= depth; le1 <= depth == 12'd1; le2 <= depth == 12'd2; le3 <= depth == 12'd3;
            end else if (o_emit && lq) begin
                if (l_cnt >= 4'd4 || l_end) begin
                    lw_we <= lrow < 12'd128; lw_lane <= lrow[6:0]; lw_addr <= lbq + lwi; lw_data <= l_new;
                    if (l_end) begin
                        // the rest of the row (if any) is the padded next word
                        pd_v <= l_cnt > 4'd4 && lrow < 12'd128; pd_lane <= lrow[6:0];
                        pd_addr <= lbq + lwi + 1'b1; pd_data <= l_cat[63:32];
                        lpk <= {4{lpq}}; lpn <= 0;
                    end else begin
                        lpk <= l_cat[63:32]; lpn <= l_cnt[1:0];
                    end
                    lwi <= lwi + 1'b1;
                end else begin
                    lpk <= l_new; lpn <= l_cnt[1:0];
                end
                if (l_end) begin
                    lcol <= 0; lrow <= lrow + 1'b1; lwi <= 0;
                    lrem2 <= depth; le1 <= depth == 12'd1; le2 <= depth == 12'd2; le3 <= depth == 12'd3;
                end else begin
                    lcol <= lcol + {9'd0, l_n};
                    // depth - lcol goes down by l_n: "k left" afterwards is "k + l_n left" now
                    lrem2 <= lrem2 - {9'd0, l_n};
                    le1 <= o5_v3 ? le4 : o5_v2 ? le3 : le2;
                    le2 <= o5_v3 ? le5 : o5_v2 ? le4 : le3;
                    le3 <= o5_v3 ? le6 : o5_v2 ? le5 : le4;
                end
            end
        end
    end

`ifdef SM_TRACE
    reg [31:0] smt_c; reg [3:0] smt_st;
    always @(posedge clk) begin
        smt_c <= smt_c + 1; smt_st <= state;
        if (state == S_HAND && !s_busy) $display("SMT %0d L->S row %0d f_n=%0d", smt_c, r, f_n);
        if (r_busy && r_wait && !o_run) $display("SMT %0d R->O", smt_c);
        if (s_busy && !s_run && !s0_v && !s1_v && !s2_v && !s3_v && !r_busy) $display("SMT %0d S->R", smt_c);
    end
`endif
`ifdef VERILATOR
    // shadow check: the kept remaining count equals depth - lc in every cycle of a run
    always @(posedge clk) if (rst_n && state != S_IDLE && lrem != depth - lc) begin
        $display("SHADOW MISMATCH sm lrem %0d != %0d - %0d", lrem, depth, lc);
        $stop;
    end
    // (v102) every cycle: the flag and the 3-bit compares against the 12-bit compares they replace
    always @(posedge clk) if (rst_n && (lr_s !== (lrem < 12'd8) ||
                                        ln !== (lrem < {9'd0, l_avail} ? lrem[2:0] : l_avail) ||
                                        l_last !== ({9'd0, ln} == lrem))) begin
        $display("SHADOW MISMATCH sm lrem flag: lr_s %b lrem %0d bp %0d ln %0d last %b", lr_s, lrem, bp, ln, l_last);
        $stop;
    end
`endif
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 0;
            araddr <= 0; arlen <= 0; arvalid <= 0; rd_phase <= 0; rd_addr <= 0; rd_left <= 0; cred <= 0;
            lut_wi <= 0; lut_left <= 0; f_wp <= 0; f_rp <= 0; f_rp2 <= 8'd2; f_n <= 0; bp <= 0;
            s_low_q <= 1'b0;
            lc <= 0; li <= 0; r <= 0; lb <= 0; mx <= 0; sw <= 0; sum <= 0; lo <= 0; lnw <= 0; o_lo <= 0;
            lrem <= 0; lr_s <= 1'b1;
            mq <= 0; mq_v <= 0;
            s0_v <= 0; s1_v <= 0; s2_v <= 0; s3_v <= 0; s0_m <= 0; s1_m <= 0; s2_m <= 0; s3_s <= 0;
            p0_v <= 0; p0_b <= 0;
            rs <= 0; r_a <= 0; r_b <= 0; hd <= 0; xx <= 0; it <= 0; scale <= 0; eshift <= 0;
            hp1q <= 0; ssm1q <= 0;
            s_busy <= 0; s_run <= 0; s_buf <= 0; s_lo <= 0; s_lnw <= 0; s_mx <= 0;
            st_q <= 0; nw_q <= 0;
            r_busy <= 0; r_wait <= 0; r_buf <= 0; r_lo <= 0; r_mx <= 0; r_sum <= 0;
            o_busy <= 0; o_run <= 0; o_mx <= 0; o_scale <= 0; o_eshift <= 0; oc <= 0; ob <= 0;
            pa_v <= 0; pb_v <= 0; pa_d <= 0; pa_d2 <= 0; p0_v2 <= 0; pa_v2 <= 0; pb_v2 <= 0;
            pa_d3 <= 0; p0_v3 <= 0; pa_v3 <= 0; pb_v3 <= 0;
            pc_v <= 0; pc_v2 <= 0; pc_v3 <= 0; w_bq <= 0; w_bok <= 0;
            pkb <= 0; pkc <= 0; of_wp <= 0; of_rp <= 0; of_n <= 0;
            w_addr <= 0; w_left <= 0; w_bl <= 0; b_pend <= 0; awaddr <= 0; awlen <= 0; awvalid <= 0;
            o2_v <= 0; o3_v <= 0; o4_v <= 0; o2_bad <= 0; o3_bad <= 0; o4_bad <= 0; o2_p <= 0; o3_q <= 0; o4_div <= 0;
            o2_v2 <= 0; o3_v2 <= 0; o4_v2 <= 0; o2_bad2 <= 0; o3_bad2 <= 0; o4_bad2 <= 0; o2_p2 <= 0; o3_q2 <= 0; o4_div2 <= 0;
            o2_v3 <= 0; o3_v3 <= 0; o4_v3 <= 0; o2_bad3 <= 0; o3_bad3 <= 0; o4_bad3 <= 0; o2_p3 <= 0; o3_q3 <= 0; o4_div3 <= 0;
            o5_v <= 0; o5_v2 <= 0; o5_v3 <= 0; o5_b <= 0; o5_b2 <= 0; o5_b3 <= 0;
        end else begin
            done <= 0;
            if (arvalid && arready) arvalid <= 0;
            if (aw_fire) awvalid <= 0;
            b_pend <= b_pend + (aw_fire ? 16'd1 : 16'd0) - (bvalid ? 16'd1 : 16'd0);

            // ---- reads ----
            if (ar_go) begin
                araddr <= rd_addr; arlen <= rd_beats[7:0] - 8'd1; arvalid <= 1;
                rd_addr <= rd_addr + {10'd0, rd_beats, 2'b00};
                rd_left <= rd_left - rd_beats;
                if (rk_last && rd_phase == 1'b0) begin
                    rd_phase <= 1'b1; rd_addr <= in_addr; rd_left <= st_q ? 20'd0 : (rows * depth) >> 2;
                end
            end
            if (r_fire && to_lut) begin lut_wi <= lut_wi + 1'b1; lut_left <= lut_left - 1'b1; end
            if (f_we) f_wp <= f_wp + 1'b1;
            if (pop) f_rp <= f_rp + 1'b1;
            if (pop) f_rp2 <= f_rp2 + 1'b1;
            f_n <= f_n_d;              // (v97) was f_n + (f_we ? 9'd1 : 9'd0) - (pop ? 9'd1 : 9'd0)
            // (v95) f_n + f_we - pop > 136
            s_low_q <= (f_we == pop) ? f_n > 9'd136 : f_we ? f_n > 9'd135 : f_n > 9'd137;
            cred <= cred + ((ar_go && rd_phase) ? {3'd0, rd_beats[5:0]} : 9'd0) - (pop ? 9'd1 : 9'd0);

            // ---- sum pipeline ----
            s0_v <= s_issue;
            for (q2 = 0; q2 < 4; q2 = q2 + 1)
                s0_m[q2] <= s_p0 + q2 >= {11'd0, s_lo} && s_p0 + q2 < {1'b0, depth} + {11'd0, s_lo};
            s1_v <= s0_v; s1_m <= s0_m;
            s2_v <= s1_v; s2_m <= s1_m;
            s3_v <= s2_v;
            s3_s <= (s2_m[0] ? s2_r[0] : 32'd0) + (s2_m[1] ? s2_r[1] : 32'd0) +
                    (s2_m[2] ? s2_r[2] : 32'd0) + (s2_m[3] ? s2_r[3] : 32'd0);
            if (s3_v) sum <= sum + s3_s;
            // ---- sum stage: issue the row words, then hand the sum to the reciprocal stage ----
            if (s_run) begin
                if (sw + 1'b1 == s_lnw) s_run <= 0;
                else sw <= sw + 1'b1;
            end
            if (s_busy && !s_run && !s0_v && !s1_v && !s2_v && !s3_v && !r_busy) begin
                s_busy <= 0;
                r_busy <= 1; r_wait <= 0; rs <= 0;
                r_buf <= s_buf; r_lo <= s_lo; r_mx <= s_mx; r_sum <= sum;
            end
            // ---- reciprocal stage: GetReciprocal(sum, 12), then hand the row to the back end ----
            if (r_busy && !r_wait) begin
                rs <= rs + 1'b1;
                case (rs)
                    4'd0: hp1q <= hp1;
                    4'd1: begin ssm1q <= (r_sum << hp1q) - 32'h80000000; eshift <= 6'd35 - hp1q; it <= 0; end
                    4'd2: hd <= hd0;
                    4'd3: begin r_a <= hd; r_b <= -32'sd1010580540; end
                    4'd6: xx <= 32'sd1515870810 + r_hq;
                    4'd7: begin r_a <= hd; r_b <= xx; end
                    4'd10: begin r_a <= xx; r_b <= 32'sd536870912 - r_hq; end
                    4'd13: begin
                        xx <= xx + satshl(r_hq, 2'd2);
                        it <= it + 1'b1;
                        if (it != 2'd2) rs <= 4'd7;
                    end
                    4'd14: begin scale <= satshl(xx, 2'd1); r_wait <= 1; end
                    default: ;
                endcase
            end
            if (r_busy && r_wait && !o_run) begin
                r_busy <= 0; r_wait <= 0;
                o_busy <= 1; o_run <= 1; oc <= 0; ob <= r_buf; o_lo <= r_lo;
                o_mx <= r_mx; o_scale <= scale; o_eshift <= eshift;
            end

            // ---- back end ----
            p0_v <= o_issue;
            p0_v2 <= o_issue && (oc + 12'd1 < depth);
            p0_v3 <= o_issue && (oc + 12'd2 < depth);
            if (o_issue) begin
                p0_b <= o_pos[1:0];
                if (oc + 12'd3 >= depth) o_run <= 0;
                oc <= oc + 12'd3;
            end
            pa_v <= p0_v; pa_v2 <= p0_v2; pa_v3 <= p0_v3;
            if (p0_v) begin pa_d <= mx_p0 - $signed(o_x); pa_d2 <= mx_p0 - $signed(o_x2); pa_d3 <= mx_p0 - $signed(o_x3); end
            if (o_busy && !o_run && !o_issue && !o_pipe && !(r_busy && r_wait)) o_busy <= 0;
            pb_v <= pa_v; pb_v2 <= pa_v2; pb_v3 <= pa_v3;
            pc_v <= pb_v; pc_v2 <= pb_v2; pc_v3 <= pb_v3;
            o2_v <= pc_v; o3_v <= o2_v; o4_v <= o3_v;
            o2_v2 <= pc_v2; o3_v2 <= o2_v2; o4_v2 <= o3_v2;
            o2_v3 <= pc_v3; o3_v3 <= o2_v3; o4_v3 <= o3_v3;
            o2_p <= $signed(sc_pc) * o_ex;
            o2_p2 <= $signed(sc_pc) * o_ex2;
            o2_p3 <= $signed(sc_pc) * o_ex3;
            o2_bad <= o_ex < 0; o2_bad2 <= o_ex2 < 0; o2_bad3 <= o_ex3 < 0;
            o3_q <= hi31(o2_p); o3_bad <= o2_bad;
            o3_q2 <= hi31(o2_p2); o3_bad2 <= o2_bad2;
            o3_q3 <= hi31(o2_p3); o3_bad3 <= o2_bad3;
            o4_div <= rdivf(o3_q, oaddp, oaddn, es_o3); o4_bad <= o3_bad;
            o4_div2 <= rdivf(o3_q2, oaddp, oaddn, es_o3); o4_bad2 <= o3_bad2;
            o4_div3 <= rdivf(o3_q3, oaddp, oaddn, es_o3); o4_bad3 <= o3_bad3;
            o5_v <= o4_v; o5_v2 <= o4_v2; o5_v3 <= o4_v3;
            o5_b <= clampb(o4_div, o4_bad); o5_b2 <= clampb(o4_div2, o4_bad2); o5_b3 <= clampb(o4_div3, o4_bad3);
            if (o_emit) begin
                if (pk_push) begin pkb <= pk_cat >> 32; pkc <= pk_cnt[2:0] - 3'd4; end
                else begin pkb <= pk_cat; pkc <= pk_cnt[2:0]; end
            end
            // ---- output FIFO / writes ----
            of_n <= of_n + (((pk_push || pk_flush) && !nw_q) ? 7'd1 : 7'd0) - (w_fire ? 7'd1 : 7'd0);
            if (pk_push || pk_flush) of_wp <= of_wp + 1'b1;
            if (pk_flush) begin pkc <= 3'd0; pkb <= 64'd0; end
            if (w_fire) begin of_rp <= of_rp + 1'b1; w_bl <= w_bl - 1'b1; end
            w_bq <= w_beats; w_bok <= 1;
            if (!awvalid && w_bl == 0 && w_left != 0 && state != S_IDLE && w_bok) begin
                awaddr <= w_addr; awlen <= w_bq[7:0] - 8'd1; awvalid <= 1;
                w_bl <= w_bq[6:0];
                w_addr <= w_addr + {10'd0, w_bq, 2'b00};
                w_left <= w_left - w_bq;
                w_bok <= 0;
            end

            mq <= m03;
            mq_v <= take;
            if (mq_v) mx <= mx_n;
            if (state == S_IDLE) begin lrem <= depth; lr_s <= depth[11:3] == 9'd0; end
            case (state)
                S_IDLE: if (start) begin
                    cred <= 0; lut_wi <= 0;
                    if (keep_tab) begin
                        rd_phase <= 1; rd_addr <= in_addr; rd_left <= stream ? 20'd0 : (rows * depth) >> 2; lut_left <= 10'd0;
                    end else begin
                        rd_phase <= 0; rd_addr <= lut_addr; rd_left <= 20'd512; lut_left <= 10'd512;
                    end
                    f_wp <= 0; f_rp <= 0; f_rp2 <= 8'd2; f_n <= 0; bp <= 0; s_low_q <= 1'b0;
                    r <= 0; lc <= 0; li <= 0; lb <= 0; mx <= -8'sd128;
                    pkb <= 0; pkc <= 0; of_wp <= 0; of_rp <= 0; of_n <= 0;
                    w_addr <= out_addr; w_left <= nowrite ? 20'd0 : (rows * depth + 24'd3) >> 2;
                    w_bok <= 0;
                    nw_q <= nowrite;
                    st_q <= stream;
                    state <= S_LUT;
                end
                S_LUT: if (lut_left == 0) state <= S_LOAD;
                // ---- load one row (up to 4 bytes per cycle), tracking the maximum ----
                S_LOAD: if (take) begin
                    bp <= bp + ln[1:0];
                    if (lc == 0) lo <= bp;
                    li <= li + 1'b1;
                    if (l_last) begin
                        lc <= 0; lrem <= depth; lr_s <= depth[11:3] == 9'd0; lnw <= li + 1'b1; state <= S_HAND;
                    end else begin
                        lc <= lc + {9'd0, ln}; lrem <= lrem - {9'd0, ln};
                        // not the row end: lrem > l_avail and ln == l_avail; lrem - l_avail < 8 <=> lrem < 12 - bp
                        lr_s <= lrem < 12'd12 - {10'd0, bp};
                    end
                end
                // ---- hand the loaded row to the sum stage once it is free ----
                S_HAND: if (!s_busy) begin
                    s_busy <= 1; s_run <= 1; s_buf <= lb; s_lo <= lo; s_lnw <= lnw; s_mx <= mx_h;
                    sw <= 0; sum <= 0;
                    if (r + 1'b1 == rows) state <= S_FIN;
                    else begin r <= r + 1'b1; lb <= lb + 1'b1; lc <= 0; li <= 0; mx <= -8'sd128; state <= S_LOAD; end
                end
                S_FIN: if (!s_busy && !r_busy && !o_busy && w_left == 0 && w_bl == 0 && of_n == 0 && !awvalid && b_pend == 0 && !bvalid) begin
                    done <= 1; state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
