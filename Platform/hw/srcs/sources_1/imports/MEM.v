//-----------------------------------------------------------------
// MEM stage
//
// Owns the whole memory-access datapath behind the EX/MEM boundary: the LSU,
// the MMU, and the fast path that lets a plain aligned cacheable access talk
// to dcache_pro.v directly instead of paying mmu_cache_ctrl's registered
// request/response FSM (~2 cycles).
//
// Unlike the previous version of this module, MEM.v owns no request register
// of its own any more -- EX_MEM_Reg IS the EX/MEM boundary register for the
// memory datapath too now (address/mask/store-data included), and
// PipelineCtrl.v freezes it (mem_busy_reg_i) for as long as this access is
// in flight, so it holds steady the whole time instead of being overwritten
// by a bubble the very next cycle. MEM.v is a pure consumer of that held
// output: everything below reads reg_* directly off EX_MEM_Reg, recomputing
// the fast-path classification and byte/sign extraction combinationally each
// cycle instead of latching a second copy.
//
//   fast path : EX_MEM_Reg -> dcache_pro.v            (aligned, cacheable ld/st)
//   slow path : EX_MEM_Reg -> lsu.v -> mmu.v -> dcache_pro.v / AXI-Lite
//               (misaligned accesses, Zicbom CMOs, uncached addresses)
//   fence.i   : EX_MEM_Reg -> dcache_pro.v clean_all walk (writes back every dirty
//               line so the I-cache refill that follows sees the stored code)
//
// Both paths share dcache_pro.v's request and response wires; mem_fast_active
// records which one the in-flight access belongs to so the response side knows
// whose completion dcache_resp_valid_i represents.
//
// req_i (EX's live one-shot mem_req pulse, same cycle the access departs EX)
// is still taken directly rather than through EX_MEM_Reg, for two things that
// genuinely need to fire before EX_MEM_Reg's held output is even valid:
// mem_busy_o (has to assert the cycle right after dispatch, not one cycle
// later, or PipelineCtrl.v's admission-freeze gap wouldn't be covered) and
// the one-shot dispatch pulse that tells the fast/slow path "the held fields
// are fresh this cycle, fire the actual request now" (without it, a
// multi-cycle miss would re-fire the dcache/lsu request every held cycle
// instead of once).
//-----------------------------------------------------------------

module MEM
(
     input           clk_i
    ,input           rst_i

    // ---- EX's live one-shot dispatch pulse (mem_req) -- NOT the held output,
    // see header comment for why this one signal still comes straight from EX
    ,input           req_i

    // ---- held request, straight off EX_MEM_Reg (valid for the entire
    // in-flight window, not just the dispatch cycle) --------------------
    ,input   [31:0]  reg_inst_i
    ,input   [31:0]  reg_rb_data_i
    ,input           reg_mem_rd_i
    ,input           reg_mem_wr_i
    ,input   [ 3:0]  reg_mem_ctrl_i
    ,input   [31:0]  reg_mem_addr_i
    ,input   [31:0]  reg_mem_data_wr_i
    ,input   [ 3:0]  reg_mem_mask_i
    ,input           reg_mem_cacheable_i // classified in Exec.v now, held by EX_MEM_Reg
    ,input   [ 1:0]  reg_mem_cacheable_x_i // (Final Project, timing) two more copies of that register
    // (Final Project, timing, v83) the value reg_mem_cacheable_i takes in the next cycle, split by
    // the one late signal in it (EX's cacheable classification):
    //   next = reg_cach_dsel_i ? reg_cach_d1_i : reg_cach_d0_i
    ,input           reg_cach_dsel_i
    ,input           reg_cach_d1_i
    ,input           reg_cach_d0_i
    // (Final Project, timing, v84) the result register of this stage (what WB gets when no load /
    // cache-op response arrives): the WB result mux is built here, see wb_result_o
    ,input   [31:0]  reg_result_i

    // ---- completion to WB -------------------------------------------------
    ,output  [31:0]  mem_writeback_value_o
    ,output          mem_writeback_valid_o
    ,output          mem_hit_o          // dcache hit_o, observability only

    // ---- occupancy, for PipelineCtrl.v's EX_MEM_Reg hold and Backend_top's
    // admission/load-use interlocks ------------------------------------
    ,output          mem_busy_o         // high from dispatch until mem_writeback_valid_o

    // High whenever the in-flight access is a fast-path op that is ALSO
    // known to be a cache hit -- i.e. guaranteed to retire on a fixed,
    // 1-cycle-away schedule, unlike a miss (unknown duration) or a slow-path
    // op. Lets PipelineCtrl.v admit a second mem op back-to-back instead of
    // fully serializing, without needing any new in-flight tracking: by the
    // time the second op's own request reaches dcache_pro.v, the first one
    // has already vacated EX_MEM_Reg on the exact same schedule (see
    // Backend_top.v's mem_writeback_valid_i-gated drain), so no extra buffer
    // slot is needed for this specific case the way an independent non-mem
    // instruction needs one.
    ,output          mem_confirmed_hit_o

    // ---- dcache_pro.v -----------------------------------------------------
    ,output  [31:0]  wb_result_o   // (v84) == mem_writeback_valid_o ? mem_writeback_value_o : reg_result_i
    ,output  [31:0]  dcache_daddr_o
    // (Final Project, timing, v83) dcache_daddr_o[13:5] in parts, for the set-index muxes inside
    // the D-cache: dcache_daddr_o[13:5] == (dcache_fsel_x_o[g] ? dcache_fidx_o : dcache_sidx_o)
    // for every g (eight copies of one select register, one per array group of the D-cache)
    ,output  [ 7:0]  dcache_fsel_x_o
    ,output  [ 8:0]  dcache_fidx_o
    ,output  [17:0]  dcache_ftag_o   // (v85) reg_mem_addr_i[31:14], for dcache_hit_f_i
    ,output  [ 8:0]  dcache_sidx_o
    ,output  [31:0]  dcache_data_o
    ,output  [ 3:0]  dcache_mask_o
    ,output          dcache_req_rd_o
    ,output          dcache_req_wr_o
    ,output          dcache_flush_o
    ,output          dcache_invalidate_o
    ,output          dcache_writeback_o
    ,output          dcache_clean_all_o  // fence.i: level request, held until dcache_clean_done_i
    ,input           dcache_clean_done_i
    ,input   [31:0]  dcache_resp_data_i
    // (Final Project, timing, v100) dcache_resp_data_i in parts, for the WB result:
    //   dcache_resp_data_i[8b+7:8b] == (dcache_resp_be_i[b] ? dcache_resp_bd_i[8b+7:8b] : dcache_resp_raw_i[8b+7:8b])
    ,input   [31:0]  dcache_resp_raw_i
    ,input   [3:0]   dcache_resp_be_i
    ,input   [31:0]  dcache_resp_bd_i
    ,input           dcache_resp_valid_i
    ,input           dcache_hit_i
    // (Final Project, timing, v85) the D-cache's hit predictor evaluated for {dcache_ftag_o,
    // dcache_fidx_o} = the line of reg_mem_addr_i
    ,input           dcache_hit_f_i

    // ---- uncached path (AXI-Lite bridge) ----------------------------------
    ,output  [31:0]  cdma_addr_o
    ,output  [31:0]  cdma_data_o
    ,output          cdma_rd_o
    ,output          cdma_wr_o
    ,input   [31:0]  cdma_data_i
    ,input           cdma_valid_i
);

// Note on hit_o: dcache_resp_valid_i already fires at the correct,
// naturally-variable time for both a hit (1 cycle, BRAM read latency) and a
// miss (many cycles, after cache-line fill) -- mem_busy_o (below) tracks
// exactly that duration for whoever downstream needs to wait on it. There's
// no separate branch needed on hit_i for the fast path's own correctness;
// it's exposed here for observability/testbench validation and as the
// documented hook point.
assign mem_hit_o = dcache_hit_i;

// ---- one-shot "the held fields are fresh this cycle" pulse ----
// req_i is EX's own one-shot mem_req, high for exactly the one cycle the
// access departs EX. Delaying it by one cycle lines it up with the first
// cycle EX_MEM_Reg's registered output actually reflects this access (the
// same edge that captures it) -- exactly the role the old req_p played, just
// no longer carrying any payload of its own.
reg req_p;
always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i) req_p <= 1'b0;
    else        req_p <= req_i;
end

// ---- occupancy: high from dispatch until this access retires ----
// Triggered directly off req_i (not req_p / the held fields) so it asserts
// the cycle right after dispatch, not one cycle later -- PipelineCtrl.v needs
// this exact timing to freeze EX_MEM_Reg's en (mem_busy_reg_i) starting the
// very next cycle, matching how a textbook 5-stage pipeline's EX/MEM register
// holds through a MEM-stage stall instead of taking a bubble.
reg mem_busy_p;
always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i)
        mem_busy_p <= 1'b0;
    else if (req_i)
        mem_busy_p <= 1'b1;
    else if (mem_writeback_valid_o)
        mem_busy_p <= 1'b0;
end

assign mem_busy_o = mem_busy_p;

// ---- fast-path eligibility (combinational off EX_MEM_Reg's held output) ---
// is_cacheable itself is no longer computed here -- it is classified in
// Exec.v (mem_cacheable_o, mirrors mmu.v's D_ADDR_MIN/D_ADDR_MAX range check)
// and arrives already held via reg_mem_cacheable_i, same as the address/mask.
wire is_plain_ldst = reg_mem_rd_i | reg_mem_wr_i; // CBO/fence.i never assert these
wire is_cacheable  = reg_mem_cacheable_i;
wire is_unaligned_half = (reg_mem_addr_i[1:0] == 2'b11) & (reg_mem_ctrl_i[2:0] == 3'b010); // lh/sh straddle
wire is_unaligned_word = (reg_mem_addr_i[1:0] != 2'b00) & (reg_mem_ctrl_i[2:0] == 3'b100); // lw/sw misaligned
wire is_misaligned = is_unaligned_half | is_unaligned_word;

// (Final Project, timing) is_cacheable already includes is_plain_ldst & ~is_misaligned (Exec.v)
wire dispatch_is_fast = req_p & is_cacheable;

// ---- fence.i: whole-D-cache writeback, handled here instead of in lsu.v ----
wire dispatch_is_fencei = req_p & (reg_mem_ctrl_i == 4'b0110);

reg fencei_active;
always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i)
        fencei_active <= 1'b0;
    else if (dispatch_is_fencei)
        fencei_active <= 1'b1;
    else if (dcache_clean_done_i)
        fencei_active <= 1'b0;
end

assign dcache_clean_all_o = fencei_active;

// ---- slow path: LSU + MMU ------------------------------------------------
wire [31:0] lsu_mmu_addr, lsu_mmu_data;
wire        lsu_mmu_rd, lsu_mmu_wr;
wire [ 3:0] lsu_mmu_mask;
wire        lsu_mmu_dflush, lsu_mmu_dinvalidate, lsu_mmu_dwriteback;
wire        lsu_mmu_dzero, lsu_mmu_iinvalidate;
wire [31:0] mmu_lsu_data;
wire        mmu_lsu_valid;
wire [31:0] lsu_writeback_value, mmu_dcache_addr, mmu_dcache_data;
wire        lsu_writeback_valid;
wire [ 3:0] mmu_dcache_mask;
wire        mmu_dcache_rd, mmu_dcache_wr;

// dispatch_is_fast gates lsu.v's opcode_valid_i so it does not also process an
// access the fast path has already claimed.
lsu u_lsu (
    .clk_i             (clk_i), .rst_i             (rst_i),
    .opcode_inst_i     (reg_inst_i), .opcode_rb_data_i  (reg_rb_data_i),
    .opcode_valid_i    (req_p & ~dispatch_is_fast & ~dispatch_is_fencei),
    .ex_mem_rd_i       (reg_mem_rd_i), .ex_mem_wr_i       (reg_mem_wr_i),
    .ex_mem_ctrl_i     (reg_mem_ctrl_i), .mmu_value_i       (mmu_lsu_data),
    .ex_mem_addr_i     (reg_mem_addr_i), .ex_mem_data_wr_i  (reg_mem_data_wr_i),
    .ex_mem_mask_i     (reg_mem_mask_i), .mmu_valid_i       (mmu_lsu_valid),
    .mmu_addr_o        (lsu_mmu_addr), .mmu_data_o        (lsu_mmu_data),
    .mmu_rd_o          (lsu_mmu_rd), .mmu_wr_o          (lsu_mmu_wr), .mmu_mask_o        (lsu_mmu_mask),
    .mmu_dflush_o      (lsu_mmu_dflush), .mmu_dinvalidate_o (lsu_mmu_dinvalidate),
    .mmu_dwriteback_o  (lsu_mmu_dwriteback), .mmu_dzero_o       (lsu_mmu_dzero),
    .mmu_iinvalidate_o (lsu_mmu_iinvalidate),
    .writeback_value_o (lsu_writeback_value), .writeback_valid_o (lsu_writeback_valid)
);

// dcache_zero_o and icache_invalidate_o are left unconnected: dcache_pro.v has
// no zero port (cbo.zero is decoded but never reaches the cache), and the
// I-cache invalidate now travels through Backend_top's redirect path instead.
mmu u_mmu (
    .clk_i               (clk_i), .rst_i               (rst_i), .priv_i              (2'b00),
    .lsu_in_addr_i       (lsu_mmu_addr), .lsu_in_data_i       (lsu_mmu_data),
    .lsu_in_rd_i         (lsu_mmu_rd), .lsu_in_wr_i         (lsu_mmu_wr),
    .lsu_in_mask_i       (lsu_mmu_mask), .lsu_in_flush_i      (lsu_mmu_dflush),
    .lsu_in_invalidate_i (lsu_mmu_dinvalidate), .lsu_in_writeback_i  (lsu_mmu_dwriteback),
    .lsu_in_zero_i       (lsu_mmu_dzero), .lsu_in_i_invalidate_i(lsu_mmu_iinvalidate),
    .lsu_out_value_o     (mmu_lsu_data), .lsu_out_valid_o     (mmu_lsu_valid),
    .dcache_in_value_i   (dcache_resp_data_i), .dcache_in_valid_i   (dcache_resp_valid_i),
    .dcache_addr_o       (mmu_dcache_addr), .dcache_value_o      (mmu_dcache_data),
    .dcache_rd_o         (mmu_dcache_rd), .dcache_wr_o         (mmu_dcache_wr),
    .dcache_mask_o       (mmu_dcache_mask), .dcache_flush_o      (dcache_flush_o),
    .dcache_invalidate_o (dcache_invalidate_o), .dcache_writeback_o  (dcache_writeback_o),
    .dcache_zero_o       (), .cdma_data_i         (cdma_data_i),
    .cdma_valid_i        (cdma_valid_i), .cdma_wr_o           (cdma_wr_o), .cdma_rd_o           (cdma_rd_o),
    .icache_invalidate_o ()
);

// The AXI-Lite bridge is driven from the MMU's dcache-facing address/data.
assign cdma_addr_o = mmu_dcache_addr;
assign cdma_data_o = mmu_dcache_data;

// ---- track which path the currently in-flight op belongs to, so the
// response side knows whose completion dcache_resp_valid_i represents ----
reg mem_fast_active;
always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i)
        mem_fast_active <= 1'b0;
    else if (dispatch_is_fast)
        mem_fast_active <= 1'b1;
    else if (mem_fast_active & dcache_resp_valid_i)
        mem_fast_active <= 1'b0;
end

// ---- confirmed-hit pulse for the back-to-back-mem-op admission relax ------
// Deliberately a single-cycle pulse, exactly the one cycle dcache_hit_i
// genuinely describes *this* access (dispatch_is_fast; a miss immediately
// takes cs out of IDLE and hit_i stops being meaningful afterward) -- NOT
// held for the rest of the in-flight window the way mem_fast_active is.
//
// This matters for more than just "when is it known": EX_MEM_Reg only has
// one slot, so at most ONE second mem op can ever be let in ahead of the
// first one's own drain. A second mem op admitted off this pulse lands in EX
// exactly one cycle later, i.e. on the very cycle the first op's
// mem_writeback_valid_i fires and frees EX_MEM_Reg (see PipelineCtrl.v's
// mem_hold) -- a perfect handoff. If this stayed asserted for the whole
// mem_fast_active window instead, it would keep admitting a THIRD, FOURTH...
// mem op on every subsequent cycle before the second one has even reached
// EX_MEM_Reg, with nowhere for their results to go (mem ops are deliberately
// excluded from the pending buffer -- see buffer_wr_en's ~EX_is_mem_op mask
// in Backend_top.v) -- silently dropping them. Confirmed by simulation: the
// held version does exactly this and loses a third back-to-back load's
// result; the single-cycle pulse throttles to one admission per handoff.
//
// (Final Project, timing, v85) with dcache_hit_f_i, the same predictor evaluated for the line of
// reg_mem_addr_i (a register) instead of the line of dcache_daddr_o (behind the address mux, whose
// select starts at req_p): in a dispatch_is_fast cycle the mux selects reg_mem_addr_i in all three
// address parts (mem_fast_hold and its copies are 1), so the two are equal whenever this is used.
assign mem_confirmed_hit_o = dispatch_is_fast & dcache_hit_f_i;

// ---- request-side mux: fast path drives dcache_pro.v, holding the address
// for the whole in-flight window (needed for a HIT specifically: dcache_pro's
// cs never leaves IDLE on a hit, so its word-select mux re-reads cpu_daddr_i
// live on the very cycle the read data appears) -- otherwise mmu.v's existing
// request passes through unchanged. reg_mem_addr_i/reg_mem_data_wr_i/
// reg_mem_mask_i/reg_mem_rd_i/reg_mem_wr_i are already held steady by
// EX_MEM_Reg for the whole window, so no separate latch is needed here the
// way the old mem_fast_addr_p/mem_fast_mask_p family required.
wire mem_fast_hold = dispatch_is_fast | mem_fast_active;
// (Final Project, timing) the select of the address mux is the start of every D-cache path (set
// index -> tag RAM -> compare, word offset -> read data) and used to be three registers with a
// fanout above 100 each. The word-offset bits and the set-index bits now have their own copies
// of the three registers (same next-state inputs as the originals, kept apart with dont_touch),
// so each copy only drives a handful of mux LUTs next to it. Same value in every cycle.
(* dont_touch = "true" *) reg req_p_x0, req_p_x1;
(* dont_touch = "true" *) reg mfa_x0, mfa_x1;
always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i) begin
        req_p_x0 <= 1'b0; req_p_x1 <= 1'b0;
    end else begin
        req_p_x0 <= req_i; req_p_x1 <= req_i;
    end
end
always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i) begin
        mfa_x0 <= 1'b0; mfa_x1 <= 1'b0;
    end else if (dispatch_is_fast) begin
        mfa_x0 <= 1'b1; mfa_x1 <= 1'b1;
    end else if (mem_fast_active & dcache_resp_valid_i) begin
        mfa_x0 <= 1'b0; mfa_x1 <= 1'b0;
    end
end
wire mem_fast_hold_x0 = (req_p_x0 & reg_mem_cacheable_x_i[0]) | mfa_x0;   // word offset, bits [4:0]
wire mem_fast_hold_x1 = (req_p_x1 & reg_mem_cacheable_x_i[1]) | mfa_x1;   // set index, bits [13:5]
assign dcache_daddr_o[ 4: 0] = mem_fast_hold_x0 ? reg_mem_addr_i[ 4: 0] : mmu_dcache_addr[ 4: 0];
assign dcache_daddr_o[13: 5] = mem_fast_hold_x1 ? reg_mem_addr_i[13: 5] : mmu_dcache_addr[13: 5];
assign dcache_daddr_o[31:14] = mem_fast_hold    ? reg_mem_addr_i[31:14] : mmu_dcache_addr[31:14];
// (Final Project, timing, v83) mem_fast_hold_x1 as a REGISTER (eight copies, kept apart with
// dont_touch, one per array group of the D-cache): loaded with the value mem_fast_hold_x1 takes in
// the next cycle,
//     (next req_p_x1 & next cacheable flag) | next mfa_x1
//   = (req_i & (reg_cach_dsel_i ? reg_cach_d1_i : reg_cach_d0_i)) | mfa_d
// written as a select by reg_cach_dsel_i between its two halves (hx_d1 / hx_d0, kept as nets), so
// the late signal (the classification of the address EX is computing) only passes one LUT. The
// D-cache merges this select, the two address registers and its own state into one LUT per set
// index bit (dcache_pro.v); the muxes above still give the same address to everything else.
wire mfa_d = dispatch_is_fast ? 1'b1 : (mem_fast_active & dcache_resp_valid_i) ? 1'b0 : mem_fast_active;
(* keep = "true" *) wire hx_d1 = (req_i & reg_cach_d1_i) | mfa_d;
(* keep = "true" *) wire hx_d0 = (req_i & reg_cach_d0_i) | mfa_d;
(* dont_touch = "true" *) reg [7:0] hx_q;
always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i) hx_q <= 8'd0;
    else        hx_q <= {8{reg_cach_dsel_i ? hx_d1 : hx_d0}};
end
assign dcache_fsel_x_o = hx_q;
assign dcache_fidx_o   = reg_mem_addr_i[13:5];
assign dcache_ftag_o   = reg_mem_addr_i[31:14];
assign dcache_sidx_o   = mmu_dcache_addr[13:5];
`ifdef FP_FWD_SHADOW
// simulation only: every copy against the select of the mux above, in every cycle
reg mem_shadow_err /* verilator public */;
wire wb_sh_bad;                      // the WB result against the old formula (below)
always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i) mem_shadow_err <= 1'b0;
    else if (hx_q != {8{mem_fast_hold_x1}} || wb_sh_bad ||
             mem_confirmed_hit_o != (dispatch_is_fast & dcache_hit_i)) begin
        if (!mem_shadow_err) $display("MEM SHADOW MISMATCH hx_q=%b exp=%b wb_bad=%b", hx_q, mem_fast_hold_x1, wb_sh_bad);
        mem_shadow_err <= 1'b1;
    end
end
`endif
assign dcache_data_o   = mem_fast_hold ? reg_mem_data_wr_i : mmu_dcache_data;
assign dcache_mask_o   = mem_fast_hold ? reg_mem_mask_i    : mmu_dcache_mask;
assign dcache_req_rd_o = dispatch_is_fast ? reg_mem_rd_i   : mmu_dcache_rd;
assign dcache_req_wr_o = dispatch_is_fast ? reg_mem_wr_i   : mmu_dcache_wr;

// fast path's own value extraction -- mirrors lsu.v's, computed combinationally
// off the held fields (already stable for the whole window, no latch needed).
// Misalignment is already excluded from the fast path, so no resp_u_type
// stitching is needed.
wire mem_fast_sign = reg_mem_ctrl_i[3] & (reg_mem_ctrl_i[1:0] != 2'b11) & reg_mem_rd_i; // mirrors lsu.v's sign_inst
wire mem_fast_lb   = (reg_mem_ctrl_i[2:0] == 3'b001) & reg_mem_rd_i;                    // mirrors lsu.v's lb_inst
wire mem_fast_lh   = (reg_mem_ctrl_i[2:0] == 3'b010) & reg_mem_rd_i;                    // mirrors lsu.v's lh_inst

reg [31:0] mem_fast_value_r;
always @(*) begin
    case (reg_mem_mask_i)
        4'b0001: mem_fast_value_r = {24'b0, dcache_resp_data_i[ 7: 0]};
        4'b0010: mem_fast_value_r = {24'b0, dcache_resp_data_i[15: 8]};
        4'b0100: mem_fast_value_r = {24'b0, dcache_resp_data_i[23:16]};
        4'b1000: mem_fast_value_r = {24'b0, dcache_resp_data_i[31:24]};
        4'b0011: mem_fast_value_r = {16'b0, dcache_resp_data_i[15: 0]};
        4'b0110: mem_fast_value_r = {16'b0, dcache_resp_data_i[23: 8]};
        4'b1100: mem_fast_value_r = {16'b0, dcache_resp_data_i[31:16]};
        4'b1111: mem_fast_value_r = dcache_resp_data_i;
        default: mem_fast_value_r = dcache_resp_data_i;
    endcase
    if (mem_fast_sign && mem_fast_lh && mem_fast_value_r[15])
        mem_fast_value_r = {16'hFFFF, mem_fast_value_r[15:0]};
    else if (mem_fast_sign && mem_fast_lb && mem_fast_value_r[7])
        mem_fast_value_r = {24'hFFFFFF, mem_fast_value_r[7:0]};
end

// ---- merged completion: single source of truth for Backend_top.v ----
assign mem_writeback_valid_o = mem_fast_active ? dcache_resp_valid_i :
                               fencei_active   ? dcache_clean_done_i : lsu_writeback_valid;
assign mem_writeback_value_o = mem_fast_active ? mem_fast_value_r    :
                               fencei_active   ? 32'b0               : lsu_writeback_value;

// (Final Project, timing, v84 / v96 / v100) The WB result, == mem_writeback_valid_o ?
// mem_writeback_value_o : reg_result_i, with the load data of the fast path entering as late as
// possible. The block RAM outputs of the cache word (block RAM -> word / way select) are the late
// signal; everything else is a register or a few LUTs behind registers:
//   - wb_other: the result in every case but a fast-path response (LSU / fence.i response or this
//     stage's own result register),
//   - the read-during-write bypass of the cache word (dcache_resp_be_i / dcache_resp_bd_i),
//   - mem_wbres (below): byte lanes and sign position from the registered mask / load type. All of
//     the above is combined into early terms; a block RAM bit passes one LUT (byte lane, or the
//     sign bit) and the LUT in front of the register -- for bits [31:16] only that LUT.
// (v96) The parts are kept apart (kept nets, dont_touch on the per-byte select): in the 115 MHz
// builds the sign bit was four LUT levels in front of the register, because the shared terms
// (take, sign extension) had been factored out behind it.
wire wb_fast_take = mem_fast_active & dcache_resp_valid_i;
wire wb_slow_valid = ~mem_fast_active & (fencei_active ? dcache_clean_done_i : lsu_writeback_valid);
(* keep = "true" *) wire [31:0] wb_other = wb_slow_valid ? (fencei_active ? 32'b0 : lsu_writeback_value) : reg_result_i;
mem_wbres u_wbres (
    .mask(reg_mem_mask_i), .ctrl(reg_mem_ctrl_i), .rd(reg_mem_rd_i), .take(wb_fast_take),
    .r(dcache_resp_raw_i), .be(dcache_resp_be_i), .bd(dcache_resp_bd_i), .o(wb_other), .y(wb_result_o)
);
`ifdef FP_FWD_SHADOW
// (v100) and the parts of the cache word against the cache word
wire [31:0] wb_sh_e = {{8{dcache_resp_be_i[3]}}, {8{dcache_resp_be_i[2]}}, {8{dcache_resp_be_i[1]}}, {8{dcache_resp_be_i[0]}}};
assign wb_sh_bad = wb_result_o != (mem_writeback_valid_o ? mem_writeback_value_o : reg_result_i) ||
                   dcache_resp_data_i != ((wb_sh_e & dcache_resp_bd_i) | (~wb_sh_e & dcache_resp_raw_i));
`endif

endmodule

// The WB result of MEM: y = take ? (load value of the fast path) : o, where the load value is the
// case (mask) alignment of the cache word d followed by the lb / lh sign extension of MEM / lsu.v
// (for every value of mask / ctrl / rd; checked against that text in simulation):
//   [ 7: 0]  byte lane s7 of d
//   [15: 8]  byte lane q15 of d (none for a byte) | sign of a signed lb
//   [31:16]  d[31:16] for a word | sign of a signed lb / lh
// (v100) The cache word comes in parts: byte b of d is be[b] ? bd : r, with r the block RAM outputs
// (late) and be / bd the read-during-write bypass (registers). Per result byte everything but r is
// combined first (kept nets):
//   [ 7: 0]  y = e0 ? v0 : (lane s7 of r)                   e0: not the RAM (no take, or bypassed)
//   [15: 8]  y = (k1 & lane q15 of r) | (xp1 & sign of r) | w1
//   [31:16]  y = (k  & r)             | (xph & sign of r) | w
// with k*: the RAM bits are taken, xp*: the sign bit of the RAM is taken, v0 / w*: the value of
// all other cases (the other result, bypassed bytes, the sign bit of a bypassed byte). The sign
// bit is picked from r by one 4:1 mux per result byte, the lane of byte 1 by one mux; each result
// bit is then one LUT (mem_wbsel0 / mem_wbsel1, kept as modules so that nothing is factored out
// across the boundary).
module mem_wbres(
    input  [3:0]  mask,
    input  [3:0]  ctrl,
    input         rd,
    input         take,     // fast-path response in this cycle
    input  [31:0] r,        // cache word: block RAM outputs
    input  [3:0]  be,       // cache word: byte b comes from the bypass
    input  [31:0] bd,       // cache word: bypass data
    input  [31:0] o,        // the result in every other case
    output [31:0] y
);
    wire sign = ctrl[3] & (ctrl[1:0] != 2'b11) & rd;
    wire lb   = (ctrl[2:0] == 3'b001) & rd;
    wire lh   = (ctrl[2:0] == 3'b010) & rd;
    wire b0 = mask == 4'b0001, b1 = mask == 4'b0010, b2 = mask == 4'b0100, b3 = mask == 4'b1000;
    wire h0 = mask == 4'b0011, h1 = mask == 4'b0110, h2 = mask == 4'b1100;
    wire byt = b0 | b1 | b2 | b3;
    wire [1:0] s7  = (b1 | h1) ? 2'd1 : (b2 | h2) ? 2'd2 : b3 ? 2'd3 : 2'd0;      // byte lane of bits [7:0]
    wire [1:0] s15 = h1 ? 2'd2 : h2 ? 2'd3 : 2'd1;                               // byte lane of bits [15:8] of a half / word
    wire [1:0] q15 = byt ? 2'd0 : s15;                                           // 0: none (a byte)
    wire [1:0] sc  = lh ? s15 : s7;                                              // lane of the sign bit
    wire       w   = ~(byt | h0 | h1 | h2);                                      // 4'b1111 and every other mask: the word as it is
    wire       xb  = sign & lb;                                                  // signed lb: bits [15:8] |= sign
    wire       xh  = sign & ((lh & ~byt) | lb);                                  // signed lb / lh: bits [31:16] |= sign
    // the selects of the RAM bits
    (* keep = "true" *) wire [1:0] s7_k  = s7;
    (* keep = "true" *) wire [1:0] q15_k = q15;
    (* keep = "true" *) wire [1:0] sc_k  = sc;
    // the bypass at the positions the result uses
    wire [7:0] bd0 = bd[7:0], bd1 = bd[15:8], bd2 = bd[23:16], bd3 = bd[31:24];
    wire       be_s7 = s7[1] ? (s7[0] ? be[3] : be[2]) : (s7[0] ? be[1] : be[0]);
    wire [7:0] bd_s7 = s7[1] ? (s7[0] ? bd3 : bd2) : (s7[0] ? bd1 : bd0);
    wire       q_nz  = q15 != 2'd0;
    wire       be_q  = q15[1] ? (q15[0] ? be[3] : be[2]) : be[1];
    wire [7:0] bd_q  = q15[1] ? (q15[0] ? bd3 : bd2) : bd1;
    wire       be_sc = sc[1] ? (sc[0] ? be[3] : be[2]) : (sc[0] ? be[1] : be[0]);
    wire       bd_sg = sc[1] ? (sc[0] ? bd[31] : bd[23]) : (sc[0] ? bd[15] : bd[7]);
    wire       sgb   = be_sc & bd_sg;                                              // the sign bit is bypassed, and set
    // early terms (take, bypass, the other result)
    (* keep = "true" *) wire       e0_k  = ~take | be_s7;
    (* keep = "true" *) wire [7:0] v0_k  = take ? bd_s7 : o[7:0];
    (* keep = "true" *) wire       k1_k  = take & q_nz & ~be_q;
    (* keep = "true" *) wire       xp1_k = take & xb & ~be_sc;
    (* keep = "true" *) wire [7:0] w1_k  = take ? (({8{q_nz & be_q}} & bd_q) | {8{xb & sgb}}) : o[15:8];
    (* keep = "true" *) wire       k2_k  = take & w & ~be[2];
    (* keep = "true" *) wire       k3_k  = take & w & ~be[3];
    (* keep = "true" *) wire       xp2_k = take & xh & ~be_sc;
    (* keep = "true" *) wire       xp3_k = take & xh & ~be_sc;
    (* keep = "true" *) wire [7:0] w2_k  = take ? (({8{w & be[2]}} & bd2) | {8{xh & sgb}}) : o[23:16];
    (* keep = "true" *) wire [7:0] w3_k  = take ? (({8{w & be[3]}} & bd3) | {8{xh & sgb}}) : o[31:24];
    // the RAM bits: lane of byte 1, sign bit (bit 7 of the top byte lane of a lb / lh; one copy
    // per result byte)
    (* keep = "true" *) wire [7:0] l1_k = q15_k[1] ? (q15_k[0] ? r[31:24] : r[23:16]) : r[15:8];
    wire sg1, sg2, sg3;
    (* dont_touch = "true" *) mem_sgnmux u_sg1 (.s(sc_k), .b({r[31], r[23], r[15], r[7]}), .y(sg1));
    (* dont_touch = "true" *) mem_sgnmux u_sg2 (.s(sc_k), .b({r[31], r[23], r[15], r[7]}), .y(sg2));
    (* dont_touch = "true" *) mem_sgnmux u_sg3 (.s(sc_k), .b({r[31], r[23], r[15], r[7]}), .y(sg3));
    (* dont_touch = "true" *) mem_wbsel0 u_b0 (.e(e0_k), .v(v0_k), .s(s7_k), .r(r), .y(y[7:0]));
    (* dont_touch = "true" *) mem_wbsel1 u_b1 (.k(k1_k), .l(l1_k),     .xp(xp1_k), .sgn(sg1), .w(w1_k), .y(y[15:8]));
    (* dont_touch = "true" *) mem_wbsel1 u_b2 (.k(k2_k), .l(r[23:16]), .xp(xp2_k), .sgn(sg2), .w(w2_k), .y(y[23:16]));
    (* dont_touch = "true" *) mem_wbsel1 u_b3 (.k(k3_k), .l(r[31:24]), .xp(xp3_k), .sgn(sg3), .w(w3_k), .y(y[31:24]));
endmodule

// 4:1 mux of single bits
module mem_sgnmux(input [1:0] s, input [3:0] b, output y);
    assign y = b[s];
endmodule

// result byte 0: e ? v : byte lane s of r. Eight inputs per bit, written as two halves (lanes 0 / 1,
// lanes 2 / 3; five inputs each) and the 2:1 mux between them (two LUTs and the MUXF7 of their
// slice, or a LUT6 and a LUT3)
module mem_wbsel0(input e, input [7:0] v, input [1:0] s, input [31:0] r, output [7:0] y);
    wire [7:0] lo = e ? v : (s[0] ? r[15:8]  : r[7:0]);
    wire [7:0] hi = e ? v : (s[0] ? r[31:24] : r[23:16]);
    assign y = s[1] ? hi : lo;
endmodule

// result bytes 1 .. 3: (k & RAM bit) | (xp & RAM sign) | w        -- five inputs per bit
module mem_wbsel1(input k, input [7:0] l, input xp, input sgn, input [7:0] w, output [7:0] y);
    assign y = ({8{k}} & l) | {8{xp & sgn}} | w;
endmodule
