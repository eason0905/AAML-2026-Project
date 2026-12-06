`timescale 1ns / 1ps
`include "riscv_defs.v"

module Backend_top (
    input         clk,
    input         rst_n,

    // Frontend Interface
    input         inst_rdy_i,
    input  [31:0] inst_pc_i,
    input  [31:0] inst_i,
    input         inst_pred_taken_i,
    output        req_inst_o,
    output        redirect_valid_o,
    output [31:0] redirect_pc_o,
    output        invalidate_o,
    input         invalid_complete_i,
    output        ifetch_hold_o,      // fence.i: hold I-cache refills until the D-cache writeback walk ends

    // Control-flow resolution feedback to the frontend predictor/BTB
    output        resolve_valid_o,
    output        resolve_is_branch_o,
    output        resolve_is_jump_o,
    output        resolve_taken_o,
    // (v92) the three raw compares of the branch unit {ltu, lt, eq} and resolve_taken_o for each of
    // their eight values: resolve_taken_o == resolve_taken_d_o[resolve_cmp_o]
    output [2:0]  resolve_cmp_o,
    output [7:0]  resolve_taken_d_o,
    output [31:0] resolve_pc_o,
    output [31:0] resolve_target_o,

    // D-Cache & AXI Interfaces
    output [31:0] dbus_rm_addr, 
	input dbus_rm_rdy, 
	input [255:0] dbus_rm_data,
    input dbus_rm_success, 
	input dbus_rm_complete, 
	output dbus_rm_vld,
    input dbus_wm_rdy, 
	output [255:0] dbus_wm_data, 
	output dbus_wm_vld,
    input dbus_wm_success, 
	input dbus_wm_complete,

    output m_axi_lite_awvalid, 
	input m_axi_lite_awready, 
	output [31:0] m_axi_lite_awaddr,
    output m_axi_lite_wvalid, 
	input m_axi_lite_wready, 
	output [31:0] m_axi_lite_wdata,
    output [ 3:0] m_axi_lite_wstrb, 
	input m_axi_lite_bvalid, 
	output m_axi_lite_bready,
    input [ 1:0] m_axi_lite_bresp, 
	output m_axi_lite_arvalid, 
	input m_axi_lite_arready,
    output [31:0] m_axi_lite_araddr, 
	input m_axi_lite_rvalid, 
	output m_axi_lite_rready,
    input [31:0] m_axi_lite_rdata, 
	input [ 1:0] m_axi_lite_rresp,

    // NPU Interface
    output [31:0] rs1_o, 
	output [31:0] rs2_o, 
	input [31:0] NPU_out,
    output NPU_start, 
	input NPU_done, 
	output [ 3:0] funct3_o, 
	output [31:0] funct7_o,

	// NPU -> D-cache coherence (Final Project): write back + invalidate the whole D-cache
	input         npu_flush_req_i,   // held high by the NPU until npu_flush_ack_o
	output reg    npu_flush_ack_o    // one-cycle pulse: the walk has finished
);

wire EX_done, EX_pc_valid_out, EX_is_br_out, EX_is_j_out, br_taken, EX_fetch_invalid_out;
wire [31:0] ALU_out, EX_pc_out, EX_pc_p4_out;
// (Final Project, timing, v85) the ALU result and the multiplier result in parts, the operands of
// the multiplier / divider; ALU_out and MUL_DIV_out are only read by the simulation checks now
wire [31:0] ALU_add, ALU_sh, ALU_ar, ALU_lg, EX_mul_op1, EX_mul_op2;
wire        ALU_is_sh, ALU_is_add, ALU_is_lt;
wire [31:0] MUL_hi, MUL_lo, DIV_res;
wire        MUL_high, MUL_sel_div;
wire        v85_bad;      // simulation only, see the end of the file
wire        ID_pred_taken_out, EX_pred_taken_out;
wire EX_ras_predicted_out;
wire [31:0] EX_ras_predicted_pc_out;
wire EX_jalr_target_valid_out;
wire [31:0] EX_jalr_target_out;

wire EX_is_impl_out, EX_reg_wr_en_out, EX_mem_rd_en_out, EX_mem_wr_en_out;
wire EX_is_MUL_DIV_out, EX_is_csr_out, EX_is_npu_out;
wire [31:0] EX_inst_out, EX_imm_out, EX_fwd_data1, EX_fwd_data2;
wire [4:0]  EX_rd_out, EX_rs1_out, EX_rs2_out, EX_rs3_out;
wire [2:0]  EX_reg_w_sel_out, EX_cmp_op_out, EX_MUL_DIV_ctrl_out;
wire [3:0]  EX_mem_ctrl_out, EX_ALU_ctrl_out;
wire [11:0] EX_csr_addr_out;
wire [1:0]  EX_bypass_sel_out;
wire EX_start, MUL_DIV_start, mem_req, MUL_done, DIV_done;
wire NPU_start_raw;
wire [31:0] MUL_DIV_out, bypass_out, csr_rd_data;
wire [31:0] EX_mem_addr_out, EX_mem_data_wr_out;
wire [3:0]  EX_mem_mask_out;
wire        EX_mem_cacheable_out;

wire        MEM_reg_wr_en, MEM_mem_rd_en;
wire [31:0] MEM_result;
wire [4:0]  MEM_rd;

wire ID_reads_pending_load;
wire [3:0] ID_lu;             // (v87) the same hazard as four nets, see ID_reads_pending_load
wire mem_pending_now_or_soon, buffer_valid, buffer_pending_now_or_soon;

// A RAS-predicted jalr (see RAS.v) only needs the real EX-verified flush
// when the prediction was actually wrong. A non-predicted jal/jalr
// (ras_predicted_out=0, e.g. no RAS entry, RAS overflow, or a plain jal)
// keeps today's unconditional-flush behavior exactly as before -- this
// only ever *removes* flushes RAS already verified were unnecessary, never
// adds new ones.
//
// Deliberately compares against EX_jalr_target_out (ID's cheap,
// hazard-checked speculative target -- see id_jalr_target/id_rs1_hazard
// above), NOT ALU_out/control_target: the first version of this compared
// against ALU_out directly, which needs ForwardUnit's compare + the ALU's
// carry-chain adder to settle first. Since this feeds br_flush's
// *condition* (not just redirect_pc_o's value, which already tolerated
// ALU_out's latency safely), that put ALU_out on the path to
// redirect_valid_o -- which fans out to the whole 16-deep frontend
// instruction buffer's flush logic -- and blew timing by -2.8ns (1808
// failing endpoints) when first tried. When EX_jalr_target_valid_out is 0
// (ID detected a same-cycle rs1 hazard, so its early read couldn't be
// trusted), force a flush rather than trust a possibly-stale target --
// exactly the "unsure -> fall back to always flush" rule this was designed
// around. redirect_pc_o's actual VALUE still comes from control_target
// (ALU_out) either way (see below) -- only the flush *decision* changed,
// and only for RAS-predicted returns.
// EX_done is a 1-cycle pulse, and EX_en is derived straight from it
// (PipelineCtrl.v: EX_en = ~EX_own_stall = EX_done) -- mem_busy only ever
// gates admission (pc_en/ID_en) and EX_clear, never EX_en itself, so the
// instruction always departs EX on the exact cycle EX_done fires. No latch
// is needed here.
wire        control_resolved = EX_pc_valid_out && EX_done &&
                               (EX_is_br_out || EX_is_j_out);
// (Final Project, timing, v80) a register now (Exec.v reg_is_jalr); the original:
//   EX_is_jalr = EX_is_j_out && ((EX_inst_out & `INST_JALR_MASK) == `INST_JALR)
wire        EX_is_jalr;
wire        control_taken;       // (v92) EX_is_j_out || (EX_is_br_out && br_taken), as ct_d[br_cmp] below
// (Final Project, timing) br_taken is the last signal of the cycle: WB / MEM result -> EX forward
// mux -> 32-bit compare. Everything that was computed from it in series (direction miss ->
// mispredict -> redirect_flush -> EX_clear / ID_en / ID_clear -> the D / CE logic of the stage
// registers, ten logic levels) is now prepared from registers for each of the eight values of the
// three raw compares br_cmp = {ltu, lt, eq} (br_taken == br_taken_d[br_cmp], BranchUnit.v) and
// selected by br_cmp in one mux. The functions are the original expressions, evaluated per value.
wire [2:0]  br_cmp;
wire [7:0]  br_taken_d;
// (Final Project, timing, v98) The selects are one bit now: br_t is the compare the instruction in
// EX uses (BranchUnit.v cmp_t_o), and every table X below depends on br_cmp only through that bit,
// so X[br_cmp] == br_t ? X[7] : X[0]. Three compare chains and an 8:1 mux per consumer became one
// chain and one LUT. br_cmp and br_taken are only read by the simulation checks now.
wire        br_t;
wire        br_t2;           // (v102) == br_t, from a second compare chain (BranchUnit.v)
wire        br_t3;           // (v103) == br_t, from a third compare chain: the BTB update only
// (Final Project, timing, v92) control_taken in the same form: its value for each of the eight
// values of br_cmp, from registers (jump / branch flags, compare operation), selected by br_cmp.
// It was EX_is_j_out || (EX_is_br_out && br_taken); br_taken == br_taken_d[br_cmp] (BranchUnit.v).
// The BTB gets ct_d and br_cmp and selects its counter write data the same way (BTB.sv).
(* keep = "true" *) wire [7:0] ct_d;
genvar cti;
generate for (cti = 0; cti < 8; cti = cti + 1) begin : g_ct
    assign ct_d[cti] = EX_is_j_out || (EX_is_br_out && br_taken_d[cti]);
end endgenerate
assign control_taken = br_t ? ct_d[7] : ct_d[0];     // (v98) == ct_d[br_cmp]
`ifdef FP_FWD_SHADOW
wire v92_bad = control_taken !== (EX_is_j_out || (EX_is_br_out && br_taken));
always @(posedge clk) if (rst_n && v92_bad)
    $display("V92 SHADOW MISMATCH t=%0t control_taken %b (j %b br %b taken %b cmp %b d %b)", $time,
             control_taken, EX_is_j_out, EX_is_br_out, br_taken, br_cmp, br_taken_d);
`endif
// (Final Project, timing, v85) from the adder of the ALU, not from its result mux: every branch
// and jump has ALU_ADD (Control.v), so this is ALU_out in every cycle in which control_target is
// used (control_resolved), and the shifters are no longer in front of the redirect pc / the BTB.
wire [31:0] control_target = {ALU_add[31:2], 2'b00};
wire [31:0] control_next_pc = control_taken ? control_target : EX_pc_p4_out;

// Conditional branches compare only the predicted and resolved directions.
// Direct JAL targets are invariant, so a BTB hit needs no EX target compare.
// JALR is excluded from the BTB and uses the separate RAS prediction.
wire EX_jalr_mispredicted = EX_ras_predicted_out &&
    (!EX_jalr_target_valid_out ||
     ({EX_jalr_target_out[31:2], 2'b0} != EX_ras_predicted_pc_out));
wire EX_jalr_needs_flush = EX_is_jalr &&
    (!EX_ras_predicted_out || EX_jalr_mispredicted);
// (Final Project, timing, v89) Was EX_pc_valid_out && EX_done && EX_fetch_invalid_out. EX_done is 1
// in every cycle in which a valid instruction with fetch_invalid is in EX:
//   * fence finishes in its first EX cycle through the bypass unit (bypass_sel = 1, Control.v),
//   * fence.i is a memory operation and finishes in its first EX cycle through mem_req,
//   * sfence.vma is not implemented (!is_impl gives EX_done),
//   * `started` is 0 in the first EX cycle of every instruction (the enable that loads the
//     instruction clears it), so that first cycle is the only one.
// So the EX_done term is dropped (checked against the original expression in every simulated
// cycle, fencei_flush_ref below). EX_done carries NPU_done, a register of the NPU:
//   NPU_done -> EX_done (three LUT levels) -> invalidate_o -> I-cache / fetch FSMs -> CE of the pc
// was the worst path of the 110 MHz build of v85; invalidate_o is one LUT behind two EX registers
// now.
wire fencei_flush = EX_pc_valid_out && EX_fetch_invalid_out;
`ifdef FP_FWD_SHADOW
wire fencei_flush_ref = EX_pc_valid_out && EX_done && EX_fetch_invalid_out;
wire v89_bad = fencei_flush !== fencei_flush_ref;
always @(posedge clk) if (rst_n && v89_bad)
    $display("V89 SHADOW MISMATCH t=%0t fencei_flush %b ref %b (valid %b done %b fetch_invalid %b)", $time,
             fencei_flush, fencei_flush_ref, EX_pc_valid_out, EX_done, EX_fetch_invalid_out);
`endif

// (Final Project, timing, v67) EX_done is itself a late signal (the unit done flags of the
// instruction in EX), and it sat at the head of EX_clear / ID_clear / the RAS clear:
//   EX_done -> EX_has_result -> buffer_wr_en -> buffer_pending -> ras_clear -> RAS fire ->
//   ras_predict_valid -> ID_clear -> the D inputs of the ID registers.
// None of those clears is observed while EX_done = 0:
//   * PipelineRegister's clear is subordinate to its enable, and every register that takes
//     EX_clear is enabled by EX_en = EX_done;
//   * the ID registers are enabled by ID_en, and ID_en = 1 implies EX_done = 1 (both terms of
//     ID_en, ~admit_stall and redirect_flush, contain EX_done);
//   * the RAS acts on fire = EX_en & ~clear.
// So the clears are computed with EX_done taken as 1 (the *_x signals below); they equal the
// original expressions in every cycle in which they are used. The enables, the frontend
// redirect and everything on the MEM side keep the original signals.
wire control_resolved_x = EX_pc_valid_out && (EX_is_br_out || EX_is_j_out);
wire fencei_flush_x     = EX_pc_valid_out && EX_fetch_invalid_out;

// per value of br_cmp: direction miss, mispredict, redirect_flush
//
// (Final Project, timing, v80) Everything in these three vectors except EX_done is a function of
// EX registers of the instruction in EX (valid, is_br / is_j / is_jalr, cmp_op, the two
// predictions, the jalr target compare, fetch_invalid): three to eight LUT levels (the 30-bit
// target compare) between those registers and the br_cmp select, at the head of
//   EX register -> mispredict -> redirect_flush -> EX_clear / ID_en / ID_clear -> D / CE logic.
// The two vectors without EX_done are now computed in ID from the values those registers are
// loaded with, and registered with the same enable and clear (EX_dmx_q / EX_rfx_q, at the end of
// this file):
//   EX_dmx_q[k] == control_resolved_x && control_direction_miss[k]
//   EX_rfx_q[k] == redirect_flush_x[k]
// in every cycle, so the vectors below are the original ones (checked in every simulated cycle
// against the original expressions, kept under FP_FWD_SHADOW).
reg  [7:0] EX_dmx_q;
reg  [7:0] EX_rfx_q;
(* keep = "true" *) wire [7:0] mispredict_d     = {8{EX_done}} & EX_dmx_q;
(* keep = "true" *) wire [7:0] redirect_flush_d = {8{EX_done}} & EX_rfx_q;
wire [7:0] redirect_flush_x = EX_rfx_q;             // redirect_flush_d with EX_done = 1
`ifdef FP_FWD_SHADOW
wire [7:0] mispredict_d0, redirect_flush_d0, redirect_flush_x0;
genvar bci;
generate for (bci = 0; bci < 8; bci = bci + 1) begin : rf_g
    wire control_direction_miss =
        (EX_is_br_out && (EX_pred_taken_out != br_taken_d[bci])) ||
        (EX_is_j_out && !EX_is_jalr && !EX_pred_taken_out) ||
        EX_jalr_needs_flush;
    assign mispredict_d0[bci] = control_resolved &&
                               control_direction_miss;
    assign redirect_flush_d0[bci] = mispredict_d0[bci] | fencei_flush_ref;
    assign redirect_flush_x0[bci] = (control_resolved_x && control_direction_miss) | fencei_flush_x;
end endgenerate
reg cf_shadow_err;
always @(posedge clk) if (rst_n && m_PipelineCtrl.v87_bad)
    $display("V87 SHADOW MISMATCH t=%0t which=%b lu=%b hazard=%b busy=%b bvx=%b", $time, m_PipelineCtrl.v87_which,
             ID_lu, ID_reads_pending_load, mem_pending_now_or_soon, buffer_pending_x);
wire id_jalr_ne_chk;      // the carry-free target compare against the plain one, see below
wire id_memop_chk;        // the early-decoded mem-op flag against the original expression
wire v96_bad;             // (v96) see the end of the file
wire v98_bad;             // (v98) the one-bit selects against the selects by br_cmp, see below
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) cf_shadow_err <= 1'b0;
    else if (mispredict_d !== mispredict_d0 || redirect_flush_d !== redirect_flush_d0 ||
             redirect_flush_x !== redirect_flush_x0 || id_jalr_ne_chk || id_memop_chk || v85_bad ||
             m_PipelineCtrl.v87_bad || v89_bad || v90_bad || v92_bad || v93_bad || v96_bad || v98_bad) begin
        if (!cf_shadow_err)
            $display("CF SHADOW ERR t=%0t md=%02x/%02x rfd=%02x/%02x rfx=%02x/%02x ne=%b", $time,
                     mispredict_d, mispredict_d0, redirect_flush_d, redirect_flush_d0,
                     redirect_flush_x, redirect_flush_x0, id_jalr_ne_chk);
        cf_shadow_err <= 1'b1;
    end
end
`endif
wire control_mispredict = br_t ? mispredict_d[7] : mispredict_d[0];     // (v98) == mispredict_d[br_cmp]

(* max_fanout = 32 *) wire redirect_flush = br_t ? redirect_flush_d[7] : redirect_flush_d[0];   // (timing) replicated
`ifdef FP_FWD_SHADOW
// simulation only (v98), every cycle: each select by the one compare bit against the select by the
// three raw compares, and the compare itself against the plain ones
wire [4:0] v98_which = {m_EX.m_Branch.t_bad, m_PipelineCtrl.v98_bad,
                        redirect_flush !== redirect_flush_d[br_cmp],
                        control_mispredict !== mispredict_d[br_cmp],
                        control_taken !== ct_d[br_cmp]};
assign v98_bad = |v98_which;
always @(posedge clk) if (rst_n && v98_bad)
    $display("V98 SHADOW MISMATCH t=%0t which=%b pc=%b cmp=%b t=%b ct_d=%b md=%b rfd=%b", $time, v98_which,
             m_PipelineCtrl.v98_which, br_cmp, br_t, ct_d, mispredict_d, redirect_flush_d);
`endif

// RAS speculative redirect -- see RAS.v's header comment for why this is
// guaranteed mutually exclusive with redirect_flush firing the same cycle.
wire ras_predict_valid;
wire [31:0] ras_predict_pc;
wire ras_predict_pre;        // (v67) ras_predict_valid without the fire term (RAS.v)
wire buffer_pending_x;       // (v67) buffer_pending_now_or_soon with EX_done = 1

// EX_done says three things at once: "my unit finished", "I am a bubble" and
// "I am an illegal instruction" -- see Exec.v's EX_done_o. EX_has_result pulls
// the first meaning back out, which is what the EX/MEM boundary needs so a
// bubble is never captured as a valid instruction.
wire EX_has_result = EX_done && EX_pc_valid_out && EX_is_impl_out;

// All flow control lives in PipelineCtrl; these are the raw conditions it
// works from, and the enables/clears it hands back.
wire pc_en, ID_en, ID_clear, EX_en, MEM_en, MEM_clear, WB_en, WB_clear;
wire ID_en2;                     // (v103) == ID_en, see PipelineCtrl.v
// (v98) ID_clear == br_t ? ID_clear_c1 : ID_clear_c0; the ID registers take it in this form and
// fold the select into their D logic (ID_Reg.v PipelineRegisterT)
wire ID_clear_c1, ID_clear_c0;
// (timing) the control registers of EX (see Exec.v)
// (v74) EX_clear comes in two parts (PipelineCtrl.v), which Exec.v ORs in the D logic of its
// registers; EX_clear itself is the value both parts stand for
(* max_fanout = 64 *) wire EX_clear_rf;
wire EX_clear_ab;
wire EX_clear = EX_clear_rf | EX_clear_ab;
wire ras_clear;

// (Final Project, timing, v102) the redirect outputs select by br_t2, the same bit from the second
// compare chain: br_t (78 loads) -> redirect_flush -> pc select -> redir_pc_q failed in the 130 MHz
// build of v100 (-0.167). The values are redirect_flush, control_mispredict and control_taken
// (control_next_pc) with br_t2 in place of br_t.
wire rf_t2 = br_t2 ? redirect_flush_d[7] : redirect_flush_d[0];
wire cm_t2 = br_t2 ? mispredict_d[7] : mispredict_d[0];
wire ct_t2 = br_t2 ? ct_d[7] : ct_d[0];
assign redirect_valid_o = rf_t2 | ras_predict_valid;
assign redirect_pc_o    = rf_t2
    ? ((cm_t2 & ct_t2) ? control_target : EX_pc_p4_out)
    : ras_predict_pc;
`ifdef FP_FWD_SHADOW
// simulation only (v102), every cycle: the second compare bit against the first, the outputs
// against their form with br_t (the v85 check compares redirect_pc_o with the original as well)
wire v102_bad = br_t2 !== br_t || m_EX.m_Branch.t2_bad ||
                redirect_valid_o !== (redirect_flush | ras_predict_valid) ||
                redirect_pc_o !== (redirect_flush ? (control_mispredict ? control_next_pc : EX_pc_p4_out) : ras_predict_pc);
wire v103_bad = br_t3 !== br_t || m_EX.m_Branch.t3_bad || ID_en2 !== ID_en;
always @(posedge clk) if (rst_n && v103_bad)
    $display("V103 SHADOW MISMATCH t=%0t br_t %b br_t3 %b ID_en %b ID_en2 %b", $time, br_t, br_t3, ID_en, ID_en2);
always @(posedge clk) if (rst_n && v102_bad)
    $display("V102 SHADOW MISMATCH t=%0t br_t %b br_t2 %b valid %b pc %h", $time, br_t, br_t2, redirect_valid_o, redirect_pc_o);
`endif

assign invalidate_o = fencei_flush;

// fence.i redirects/invalidates the I-cache from EX, but the stored code may still
// sit dirty in the D-cache: block I-cache refills until MEM's clean_all walk is done.
// Plain fence also sets fetch_invalid but never reaches the walk, so it is excluded.
wire EX_is_fencei = (EX_mem_ctrl_out == 4'b0110);
wire dcache_clean_done;
wire dcache_clean_done_raw;
reg  fencei_wait;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n)                           fencei_wait <= 1'b0;
    else if (fencei_flush & EX_is_fencei) fencei_wait <= 1'b1;
    else if (dcache_clean_done)           fencei_wait <= 1'b0;
end
assign ifetch_hold_o = fencei_wait;

// Never allocate/train JALR in the predictor or BTB. Its dynamic target is
// resolved by the forwarded ALU operands in EX on every execution.
assign resolve_valid_o     = control_resolved && !EX_is_jalr;
assign resolve_is_branch_o = control_resolved && EX_is_br_out;
assign resolve_is_jump_o   = control_resolved && EX_is_j_out && !EX_is_jalr;
assign resolve_taken_o     = control_taken;
assign resolve_cmp_o       = {3{br_t3}};     // (v103) br_t3      // (v98) the BTB selects by bit 0 between entries 0 and 7
assign resolve_taken_d_o   = ct_d;
assign resolve_pc_o        = EX_pc_out;
assign resolve_target_o    = control_target;

PipelineCtrl m_PipelineCtrl(
    .redirect_flush_x_i (redirect_flush_x), .br_cmp_i (br_cmp), .br_t_i (br_t), .br_t2_i (br_t2), .inst_rdy_i     (inst_rdy_i),
    .EX_done        (EX_done), .EX_has_result  (EX_has_result),
    .mem_busy_i     (mem_pending_now_or_soon), .mem_busy_reg_i (mem_busy),
    .mem_writeback_valid_i (mem_writeback_valid),
    .buffer_valid_i (buffer_pending_now_or_soon), .buffer_valid_x_i (buffer_pending_x), .ID_is_mem_op_i (ID_is_mem_op),
    .mem_confirmed_hit_i (mem_confirmed_hit),
    .ID_load_use_hazard_i (ID_reads_pending_load), .ID_lu_i (ID_lu),
    .ras_pre_i (ras_predict_pre),

    .req_inst_o (req_inst_o),
    .pc_en      (pc_en),
    .ID_en      (ID_en),  .ID_en2 (ID_en2), .ID_clear  (ID_clear), .ID_clear_c1 (ID_clear_c1), .ID_clear_c0 (ID_clear_c0),
    .EX_en      (EX_en),  .EX_clear_rf (EX_clear_rf), .EX_clear_ab (EX_clear_ab),
    .MEM_en     (MEM_en), .MEM_clear (MEM_clear),
    .WB_en      (WB_en),  .WB_clear  (WB_clear),
    .ras_clear_o (ras_clear)
);

wire        ID_pc_valid_out;
wire [31:0] ID_pc_out, ID_pc_p4_out, ID_inst_out, decode_imm;
wire [4:0]  decode_rs1, decode_rs2, decode_rs3, decode_rd;
wire [11:0] decode_csr_addr;
wire        is_impl, reg_wr_en, mem_wr_en, mem_rd_en, is_j, is_br, ALU_sel1, ALU_sel2, is_MUL_DIV, is_csr, is_npu, fetch_invalid;
wire [2:0]  reg_w_sel, cmp_op, MUL_DIV_ctrl;
wire [3:0]  mem_ctrl, ALU_ctrl;
wire [1:0]  bypass_sel;

wire [31:0] inst_pc_p4 = inst_pc_i + 32'd4;

Decode m_ID(
    .clk             (clk), .rst_n           (rst_n), .en              (ID_en), .en2 (ID_en2), .clear           (ID_clear),
    .clear_t         (br_t), .clear_c1        (ID_clear_c1), .clear_c0        (ID_clear_c0),
    .inst_valid_i    (inst_rdy_i), .pc_i            (inst_pc_i), .pc_p4_i         (inst_pc_p4), .inst_i          (inst_i),
    .pc_valid_o      (ID_pc_valid_out), .pc_o            (ID_pc_out), .pc_p4_o         (ID_pc_p4_out), .inst_o          (ID_inst_out),
    .rs1_o           (decode_rs1), .rs2_o           (decode_rs2), .rs3_o           (decode_rs3), .rd_o            (decode_rd),
    .csr_addr_o      (decode_csr_addr), .imm_o           (decode_imm), .reg_wr_en_o     (reg_wr_en), .reg_w_sel_o     (reg_w_sel),
    .mem_wr_en_o     (mem_wr_en), .mem_rd_en_o     (mem_rd_en), .mem_ctrl_o      (mem_ctrl), .is_j_o          (is_j),
    .is_br_o         (is_br), .cmp_op_o        (cmp_op), .ALU_ctrl_o      (ALU_ctrl), .ALU_sel1_o      (ALU_sel1),
    .ALU_sel2_o      (ALU_sel2), .is_MUL_DIV_o    (is_MUL_DIV), .MUL_DIV_ctrl_o  (MUL_DIV_ctrl), .is_csr_o        (is_csr),
    .is_npu_o        (is_npu), .bypass_sel_o    (bypass_sel), .fetch_invalid_o (fetch_invalid), .is_impl_o       (is_impl)
);

// en reuses EX_en so the stack only mutates -- and ras_predict_valid only
// pulses -- on the exact cycle ID's content is genuinely captured into EX
// (see RAS.v's header comment). clear uses ras_clear, a pessimistic version
// of EX_clear with the mem_confirmed_hit_i-dependent (dcache-tag-compare-
// depth) term dropped -- see PipelineCtrl.v's ras_clear_o comment for the
// safety argument (never less restrictive than EX_clear, so no double-fire
// risk; the only cost is an occasional missed prediction, never a wrong
// execution result, since EX_jalr_mispredicted's fallback still applies).
RAS m_RAS(
    .clk        (clk), .rst_n      (rst_n),
    .en         (EX_en), .clear      (ras_clear),
    .id_valid   (ID_pc_valid_out), .id_inst    (ID_inst_out),
    .id_rd      (decode_rd), .id_rs1     (decode_rs1),
    .id_pc_p4   (ID_pc_p4_out),
    .predict_valid_o (ras_predict_valid), .predict_pc_o    (ras_predict_pc),
    .predict_pre_o   (ras_predict_pre)
);

// Prediction metadata follows the same enables and clears as the instruction
// itself through ID and EX.  The EX copy is therefore the prediction that was
// actually made when this exact control-flow instruction was fetched.
PipelineRegisterT #(.WIDTH(1)) m_ID_pred_taken (       // (v98) ID_clear folded into the D logic
    .clk(clk), .rst_n(rst_n), .t(br_t), .c1(ID_clear_c1), .c0(ID_clear_c0), .en(ID_en),
    .data_i(inst_pred_taken_i), .data_o(ID_pred_taken_out)
);

// Whether the instruction currently sitting in ID (the next admission
// candidate) is itself a mem op -- PipelineCtrl needs this to keep blocking
// admission of a second mem op while an earlier one is still in flight,
// UNLESS the earlier one is a confirmed cache hit (mem_confirmed_hit, see
// MEM.v): a hit retires on a fixed, known schedule, so a second mem op can
// ride the exact same drain timing the buffer-based non-mem relaxation
// already uses, without needing its own buffer slot. A miss still fully
// serializes, since its duration is unknown. Gated on ID_pc_valid_out so a
// bubble/invalid ID slot never reads as a false positive.
// (Final Project, timing) The flag used to be decoded from the instruction register of ID
// (4 logic levels) in front of the admission logic that drives ID_en / EX_en. It is now decoded
// one stage early: a second copy of the decoder looks at the instruction that is about to enter
// ID_Reg, and the result is registered with ID_Reg's own en / clear. Both registers load in the
// same cycles from the same instruction, so  ID_memop_q == the original expression  at all times
// (checked every cycle in simulation, FP_FWD_SHADOW).
wire        pd_mem_wr_en, pd_mem_rd_en;
wire [3:0]  pd_mem_ctrl;
Control m_ID_predec (
    .inst(inst_i),
    .reg_wr_en_o(), .reg_w_sel_o(),
    .mem_wr_en_o(pd_mem_wr_en), .mem_rd_en_o(pd_mem_rd_en), .mem_ctrl_o(pd_mem_ctrl),
    .is_j_o(), .is_br_o(), .cmp_op_o(), .ALU_ctrl_o(), .ALU_sel1_o(), .ALU_sel2_o(),
    .is_MUL_DIV_o(), .MUL_DIV_ctrl_o(), .is_csr_o(), .csr_addr_o(), .is_npu_o(),
    .bypass_sel_o(), .fetch_invalid_o(), .is_impl_o()
);
wire ID_memop_d = inst_rdy_i & (pd_mem_wr_en | pd_mem_rd_en |
    (pd_mem_ctrl[1:0] == 2'b11) | (pd_mem_ctrl[2:1] == 2'b11));
wire ID_memop_q;
PipelineRegisterT #(.WIDTH(1)) m_ID_memop (            // (v98) ID_clear folded into the D logic
    .clk(clk), .rst_n(rst_n), .t(br_t), .c1(ID_clear_c1), .c0(ID_clear_c0), .en(ID_en),
    .data_i(ID_memop_d), .data_o(ID_memop_q)
);
wire ID_is_mem_op = ID_memop_q;
`ifdef FP_FWD_SHADOW
assign id_memop_chk = (ID_is_mem_op !== (ID_pc_valid_out & (mem_wr_en | mem_rd_en |
    (mem_ctrl[1:0] == 2'b11) | (mem_ctrl[2:1] == 2'b11))));
`endif

// Whether the ID candidate has a genuine load-use hazard against a pending
// load, checked against BOTH of the two places that load's rd can be sitting
// depending on the exact cycle:
//   - EX_rd_out/EX_mem_rd_en_out: the load is STILL live in EX this cycle,
//     about to depart into EX_MEM_Reg on this same edge -- the same "now or
//     soon" gap as mem_pending_now_or_soon/buffer_pending_now_or_soon (see
//     PipelineCtrl.v): a candidate sitting in ID gets admitted on the exact
//     cycle the load departs, one cycle before MEM_rd below would show it.
//   - MEM_rd/MEM_mem_rd_en: EX_MEM_Reg's held output, once the load has
//     actually moved there and is being held for the rest of its in-flight
//     window.
// Both gated on "is this actually a load" (mem_rd_en, not mem_wr_en/CBO/
// fence.i -- those never write a register, matching the same "was this a
// load" test the wb_* mux uses on completion) and rd!=x0 (reading x0 is
// never a real dependency). The traditional model never had to check this at
// all, since nothing could reach EX while a mem op was in flight; the buffer
// scheme's admission relaxation is exactly what can now put a genuinely
// dependent instruction in front of EX.
assign ID_reads_pending_load = ID_pc_valid_out & (
    (EX_mem_rd_en_out & (EX_rd_out != 5'd0) &
        ((decode_rs1 == EX_rd_out) | (decode_rs2 == EX_rd_out) | (decode_rs3 == EX_rd_out))) |
    (MEM_mem_rd_en & (MEM_rd != 5'd0) &
        ((decode_rs1 == MEM_rd) | (decode_rs2 == MEM_rd) | (decode_rs3 == MEM_rd)))
);
// (Final Project, timing, v87) The expression above is only the reference of the simulation check
// now (PipelineCtrl.v). The hazard goes to PipelineCtrl as four nets, each one or two LUTs behind
// registers (ID instruction, EX / MEM rd and load flag):
//   ID_lu[0] / ID_lu[2]: one of rs1, rs2, rs3 of the valid instruction in ID equals the rd in
//                        EX / MEM (low three bits and high two bits compared side by side)
//   ID_lu[1] / ID_lu[3]: EX / MEM holds a load with rd != x0
//   ID_reads_pending_load == (ID_lu[0] & ID_lu[1]) | (ID_lu[2] & ID_lu[3])
(* keep = "true" *) wire [2:0] lu_ex_lo  = {decode_rs3[2:0] == EX_rd_out[2:0],
                                            decode_rs2[2:0] == EX_rd_out[2:0],
                                            decode_rs1[2:0] == EX_rd_out[2:0]};
(* keep = "true" *) wire [2:0] lu_ex_hi  = {3{ID_pc_valid_out}} &
                                           {decode_rs3[4:3] == EX_rd_out[4:3],
                                            decode_rs2[4:3] == EX_rd_out[4:3],
                                            decode_rs1[4:3] == EX_rd_out[4:3]};
(* keep = "true" *) wire [2:0] lu_mem_lo = {decode_rs3[2:0] == MEM_rd[2:0],
                                            decode_rs2[2:0] == MEM_rd[2:0],
                                            decode_rs1[2:0] == MEM_rd[2:0]};
(* keep = "true" *) wire [2:0] lu_mem_hi = {3{ID_pc_valid_out}} &
                                           {decode_rs3[4:3] == MEM_rd[4:3],
                                            decode_rs2[4:3] == MEM_rd[4:3],
                                            decode_rs1[4:3] == MEM_rd[4:3]};
(* keep = "true" *) wire lu_ex_m   = |(lu_ex_lo  & lu_ex_hi);
(* keep = "true" *) wire lu_mem_m  = |(lu_mem_lo & lu_mem_hi);
(* keep = "true" *) wire lu_ex_ld  = EX_mem_rd_en_out & (EX_rd_out != 5'd0);
(* keep = "true" *) wire lu_mem_ld = MEM_mem_rd_en & (MEM_rd != 5'd0);
assign ID_lu = {lu_mem_ld, lu_mem_m, lu_ex_ld, lu_ex_m};

wire [31:0] wb_data_in, reg_data1_out, reg_data2_out;
wire        WB_reg_wr_en_out;
wire [4:0]  WB_rd_out;

wire [31:0] reg_data1_nb;        // (v90) rs1 read without the WB write-through, see id_jalr_ne
(* keep = "true" *) wire rd1_byp;   // (v90) WB writes the register rs1 names
wire [31:0] reg_x1, reg_x5;      // (v102) copies of x1 / x5, see jne_allq
Register m_Register(
    .clk        (clk), .rst_n      (rst_n), .wr_en      (WB_reg_wr_en_out),
    .rs1        (decode_rs1), .rs2        (decode_rs2), .rd         (WB_rd_out),
    .data_i     (wb_data_in), .rd_data1_o (reg_data1_out), .rd_data2_o (reg_data2_out),
    .rd_data1_nb_o (reg_data1_nb), .rd_byp1_o (rd1_byp),
    .x1_o (reg_x1), .x5_o (reg_x5)
);

PipelineRegister #(.WIDTH(1)) m_EX_pred_taken (
    .clk(clk), .rst_n(rst_n), .clear(EX_clear), .en(EX_en),
    .data_i(ID_pred_taken_out), .data_o(EX_pred_taken_out)
);

// (Final Project, timing) forward selects of the instruction in ID, see the end of this file
wire [1:0] ID_fwd1_sel, ID_fwd2_sel;

Exec m_EX(
    .clk              (clk), .rst_n            (rst_n), .en               (EX_en), .clear            (EX_clear_rf), .clear_ab (EX_clear_ab),
    .is_impl_i        (is_impl), .pc_valid_i       (ID_pc_valid_out), .inst_i           (ID_inst_out),
    .pc_i             (ID_pc_out), .pc_p4_i          (ID_pc_p4_out), .reg_rd_data1_i   (reg_data1_out),
    .reg_rd_data2_i   (reg_data2_out), .imm_i            (decode_imm), .rd_i             (decode_rd),
    .rs1_i            (decode_rs1), .rs2_i            (decode_rs2), .rs3_i            (decode_rs3),
    .reg_wr_en_i      (reg_wr_en), .reg_w_sel_i      (reg_w_sel), .mem_rd_en_i      (mem_rd_en),
    .mem_wr_en_i      (mem_wr_en), .mem_ctrl_i       (mem_ctrl), .is_j_i           (is_j),
    .is_br_i          (is_br), .ras_predicted_i (ras_predict_valid), .ras_predicted_pc_i (ras_predict_pc),
    .jalr_target_valid_i (id_jalr_target_valid), .jalr_target_i (id_jalr_target),
    .cmp_op_i         (cmp_op), .ALU_sel1_i       (ALU_sel1),
    .ALU_sel2_i       (ALU_sel2), .ALU_ctrl_i       (ALU_ctrl), .is_MUL_DIV_i     (is_MUL_DIV),
    .MUL_DIV_ctrl_i   (MUL_DIV_ctrl), .csr_addr_i       (decode_csr_addr), .is_csr_i         (is_csr),
    .is_npu_i         (is_npu), .bypass_sel_i     (bypass_sel), .fetch_invalid_i  (fetch_invalid),
    .MEM_rd_i         (MEM_rd), .MEM_reg_wr_en_i  (MEM_reg_wr_en), .MEM_fwd_data_i   (MEM_result),
    .WB_rd_i          (WB_rd_out), .WB_reg_wr_en_i   (WB_reg_wr_en_out), .wb_data_i        (wb_data_in),
    .fwd1_sel_i       (ID_fwd1_sel), .fwd2_sel_i       (ID_fwd2_sel),

    .is_impl_o        (EX_is_impl_out), .pc_valid_o       (EX_pc_valid_out), .inst_o           (EX_inst_out), .is_jalr_o (EX_is_jalr),
    .pc_o             (EX_pc_out), .pc_p4_o          (EX_pc_p4_out), .reg_fwd_data1_o  (EX_fwd_data1), .reg_fwd_data2_o  (EX_fwd_data2),
    .mul_op1_o        (EX_mul_op1), .mul_op2_o        (EX_mul_op2),
    .ALU_add_o        (ALU_add), .ALU_sh_o (ALU_sh), .ALU_ar_o (ALU_ar), .ALU_lg_o (ALU_lg),
    .ALU_is_sh_o      (ALU_is_sh), .ALU_is_add_o (ALU_is_add), .ALU_is_lt_o (ALU_is_lt),
    .imm_o            (EX_imm_out), .rd_o             (EX_rd_out), .rs1_o            (EX_rs1_out),
    .rs2_o            (EX_rs2_out), .rs3_o            (EX_rs3_out), .reg_wr_en_o      (EX_reg_wr_en_out),
    .reg_w_sel_o      (EX_reg_w_sel_out), .mem_rd_en_o      (EX_mem_rd_en_out), .mem_wr_en_o      (EX_mem_wr_en_out),
    .mem_ctrl_o       (EX_mem_ctrl_out), .is_j_o           (EX_is_j_out), .is_br_o          (EX_is_br_out),
    .ras_predicted_o  (EX_ras_predicted_out), .ras_predicted_pc_o (EX_ras_predicted_pc_out),
    .jalr_target_valid_o (EX_jalr_target_valid_out), .jalr_target_o (EX_jalr_target_out),
    .br_taken_o       (br_taken), .br_cmp_o (br_cmp), .br_taken_d_o (br_taken_d), .br_t_o (br_t), .br_t2_o (br_t2), .br_t3_o (br_t3), .ALU_ctrl_o       (EX_ALU_ctrl_out), .ALU_o            (ALU_out),
    .is_MUL_DIV_o     (EX_is_MUL_DIV_out), .MUL_DIV_ctrl_o   (EX_MUL_DIV_ctrl_out), .csr_rd_data_o    (csr_rd_data),
    .is_npu_o         (EX_is_npu_out), .bypass_sel_o     (EX_bypass_sel_out), .bypass_o         (bypass_out),
    .fetch_invalid_o  (EX_fetch_invalid_out),
    .mem_addr_o       (EX_mem_addr_out), .mem_mask_o       (EX_mem_mask_out), .mem_data_wr_o    (EX_mem_data_wr_out),
    .mem_cacheable_o  (EX_mem_cacheable_out),

    .EX_start_o       (EX_start), .MUL_DIV_start_o  (MUL_DIV_start), .NPU_start_o      (NPU_start_raw),
    .mem_req_o        (mem_req), .MUL_done_i       (MUL_done), .DIV_done_i       (DIV_done),
    .NPU_done_i       (NPU_done),
    .EX_done_o        (EX_done)
);

// ---- EX/MEM boundary ----
// Whether EX currently holds a load/store/CBO/fence.i, straight off Exec.v's
// own registered decode -- stable for as long as that instruction sits in EX,
// unlike mem_req (which only pulses on the one cycle it was admitted). This
// is what reg_wr_en_i below needs: "is the thing departing EX *right now* a
// mem op", not "did a mem op get admitted at some point in the past".
wire EX_is_mem_op = EX_mem_rd_en_out || EX_mem_wr_en_out ||
    (EX_mem_ctrl_out[1:0] == 2'b11) || (EX_mem_ctrl_out[2:1] == 2'b11);

// Every non-mem result is resolved by the time an instruction leaves EX, so
// the other six result buses still collapse into one here. A load/store is
// different now: EX reports done at request time (mem_req), before
// mem_writeback_value exists, so case 3'b010 below is never actually read --
// reg_wr_en_i is forced off for that departure cycle (see below), and the
// real mem result is picked up later, straight from MEM.v, by the wb_* mux
// further down instead of ever passing through this register.
//
// (Final Project, timing, v79) The same mux, split so that the ALU result -- the last signal of
// the EX stage -- enters behind everything else: EX_other_k is the mux of the other sources
// (registers, or one or two levels behind one), EX_sel_alu_k the decoded select. The original
// was  case (EX_reg_w_sel_out) 0: pc + 4, 1: ALU_out, 2: 0, 3: csr, 5: bypass, 6: MUL_DIV, 7: NPU,
// default: 0.
reg [31:0] EX_other_r;
always @(*) begin
    case (EX_reg_w_sel_out)
        3'b000:  EX_other_r = EX_pc_p4_out;
        3'b010:  EX_other_r = 32'b0; // mem: not ready yet at this cycle, see comment above
        3'b011:  EX_other_r = 32'b0;         // (v98) the CSR read data enters below, see EX_sel_csr_k
        3'b101:  EX_other_r = bypass_out;
        3'b110:  EX_other_r = DIV_res;       // (v85) a product enters below, see EX_sel_mh_k
        3'b111:  EX_other_r = NPU_out;
        default: EX_other_r = 32'b0;   // 1 (the ALU, below) and 4
    endcase
end
// (Final Project, timing, v98) The CSR read data is three LUT levels behind the address bits of the
// instruction in EX (the read mux of CSR.v) and used to enter the first level of the case above:
// CSR address -> read data -> two mux levels -> the lanes below -> EX/MEM result was nine levels
// (+0.040 ns in the 125 MHz build of v97). It enters one level later now, through one LUT of its
// own; the select is decoded from the register only. Same value as the case with csr_rd_data for 3.
(* keep = "true" *) wire [31:0] EX_othern_k  = EX_other_r;
(* keep = "true" *) wire        EX_sel_csr_k = (EX_reg_w_sel_out == 3'b011);
(* keep = "true" *) wire [31:0] EX_other_k   = EX_sel_csr_k ? csr_rd_data : EX_othern_k;
(* keep = "true" *) wire        EX_sel_alu_k = (EX_reg_w_sel_out == 3'b001);
// (Final Project, timing, v85) The result in lanes, == EX_sel_alu_k ? ALU_out : (the case above
// with MUL_DIV_out for 6). The late values enter last, each through one LUT:
//   shift result (three LUT levels behind the operands)          last LUT
//   adder result, and in bit 0 the compare result of SLT / SLTU   last LUT
//   the two halves of the product (behind a 47-bit carry chain)    one LUT before that
//   AND / OR / XOR result and everything else (EX_other_k)        in parallel, before those
// All selects are decoded from registers only (ALU_ctrl, reg_w_sel, the multiplier's own flags).
(* keep = "true" *) wire        EX_sel_sh_k  = EX_sel_alu_k & ALU_is_sh;
(* keep = "true" *) wire        EX_sel_ar_k  = EX_sel_alu_k & ALU_is_add;                  // bits 31:1
(* keep = "true" *) wire        EX_sel_ar0_k = EX_sel_alu_k & (ALU_is_add | ALU_is_lt);   // bit 0
(* keep = "true" *) wire        EX_sel_lg_k  = EX_sel_alu_k;
wire                            EX_sel_mul   = (EX_reg_w_sel_out == 3'b110) & ~MUL_sel_div;
(* keep = "true" *) wire        EX_sel_mh_k  = EX_sel_mul & MUL_high;
(* keep = "true" *) wire        EX_sel_ml_k  = EX_sel_mul & ~MUL_high;
wire [31:0] EX_sel_ar_v = {{31{EX_sel_ar_k}}, EX_sel_ar0_k};
(* keep = "true" *) wire [31:0] EX_o3_k   = EX_sel_lg_k ? ALU_lg : EX_other_k;
(* keep = "true" *) wire [31:0] EX_rest_k = EX_sel_mh_k ? MUL_hi : EX_sel_ml_k ? MUL_lo : EX_o3_k;
wire [31:0] EX_result_r = EX_sel_sh_k ? ALU_sh : ((EX_sel_ar_v & ALU_ar) | (~EX_sel_ar_v & EX_rest_k));

wire        MEM_pc_valid, MEM_is_impl;
wire [31:0] MEM_pc_p4;
wire        MEM_mem_wr_en;
wire [ 3:0] MEM_mem_ctrl;
wire [31:0] MEM_mem_addr, MEM_mem_data_wr, MEM_inst, MEM_rb_data;
wire [ 3:0] MEM_mem_mask;
wire        MEM_mem_cacheable;
wire [ 1:0] MEM_mem_cacheable_x;   // (timing) copies of MEM_mem_cacheable for MEM.v's address mux

// RAS timing fix: whether decode_rs1 is safe to trust as already-correct in
// ID's raw (unforwarded) regfile read. Only EX and MEM producers are
// hazards -- ForwardUnit.v's own header comment documents that the register
// file's negedge write (Register.v) gives WB->ID write-through for free, so
// a producer currently in WB has already committed by the time this same
// cycle's combinational read is captured at the next posedge (matches why
// ID_reads_pending_load above never checks WB_rd either).
wire id_rs1_hazard = (decode_rs1 != 5'd0) &
    ((EX_reg_wr_en_out & (decode_rs1 == EX_rd_out)) |
     (MEM_reg_wr_en    & (decode_rs1 == MEM_rd)));

// Speculative jalr target computed straight off ID's raw register read
// (reg_data1_out, not EX's forwarded reg_fwd_data1_o) -- cheap (one adder,
// no ForwardUnit compare first), but only trustworthy when id_rs1_hazard is
// clear. Only meaningful for a RAS-predicted return (same condition RAS.v
// checks internally); computed unconditionally since gating it would just
// relocate the same mux, not remove it. See EX_jalr_mispredicted below for
// why this exists: comparing against ALU_out directly put ForwardUnit's
// compare + the ALU's carry-chain adder on the path feeding
// redirect_valid_o, which fans out to the whole frontend instruction
// buffer's flush logic and blew timing by -2.8ns when first tried.
wire [31:0] id_jalr_target = reg_data1_out + decode_imm;
wire        id_jalr_target_valid = ~id_rs1_hazard;

// ---- (Final Project, timing, v80) control-flow resolution of the instruction in ID, for
// EX_dmx_q / EX_rfx_q (see mispredict_d above). Each term is the original EX expression with the
// EX register replaced by the value it is loaded with:
//   EX_pc_valid_out -> ID_pc_valid_out      EX_is_br_out / EX_is_j_out -> is_br / is_j
//   EX_is_jalr -> id_is_jalr                br_taken_d -> BranchUnit's function of cmp_op, is_br, is_j
//   EX_pred_taken_out -> ID_pred_taken_out  EX_fetch_invalid_out -> fetch_invalid
//   EX_jalr_target_valid_out -> id_jalr_target_valid
//   EX_ras_predicted_out -> ras_predict_valid = fire & ras_predict_pre with fire = EX_en & ~ras_clear
//     (RAS.v); the registers load only when EX_en = 1, so here it is ras_predict_pre & ~ras_clear
//   {EX_jalr_target_out[31:2], 2'b0} != EX_ras_predicted_pc_out -> id_jalr_ne
// (v90) straight from the instruction word: is_j is "JAL or JALR" (Control.v, is_j_w), so the JALR
// pattern implies it. It used to come behind the is_j net of the decoder (a kept net shared with
// the EX registers: three LUT levels and 5 ns of routing in the 110 MHz build of v87).
(* keep = "true" *) wire id_is_jalr = (ID_inst_out & `INST_JALR_MASK) == `INST_JALR;
`ifdef FP_FWD_SHADOW
wire v90_bad = id_is_jalr !== (is_j && ((ID_inst_out & `INST_JALR_MASK) == `INST_JALR));
always @(posedge clk) if (rst_n && v90_bad)
    $display("V90 SHADOW MISMATCH t=%0t id_is_jalr %b is_j %b inst %h", $time, id_is_jalr, is_j, ID_inst_out);
`endif

// id_jalr_ne == ({id_jalr_target[31:2], 2'b0} != ras_predict_pc) without the adder's carry chain:
// a + b == p (bits 31:2) iff every bit i has a[i] ^ b[i] ^ k[i] == p[i], where k[i] is the carry
// into bit i that follows from bit i - 1 when bit i - 1 of the sum equals p[i - 1]:
// k[i] = a & b | (a ^ b) & ~p (bit i - 1); the carry into bit 2 is the real one (the two low
// bits of the sum are not compared). By induction from bit 2 up, all bits agree exactly when
// the sum equals p.
//
// (Final Project, timing, v90) The compare is done twice, side by side: on the rs1 value of the
// register file without the WB write-through (reg_data1_nb) and on the value WB writes
// (wb_data_in, a register), and the write-through select (rd1_byp) picks one of the two results:
// reg_data1_out == rd1_byp ? wb_data_in : reg_data1_nb. The select used to pick the value in front
// of the compare: WB write enable -> select -> rs1 value -> compare -> EX_dmx_q / EX_rfx_q was 9
// logic levels (second worst path of the 110 MHz build of v87).
// (Final Project, timing, v93) The immediate of the compare is the I-type immediate straight from
// the instruction word. The compare result is only used for a jalr (id_is_jalr, see id_jq_k
// below), and for the jalr opcode decode_imm is exactly this value (Decode.v). decode_imm itself is
// two LUT levels and 3 ns of routing behind the instruction register (opcode -> immediate type ->
// bit): instruction -> decode_imm -> compare -> EX_rfx_q was the only failing path of the 110 MHz
// build of v90.
wire [31:0] jimm = {{20{ID_inst_out[31]}}, ID_inst_out[31:20]};
(* keep = "true" *) wire [31:2] jne_okw;
wire jne_c2w = (wb_data_in[1] & jimm[1]) |
               ((wb_data_in[1] ^ jimm[1]) & wb_data_in[0] & jimm[0]);
assign jne_okw[2] = ((wb_data_in[2] ^ jimm[2] ^ jne_c2w) == ras_predict_pc[2]);
genvar jni;
generate for (jni = 3; jni < 32; jni = jni + 1) begin : jne_g
    wire kw = (wb_data_in[jni-1] & jimm[jni-1]) |
              ((wb_data_in[jni-1] ^ jimm[jni-1]) & ~ras_predict_pc[jni-1]);
    assign jne_okw[jni] = ((wb_data_in[jni] ^ jimm[jni] ^ kw) == ras_predict_pc[jni]);
end endgenerate
(* keep = "true" *) wire jne_allw = &jne_okw;
// (Final Project, timing, v102) The q side (the register file read without the write-through)
// compares the copies of the link registers x1 and x5 (Register.v) instead: ID instruction ->
// register file address (44 loads) -> LUT RAM -> compare -> EX_dmx_q / EX_rfx_q failed in the
// 130 MHz build of v100 (-0.261). The compare result only counts when id_jf_e == 0 (id_dme_k /
// id_rfe_k are all ones otherwise), which needs ras_predict_pre: RAS.v predicts a return only for
// rs1 = x1 or x5 (rs1_is_link on decode_rs1 = ID_inst_out[19:15]). Then rs1 is 5'd1 or 5'd5, bit
// 17 tells which, and reg_data1_nb is that register. Both copies are compared, the bit selects.
function jne_f(input [31:0] a, input [31:0] b, input [31:0] p);    // (a + b)[31:2] == p[31:2]
    integer i;
    reg k, ok;
    begin
        k = (a[1] & b[1]) | ((a[1] ^ b[1]) & a[0] & b[0]);
        ok = ((a[2] ^ b[2] ^ k) == p[2]);
        for (i = 3; i < 32; i = i + 1) begin
            k = (a[i-1] & b[i-1]) | ((a[i-1] ^ b[i-1]) & ~p[i-1]);
            ok = ok & ((a[i] ^ b[i] ^ k) == p[i]);
        end
        jne_f = ok;
    end
endfunction
// (Final Project, timing, v103) per bit with keep, as the w side: in the function form synthesis
// built each 30-bit compare as a serial chain of five LUT6 (RAS stack -> compare -> EX_rfx_q,
// -0.168 ns in the 130 MHz build of v102). jne_f is only used by the simulation check below.
(* keep = "true" *) wire [31:2] jok1, jok5;
wire jc1 = (reg_x1[1] & jimm[1]) | ((reg_x1[1] ^ jimm[1]) & reg_x1[0] & jimm[0]);
wire jc5 = (reg_x5[1] & jimm[1]) | ((reg_x5[1] ^ jimm[1]) & reg_x5[0] & jimm[0]);
assign jok1[2] = ((reg_x1[2] ^ jimm[2] ^ jc1) == ras_predict_pc[2]);
assign jok5[2] = ((reg_x5[2] ^ jimm[2] ^ jc5) == ras_predict_pc[2]);
genvar jli;
generate for (jli = 3; jli < 32; jli = jli + 1) begin : jl_g
    wire k1 = (reg_x1[jli-1] & jimm[jli-1]) | ((reg_x1[jli-1] ^ jimm[jli-1]) & ~ras_predict_pc[jli-1]);
    wire k5 = (reg_x5[jli-1] & jimm[jli-1]) | ((reg_x5[jli-1] ^ jimm[jli-1]) & ~ras_predict_pc[jli-1]);
    assign jok1[jli] = ((reg_x1[jli] ^ jimm[jli] ^ k1) == ras_predict_pc[jli]);
    assign jok5[jli] = ((reg_x5[jli] ^ jimm[jli] ^ k5) == ras_predict_pc[jli]);
end endgenerate
(* keep = "true" *) wire jne_all1 = &jok1;
(* keep = "true" *) wire jne_all5 = &jok5;
(* keep = "true" *) wire jne_allq = ID_inst_out[17] ? jne_all5 : jne_all1;
`ifdef FP_FWD_SHADOW
// simulation only (v102): the q side on the register file read; id_jalr_ne (only read by the check
// below) uses it, and for a predicted return (ras_predict_pre) the two q sides must agree
wire jne_allq_rf = jne_f(reg_data1_nb, jimm, ras_predict_pc);
wire id_jalr_ne = ~(rd1_byp ? jne_allw : jne_allq_rf) | ras_predict_pc[1] | ras_predict_pc[0];
always @(posedge clk) if (rst_n && ras_predict_pre && jne_allq !== jne_allq_rf)
    $display("V102 SHADOW MISMATCH t=%0t return check: q %b rf %b inst %h x1 %h x5 %h", $time, jne_allq, jne_allq_rf,
             ID_inst_out, reg_x1, reg_x5);
// simulation only, every cycle: the carry-free compare against the plain one on the same immediate
// (any instruction word), and the immediate against the decoder's for a jalr
wire [31:0] jne_sum = reg_data1_out + jimm;
assign id_jalr_ne_chk = (id_jalr_ne !== ({jne_sum[31:2], 2'b0} != ras_predict_pc)) ||
                        (id_is_jalr && jimm !== decode_imm);
`endif

// EX_jalr_needs_flush = EX_is_jalr && (!EX_ras_predicted_out || EX_jalr_mispredicted)
//                     = EX_is_jalr && (!ras_predicted || !target_valid || target != predicted)
// in ID: id_is_jalr && (ras_clear || id_jf_y); ras_clear (admission, PipelineCtrl.v) is the late
// term, so it is applied in the D logic of the registers
(* keep = "true" *) wire id_jl_k = ID_pc_valid_out & id_is_jalr;
// (Final Project, timing, v93) id_jf_y = ~ras_predict_pre | ~id_jalr_target_valid | id_jalr_ne was
// one net behind the compare, in front of three more LUT levels. It is split into the part that
// does not wait for the 30-bit compare (id_jf_e: RAS state, rs1 hazard, low bits of the prediction)
// and the compare itself (id_jq_k below):
//   id_jf_y == id_jf_e | ~(rd1_byp ? jne_allw : jne_allq)
wire id_jf_e = ~ras_predict_pre | ~id_jalr_target_valid | ras_predict_pc[1] | ras_predict_pc[0];

// br_taken per value of the three raw compares, the function of BranchUnit.v
function id_bt_f(input [2:0] op, input br, input j, input [2:0] c);
    begin
        case (op)
            3'b000: id_bt_f = (br & c[0]) | j;    // beq
            3'b001: id_bt_f = (br & ~c[0]) | j;   // bne
            3'b010: id_bt_f = (br & c[1]) | j;    // blt
            3'b011: id_bt_f = (br & ~c[1]) | j;   // bge
            3'b100: id_bt_f = (br & c[2]) | j;    // bltu
            3'b101: id_bt_f = (br & ~c[2]) | j;   // bgeu
            default: id_bt_f = 1'b0;
        endcase
    end
endfunction

// (v93) The v92 expressions were, per compare value idc:
//   dm      = (is_br && (ID_pred_taken_out != id_bt_f(..., idc))) ||
//             (is_j && !id_is_jalr && !ID_pred_taken_out) || (id_is_jalr && id_jf_y)
//   id_dmx  = ID_pc_valid_out && (is_br || is_j) && dm
//   id_rfx  = id_dmx | (ID_pc_valid_out && fetch_invalid)
//   D       = id_dmx / id_rfx | {8{id_jl_k & ras_clear}}
// A jalr is a jump and not a branch (Control.v), so its term is ID_pc_valid_out && id_is_jalr &&
// id_jf_y = id_jl_k & id_jf_y. Regrouped:
//   id_dmn / id_rfn  the branch, jal and fetch_invalid terms (no jalr term)
//   id_dme_k / id_rfe_k  those plus id_jl_k & id_jf_e: everything that does not wait for the compare
//   id_jq_k          id_jl_k & "the target differs from the prediction": one LUT behind the two
//                    30-bit ANDs and the write-through select
//   D = id_dme_k / id_rfe_k | id_jq_k | id_jl_k & ras_clear   (one LUT with the two clears)
wire [7:0] id_dmn, id_rfn;
genvar idc;
generate for (idc = 0; idc < 8; idc = idc + 1) begin : idrf_g
    wire dm = (is_br && (ID_pred_taken_out != id_bt_f(cmp_op, is_br, is_j, idc[2:0]))) ||
              (is_j && !id_is_jalr && !ID_pred_taken_out);
    assign id_dmn[idc] = ID_pc_valid_out && (is_br || is_j) && dm;
    assign id_rfn[idc] = id_dmn[idc] | (ID_pc_valid_out && fetch_invalid);
end endgenerate
(* keep = "true" *) wire [7:0] id_dme_k = id_dmn | {8{id_jl_k & id_jf_e}};
(* keep = "true" *) wire [7:0] id_rfe_k = id_rfn | {8{id_jl_k & id_jf_e}};
// (v96) id_jq_k also carries the ras_clear term of a jalr (it was id_jl_k & ~(compare), with
// id_jq_k | (id_jl_k & ras_clear) as one more LUT in front of the 16 D inputs): the compare result
// is one LUT (id_jq_k) in front of the LUT of the register now.
(* keep = "true" *) wire id_jq_k = id_jl_k & (ras_clear | ~(rd1_byp ? jne_allw : jne_allq));
wire [7:0] ex_dmx_d = id_dme_k | {8{id_jq_k}};
wire [7:0] ex_rfx_d = id_rfe_k | {8{id_jq_k}};
`ifdef FP_FWD_SHADOW
// simulation only, every cycle: the two D values against the v92 expressions, with the plain adder
// compare of the jalr target (id_jalr_target is reg_data1_out + decode_imm)
wire id_jf_y0 = ~ras_predict_pre | ~id_jalr_target_valid | ({id_jalr_target[31:2], 2'b0} != ras_predict_pc);
wire id_jl0 = ID_pc_valid_out & is_j & ((ID_inst_out & `INST_JALR_MASK) == `INST_JALR);
wire [7:0] id_dmx0, id_rfx0;
genvar idc0;
generate for (idc0 = 0; idc0 < 8; idc0 = idc0 + 1) begin : idrf0_g
    wire dm = (is_br && (ID_pred_taken_out != id_bt_f(cmp_op, is_br, is_j, idc0[2:0]))) ||
              (is_j && !id_is_jalr && !ID_pred_taken_out) ||
              (id_is_jalr && id_jf_y0);
    assign id_dmx0[idc0] = ID_pc_valid_out && (is_br || is_j) && dm;
    assign id_rfx0[idc0] = id_dmx0[idc0] | (ID_pc_valid_out && fetch_invalid);
end endgenerate
wire [7:0] ex_dmx_d0 = id_dmx0 | {8{id_jl0 & ras_clear}};
wire [7:0] ex_rfx_d0 = id_rfx0 | {8{id_jl0 & ras_clear}};
wire v93_bad = ex_dmx_d !== ex_dmx_d0 || ex_rfx_d !== ex_rfx_d0;
always @(posedge clk) if (rst_n && v93_bad)
    $display("V93 SHADOW MISMATCH t=%0t dmx %b ref %b rfx %b ref %b (inst %h jl %b jf_e %b jq %b byp %b allq %b allw %b ras_clear %b pre %b tv %b)",
             $time, ex_dmx_d, ex_dmx_d0, ex_rfx_d, ex_rfx_d0, ID_inst_out, id_jl_k, id_jf_e, id_jq_k, rd1_byp,
             jne_allq, jne_allw, ras_clear, ras_predict_pre, id_jalr_target_valid);
`endif

// same enable and clear as the EX registers (Exec.v PipelineRegisterC2)
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        EX_dmx_q <= 8'b0;
        EX_rfx_q <= 8'b0;
    end else if (EX_en) begin
        if (EX_clear_rf | EX_clear_ab) begin
            EX_dmx_q <= 8'b0;
            EX_rfx_q <= 8'b0;
        end else begin
            EX_dmx_q <= ex_dmx_d;      // (v93) were id_dmx_k / id_rfx_k | {8{id_jl_k & ras_clear}}
            EX_rfx_q <= ex_rfx_d;
        end
    end
end

// EX's own live-signal-derived reg_wr_en, shared by both the pending buffer
// (below) and the direct/normal path -- ~EX_is_mem_op: a load/store/CBO/
// fence.i departing EX has no result yet, its eventual write-enable is
// derived from mem_rd_en_o itself (a load reads, a store/CBO/fence.i does
// not) once mem_writeback_valid fires. A mem op is never the one buffered
// (ID_is_mem_op keeps a second mem op from ever being admitted while an
// earlier one is still in flight), so this mask is only load-bearing on the
// direct path in practice, but is kept identical on both for consistency.
wire EX_live_reg_wr_en = EX_reg_wr_en_out & EX_pc_valid_out & EX_is_impl_out & ~EX_is_mem_op;

// ---- 1-slot pending buffer ----
// Lets one independent, non-mem instruction (op2) run ahead of a still-
// in-flight mem access (op1) instead of waiting for it: EX keeps computing
// op2 while EX_MEM_Reg is held hostage by op1 (PipelineCtrl.v's mem_busy_reg_i
// freeze), and this buffer catches op2's result the moment EX produces it so
// EX itself can go back to idle/bubble rather than stalling a second time.
// Reuses EX_MEM_Reg itself (same field set, same shape) rather than hand-
// rolling a parallel set of registers.
wire        pending_pc_valid, pending_is_impl, pending_reg_wr_en;
wire [31:0] pending_pc_p4, pending_result;
wire [ 4:0] pending_rd;
wire        pending_mem_rd_en, pending_mem_wr_en;
wire [ 3:0] pending_mem_ctrl;
wire [31:0] pending_mem_addr, pending_mem_data_wr, pending_inst, pending_rb_data;
wire [ 3:0] pending_mem_mask;
wire        pending_mem_cacheable;

// Capture into the buffer only while EX_MEM_Reg can't take the result
// directly (mem_busy, i.e. op1 still in flight) and the buffer isn't already
// holding something (admit_stall/EX_clear already guarantee EX can't produce
// a second result while buffer_valid is set, so this is defensive, not
// load-bearing). Drain the moment mem frees EX_MEM_Reg back up.
//
// ~EX_is_mem_op: a second mem op admitted via the confirmed-hit relaxation
// (see ID_is_mem_op_i/mem_confirmed_hit_i in PipelineCtrl.v) also produces a
// genuine EX_has_result while mem_busy is still 1 for the FIRST op -- but it
// must never land in this buffer. It has its own dedicated drain timing
// (rides mem_writeback_valid_i straight into normal_capture, see
// PipelineCtrl.v's mem_hold), and this buffer only ever holds one slot's
// worth of a non-mem result at a time; without this mask the second mem op
// would wrongly consume that slot instead.
wire buffer_wr_en = mem_busy & EX_has_result & ~buffer_valid & ~EX_is_mem_op;
wire buffer_drain = buffer_valid & ~mem_busy;

reg buffer_valid_r;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n)            buffer_valid_r <= 1'b0;
    else if (buffer_wr_en) buffer_valid_r <= 1'b1;
    else if (buffer_drain) buffer_valid_r <= 1'b0;
end
assign buffer_valid = buffer_valid_r;

// "Now or soon", same gap as mem_pending_now_or_soon below: buffer_valid is
// registered, so on the exact cycle op2 is departing EX into the buffer
// (buffer_wr_en=1), buffer_valid itself is still 0 for that whole cycle --
// without covering it too, a THIRD instruction could sneak into EX on that
// same cycle (admit_stall would see an empty buffer that is, in fact, about
// to be full one edge later), corrupting the one-slot invariant. Only the
// admission-blocking use needs this; EX_MEM_Reg's drain mux/MEM_en below
// deliberately keep using the raw, registered buffer_valid.
assign buffer_pending_now_or_soon = buffer_valid | buffer_wr_en;
// (v67) the same with EX_done = 1 (EX_has_result = EX_done & pc_valid & is_impl): registers only.
// Used for the admission clears only, see the *_x comment near fencei_flush.
assign buffer_pending_x = buffer_valid | (mem_busy & EX_pc_valid_out & EX_is_impl_out & ~EX_is_mem_op);

EX_MEM_Reg m_EX_pending(
    .clk (clk), .rst_n (rst_n),
    .en    (buffer_wr_en), .clear (1'b0),

    .pc_valid_i  (EX_pc_valid_out), .is_impl_i   (EX_is_impl_out),
    .pc_p4_i     (EX_pc_p4_out), .rd_i        (EX_rd_out),
    .reg_wr_en_i (EX_live_reg_wr_en), .result_i    (EX_result_r),

    .mem_rd_en_i    (EX_mem_rd_en_out), .mem_wr_en_i    (EX_mem_wr_en_out),
    .mem_ctrl_i     (EX_mem_ctrl_out), .mem_addr_i     (EX_mem_addr_out),
    .mem_mask_i     (EX_mem_mask_out), .mem_data_wr_i  (EX_mem_data_wr_out),
    .inst_i         (EX_inst_out), .rb_data_i      (EX_fwd_data2),
    .mem_cacheable_i (EX_mem_cacheable_out),

    .pc_valid_o  (pending_pc_valid), .is_impl_o   (pending_is_impl),
    .pc_p4_o     (pending_pc_p4), .rd_o        (pending_rd),
    .reg_wr_en_o (pending_reg_wr_en), .result_o    (pending_result),

    .mem_rd_en_o    (pending_mem_rd_en), .mem_wr_en_o    (pending_mem_wr_en),
    .mem_ctrl_o     (pending_mem_ctrl), .mem_addr_o     (pending_mem_addr),
    .mem_mask_o     (pending_mem_mask), .mem_data_wr_o  (pending_mem_data_wr),
    .inst_o         (pending_inst), .rb_data_o      (pending_rb_data),
    .mem_cacheable_o (pending_mem_cacheable)
);

// EX_MEM_Reg's real input: the buffer's held content on a drain cycle
// (PipelineCtrl.v's MEM_en only fires via "drain" when buffer_valid is set,
// see PipelineCtrl.v), otherwise EX's live output exactly as before.
// (v85) = buffer_valid ? pending_result : EX_result_r, in the same lanes as EX_result_r
(* keep = "true" *) wire [31:0] exm_o3_k   = buffer_valid ? pending_result : EX_sel_lg_k ? ALU_lg : EX_other_k;
(* keep = "true" *) wire        exm_sh_k   = ~buffer_valid & EX_sel_sh_k;
(* keep = "true" *) wire        exm_ar_k   = ~buffer_valid & EX_sel_ar_k;
(* keep = "true" *) wire        exm_ar0_k  = ~buffer_valid & EX_sel_ar0_k;
(* keep = "true" *) wire        exm_mh_k   = ~buffer_valid & EX_sel_mh_k;
(* keep = "true" *) wire        exm_ml_k   = ~buffer_valid & EX_sel_ml_k;
(* keep = "true" *) wire [31:0] exm_rest_k = exm_mh_k ? MUL_hi : exm_ml_k ? MUL_lo : exm_o3_k;
wire [31:0] exm_ar_v     = {{31{exm_ar_k}}, exm_ar0_k};
wire [31:0] exm_result_w = exm_sh_k ? ALU_sh : ((exm_ar_v & ALU_ar) | (~exm_ar_v & exm_rest_k));
EX_MEM_Reg m_EX_MEM(
    .clk (clk), .rst_n (rst_n),
    .en    (MEM_en), .clear (MEM_clear),

    .pc_valid_i  (buffer_valid ? pending_pc_valid  : EX_pc_valid_out),
    .is_impl_i   (buffer_valid ? pending_is_impl   : EX_is_impl_out),
    .pc_p4_i     (buffer_valid ? pending_pc_p4     : EX_pc_p4_out),
    .rd_i        (buffer_valid ? pending_rd        : EX_rd_out),
    .reg_wr_en_i (buffer_valid ? pending_reg_wr_en : EX_live_reg_wr_en),
    // (v79 / v85) = buffer_valid ? pending_result : EX_result_r, the late values selected last
    .result_i    (exm_result_w),

    // mem request payload -- held steady by MEM_en's mem_busy_reg_i freeze
    // (see PipelineCtrl.v) for as long as this access is in flight.
    .mem_rd_en_i    (buffer_valid ? pending_mem_rd_en   : EX_mem_rd_en_out),
    .mem_wr_en_i    (buffer_valid ? pending_mem_wr_en   : EX_mem_wr_en_out),
    .mem_ctrl_i     (buffer_valid ? pending_mem_ctrl    : EX_mem_ctrl_out),
    .mem_addr_i     (buffer_valid ? pending_mem_addr    : EX_mem_addr_out),
    .mem_mask_i     (buffer_valid ? pending_mem_mask    : EX_mem_mask_out),
    .mem_data_wr_i  (buffer_valid ? pending_mem_data_wr : EX_mem_data_wr_out),
    .inst_i         (buffer_valid ? pending_inst        : EX_inst_out),
    .rb_data_i      (buffer_valid ? pending_rb_data     : EX_fwd_data2),
    .mem_cacheable_i (buffer_valid ? pending_mem_cacheable : EX_mem_cacheable_out),

    .pc_valid_o  (MEM_pc_valid), .is_impl_o   (MEM_is_impl),
    .pc_p4_o     (MEM_pc_p4), .rd_o        (MEM_rd),
    .reg_wr_en_o (MEM_reg_wr_en), .result_o    (MEM_result),

    .mem_rd_en_o    (MEM_mem_rd_en), .mem_wr_en_o    (MEM_mem_wr_en),
    .mem_ctrl_o     (MEM_mem_ctrl), .mem_addr_o     (MEM_mem_addr),
    .mem_mask_o     (MEM_mem_mask), .mem_data_wr_o  (MEM_mem_data_wr),
    .inst_o         (MEM_inst), .rb_data_o      (MEM_rb_data),
    .mem_cacheable_o (MEM_mem_cacheable),
    .mem_cacheable_x_o (MEM_mem_cacheable_x)
);
// (Final Project, timing, v83) the value MEM_mem_cacheable takes in the next cycle (the register
// above: en / clear / the input mux), once for EX_mem_cacheable_out = 1 and once for = 0. MEM
// registers the select of its D-cache address mux one cycle ahead from these two and takes the
// late EX classification as the last select (see MEM.v).
// (v96) exm_cach_d1 / exm_cach_d0 are defined below, behind mem_busy (they do not wait for MEM_en /
// MEM_clear any more).
wire exm_cach_d1, exm_cach_d0;
wire [7:0] mem_dcache_fsel_x;
wire [8:0] mem_dcache_fidx, mem_dcache_sidx;
wire [17:0] mem_dcache_ftag;   // (v85) for the hit predictor, see MEM.v
wire        dcache_hit_pred_f;

// NPU dispatch is decoupled from NPU_start_raw by one cycle so NPU always
// samples registered, forward-mux-free operands. Root cause: NPU's own
// multiply-accumulate is un-pipelined, and its critical path used to run
// straight from EX's forward mux (WB_Reg/r_rd -> EX forward mux, ~5.8ns)
// through NPU's DSP+carry-chain accumulate (~9.8ns) in one shared cycle --
// measured WNS=-2.421ns at 75MHz (Backend_top/m_EX/reg_rs2 ->
// NPU_0/new_sum_prods_reg[30], 15.612ns/22 logic levels). Registering
// EX_fwd_data1/2 (+funct3/funct7) here, and delaying NPU_start to match,
// splits that into two independent register-to-register hops, each within
// budget on its own, without touching NPU.v. EX_done_o's NPU_done_i term
// (Exec.v) is unqualified by is_npu_o and EX just keeps stalling until
// NPU_done_i pulses, so the extra cycle needs no change there -- the
// existing blocking-stall interlock absorbs it transparently.
reg [31:0] npu_rs1_r, npu_rs2_r, npu_funct7_r;
reg [ 3:0] npu_funct3_r;
reg        npu_start_r;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        npu_rs1_r    <= 32'd0;
        npu_rs2_r    <= 32'd0;
        npu_funct3_r <= 4'd0;
        npu_funct7_r <= 32'd0;
        npu_start_r  <= 1'b0;
    end else begin
        if (NPU_start_raw) begin
            npu_rs1_r    <= EX_fwd_data1;
            npu_rs2_r    <= EX_fwd_data2;
            npu_funct3_r <= EX_inst_out[14:12];
            npu_funct7_r <= EX_inst_out[31:25];
        end
        npu_start_r <= NPU_start_raw;
    end
end
assign rs1_o     = npu_rs1_r;
assign rs2_o     = npu_rs2_r;
assign funct3_o  = npu_funct3_r;
assign funct7_o  = npu_funct7_r;
assign NPU_start = npu_start_r;

MUL_DIV_top m_MUL_DIV_top(
    .clk           (clk), .rst_n         (rst_n), .data1         (EX_mul_op1),
    .data2         (EX_mul_op2), .MUL_DIV_start (MUL_DIV_start), .MUL_DIV_ctrl  (EX_MUL_DIV_ctrl_out),
    .MUL_DIV_out   (MUL_DIV_out), .MUL_done_o    (MUL_done), .DIV_done_o    (DIV_done),
    .MUL_hi_o      (MUL_hi), .MUL_lo_o (MUL_lo), .MUL_high_o (MUL_high), .DIV_out_o (DIV_res),
    .sel_div_o     (MUL_sel_div)
);

// MEM stage: LSU + MMU + the dcache fast path all live in MEM.v now, so this
// is the whole memory subsystem interface -- one request in, one completion out.
wire        mem_hit;
wire [31:0] mem_dcache_daddr, mem_dcache_data;
wire [ 3:0] mem_dcache_mask;
wire        mem_dcache_req_rd, mem_dcache_req_wr;
wire        mem_dcache_flush, mem_dcache_invalidate, mem_dcache_writeback, mem_dcache_clean_all;
wire [31:0] mem_writeback_value;
wire [31:0] mem_wb_result;      // (Final Project, timing, v84) the WB result mux, built inside MEM
wire        mem_writeback_valid;

// MEM.v's own occupancy -- valid for however long a dispatched access is
// still in flight, since EX itself no longer waits. Retirement info (rd/
// is_impl/pc_valid/pc_p4) no longer needs a shadow copy of its own: it's read
// straight off EX_MEM_Reg's own held output (MEM_rd/MEM_is_impl/...) instead,
// since EX_MEM_Reg now stays frozen on that same info for the whole window.
wire        mem_busy;
// (Final Project, timing, v96) "MEM keeps its instruction in this cycle" (PipelineCtrl.v mem_hold),
// from two signals of MEM. MEM_en / MEM_clear also wait for EX_done (MEM_en = drain |
// normal_capture with normal_capture = ~mem_hold & ~buffer & EX_en; MEM_clear = buffer ? 0 :
// ~EX_has_result), but the two values below are only used in cycles with EX_done = 1:
//   - exm_cach_d1 / d0 only under mem_req (MEM.v hx_d1 / hx_d0), which is an EX_done term and
//     means that EX holds a valid instruction: EX_en = 1 and EX_has_result = 1, so MEM_clear = 0
//     and MEM_en = ~mem_hold (drain = buffer & ~mem_hold, normal_capture = ~mem_hold & ~buffer);
//   - the MEM-stage forward selects (fw1_mem_nx / fw2_mem_nx below) are only loaded with EX_en = 1.
// The values were
//   MEM_en ? (MEM_clear ? 1'b0 : (buffer_valid ? pending_mem_cacheable : 1'b1 / 1'b0)) : MEM_mem_cacheable
wire mem_hold_b = mem_busy & ~mem_writeback_valid;
assign exm_cach_d1 = mem_hold_b ? MEM_mem_cacheable : (buffer_valid ? pending_mem_cacheable : 1'b1);
assign exm_cach_d0 = mem_hold_b ? MEM_mem_cacheable : (buffer_valid ? pending_mem_cacheable : 1'b0);

// High while the in-flight access is a fast-path op confirmed to be a cache
// hit -- lets PipelineCtrl.v admit a second mem op back-to-back instead of
// fully serializing (see MEM.v's mem_confirmed_hit_o header comment).
wire        mem_confirmed_hit;
wire [31:0] dcache_in_value_i;
wire [31:0] dcache_in_raw;      // (Final Project, timing, v100) dcache_in_value_i in parts, see dcache_pro.v
wire [3:0]  dcache_in_be;
wire [31:0] dcache_in_bd;
wire        dcache_in_valid_i;
wire        dcache_hit_o;
wire        dcache_hit_pred;    // (timing) early sufficient hit condition, see dcache_pro.v

wire [31:0] cdma_addr, cdma_wdata, cdma_data_i;
wire        cdma_valid_i, cdma_rd_o, cdma_wr_o;

MEM m_MEM (
    .clk_i (clk), .rst_i (rst_n),

    .req_i               (mem_req),

    .reg_inst_i          (MEM_inst), .reg_rb_data_i       (MEM_rb_data),
    .reg_mem_rd_i        (MEM_mem_rd_en), .reg_mem_wr_i        (MEM_mem_wr_en),
    .reg_mem_ctrl_i      (MEM_mem_ctrl), .reg_mem_addr_i      (MEM_mem_addr),
    .reg_mem_data_wr_i   (MEM_mem_data_wr), .reg_mem_mask_i      (MEM_mem_mask),
    .reg_mem_cacheable_i (MEM_mem_cacheable), .reg_mem_cacheable_x_i (MEM_mem_cacheable_x),
    .reg_cach_dsel_i (EX_mem_cacheable_out), .reg_cach_d1_i (exm_cach_d1), .reg_cach_d0_i (exm_cach_d0),
    .reg_result_i (MEM_result), .wb_result_o (mem_wb_result),

    .mem_writeback_value_o (mem_writeback_value), .mem_writeback_valid_o (mem_writeback_valid),
    .mem_hit_o             (mem_hit),

    .mem_busy_o          (mem_busy),
    .mem_confirmed_hit_o (mem_confirmed_hit),

    .dcache_daddr_o      (mem_dcache_daddr), .dcache_data_o       (mem_dcache_data),
    .dcache_fsel_x_o (mem_dcache_fsel_x), .dcache_fidx_o (mem_dcache_fidx), .dcache_sidx_o (mem_dcache_sidx),
    .dcache_ftag_o   (mem_dcache_ftag), .dcache_hit_f_i (dcache_hit_pred_f),
    .dcache_mask_o       (mem_dcache_mask), .dcache_req_rd_o     (mem_dcache_req_rd),
    .dcache_req_wr_o     (mem_dcache_req_wr), .dcache_flush_o      (mem_dcache_flush),
    .dcache_invalidate_o (mem_dcache_invalidate), .dcache_writeback_o  (mem_dcache_writeback),
    .dcache_clean_all_o  (mem_dcache_clean_all), .dcache_clean_done_i (dcache_clean_done),
    .dcache_resp_data_i  (dcache_in_value_i), .dcache_resp_valid_i (dcache_in_valid_i),
    .dcache_resp_raw_i (dcache_in_raw), .dcache_resp_be_i (dcache_in_be), .dcache_resp_bd_i (dcache_in_bd),
    .dcache_hit_i        (dcache_hit_pred),

    .cdma_addr_o (cdma_addr), .cdma_data_o  (cdma_wdata),
    .cdma_rd_o   (cdma_rd_o), .cdma_wr_o    (cdma_wr_o),
    .cdma_data_i (cdma_data_i), .cdma_valid_i (cdma_valid_i)
);

// ---- MEM occupancy ----
// Traditional/simple model: this alone freezes admission at PC/ID/EX (see
// PipelineCtrl's mem_busy_i), the same way a cache miss would stall a
// textbook 5-stage pipeline. Nothing new is admitted into EX while a mem
// access is in flight, so this single flag also stands in for admission
// (no second mem op can start) and load-use (a dependent instruction can't
// even get into EX yet). Trades the "unrelated instructions keep going
// during a miss" throughput win for not needing any separate hazard checks.
//
// mem_busy | mem_req, not mem_busy alone: mem_req (the dispatch pulse) fires
// the same cycle a mem op leaves EX, one cycle before MEM.v's own registered
// mem_busy_o catches up -- without covering that cycle too, the *next*
// instruction could still be admitted into EX on the dispatch cycle itself
// and immediately fire its own EX_start_o-derived mem_req, corrupting the
// request MEM.v just latched.
assign mem_pending_now_or_soon = mem_busy | mem_req;

// ---- WB input mux ----
// is_impl/pc_valid/pc_p4/rd no longer need a branch at all: EX_MEM_Reg is now
// held frozen on this exact instruction's identity for the whole in-flight
// window (mem_busy_reg_i, see PipelineCtrl.v), including the completion
// cycle itself (mem_busy_o only drops the cycle AFTER mem_writeback_valid_o
// fires), so MEM_* is already correct on that cycle -- no separate shadow
// copy from MEM.v needed any more.
//
// reg_wr_en/result still need the branch: a load's value only exists once
// mem_writeback_value arrives (EX_MEM_Reg's own result_i/reg_wr_en_i were
// forced to 0/dummy at capture, see EX_result_r above and the ~EX_is_mem_op
// mask on reg_wr_en_i). MEM_mem_rd_en (held) stands in for "was this a load":
// true for a load, false for a store/CBO/fence.i, exactly matching what the
// completing access's own reg_wr_en should be. mem_busy_reg_i freezing
// EX_MEM_Reg guarantees these two cases can never collide -- EX_MEM_Reg only
// ever has something NEW to offer on the one cycle a mem access is not in
// flight, which cannot coincide with mem_writeback_valid completing one.
wire        wb_is_impl    = MEM_is_impl;
wire        wb_pc_valid   = MEM_pc_valid;
wire [31:0] wb_pc_p4      = MEM_pc_p4;
wire [4:0]  wb_rd         = MEM_rd;
wire        wb_reg_wr_en  = mem_writeback_valid ? MEM_mem_rd_en : MEM_reg_wr_en;
// (v84) == mem_writeback_valid ? mem_writeback_value : MEM_result, see MEM.v
wire [31:0] wb_result     = mem_wb_result;

// ---- NPU whole-cache flush (Final Project hardware coherence) ----
// The NPU requests it while its own instruction stalls in EX, so MEM is idle and the
// D-cache can run the flush-all walk. The walk's completion pulse goes back to the NPU and
// is hidden from MEM / the fence.i logic.
wire dcache_idle;
reg  npu_flush_busy;
// (Final Project) also wait until the MEM stage has no access in flight.
// The NPU instruction can sit in EX while the previous load/store is still
// in MEM; a multi-request access (misaligned word/half, CBO) would otherwise
// lose its second request to the flush walk and never complete.
wire npu_flush_issue = npu_flush_req_i & ~npu_flush_busy & ~npu_flush_ack_o & dcache_idle & ~mem_busy;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        npu_flush_busy  <= 1'b0;
        npu_flush_ack_o <= 1'b0;
    end else begin
        npu_flush_ack_o <= 1'b0;
        if (npu_flush_issue) npu_flush_busy <= 1'b1;
        else if (npu_flush_busy & dcache_clean_done_raw) begin
            npu_flush_busy  <= 1'b0;
            npu_flush_ack_o <= 1'b1;
        end
    end
end
assign dcache_clean_done = dcache_clean_done_raw & ~npu_flush_busy;

dcache_pro m_dcache (
    .clk               (clk), .rst_n             (rst_n), .cpu_daddr_i       (mem_dcache_daddr),
    .cpu_fsel_x_i (mem_dcache_fsel_x), .cpu_fidx_i (mem_dcache_fidx), .cpu_sidx_i (mem_dcache_sidx),
    .cpu_ftag_i   (mem_dcache_ftag), .hit_pred_f_o (dcache_hit_pred_f),
    .cpu_data_i        (mem_dcache_data), .mask_i            (mem_dcache_mask), .cpu_req_wr        (mem_dcache_req_wr),
    .cpu_req_rd        (mem_dcache_req_rd), .cpu_data_o        (dcache_in_value_i), .dcache_rdy_o      (dcache_idle),
    .cpu_raw_o (dcache_in_raw), .cpu_be_o (dcache_in_be), .cpu_bd_o (dcache_in_bd),
    .dcache_data_vld_o (dcache_in_valid_i), .d_exception       (), .hit_o             (dcache_hit_o), .hit_pred_o (dcache_hit_pred), .invalidate_i      (mem_dcache_invalidate),
    .flush_i           (mem_dcache_flush), .writeback_i       (mem_dcache_writeback), .mem_addr          (dbus_rm_addr),
    .clean_all_i       (mem_dcache_clean_all), .flush_all_i       (npu_flush_issue),
    .clean_done_o      (dcache_clean_done_raw),
    .rm_rdy            (dbus_rm_rdy), .rm_data           (dbus_rm_data), .rm_success        (dbus_rm_success),
    .rm_complete       (dbus_rm_complete), .rm_vld            (dbus_rm_vld), .wm_rdy            (dbus_wm_rdy),
    .wm_data           (dbus_wm_data), .wm_vld            (dbus_wm_vld), .wm_success        (dbus_wm_success),
    .wm_complete       (dbus_wm_complete)
);

cpu_axiLite_bridge m_axi_lite_bridge (
    .aclk               (clk), .aresetn            (rst_n), .req_rd_mm          (cdma_rd_o),
    .req_wr_mm          (cdma_wr_o), .mm_addr_i          (cdma_addr), .mm_data_i          (cdma_wdata),
    .mm_data_out        (cdma_data_i), .mm_exception       (), .mm_rdy             (), .mm_vld             (cdma_valid_i),
    .m_axi_lite_awvalid (m_axi_lite_awvalid), .m_axi_lite_awready (m_axi_lite_awready), .m_axi_lite_awaddr  (m_axi_lite_awaddr),
    .m_axi_lite_wvalid  (m_axi_lite_wvalid), .m_axi_lite_wready  (m_axi_lite_wready), .m_axi_lite_wdata   (m_axi_lite_wdata),
    .m_axi_lite_wstrb   (m_axi_lite_wstrb), .m_axi_lite_bvalid  (m_axi_lite_bvalid), .m_axi_lite_bready  (m_axi_lite_bready),
    .m_axi_lite_bresp   (m_axi_lite_bresp), .m_axi_lite_arvalid (m_axi_lite_arvalid), .m_axi_lite_arready (m_axi_lite_arready),
    .m_axi_lite_araddr  (m_axi_lite_araddr), .m_axi_lite_rvalid  (m_axi_lite_rvalid), .m_axi_lite_rready  (m_axi_lite_rready),
    .m_axi_lite_rdata   (m_axi_lite_rdata), .m_axi_lite_rresp   (m_axi_lite_rresp)
);

wire        WB_is_impl_out, WB_pc_valid_out;
wire [31:0] WB_pc_out;

Writeback m_WB(
    .clk (clk), .rst_n (rst_n), .en (WB_en), .clear (WB_clear),

    .is_impl_i   (wb_is_impl), .pc_valid_i  (wb_pc_valid),
    .pc_i        (wb_pc_p4 - 32'd4), .pc_p4_i     (wb_pc_p4),
    .rd_i        (wb_rd), .result_i    (wb_result),
    .reg_wr_en_i (wb_reg_wr_en),

    .is_impl_o   (WB_is_impl_out), .pc_valid_o  (WB_pc_valid_out),
    .pc_o        (WB_pc_out), .rd_o        (WB_rd_out),
    .wb_data_o   (wb_data_in), .reg_wr_en_o (WB_reg_wr_en_out)
);
// ---- EX forward selects, one cycle early (Final Project, timing) ----
// Exec.v only looks at a forward select in the first EX cycle of an instruction, i.e. the cycle
// after it leaves ID. In that cycle the EX/MEM and MEM/WB registers contain what is on their
// inputs in this cycle, so ForwardUnit's comparison (MEM wins over WB, x0 never forwards) is
// made here on exactly those next-state values and the result is registered in Exec.v together
// with rs1 / rs2:
//   EX/MEM: en = MEM_en, clear = MEM_clear, rd_i / reg_wr_en_i = the m_EX_MEM input muxes above
//   MEM/WB: en = WB_en,  clear = WB_clear,  rd_i = wb_rd, reg_wr_en_i = Writeback.v's guard
function fw_hit;
    input       we;
    input [4:0] rd;
    input [4:0] rs;
    fw_hit = we && (rd != 5'd0) && (rd == rs);
endfunction

wire fw_wb_we_d = wb_reg_wr_en & wb_pc_valid & wb_is_impl;

// (Final Project, timing, v96) The MEM-stage hit of the instruction that will be in MEM in the next
// cycle. It was
//   MEM_en ? (~MEM_clear & (buffer_valid ? hit(pending) : hit(EX))) : hit(MEM)
// and waited for EX_done through MEM_en / MEM_clear (EX_done -> ... -> the forward-select registers
// of EX). The selects are only loaded with EX_en = 1 (Exec.v), where
//   MEM_en    = ~mem_hold                        (see mem_hold_b above)
//   MEM_clear = 0 with a pending instruction, else ~EX_has_result -- and a hit of the instruction
//               in EX (EX_live_reg_wr_en) means that EX holds a valid implemented instruction,
//               which with EX_done = 1 is EX_has_result,
// so with EX_en = 1 it is the value below (compared with the old expression in simulation).
wire fw1_mem_nx = mem_hold_b ? fw_hit(MEM_reg_wr_en, MEM_rd, decode_rs1)
                             : (buffer_valid ? fw_hit(pending_reg_wr_en, pending_rd, decode_rs1)
                                             : fw_hit(EX_live_reg_wr_en, EX_rd_out,  decode_rs1));
wire fw2_mem_nx = mem_hold_b ? fw_hit(MEM_reg_wr_en, MEM_rd, decode_rs2)
                             : (buffer_valid ? fw_hit(pending_reg_wr_en, pending_rd, decode_rs2)
                                             : fw_hit(EX_live_reg_wr_en, EX_rd_out,  decode_rs2));
wire fw1_wb_nx  = WB_en  ? (~WB_clear & fw_hit(fw_wb_we_d, wb_rd, decode_rs1))
                         : fw_hit(WB_reg_wr_en_out, WB_rd_out, decode_rs1);
wire fw2_wb_nx  = WB_en  ? (~WB_clear & fw_hit(fw_wb_we_d, wb_rd, decode_rs2))
                         : fw_hit(WB_reg_wr_en_out, WB_rd_out, decode_rs2);

// Exec.v encoding: 0 = register file, 1 = WB, 2 = MEM
assign ID_fwd1_sel = fw1_mem_nx ? 2'd2 : fw1_wb_nx ? 2'd1 : 2'd0;
assign ID_fwd2_sel = fw2_mem_nx ? 2'd2 : fw2_wb_nx ? 2'd1 : 2'd0;

`ifdef FP_FWD_SHADOW
// simulation only (v96), every cycle: EX_done and its register (Exec.v), the MEM-stage forward
// selects and the cacheable pre-decode against the old expressions in the cycles in which they are
// used, the index register of the D-cache walk (dcache_pro.v)
wire fw1_mem_nx0 = MEM_en ? (~MEM_clear & (buffer_valid ? fw_hit(pending_reg_wr_en, pending_rd, decode_rs1)
                                                         : fw_hit(EX_live_reg_wr_en, EX_rd_out,  decode_rs1)))
                         : fw_hit(MEM_reg_wr_en, MEM_rd, decode_rs1);
wire fw2_mem_nx0 = MEM_en ? (~MEM_clear & (buffer_valid ? fw_hit(pending_reg_wr_en, pending_rd, decode_rs2)
                                                         : fw_hit(EX_live_reg_wr_en, EX_rd_out,  decode_rs2)))
                         : fw_hit(MEM_reg_wr_en, MEM_rd, decode_rs2);
wire exm_cach_d10 = MEM_en ? (MEM_clear ? 1'b0 : (buffer_valid ? pending_mem_cacheable : 1'b1)) : MEM_mem_cacheable;
wire exm_cach_d00 = MEM_en ? (MEM_clear ? 1'b0 : (buffer_valid ? pending_mem_cacheable : 1'b0)) : MEM_mem_cacheable;
wire [3:0] v96_which = {m_dcache.v96_nq_bad,
                        mem_req && (exm_cach_d1 !== exm_cach_d10 || exm_cach_d0 !== exm_cach_d00),
                        EX_en && (fw1_mem_nx !== fw1_mem_nx0 || fw2_mem_nx !== fw2_mem_nx0),
                        m_EX.v96_exdone_bad};
assign v96_bad = |v96_which;
always @(posedge clk) if (rst_n && v96_bad)
    $display("V96 SHADOW MISMATCH t=%0t which=%b EX_done %b ref %b slow %b ref %b fw %b%b ref %b%b cach %b%b ref %b%b (EX_en %b MEM_en %b MEM_clear %b hold %b bufv %b req %b)",
             $time, v96_which, m_EX.EX_done_o, m_EX.EX_done_ref, m_EX.slow_q, m_EX.slow_ref,
             fw1_mem_nx, fw2_mem_nx, fw1_mem_nx0, fw2_mem_nx0, exm_cach_d1, exm_cach_d0, exm_cach_d10, exm_cach_d00,
             EX_en, MEM_en, MEM_clear, mem_hold_b, buffer_valid, mem_req);
`endif


`ifdef FP_FWD_SHADOW
// simulation only (v85): the new result lanes and the adder-based control target against the old
// formulas, in every cycle
reg [31:0] sh85_other;
always @(*) begin
    case (EX_reg_w_sel_out)
        3'b000:  sh85_other = EX_pc_p4_out;
        3'b011:  sh85_other = csr_rd_data;
        3'b101:  sh85_other = bypass_out;
        3'b110:  sh85_other = MUL_DIV_out;
        3'b111:  sh85_other = NPU_out;
        default: sh85_other = 32'b0;
    endcase
end
wire [31:0] sh85_result = (EX_reg_w_sel_out == 3'b001) ? ALU_out : sh85_other;
wire [31:0] sh85_target = {ALU_out[31:2], 2'b00};
wire [31:0] sh85_redir  = redirect_flush
    ? (control_mispredict ? (control_taken ? sh85_target : EX_pc_p4_out) : EX_pc_p4_out)
    : ras_predict_pc;
wire [3:0] v85_which = {redirect_pc_o != sh85_redir,
                        resolve_valid_o && resolve_target_o != sh85_target,
                        exm_result_w != (buffer_valid ? pending_result : sh85_result),
                        EX_result_r != sh85_result};
assign v85_bad = |v85_which;
always @(posedge clk) if (rst_n && v85_bad)
    $display("V85 SHADOW MISMATCH t=%0t which=%b pc=%h ctrl=%h wsel=%d", $time, v85_which, EX_pc_out,
             EX_ALU_ctrl_out, EX_reg_w_sel_out);
`else
assign v85_bad = 1'b0;
`endif
endmodule
