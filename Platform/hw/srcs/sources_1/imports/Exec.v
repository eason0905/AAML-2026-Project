`include "riscv_defs.v"
module Exec(
    input clk
    ,input rst_n
    
    ,input en
    ,input clear
    ,input clear_ab    // (Final Project, timing, v74) the admission part of the clear, see clear_c
    
    ,input is_impl_i
    ,input pc_valid_i
    ,input [31:0] pc_i
    ,input [31:0] pc_p4_i
    ,input [31:0] inst_i
    ,input  wire [31:0] reg_rd_data1_i
    ,input  wire [31:0] reg_rd_data2_i
    
    ,input  wire [31:0] imm_i
    
    ,input  wire [4:0]  rd_i
    ,input  wire [4:0]  rs1_i
    ,input  wire [4:0]  rs2_i
    ,input  wire [4:0]  rs3_i
    // reg
    ,input wire        reg_wr_en_i
    ,input wire [2:0]  reg_w_sel_i
    // mem
    ,input wire        mem_wr_en_i
    ,input wire        mem_rd_en_i
    ,input wire [3:0]  mem_ctrl_i
    // Br and Jump
    ,input wire        is_j_i
    ,input wire        is_br_i
    // RAS: whether ID's departing instruction had a speculative return
    // prediction, and what it was -- carried through so EX can compare
    // against the real ALU-computed target (see Backend_top.v's br_flush)
    ,input wire        ras_predicted_i
    ,input wire [31:0] ras_predicted_pc_i
    // ID-computed jalr target + whether it was safe to compute (no rs1
    // hazard) -- see Backend_top.v's id_jalr_target/id_rs1_hazard comment
    ,input wire        jalr_target_valid_i
    ,input wire [31:0] jalr_target_i
    // ALU
    ,input wire        ALU_sel1_i
    ,input wire        ALU_sel2_i
    ,input wire [3:0]  ALU_ctrl_i
    // cmp
    ,input wire [2:0]  cmp_op_i
    
    // MUL/DIV
    ,input wire is_MUL_DIV_i
    ,input wire [2:0] MUL_DIV_ctrl_i

    // csr
    ,input wire [11:0] csr_addr_i

    ,input wire is_csr_i

    // npu
    ,input wire is_npu_i

    // bypass
    ,input wire [1:0] bypass_sel_i
    // fence
    ,input wire fetch_invalid_i

    // forwarding
    ,input [4:0]  MEM_rd_i
    ,input        MEM_reg_wr_en_i
    ,input [31:0] MEM_fwd_data_i
    ,input [4:0] WB_rd_i
    ,input WB_reg_wr_en_i
    ,input [31:0] wb_data_i
    // (Final Project, timing) forward selects for the instruction now in ID, as they will be in
    // its first EX cycle: 0 = register file, 1 = WB, 2 = MEM (computed in Backend_top.v)
    ,input [1:0] fwd1_sel_i
    ,input [1:0] fwd2_sel_i
//=================================
    // output
    // data
    ,output wire         is_impl_o
    ,output  wire        pc_valid_o
    ,output  wire [31:0] pc_o
    ,output  wire [31:0] pc_p4_o
    ,output wire [31:0] inst_o
    
    ,output wire [31:0] reg_fwd_data1_o
    ,output wire [31:0] reg_fwd_data2_o
    
    ,output wire [31:0] imm_o
    
    ,output wire [4:0]  rd_o
    ,output wire [4:0]  rs1_o
    ,output wire [4:0]  rs2_o
    ,output wire [4:0]  rs3_o
    
    // reg
    ,output wire        reg_wr_en_o
    ,output wire [2:0]  reg_w_sel_o
    // mem
    ,output wire        mem_wr_en_o
    ,output wire        mem_rd_en_o
    ,output wire [3:0]  mem_ctrl_o
    // Br and Jump
    ,output wire        is_j_o
    ,output wire        is_jalr_o      // (Final Project, timing, v80) see reg_is_jalr
    ,output wire        is_br_o
    ,output wire        ras_predicted_o
    ,output wire [31:0] ras_predicted_pc_o
    ,output wire        jalr_target_valid_o
    ,output wire [31:0] jalr_target_o
    // ALU
    ,output wire [3:0]  ALU_ctrl_o
    ,output wire [31:0] ALU_o
    // (Final Project, timing, v85) the ALU result in parts, see ALU_top.v and the result mux in
    // Backend_top.v
    ,output wire [31:0] ALU_add_o
    ,output wire [31:0] ALU_sh_o
    ,output wire [31:0] ALU_ar_o
    ,output wire [31:0] ALU_lg_o
    ,output wire        ALU_is_sh_o
    ,output wire        ALU_is_add_o
    ,output wire        ALU_is_lt_o
    // (v85) reg_fwd_data1_o / reg_fwd_data2_o again, for the multiplier and the divider only
    ,output wire [31:0] mul_op1_o
    ,output wire [31:0] mul_op2_o
    // Branch
    ,output wire        br_taken_o
    // (Final Project, timing) the raw compares and br_taken per compare value, see BranchUnit.v
    ,output wire [2:0]  br_cmp_o
    ,output wire [7:0]  br_taken_d_o
    ,output wire        br_t_o          // (v98) the one compare the instruction uses, see BranchUnit.v
    ,output wire        br_t2_o         // (v102) the same compare from a second chain, see BranchUnit.v
    ,output wire        br_t3_o         // (v103) and from a third one (BTB), see BranchUnit.v

    // load/store address + mask + rotated store-data, computed here instead of lsu.v (Phase 1 roadmap)
    ,output wire [31:0] mem_addr_o
    ,output wire [ 3:0] mem_mask_o
    ,output wire [31:0] mem_data_wr_o
    // cacheable-address classification, computed here instead of MEM.v (Phase 1 roadmap)
    ,output wire         mem_cacheable_o

    // MUL/DIV
    ,output wire is_MUL_DIV_o
    ,output wire [2:0] MUL_DIV_ctrl_o

    // csr
    ,output wire [31:0] csr_rd_data_o

    // npu
    ,output wire is_npu_o

    ,output wire [1:0] bypass_sel_o
    ,output wire [31:0] bypass_o

    ,output wire fetch_invalid_o
// EX control
    ,output wire EX_start_o
    ,output wire MUL_DIV_start_o
    ,output wire NPU_start_o
    ,output wire mem_req_o
    
    ,input wire MUL_done_i
    ,input wire DIV_done_i
    ,input wire NPU_done_i
    //,input wire SYS_done_i
    
    ,output wire EX_done_o
);
// (Final Project, timing, v74) the EX clear arrives in two parts: clear is the redirect part
// (redirect_flush_x selected by the branch compare, the last signal of the cycle), clear_ab the
// admission part (admit_block_x, PipelineCtrl.v). The admission part used to be ORed into each of
// the eight per-compare values in front of that select (EX_clear_d[k]), so it went through two
// more LUT levels, the select mux and its 50-load net before it reached a register. Now the two
// parts meet in the LUT in front of each cleared flip-flop (PipelineRegisterC2, at the end of
// this file): the same value, redirect | admit_block.
wire clear_c = clear | clear_ab;     // used as such only by the simulation model of PipelineRegisterD
wire [31:0] reg_rd_data1_o;
wire [31:0] reg_rd_data2_o;

wire ALU_sel1_o;
wire ALU_sel2_o;

wire [2:0] cmp_op_o;
wire [11:0] csr_addr_o;
wire is_csr_o;
wire SYS_done;

// data
// (Final Project, timing) The registers that only carry data (PipelineRegisterD: inst, pc, pc + 4,
// the operands, imm, rd, the RAS / jalr targets) are not cleared for a bubble any more: clear is
// the last signal of the cycle (EX operand forward -> branch compare -> mispredict), and it was
// in the D logic of ~270 flip-flops. A bubble is made by the cleared control registers below
// (pc_valid, is_impl, the write / memory / branch / unit selects); every
// consumer of a data field is qualified by one of them (v74: cmp_op and csr_addr as well, see
// their registers below):
//   inst   : EX_is_jalr (is_j), the NPU funct fields (NPU_start), EX/MEM and the pending buffer
//            (cleared / not written when EX has no result)
//   pc, pc + 4, imm, operands, jalr / RAS targets : ALU, address, branch compare, link value and
//            the predictor update -- used through reg_w_sel / mem_req / control_resolved / the
//            unit start pulses, all 0 in a bubble
//   rd     : forward and load-use compares, always together with reg_wr_en / mem_rd_en
PipelineRegisterC2 #(.WIDTH( 1)) reg_is_impl   (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en), .data_i(is_impl_i),   .data_o(is_impl_o));
PipelineRegisterC2 #(.WIDTH( 1)) reg_pc_valid  (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en), .data_i(pc_valid_i),   .data_o(pc_valid_o));
PipelineRegisterD #(.WIDTH(32)) reg_inst      (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(inst_i),     .data_o(inst_o));
PipelineRegisterD #(.WIDTH(32)) reg_pc        (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(pc_i),      .data_o(pc_o));
PipelineRegisterD #(.WIDTH(32)) reg_pc_p4     (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(pc_p4_i),   .data_o(pc_p4_o));

PipelineRegisterD #(.WIDTH(32)) reg_rd_data1  (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(reg_rd_data1_i), .data_o(reg_rd_data1_o));
PipelineRegisterD #(.WIDTH(32)) reg_rd_data2  (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(reg_rd_data2_i), .data_o(reg_rd_data2_o));

PipelineRegisterD #(.WIDTH(32)) reg_imm       (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(imm_i),      .data_o(imm_o));
PipelineRegisterD #(.WIDTH(5)) reg_rd        (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(rd_i),       .data_o(rd_o));
PipelineRegisterC2 #(.WIDTH(5))  reg_rs1       (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(rs1_i),      .data_o(rs1_o));
PipelineRegisterC2 #(.WIDTH(5))  reg_rs2       (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(rs2_i),      .data_o(rs2_o));
PipelineRegisterC2 #(.WIDTH(5))  reg_rs3       (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(rs3_i),      .data_o(rs3_o));

// control
PipelineRegisterC2 #(.WIDTH(1))  reg_reg_wr_en (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(reg_wr_en_i), .data_o(reg_wr_en_o));
// (Final Project, timing, v105) the result select: PipelineRegisterC2 written out, so that it can be
// replicated (max_fanout): 100 loads, 1.6 ns of routing at the head of the result mux (EX_MEM result,
// -0.084 ns in the 130 MHz build of v104b)
(* keep = "true" *) wire [2:0] reg_w_sel_k = reg_w_sel_i;
(* max_fanout = 24 *) reg [2:0] reg_w_sel_q;
always @(posedge clk or negedge rst_n) begin
    if (~rst_n) reg_w_sel_q <= 3'd0;
    else if (en) begin
        if (clear | clear_ab) reg_w_sel_q <= 3'd0;
        else reg_w_sel_q <= reg_w_sel_k;
    end
end
assign reg_w_sel_o = reg_w_sel_q;
// mem
PipelineRegisterC2 #(.WIDTH(1))  reg_mem_rd_en (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(mem_rd_en_i), .data_o(mem_rd_en_o));
PipelineRegisterC2 #(.WIDTH(1))  reg_mem_wr_en (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(mem_wr_en_i), .data_o(mem_wr_en_o));
PipelineRegisterC2 #(.WIDTH(4))  reg_mem_ctrl  (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(mem_ctrl_i), .data_o(mem_ctrl_o));
// Br and Jump
PipelineRegisterC2 #(.WIDTH(1))  reg_is_j      (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(is_j_i), .data_o(is_j_o));
// (Final Project, timing, v80) "the instruction in EX is a jalr", decoded in ID. Backend_top.v
// used to decode it from inst_o (is_j_o && opcode / funct3 match). inst_o and is_j_o are loaded
// by the same enable from inst_i and is_j_i, and this register has the clear of is_j_o, so
// is_jalr_o == is_j_o && (inst_o is a jalr) in every cycle.
wire is_jalr_d = is_j_i && ((inst_i & `INST_JALR_MASK) == `INST_JALR);
PipelineRegisterC2 #(.WIDTH(1))  reg_is_jalr   (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(is_jalr_d), .data_o(is_jalr_o));
PipelineRegisterC2 #(.WIDTH(1))  reg_is_br     (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(is_br_i), .data_o(is_br_o));
PipelineRegisterC2 #(.WIDTH(1))  reg_ras_predicted    (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(ras_predicted_i),    .data_o(ras_predicted_o));
PipelineRegisterD #(.WIDTH(32)) reg_ras_predicted_pc (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(ras_predicted_pc_i), .data_o(ras_predicted_pc_o));
PipelineRegisterC2 #(.WIDTH(1))  reg_jalr_target_valid (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en), .data_i(jalr_target_valid_i), .data_o(jalr_target_valid_o));
PipelineRegisterD #(.WIDTH(32)) reg_jalr_target       (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en), .data_i(jalr_target_i),       .data_o(jalr_target_o));
// ALU
PipelineRegisterC2 #(.WIDTH(1))  reg_ALU_sel1  (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(ALU_sel1_i), .data_o(ALU_sel1_o));
PipelineRegisterC2 #(.WIDTH(1))  reg_ALU_sel2  (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(ALU_sel2_i), .data_o(ALU_sel2_o));
PipelineRegisterC2 #(.WIDTH(4))  reg_ALU_ctrl  (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(ALU_ctrl_i), .data_o(ALU_ctrl_o));
// cmp
// (Final Project, timing, v74) a data register: the only reader is BranchUnit, whose br_taken_d_o
// is 0 for every cmp_op when is_br = is_j = 0 (both cleared for a bubble)
PipelineRegisterD #(.WIDTH(3))  reg_cmp_op    (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(cmp_op_i), .data_o(cmp_op_o));
// MUL/DIV
PipelineRegisterC2 #(.WIDTH(1))  reg_is_MUL_DIV (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(is_MUL_DIV_i), .data_o(is_MUL_DIV_o));
PipelineRegisterC2 #(.WIDTH(3))  reg_MUL_DIV_ctrl (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(MUL_DIV_ctrl_i), .data_o(MUL_DIV_ctrl_o));
// csr
// (Final Project, timing, v74) a data register: the only reader is the read mux of CSR.v, whose
// output is used through reg_w_sel == 3 only (Backend_top.v EX_result_r; reg_w_sel is cleared
// for a bubble). These 12 flip-flops were the far end of the EX clear net.
PipelineRegisterD #(.WIDTH(12)) reg_csr_addr  (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),  .data_i(csr_addr_i), .data_o(csr_addr_o));
PipelineRegisterC2 #(.WIDTH(1))  reg_is_csr    (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(is_csr_i), .data_o(is_csr_o));

// vpu
PipelineRegisterC2 #(.WIDTH(1))  reg_is_npu    (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(is_npu_i), .data_o(is_npu_o));
// bypass
PipelineRegisterC2 #(.WIDTH(2))  reg_bypass_sel (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(bypass_sel_i), .data_o(bypass_sel_o));
// Fence
PipelineRegisterC2 #(.WIDTH(1))  reg_fetch_invalid (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en),  .data_i(fetch_invalid_i), .data_o(fetch_invalid_o));


// Forwarding
//
// (Final Project, timing) The forward selects used to be computed here, combinationally, by
// ForwardUnit from rs1_o / rs2_o against MEM_rd / WB_rd, and the result then went through a
// second mux (started ? held : current). Both sat at the head of every EX path (operand ->
// ALU / branch compare -> result / flush). They are now a registered 2-bit select per operand:
//
//   * A forward select is only observed in the first cycle of an instruction in EX (started = 0),
//     which is always the cycle right after an EX register load (en = 1): en = 0 means EX_done = 0,
//     which implies a valid implemented instruction, so started is 1 in every cycle after an
//     en = 0 edge and 0 in every cycle after an en = 1 edge.
//   * In that first cycle MEM_rd / MEM_reg_wr_en / WB_rd / WB_reg_wr_en hold what was on the
//     EX/MEM and MEM/WB register inputs one cycle earlier. Backend_top.v evaluates ForwardUnit's
//     comparison on those next-state values for the instruction in ID (fwd*_sel_i); it is loaded
//     here with the same en as rs1_o / rs2_o.
//   * After an en = 0 edge the select becomes 3 = "held operand", which replaces the started mux.
//   * (v96) A bubble does not clear the selects any more (it used to load 0 = "register file", as
//     ForwardUnit gives for the cleared rs = 0). The clear is the last signal of the cycle (WB
//     result -> forward mux -> branch compare -> redirect), and the operand registers behind the
//     selects are not cleared for a bubble either (PipelineRegisterD), so the operands of a
//     bubble were arbitrary values before: every consumer is qualified by a cleared control
//     register (see the list at the EX data registers above). A bubble has EX_done = 1, so it
//     never takes the en = 0 branch, and the next instruction loads its own selects. With
//     FP_BUBBLE_GARBAGE (simulation only) a bubble loads random selects.
//
// 0 = register file, 1 = WB, 2 = MEM, 3 = held operand
localparam [1:0] FWD_REG = 2'd0, FWD_WB = 2'd1, FWD_MEM = 2'd2, FWD_HELD = 2'd3;
reg [1:0] fwd1_sel_q, fwd2_sel_q;
`ifdef FP_BUBBLE_GARBAGE
// (v104) the random selects of a bubble, shared by fwd*_sel_q and the copies fwd*_sel_b below
reg [1:0] gb_s1, gb_s2;
always @(negedge clk) begin gb_s1 = $random; gb_s2 = $random; end
`endif
// (v74) kept as nets, like d_k of PipelineRegisterC2: the two clear parts and en are the late inputs
(* keep = "true" *) wire [1:0] fwd1_sel_k = fwd1_sel_i;
(* keep = "true" *) wire [1:0] fwd2_sel_k = fwd2_sel_i;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        fwd1_sel_q <= FWD_REG;
        fwd2_sel_q <= FWD_REG;
    end else if (en) begin
        fwd1_sel_q <= fwd1_sel_k;      // (v96) were (clear | clear_ab) ? FWD_REG : fwd*_sel_k
        fwd2_sel_q <= fwd2_sel_k;
`ifdef FP_BUBBLE_GARBAGE
        if (clear | clear_ab) begin fwd1_sel_q <= gb_s1; fwd2_sel_q <= gb_s2; end
`endif
    end else begin
        fwd1_sel_q <= FWD_HELD;
        fwd2_sel_q <= FWD_HELD;
    end
end

reg [31:0] held_fwd_data1;
reg [31:0] held_fwd_data2;

reg [31:0] fwd1_r, fwd2_r;
always @(*) begin
    case (fwd1_sel_q)
        FWD_WB:   fwd1_r = wb_data_i;
        FWD_MEM:  fwd1_r = MEM_fwd_data_i;
        FWD_HELD: fwd1_r = held_fwd_data1;
        default:  fwd1_r = reg_rd_data1_o;
    endcase
    case (fwd2_sel_q)
        FWD_WB:   fwd2_r = wb_data_i;
        FWD_MEM:  fwd2_r = MEM_fwd_data_i;
        FWD_HELD: fwd2_r = held_fwd_data2;
        default:  fwd2_r = reg_rd_data2_o;
    endcase
end
assign reg_fwd_data1_o = fwd1_r;
assign reg_fwd_data2_o = fwd2_r;

// (Final Project, timing, v85) The multiplier / divider operands: the same value as
// reg_fwd_data1_o / reg_fwd_data2_o, from forwarding muxes of their own with their own copies of
// the select registers (same next-state function, kept apart with dont_touch). The shared mux
// output fans out to the ALU, the memory address adder, the store data, the NPU operands ... and
// sat far from the DSP blocks; these copies only drive the multiplier and the divider.
(* dont_touch = "true" *) reg [1:0] fwd1_sel_m, fwd2_sel_m;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        fwd1_sel_m <= FWD_REG;
        fwd2_sel_m <= FWD_REG;
    end else if (en) begin
        fwd1_sel_m <= fwd1_sel_k;      // (v96) as fwd1_sel_q / fwd2_sel_q
        fwd2_sel_m <= fwd2_sel_k;
`ifdef FP_BUBBLE_GARBAGE
        if (clear | clear_ab) begin fwd1_sel_m <= $random; fwd2_sel_m <= $random; end
`endif
    end else begin
        fwd1_sel_m <= FWD_HELD;
        fwd2_sel_m <= FWD_HELD;
    end
end
(* dont_touch = "true" *) ex_fwdmux u_mulop1 (.s(fwd1_sel_m), .r(reg_rd_data1_o), .w(wb_data_i),
    .m(MEM_fwd_data_i), .h(held_fwd_data1), .y(mul_op1_o));
(* dont_touch = "true" *) ex_fwdmux u_mulop2 (.s(fwd2_sel_m), .r(reg_rd_data2_o), .w(wb_data_i),
    .m(MEM_fwd_data_i), .h(held_fwd_data2), .y(mul_op2_o));

// (Final Project, timing, v104) The operands of the second and third compare chain (BranchUnit.v:
// ID enable, instruction request, redirect, BTB): the same value as reg_fwd_data1_o /
// reg_fwd_data2_o, from forwarding muxes of their own with their own select registers, as for the
// multiplier. The shared mux outputs had 10 loads (1.2 to 1.4 ns of routing in front of the
// chains in the 130 MHz build of v103).
(* dont_touch = "true" *) reg [1:0] fwd1_sel_b, fwd2_sel_b;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        fwd1_sel_b <= FWD_REG;
        fwd2_sel_b <= FWD_REG;
    end else if (en) begin
        fwd1_sel_b <= fwd1_sel_k;
        fwd2_sel_b <= fwd2_sel_k;
`ifdef FP_BUBBLE_GARBAGE
        if (clear | clear_ab) begin fwd1_sel_b <= gb_s1; fwd2_sel_b <= gb_s2; end
`endif
    end else begin
        fwd1_sel_b <= FWD_HELD;
        fwd2_sel_b <= FWD_HELD;
    end
end
wire [31:0] br_op1, br_op2;
(* dont_touch = "true" *) ex_fwdmux u_brop1 (.s(fwd1_sel_b), .r(reg_rd_data1_o), .w(wb_data_i),
    .m(MEM_fwd_data_i), .h(held_fwd_data1), .y(br_op1));
(* dont_touch = "true" *) ex_fwdmux u_brop2 (.s(fwd2_sel_b), .r(reg_rd_data2_o), .w(wb_data_i),
    .m(MEM_fwd_data_i), .h(held_fwd_data2), .y(br_op2));

// (Final Project, timing, v79) The ALU operands. ALU_src1 = ALU_sel1 ? forwarded rs1 : pc (and
// ALU_src2 = ALU_sel2 ? imm : forwarded rs2) used to be a second mux behind the forward mux
// above, on the longest path of the CPU: MEM/WB result -> forward mux -> ALU_src mux -> shifter
// / adder -> result mux -> EX/MEM result. The two muxes are now one per operand, with a
// registered 2-bit select of its own, and the value that is not forwarded has its own register,
// chosen in ID (ALU_sel1_i / ALU_sel2_i come straight from the decoder):
//
//   alu_a_q    = ALU_sel1 ? rd_data1 : pc         loaded like reg_rd_data1 / reg_pc
//   fwda_sel_q = ALU_sel1 ? (fwd1_sel_q) : FWD_REG
//                after an en = 0 edge: ALU_sel1 ? FWD_HELD : FWD_REG (alu_a_q keeps the pc, as pc_o does)
//   alu_b_q    = ALU_sel2 ? imm : rd_data2
//   fwdb_sel_q = ALU_sel2 ? FWD_REG : (fwd2_sel_q); after an en = 0 edge ALU_sel2 ? FWD_REG : FWD_HELD
//
// so ALU_src1 / ALU_src2 are one 4:1 mux of registers each, equal to the old two-mux value in
// every cycle in which EX holds an instruction. In a bubble the not-forwarded register holds a
// different value than before (ALU_sel1_o / ALU_sel2_o are cleared, the new register was loaded
// with the choice of the squashed instruction); the ALU output of a bubble is not used, see the
// list at the EX data registers above (alu_a_q / alu_b_q are PipelineRegisterD like them).
wire [31:0] alu_a_q, alu_b_q;
PipelineRegisterD #(.WIDTH(32)) reg_alu_a (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),
    .data_i(ALU_sel1_i ? reg_rd_data1_i : pc_i), .data_o(alu_a_q));
PipelineRegisterD #(.WIDTH(32)) reg_alu_b (.clk(clk), .rst_n(rst_n), .clear(clear_c), .en(en),
    .data_i(ALU_sel2_i ? imm_i : reg_rd_data2_i), .data_o(alu_b_q));
reg [1:0] fwda_sel_q, fwdb_sel_q;
(* keep = "true" *) wire [1:0] fwda_sel_k = ALU_sel1_i ? fwd1_sel_i : FWD_REG;
(* keep = "true" *) wire [1:0] fwdb_sel_k = ALU_sel2_i ? FWD_REG : fwd2_sel_i;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        fwda_sel_q <= FWD_REG;
        fwdb_sel_q <= FWD_REG;
    end else if (en) begin
        fwda_sel_q <= fwda_sel_k;      // (v96) as fwd1_sel_q / fwd2_sel_q
        fwdb_sel_q <= fwdb_sel_k;
`ifdef FP_BUBBLE_GARBAGE
        if (clear | clear_ab) begin fwda_sel_q <= $random; fwdb_sel_q <= $random; end
`endif
    end else begin
        fwda_sel_q <= ALU_sel1_o ? FWD_HELD : FWD_REG;
        fwdb_sel_q <= ALU_sel2_o ? FWD_REG : FWD_HELD;
    end
end
reg [31:0] alu_a_r, alu_b_r;
always @(*) begin
    case (fwda_sel_q)
        FWD_WB:   alu_a_r = wb_data_i;
        FWD_MEM:  alu_a_r = MEM_fwd_data_i;
        FWD_HELD: alu_a_r = held_fwd_data1;
        default:  alu_a_r = alu_a_q;
    endcase
    case (fwdb_sel_q)
        FWD_WB:   alu_b_r = wb_data_i;
        FWD_MEM:  alu_b_r = MEM_fwd_data_i;
        FWD_HELD: alu_b_r = held_fwd_data2;
        default:  alu_b_r = alu_b_q;
    endcase
end

// EX start control
wire bypass_start;
wire ALU_start;
wire Br_start;
wire SYS_start;

// start logic
/*
set to 0 if
    - first cycle of execution
    - not executing
set to 1 if
    - not the first cycle of execution
*/
reg started;
always @(posedge clk or negedge rst_n) begin
    if(!rst_n) started <= 0;
    else begin
        if(en || !(pc_valid_o && is_impl_o)) started <= 0;
        else if((pc_valid_o && is_impl_o) && !started)
            started <= 1;
    end
end
assign EX_start_o = (!started) && (pc_valid_o && is_impl_o);

// the operands of the first EX cycle, held for the rest of a multi-cycle instruction
// (started = 0 <=> the selects above are not FWD_HELD, so this captures the forwarded value)
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        held_fwd_data1 <= 32'd0;
        held_fwd_data2 <= 32'd0;
    end else if (!started) begin
        held_fwd_data1 <= reg_fwd_data1_o;
        held_fwd_data2 <= reg_fwd_data2_o;
    end
end

`ifdef FP_FWD_SHADOW
// simulation only: the original combinational forwarding, checked against the registered selects
wire [1:0] sh_sel1, sh_sel2;
ForwardUnit m_Forward_shadow(
    .EX_rs1(rs1_o), .EX_rs2(rs2_o), .EX_rs3(rs3_o),
    .MEM_rd(MEM_rd_i), .MEM_reg_wr_en(MEM_reg_wr_en_i),
    .WB_rd(WB_rd_i),   .WB_reg_wr_en(WB_reg_wr_en_i),
    .EX_fwd_sel1(sh_sel1), .EX_fwd_sel2(sh_sel2)
);
wire [31:0] sh_cur1 = (sh_sel1 == 2'd0) ? wb_data_i : (sh_sel1 == 2'd2) ? MEM_fwd_data_i : reg_rd_data1_o;
wire [31:0] sh_cur2 = (sh_sel2 == 2'd0) ? wb_data_i : (sh_sel2 == 2'd2) ? MEM_fwd_data_i : reg_rd_data2_o;
wire [1:0]  sh_exp1 = started ? FWD_HELD : (sh_sel1 == 2'd0) ? FWD_WB : (sh_sel1 == 2'd2) ? FWD_MEM : FWD_REG;
wire [1:0]  sh_exp2 = started ? FWD_HELD : (sh_sel2 == 2'd0) ? FWD_WB : (sh_sel2 == 2'd2) ? FWD_MEM : FWD_REG;
reg [31:0] sh_held1, sh_held2;
reg        fwd_shadow_err /* verilator public */;
integer    fwd_shadow_n   /* verilator public */;
always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin sh_held1 <= 32'd0; sh_held2 <= 32'd0; fwd_shadow_err <= 1'b0; fwd_shadow_n <= 0; end
    else begin
        if (!started) begin sh_held1 <= sh_cur1; sh_held2 <= sh_cur2; end
        fwd_shadow_n <= fwd_shadow_n + 1;
        // (v96) the selects and the operands whenever EX holds an instruction: a bubble does not
        // clear the selects any more
        if ((pc_valid_o && (fwd1_sel_q != sh_exp1 || fwd2_sel_q != sh_exp2 ||
                            reg_fwd_data1_o != (started ? sh_held1 : sh_cur1) ||
                            reg_fwd_data2_o != (started ? sh_held2 : sh_cur2) ||
                            mul_op1_o != reg_fwd_data1_o || mul_op2_o != reg_fwd_data2_o)) ||
            is_jalr_o != (is_j_o && ((inst_o & `INST_JALR_MASK) == `INST_JALR)) ||
            (pc_valid_o && (alu_a_r != (ALU_sel1_o ? reg_fwd_data1_o : pc_o) ||
                            alu_b_r != (ALU_sel2_o ? imm_o : reg_fwd_data2_o)))) begin
            if (!fwd_shadow_err)
                $display("FWD SHADOW MISMATCH pc=%h started=%b sel=%d/%d exp=%d/%d", pc_o, started,
                         fwd1_sel_q, fwd2_sel_q, sh_exp1, sh_exp2);
            fwd_shadow_err <= 1'b1;
        end
    end
end
`endif
// ====================================================================

// ALU src
// (v79) one mux per operand, see alu_a_q / fwda_sel_q above. The original:
//   ALU_src1 = ALU_sel1_o ? reg_fwd_data1_o : pc_o;  ALU_src2 = ALU_sel2_o ? imm_o : reg_fwd_data2_o;
`ifdef FP_V79_OLD_ALUSRC
wire [31:0] ALU_src1 = ALU_sel1_o ? reg_fwd_data1_o : pc_o;
wire [31:0] ALU_src2 = ALU_sel2_o ? imm_o : reg_fwd_data2_o;
`else
wire [31:0] ALU_src1 = alu_a_r;
wire [31:0] ALU_src2 = alu_b_r;
`endif

assign bypass_start = EX_start_o && (|bypass_sel_o);
assign ALU_start = EX_start_o && (|ALU_ctrl_o);
assign Br_start  = EX_start_o && (is_br_o || is_j_o);
assign SYS_start = EX_start_o && is_csr_o;
assign MUL_DIV_start_o = EX_start_o && is_MUL_DIV_o;
assign NPU_start_o = EX_start_o && is_npu_o;
// (Final Project, timing, v74) "the instruction in EX is a valid memory operation" has a register
// of its own. It has the clock, reset, clear and enable of reg_pc_valid / reg_is_impl /
// reg_mem_rd_en / reg_mem_wr_en / reg_mem_ctrl, and its input is the function of their inputs
// that pc_valid_o && is_impl_o && (load | store | cbo.* | fence.i) is of their outputs (0 for an
// all-zero input, like the cleared registers), so it holds that value in every cycle.
// mem_req_o starts the admission chain (mem_req -> mem_pending_now_or_soon -> admit_block ->
// the clear / enable logic of the ID and EX registers): it is one LUT behind two registers now,
// it used to be two LUT levels behind eight.
wire mem_op_d = pc_valid_i && is_impl_i &&
                (mem_wr_en_i || mem_rd_en_i || (mem_ctrl_i[1:0] == 2'b11) || (mem_ctrl_i[2:1] == 2'b11));
wire mem_op_q;
PipelineRegisterC2 #(.WIDTH(1)) reg_mem_op (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en), .data_i(mem_op_d), .data_o(mem_op_q));
assign mem_req_o = (!started) && mem_op_q;

// Load/store address + byte mask + rotated store-data =====
// decode mirrors lsu.v's former lb_inst/lh_inst/.../sw_inst (now computed here, one cycle earlier)
wire mem_is_lb_w = (mem_ctrl_o[2:0] == 3'b001) & mem_rd_en_o & mem_req_o;
wire mem_is_lh_w = (mem_ctrl_o[2:0] == 3'b010) & mem_rd_en_o & mem_req_o;
wire mem_is_lw_w = (mem_ctrl_o[2:0] == 3'b100) & mem_rd_en_o & mem_req_o;
wire mem_is_sb_w = (mem_ctrl_o[2:0] == 3'b001) & mem_wr_en_o & mem_req_o;
wire mem_is_sh_w = (mem_ctrl_o[2:0] == 3'b010) & mem_wr_en_o & mem_req_o;
wire mem_is_sw_w = (mem_ctrl_o[2:0] == 3'b100) & mem_wr_en_o & mem_req_o;

assign mem_addr_o = reg_fwd_data1_o + imm_o;

// Cacheable-address classification, moved here from MEM.v: same range check
// mmu.v's d_cachable uses (mmu.v:3-4,76), duplicated as a plain combinational
// function of mem_addr_o so MEM.v no longer has to re-derive it after the
// address arrives one stage later.
localparam [31:0] D_ADDR_MIN = 32'h6000_0000;
localparam [31:0] D_ADDR_MAX = 32'hFFFF_FFFF;
// Final Project (timing): the whole MEM fast-path eligibility is classified here and held by
// EX_MEM_Reg (MEM.v's dispatch_is_fast = req_p & this bit): plain load / store, cacheable, aligned
wire mem_misaligned_w = ((mem_addr_o[1:0] == 2'b11) && (mem_ctrl_o[2:0] == 3'b010)) ||
                        ((mem_addr_o[1:0] != 2'b00) && (mem_ctrl_o[2:0] == 3'b100));
assign mem_cacheable_o = (mem_addr_o >= D_ADDR_MIN) && (mem_addr_o <= D_ADDR_MAX) &&
                         (mem_rd_en_o || mem_wr_en_o) && !mem_misaligned_w;

reg [31:0] mem_data_wr_r;
reg [ 3:0] mem_mask_r;
always @(*) begin
    mem_mask_r = 4'b0000; mem_data_wr_r = 32'b0;
    if (mem_is_sw_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {reg_fwd_data2_o[15:0], 16'h0};
        2'b01:   mem_data_wr_r = {reg_fwd_data2_o[23:0], 8'h0};
        2'b00:   mem_data_wr_r = reg_fwd_data2_o;
        endcase
    end else if (mem_is_sh_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {reg_fwd_data2_o[15:0], 16'h0};
        2'b01:   mem_data_wr_r = {8'h0, reg_fwd_data2_o[15:0], 8'h0};
        2'b00:   mem_data_wr_r = {16'h0, reg_fwd_data2_o[15:0]};
        endcase
    end else if (mem_is_sb_w) begin
        case (mem_addr_o[1:0])
        2'b11:   mem_data_wr_r = {reg_fwd_data2_o[7:0], 24'h0};
        2'b10:   mem_data_wr_r = {{8'h0, reg_fwd_data2_o[7:0]}, 16'h0};
        2'b01:   mem_data_wr_r = {{16'h0, reg_fwd_data2_o[7:0]}, 8'h0};
        2'b00:   mem_data_wr_r = {24'h0, reg_fwd_data2_o[7:0]};
        endcase
    end

    if (mem_is_sw_w || mem_is_lw_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b1100;
        2'b01: mem_mask_r = 4'b1110; 2'b00: mem_mask_r = 4'b1111;
        endcase
    end else if (mem_is_sh_w || mem_is_lh_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b1100;
        2'b01: mem_mask_r = 4'b0110; 2'b00: mem_mask_r = 4'b0011;
        endcase
    end else if (mem_is_sb_w || mem_is_lb_w) begin
        case (mem_addr_o[1:0])
        2'b11: mem_mask_r = 4'b1000; 2'b10: mem_mask_r = 4'b0100;
        2'b01: mem_mask_r = 4'b0010; 2'b00: mem_mask_r = 4'b0001;
        endcase
    end
end
assign mem_mask_o    = mem_mask_r;
assign mem_data_wr_o = mem_data_wr_r;

// ALU =========================
wire ALU_done;
ALU_top m_ALU(
    .ALU_ctrl(ALU_ctrl_o),
    .a(ALU_src1),
    .b(ALU_src2),
    .is_imm_i(ALU_sel2_o),
    
    .out(ALU_o),
    .add_o(ALU_add_o), .sh_o(ALU_sh_o), .ar_o(ALU_ar_o), .lg_o(ALU_lg_o),
    .is_sh_o(ALU_is_sh_o), .is_add_o(ALU_is_add_o), .is_lt_o(ALU_is_lt_o)
);
assign ALU_done = ALU_start;

// BypassUnit ==================
wire bypass_done;
BypassUnit m_BypassUnit(
    .bypass_sel(bypass_sel_o),
    .imm(imm_o),
    .reg_data1(reg_fwd_data1_o),
    .result_o(bypass_o)
);
assign bypass_done = bypass_start;

// Branch Unit =================
wire Br_done;
BranchUnit m_Branch(
    .is_br(is_br_o),
    .is_j(is_j_o),
    .cmp_op(cmp_op_o),
    .reg_rd_data1(reg_fwd_data1_o),
    .reg_rd_data2(reg_fwd_data2_o),
    .reg_rd_data1_b(br_op1),           // (v104) the same operands, from the copies above
    .reg_rd_data2_b(br_op2),

    .br_taken(br_taken_o),
    .cmp_o(br_cmp_o),
    .br_taken_d_o(br_taken_d_o),
    .cmp_t_o(br_t_o),
    .cmp_t2_o(br_t2_o),
    .cmp_t3_o(br_t3_o)
);
assign Br_done = Br_start;

// CSR =========================
CSR m_CSR(
    .clk(clk),
    .rst_n(rst_n),
    .csr_rd_addr_i(csr_addr_o),
    .csr_rd_data_o(csr_rd_data_o)
);

assign SYS_done = SYS_start;

// EX done logic
//
// Memory is dispatch-and-forget again: mem_req_o itself (the EX_start_o pulse
// for a load/store/CBO/fence.i, already qualified by the memory-op decode) is what
// retires the instruction out of EX, not a completion strobe. EX no longer
// knows or cares when the access actually finishes -- MEM.v owns that, using
// the request register it already latches off this same mem_req_o pulse.
// This brings the load-use hazard back (a dependent instruction can enter EX
// before the load's data exists), so something downstream of EX -- MEM.v's
// own busy/admission tracking plus a stall into EX -- has to interlock it;
// EX itself has no completion signal left to interlock on.
//
// MUL/DIV are unaffected by this: both still hold EX until their own
// completion strobe, same as before.
//
// Each completion strobe is qualified by the instruction actually in EX. The
// units' done pulses are one cycle wide and are not otherwise tied to who owns
// them, so an unqualified strobe could retire an unrelated instruction that
// happened to be sitting in EX.
wire MUL_done_w = MUL_done_i && is_MUL_DIV_o && ~MUL_DIV_ctrl_o[2];
wire DIV_done_w = DIV_done_i && is_MUL_DIV_o &&  MUL_DIV_ctrl_o[2];

// (Final Project, timing, v96) EX_done was
//   (!pc_valid_o) | (!is_impl_o) | ALU_done | Br_done | mem_req_o | MUL_done_w | SYS_done |
//   bypass_done | DIV_done_w | NPU_done_i
// one OR behind the unit selects (ALU_ctrl, is_br, is_j, is_csr, bypass_sel, the memory fields) and
// started. ALU_done / Br_done / SYS_done / bypass_done / mem_req_o are "first cycle (started = 0)
// of a valid implemented instruction of that kind". Such an instruction therefore has EX_done = 1
// in its first cycle, the EX register loads (en = EX_done) and started never becomes 1 for it:
// started = 1 implies an instruction of none of these kinds. So
//   EX_done = ~slow | MUL_done_w | DIV_done_w | NPU_done_i
// with slow = "valid implemented instruction that is none of ALU / branch / jump / csr / bypass /
// memory operation" (a multiply, a divide, an NPU instruction; an instruction with no unit at all
// waits as before). slow has a register of its own, like mem_op_q above: the clock, reset, clear
// and enable of the control registers it replaces and the same function of their inputs (0 for an
// all-zero input). EX_done is the enable of the EX registers and goes into MEM_en / MEM_clear and
// the stall logic of ID; it is two LUTs behind three registers and the done strobes now.
wire slow_d = pc_valid_i && is_impl_i &&
              !((|ALU_ctrl_i) ||
                is_br_i ||
                is_j_i ||
                is_csr_i ||
                (|bypass_sel_i) ||
                mem_wr_en_i || mem_rd_en_i || (mem_ctrl_i[1:0] == 2'b11) || (mem_ctrl_i[2:1] == 2'b11));
wire slow_q;
PipelineRegisterC2 #(.WIDTH(1)) reg_slow (.clk(clk), .rst_n(rst_n), .clear(clear), .clear_ab(clear_ab), .en(en), .data_i(slow_d), .data_o(slow_q));
(* keep = "true" *) wire md_done_k = is_MUL_DIV_o & (MUL_DIV_ctrl_o[2] ? DIV_done_i : MUL_done_i);   // MUL_done_w | DIV_done_w
assign EX_done_o = ~slow_q | md_done_k | NPU_done_i;
`ifdef FP_FWD_SHADOW
// simulation only, every cycle: the original expression, and the register against the function of
// the control registers it stands for
wire EX_done_ref = (!pc_valid_o) | (!is_impl_o) |
    ALU_done | Br_done | mem_req_o | MUL_done_w |
    SYS_done | bypass_done | DIV_done_w |
    NPU_done_i;
wire slow_ref = pc_valid_o && is_impl_o &&
                !((|ALU_ctrl_o) || is_br_o || is_j_o || is_csr_o || (|bypass_sel_o) ||
                  mem_wr_en_o || mem_rd_en_o || (mem_ctrl_o[1:0] == 2'b11) || (mem_ctrl_o[2:1] == 2'b11));
wire v96_exdone_bad = (EX_done_o !== EX_done_ref) || (slow_q !== slow_ref);
`endif

endmodule

// (Final Project, timing) pipeline register for a data-only field: same reset and enable as
// PipelineRegister, but a bubble (clear) leaves the value undefined instead of zero (it loads
// data_i; with FP_BUBBLE_GARBAGE, simulation only, it loads a random value to show that nothing
// depends on it).
module PipelineRegisterD #(parameter WIDTH = 32) (
    input clk,
    input rst_n,
    input clear,
    input en,
    input [WIDTH-1:0] data_i,
    output reg [WIDTH-1:0] data_o
);
`ifdef FP_BUBBLE_GARBAGE
    reg [63:0] g;
`endif
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) data_o <= {WIDTH{1'b0}};
        else if (en) begin
`ifdef FP_BUBBLE_GARBAGE
            if (clear) begin g = {$random, $random}; data_o <= g[WIDTH-1:0]; end
            else data_o <= data_i;
`else
            data_o <= data_i;
`endif
        end
    end
endmodule

// (Final Project, timing, v74) PipelineRegister for the control fields of EX, with the clear in two
// parts (clear_c in Exec). Both parts are late (branch compare / D-cache hit predictor), the data
// comes from the decoder of the instruction in ID with nanoseconds to spare. d_k is kept as a
// net so that the LUT in front of each flip-flop is  d & ~clear & ~clear_ab , whatever the width
// of the decode function behind d (left to itself, synthesis put a shared clear | clear_ab LUT in
// front of the registers whose decode function already filled a LUT).
module PipelineRegisterC2 #(parameter WIDTH = 1) (
    input wire clk,
    input wire rst_n,
    input wire clear,
    input wire clear_ab,
    input wire en,
    input wire [WIDTH-1:0] data_i,
    output reg [WIDTH-1:0] data_o
);
    (* keep = "true" *) wire [WIDTH-1:0] d_k = data_i;
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) data_o <= {WIDTH{1'b0}};
        else if (en) begin
            if (clear | clear_ab) data_o <= {WIDTH{1'b0}};
            else data_o <= d_k;
        end
    end
endmodule

// (Final Project, timing, v85) forwarding mux of the multiplier / divider operands, see Exec
module ex_fwdmux (
    input  wire [1:0]  s,      // 0 = register file value, 1 = WB, 2 = MEM, 3 = held operand
    input  wire [31:0] r,
    input  wire [31:0] w,
    input  wire [31:0] m,
    input  wire [31:0] h,
    output reg  [31:0] y
);
always @(*) begin
    case (s)
        2'd1:    y = w;
        2'd2:    y = m;
        2'd3:    y = h;
        default: y = r;
    endcase
end
endmodule
