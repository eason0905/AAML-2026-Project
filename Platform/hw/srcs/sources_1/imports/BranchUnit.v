module BranchUnit (
    input is_br,
    input is_j,

    input [2:0] cmp_op,
    input signed [31:0] reg_rd_data1,
    input signed [31:0] reg_rd_data2,
    // (Final Project, timing, v104) the same operands from forward muxes of their own (Exec.v), for
    // the second and third chain
    input [31:0] reg_rd_data1_b,
    input [31:0] reg_rd_data2_b,

    output br_taken, // inst br taken
    // (Final Project, timing) the three raw compares {ltu, lt, eq} of the operands, and br_taken
    // for each of their eight values (a function of is_br / is_j / cmp_op only):
    // br_taken == br_taken_d_o[cmp_o]. The operands arrive late (EX forward mux), so everything
    // that depends on br_taken is prepared per value from registers and selected by cmp_o last
    // (Backend_top.v, PipelineCtrl.v).
    output [2:0] cmp_o,
    output [7:0] br_taken_d_o,
    // (Final Project, timing, v98) the one compare the instruction uses, see the end of the file:
    // br_taken == cmp_t_o ? br_taken_d_o[7] : br_taken_d_o[0]
    output cmp_t_o,
    // (Final Project, timing, v102) the same compare from a second chain of its own (br_cmp_chain
    // below), for the few selects on the failing paths of the 130 MHz build of v100
    output cmp_t2_o,
    // (Final Project, timing, v103) a third copy, for the BTB counter update (resolve_cmp_o)
    output cmp_t3_o
);
// 0 beq
// 1 bne
// 2 blt
// 3 bge
// 4 bltu
// 5 bgeu

wire cmp_eq  = (reg_rd_data1 == reg_rd_data2);
wire cmp_lt  = (reg_rd_data1 < reg_rd_data2);
wire cmp_ltu = ($unsigned(reg_rd_data1) < $unsigned(reg_rd_data2));
assign cmp_o = {cmp_ltu, cmp_lt, cmp_eq};

// the original case statement, with the compares as an argument
function bt_f(input [2:0] op, input br, input j, input [2:0] c);
    begin
        case (op)
            3'b000: bt_f = (br & c[0]) | j;    // beq
            3'b001: bt_f = (br & ~c[0]) | j;   // bne
            3'b010: bt_f = (br & c[1]) | j;    // blt
            3'b011: bt_f = (br & ~c[1]) | j;   // bge
            3'b100: bt_f = (br & c[2]) | j;    // bltu
            3'b101: bt_f = (br & ~c[2]) | j;   // bgeu
            default: bt_f = 1'b0;              // default case
        endcase
    end
endfunction

genvar ci;
generate for (ci = 0; ci < 8; ci = ci + 1) begin : bt_g
    assign br_taken_d_o[ci] = bt_f(cmp_op, is_br, is_j, ci[2:0]);
end endgenerate

assign br_taken = br_taken_d_o[cmp_o];

// (Final Project, timing, v98) One compare instead of three. br_taken_d_o depends on the three
// compares only through the bit cmp_op selects (bt_f above: eq for 0 / 1, lt for 2 / 3, ltu for
// 4 / 5, none for 6 / 7). The same holds for every table X that is prepared per compare value
// from it (Backend_top.v, PipelineCtrl.v, BTB.sv), so
//   X[cmp_o] == cmp_t_o ? X[7] : X[0]    with cmp_t_o = cmp_op[2] ? ltu : cmp_op[1] ? lt : eq
// and each consumer selects with one bit (one LUT) instead of an 8:1 mux behind three compares.
// cmp_t_o is the carry out of one chain over 16 two-bit digits, the most significant digit last:
//   cp  the digits are equal: the carry passes
//   cg  a digit < b digit (in the two less-than modes only): the carry is set
//   the carry in is 1 for the equality (so the carry out is "all digits equal") and 0 for less-than
//   signed less-than is the unsigned one with both sign bits inverted
// It is written as an addition so that it maps to the carry chain: the digit sum cg + (cp | cg) +
// carry has the carry out cg | (cp & carry). cmp_o and br_taken above are only read by the
// simulation checks now (no loads in synthesis).
wire [31:0] ua = reg_rd_data1;
wire [31:0] ub = reg_rd_data2;
wire m_eq = (cmp_op[2:1] == 2'b00);
wire m_sg = (cmp_op[2:1] == 2'b01);
wire [15:0] cp, cg;
genvar di;
generate for (di = 0; di < 16; di = di + 1) begin : g_dg
    wire [1:0] xa = (di == 15) ? {ua[31] ^ m_sg, ua[30]} : ua[2*di +: 2];
    wire [1:0] xb = (di == 15) ? {ub[31] ^ m_sg, ub[30]} : ub[2*di +: 2];
    assign cp[di] = (ua[2*di +: 2] == ub[2*di +: 2]);
    assign cg[di] = ~m_eq & (xa < xb);
end endgenerate
wire [16:0] cs = {1'b0, cg} + {1'b0, cp | cg} + {16'b0, m_eq};
assign cmp_t_o = cs[16];
// (Final Project, timing, v102) cmp_t_o had 78 loads all over the backend (1.9 ns of routing in
// front of the ID enable select, -0.417 ns in the 130 MHz build of v100). A second copy of the
// chain (own digit LUTs and carry chain, kept apart by dont_touch) drives only the ID enable and
// instruction request selects (PipelineCtrl.v) and the redirect outputs (Backend_top.v).
(* dont_touch = "true" *) br_cmp_chain u_t2 (.ua(reg_rd_data1_b), .ub(reg_rd_data2_b), .cmp_op(cmp_op), .t(cmp_t2_o));
// (Final Project, timing, v103) a third copy for the BTB (Frontend): br_t -> BTB counter RAM had
// 2.1 ns of routing on the 71-load net (-0.030 ns in the 130 MHz build of v102)
(* dont_touch = "true" *) br_cmp_chain u_t3 (.ua(reg_rd_data1_b), .ub(reg_rd_data2_b), .cmp_op(cmp_op), .t(cmp_t3_o));
`ifdef FP_FWD_SHADOW
// simulation only, every cycle: against the plain compares (reported by Backend_top.v, this module
// has no clock)
wire t_bad = cmp_t_o !== (cmp_op[2] ? cmp_ltu : cmp_op[1] ? cmp_lt : cmp_eq);
wire t2_bad = cmp_t2_o !== cmp_t_o ||    // (v102) reported by Backend_top.v
              reg_rd_data1_b !== reg_rd_data1 || reg_rd_data2_b !== reg_rd_data2;   // (v104)
wire t3_bad = cmp_t3_o !== cmp_t_o;       // (v103) reported by Backend_top.v
`endif

endmodule

// (Final Project, timing, v102) the compare chain of BranchUnit (cmp_t_o, see there) as a module
module br_cmp_chain (input [31:0] ua, input [31:0] ub, input [2:0] cmp_op, output t);
wire m_eq = (cmp_op[2:1] == 2'b00);
wire m_sg = (cmp_op[2:1] == 2'b01);
wire [15:0] cp, cg;
genvar di;
generate for (di = 0; di < 16; di = di + 1) begin : g_dg
    wire [1:0] xa = (di == 15) ? {ua[31] ^ m_sg, ua[30]} : ua[2*di +: 2];
    wire [1:0] xb = (di == 15) ? {ub[31] ^ m_sg, ub[30]} : ub[2*di +: 2];
    assign cp[di] = (ua[2*di +: 2] == ub[2*di +: 2]);
    assign cg[di] = ~m_eq & (xa < xb);
end endgenerate
wire [16:0] cs = {1'b0, cg} + {1'b0, cp | cg} + {16'b0, m_eq};
assign t = cs[16];
endmodule
