/* verilator lint_off UNUSEDSIGNAL */
`include "riscv_defs.v"
// (Final Project, timing) Same function as before, written flat instead of through ALU.v:
//   * SUB is a + ~b + 1 in one carry chain (was: negate b in a first chain, then add);
//   * the shifters take their amount straight from b[4:0] (was: behind the negate / select mux of
//     ALU.v, although a shift never negates b), and each operation has its own datapath, so the
//     operand reaches the result mux through one of them instead of through a chain of them.
// Unused control codes still give 0.
module ALU_top(
    input [3:0] ALU_ctrl,
    input [31:0] a,
    input [31:0] b,
    input        is_imm_i,
    output reg [31:0] out,
    // (Final Project, timing, v85) the result in parts, so that the stage's result mux can take
    // each of them in its last LUT instead of behind a result mux of the ALU:
    //   out == is_sh_o ? sh_o : (is_add_o | (bit 0 & is_lt_o)) ? ar_o : lg_o      (per bit)
    output [31:0] add_o,     // a + b / a - b: ADD / SUB, and the target of every branch and jump
    output [31:0] sh_o,      // result of SLL / SRL / SRA
    output [31:0] ar_o,      // add_o, with the compare result of SLT / SLTU in bit 0
    output [31:0] lg_o,      // result of AND / OR / XOR, 0 for every other code
    output        is_sh_o,
    output        is_add_o,
    output        is_lt_o
);

wire        sub    = (ALU_ctrl == `ALU_SUB);
wire [31:0] addsub = a + (b ^ {32{sub}}) + {31'd0, sub};
wire [31:0] sll    = a << b[4:0];
wire [31:0] srl    = a >> b[4:0];
wire [31:0] sra    = $signed(a) >>> b[4:0];

// (Final Project, timing, v85) The shifts as three LUT levels. The three shifters above were
// built as four LUT levels plus two more in the result mux below, and operand -> shifter ->
// result mux -> EX/MEM result was the longest path of the CPU. Here every stage is a 4:1 mux (one
// LUT6): by b[1:0], by 4 * b[3:2], and the last one takes the shift by 16 and the direction
// together. A right shift fills with fill = arithmetic & sign (SRL and SRA share one shifter).
// The stage outputs are kept as nets so that the stages stay LUTs of their own.
wire        left  = (ALU_ctrl == `ALU_SHIFTL);
wire        arith = (ALU_ctrl == `ALU_SHIFTR_ARITH);
(* keep = "true" *) wire        fill_k = arith & a[31];
(* keep = "true" *) wire [31:0] l1 = a << b[1:0];
(* keep = "true" *) wire [31:0] l2 = l1 << {b[3:2], 2'b00};
wire signed [32:0] r0x = {arith & a[31], a};
wire signed [32:0] r1x = r0x >>> b[1:0];
(* keep = "true" *) wire [31:0] r1 = r1x[31:0];
wire signed [32:0] r1f = {fill_k, r1};
wire signed [32:0] r2x = r1f >>> {b[3:2], 2'b00};
(* keep = "true" *) wire [31:0] r2 = r2x[31:0];
wire signed [32:0] r2f = {fill_k, r2};
wire signed [32:0] r3x = r2f >>> {b[4], 4'b0000};
wire        [31:0] l3  = l2 << {b[4], 4'b0000};
assign sh_o = left ? l3 : r3x[31:0];

wire lt_u = a < b;
wire lt_s = $signed(a) < $signed(b);
wire is_and = (ALU_ctrl == `ALU_AND), is_or = (ALU_ctrl == `ALU_OR), is_xor = (ALU_ctrl == `ALU_XOR);
assign is_sh_o  = (ALU_ctrl[3:2] == 2'b00) & (ALU_ctrl[1:0] != 2'b00);
assign is_add_o = (ALU_ctrl == `ALU_ADD) | (ALU_ctrl == `ALU_SUB);
assign is_lt_o  = (ALU_ctrl == `ALU_LESS_THAN) | (ALU_ctrl == `ALU_LESS_THAN_SIGNED);
assign add_o    = addsub;
assign ar_o     = {addsub[31:1], is_lt_o ? (ALU_ctrl[0] ? lt_s : lt_u) : addsub[0]};
assign lg_o     = is_and ? (a & b) : is_or ? (a | b) : is_xor ? (a ^ b) : 32'd0;

always @(*) begin
    case (ALU_ctrl)
        `ALU_ADD,
        `ALU_SUB:              out = addsub;
        `ALU_AND:              out = a & b;
        `ALU_OR:               out = a | b;
        `ALU_XOR:              out = a ^ b;
        `ALU_SHIFTL:           out = sll;
        `ALU_SHIFTR:           out = srl;
        `ALU_SHIFTR_ARITH:     out = sra;
        `ALU_LESS_THAN:        out = {31'b0, a < b};
        `ALU_LESS_THAN_SIGNED: out = {31'b0, $signed(a) < $signed(b)};
        default:               out = 32'b0;
    endcase
end

endmodule
