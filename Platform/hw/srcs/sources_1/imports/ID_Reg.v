module ID_Reg (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,
    input  wire        en2,        // (v103) == en, a second copy: reg_pc_valid and reg_inst
    input  wire        clear,
    // (Final Project, timing, v98) the same clear as it arrives: clear == clear_t ? clear_c1 : clear_c0.
    // clear_t is the branch compare of the instruction in EX, the last signal of the cycle; c1 / c0
    // come from registers.
    input  wire        clear_t,
    input  wire        clear_c1,
    input  wire        clear_c0,
    input  wire        pc_valid_i,
    input  wire [31:0] pc_i,
    input  wire [31:0] pc_p4_i,
    output wire        pc_valid_o,
    output wire [31:0] pc_o,
    output wire [31:0] pc_p4_o,
    input  wire [31:0] inst_i,
    output wire [31:0] inst_o
);
    // (Final Project, timing, v98) The clear was the 8:1 mux of PipelineCtrl.v behind the three branch
    // compares, a net with 98 loads and one LUT in front of every D input here (the failing paths of
    // the 125 MHz build of v97, -0.047 ns). Now:
    //   valid bit, instruction   the clear is folded into the D logic: d & ~(t ? c1 : c0), one LUT
    //                            behind the compare (PipelineRegisterT below)
    //   pc, pc + 4               data-only (PipelineRegisterD, Exec.v): a bubble leaves them
    //                            undefined. They are read by the pc registers of EX (data-only as
    //                            well, every use qualified by the valid bit / the control flags of
    //                            EX, which a bubble clears) and by the push of the RAS (only for a
    //                            valid call in ID). The instruction of a bubble is still 0, so the
    //                            decoder gives no control flags for it.
    PipelineRegisterT #(.WIDTH( 1)) reg_pc_valid (.clk(clk), .rst_n(rst_n), .t(clear_t), .c1(clear_c1), .c0(clear_c0), .en(en2), .data_i(pc_valid_i),   .data_o(pc_valid_o));
    PipelineRegisterD #(.WIDTH(32)) reg_pc       (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .data_i(pc_i),   .data_o(pc_o));
    PipelineRegisterD #(.WIDTH(32)) reg_pc4      (.clk(clk), .rst_n(rst_n), .clear(clear), .en(en), .data_i(pc_p4_i), .data_o(pc_p4_o));
    PipelineRegisterT #(.WIDTH(32)) reg_inst     (.clk(clk), .rst_n(rst_n), .t(clear_t), .c1(clear_c1), .c0(clear_c0), .en(en2), .data_i(inst_i), .data_o(inst_o));
endmodule

// (Final Project, timing, v98) PipelineRegister with the clear given as t ? c1 : c0, t being the late
// select. Each D input is one LUT4 of its own (pr_fold, kept as a cell so that synthesis does not
// share the t ? c1 : c0 mux between the bits and put a second LUT level behind t).
module PipelineRegisterT #(parameter WIDTH = 32) (
    input  wire             clk,
    input  wire             rst_n,
    input  wire             en,
    input  wire             t,
    input  wire             c1,
    input  wire             c0,
    input  wire [WIDTH-1:0] data_i,
    output reg  [WIDTH-1:0] data_o
);
    wire [WIDTH-1:0] d_f;
    genvar fi;
    generate for (fi = 0; fi < WIDTH; fi = fi + 1) begin : g_f
        (* dont_touch = "true" *) pr_fold f (.d(data_i[fi]), .t(t), .c1(c1), .c0(c0), .y(d_f[fi]));
    end endgenerate
    always @(posedge clk or negedge rst_n) begin
        if (~rst_n) data_o <= {WIDTH{1'b0}};
        else if (en) data_o <= d_f;
    end
endmodule

module pr_fold (
    input  wire d,
    input  wire t,
    input  wire c1,
    input  wire c0,
    output wire y
);
    assign y = d & ~(t ? c1 : c0);
endmodule
