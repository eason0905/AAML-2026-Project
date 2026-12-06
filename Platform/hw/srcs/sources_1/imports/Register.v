// Register file. The write happens at the rising edge (it was a falling-edge write, the only
// negative-edge logic of the design); a value being written is bypassed to the read ports, so a
// read sees exactly what it saw with the write half a cycle earlier.
module Register #(parameter sp_init = 65536) (
    input clk,
    input rst_n,
    input [4:0] rs1,
    input [4:0] rs2,
    input wr_en,
    input [4:0] rd,
    input [31:0] data_i,
    output [31:0] rd_data1_o,
    output [31:0] rd_data2_o,
    // (Final Project, timing, v90) the rs1 read without the write-through, and the write-through
    // select: rd_data1_o == rd_byp1_o ? data_i : rd_data1_nb_o. For the return-address check in
    // ID (Backend_top.v), which compares both values side by side.
    output [31:0] rd_data1_nb_o,
    output rd_byp1_o,
    // (Final Project, timing, v102) copies of the link registers x1 and x5, written like regs[1] /
    // regs[5], for the return-address check in ID (Backend_top.v, id_jq_k)
    output [31:0] x1_o,
    output [31:0] x5_o
    );
    reg [31:0] regs [0:31];
    reg [31:0] sp_r;
    wire wr = wr_en && rd != 5'd0;
    wire [31:0] q1 = rs1 == 5'd2 ? sp_r : regs[rs1];
    wire [31:0] q2 = rs2 == 5'd2 ? sp_r : regs[rs2];
    assign rd_data1_o = rs1 == 5'd0 ? 32'd0 : (wr && rd == rs1) ? data_i : q1;
    assign rd_byp1_o = wr && rd == rs1;       // wr has rd != 0, so rs1 != 0 here
    assign rd_data1_nb_o = rs1 == 5'd0 ? 32'd0 : q1;
    assign rd_data2_o = rs2 == 5'd0 ? 32'd0 : (wr && rd == rs2) ? data_i : q2;
    integer i;
    initial for (i = 0; i < 32; i = i + 1) regs[i] = 32'd0;
    always @(posedge clk) begin
        if (wr_en && rd != 5'd0 && rd != 5'd2) regs[rd] <= data_i;
    end
    reg [31:0] x1_r = 32'd0, x5_r = 32'd0;      // (initial values: those of regs)
    always @(posedge clk) begin
        if (wr_en && rd == 5'd1) x1_r <= data_i;
        if (wr_en && rd == 5'd5) x5_r <= data_i;
    end
    assign x1_o = x1_r;
    assign x5_o = x5_r;
`ifdef FP_FWD_SHADOW
    // simulation only (v102), every cycle: the copies against the register file
    always @(posedge clk) if (x1_r !== regs[1] || x5_r !== regs[5])
        $display("V102 SHADOW MISMATCH t=%0t link register copies %h %h, regs %h %h", $time, x1_r, x5_r, regs[1], regs[5]);
`endif
    always @(posedge clk, negedge rst_n) begin
        if (~rst_n) sp_r <= sp_init;
        else if (wr_en && rd == 5'd2) sp_r <= data_i;
    end
endmodule
