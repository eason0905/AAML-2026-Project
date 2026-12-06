module DSP_Multiplier (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [31:0] multiplicand,
    input  wire [31:0] multiplier,
    input  wire [ 2:0] MUL_DIV_ctrl,

    output      [31:0] MUL_out,
    output reg         MUL_done,
    // (Final Project, timing, v85) MUL_out == MUL_high_o ? MUL_hi_o : MUL_lo_o, for the result mux
    // of the EX stage (the sum below enters it directly instead of through three muxes)
    output      [31:0] MUL_hi_o,
    output      [31:0] MUL_lo_o,
    output             MUL_high_o
);

    localparam MUL    = 3'b000;
    localparam MULH   = 3'b001;
    localparam MULHSU = 3'b010;
    localparam MULHU  = 3'b011;

    // One 33x33 signed multiply covers all four variants: the operand that is
    // unsigned for this opcode gets a zero top bit, the rest get their sign
    // bit. MULHSU is signed(rs1) x unsigned(rs2), so only the multiplier side
    // is zero-extended there.
    //
    // The previous version sign-extended both operands to 64 bits inside a
    // four-way case, i.e. four independent 64x64 multiplies for the synthesiser
    // to build and mux -- 10 DSP48 slices for what needs at most four.
    wire unsigned_a = (MUL_DIV_ctrl == MULHU);
    wire unsigned_b = (MUL_DIV_ctrl == MULHU) || (MUL_DIV_ctrl == MULHSU);

    wire signed [32:0] a = {unsigned_a ? 1'b0 : multiplicand[31], multiplicand};
    wire signed [32:0] b = {unsigned_b ? 1'b0 : multiplier[31],   multiplier};

    // (Final Project, timing) Four registered partial products, one DSP48 each, summed after the
    // register.
    //
    // The product used to be one registered 33x33 multiply. Synthesis built it as two pairs of
    // cascaded DSP48s with only the second of each pair registered, so the EX cycle held the
    // forwarding mux, a combinational DSP48 (3.7 ns) and then either the cascade into the next
    // DSP48 or a route to fabric flip-flops. With every DSP48 site of the device in use the
    // multiplier cannot be placed freely, and that path set the floor of a whole placement.
    //
    // Now each of the four 17x17 partial products goes from the operands straight into the P
    // register of its own DSP48 (no reset, so that it can live there; the value is only read
    // after a start). The sum is formed in the next cycle, the one in which MUL_done is high:
    // a 3:2 compression and one carry chain. Same latency, same results.
    //
    //   a = aH * 2^17 + aL,  b = bH * 2^17 + bL   (aH, bH signed 16 bit; aL, bL unsigned 17 bit)
    //   a * b = pLL + (pLH + pHL) * 2^17 + pHH * 2^34
    wire [16:0]        aL = a[16:0];
    wire [16:0]        bL = b[16:0];
    wire signed [15:0] aH = a[32:17];
    wire signed [15:0] bH = b[32:17];

    (* use_dsp = "yes" *) reg        [33:0] pLL;
    (* use_dsp = "yes" *) reg signed [32:0] pLH;
    (* use_dsp = "yes" *) reg signed [32:0] pHL;
    (* use_dsp = "yes" *) reg signed [31:0] pHH;
    always @(posedge clk) begin
        if (start) begin
            pLL <= aL * bL;
            pLH <= $signed({1'b0, aL}) * bH;
            pHL <= aH * $signed({1'b0, bL});
            pHH <= aH * bH;
        end
    end

    // bits 63:17 of the product (bits 16:0 are pLL[16:0]; bits 65:64 are never read)
    wire [46:0] sx = {pHH[29:0], pLL[33:17]};
    wire [46:0] sy = {{14{pLH[32]}}, pLH};
    wire [46:0] sz = {{14{pHL[32]}}, pHL};
    wire [46:0] cs_s = sx ^ sy ^ sz;
    wire [46:0] cs_c = {(sx[45:0] & sy[45:0]) | (sx[45:0] & sz[45:0]) | (sy[45:0] & sz[45:0]), 1'b0};
    wire [46:0] p_hi = cs_s + cs_c;
    wire [63:0] dsp_p = {p_hi, pLL[16:0]};

    reg high;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            high     <= 1'b0;
            MUL_done <= 1'b0;
        end else if (start) begin
            high     <= (MUL_DIV_ctrl != MUL);
            MUL_done <= 1'b1;
        end else begin
            MUL_done <= 1'b0;
        end
    end

    // Stays readable until the next start, which Backend_top.v's admission
    // check cannot let happen while this result is still in the MEM slot.
    assign MUL_out = high ? dsp_p[63:32] : dsp_p[31:0];
    assign MUL_hi_o   = dsp_p[63:32];
    assign MUL_lo_o   = dsp_p[31:0];
    assign MUL_high_o = high;

endmodule
