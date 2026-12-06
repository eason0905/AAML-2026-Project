// Final Project (area): iterative radix-2 divider in place of the 20-stage SRT pipeline (4.2K
// LUTs). The execute stage holds a divide until DIV_done, so only one divide is ever in flight
// and the pipeline gave no throughput; this unit takes 33 cycles (start -> DIV_done) instead of 21.
// Same ports and RV32M semantics: DIV/DIVU/REM/REMU (MUL_DIV_ctrl[0] = unsigned, [1] = remainder),
// x / 0 = all ones, x % 0 = x, -2^31 / -1 = -2^31 (remainder 0). DIV_out is valid while DIV_done
// is high (and stays until the next divide finishes).
//
// (Final Project, timing, v90) DIV_out is a register. It used to be the sign fix-up (a 32-bit
// negation) and the result selection behind q / r, in front of the result multiplexers of the
// execute stage (11 logic levels to the EX/MEM result register). The same 33 cycles: the first of
// the 32 restoring steps is done in the start cycle -- r is 0 there, so the step only needs the top
// bit of |dividend| and "|divisor| is 0 or 1" -- and the cycle that is freed at the end registers the
// result.
module SRTDivider (
    input clk,
    input rst_n,
    input start,
    input wire [31:0] remainder,      // dividend
    input wire [31:0] divisor,

    input wire [2:0] MUL_DIV_ctrl,

    output wire [31:0] DIV_out,
    output wire DIV_done
);
    wire unsign = MUL_DIV_ctrl[0];
    wire rem = MUL_DIV_ctrl[1];
    wire sa = remainder[31] & ~unsign;
    wire sb = divisor[31] & ~unsign;
    wire [31:0] ua = sa ? -remainder : remainder;
    wire [31:0] ub = sb ? -divisor : divisor;

    reg busy, done_r;
    reg [5:0] cnt;                    // restoring steps left
    reg [31:0] q, d, a_in;
    reg [31:0] r;
    reg neg_q, neg_r, is_rem, dz;
    reg [31:0] res;
    // restoring step: shift the next dividend bit (q[31]) into r, subtract d when it fits
    wire [32:0] rs = {r, q[31]};
    wire [32:0] diff = rs - {1'b0, d};
    wire ge = !diff[32];

    // the first step, from the operands: r = 0, so {r, q[31]} is the top bit of |dividend|
    //   ua31: for a negative dividend, -a has bit 31 set only for a = -2^31
    //   ub1:  |divisor| == 1
    // top bit >= |divisor|  iff  |divisor| == 0, or |divisor| == 1 and the top bit is 1; the remainder
    // after the step is the top bit, except that subtracting 1 from it leaves 0
    wire ua31 = sa ? remainder[30:0] == 31'd0 : remainder[31];
    wire ub1 = divisor == 32'd1 || (!unsign && divisor == 32'hFFFFFFFF);
    wire dz_w = divisor == 32'd0;
    wire ge0 = dz_w || (ub1 && ua31);

    wire [31:0] qf = neg_q ? -q : q;
    wire [31:0] rf = neg_r ? -r : r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0; done_r <= 1'b0; cnt <= 6'd0; q <= 32'd0; d <= 32'd0; a_in <= 32'd0; r <= 32'd0;
            neg_q <= 1'b0; neg_r <= 1'b0; is_rem <= 1'b0; dz <= 1'b0; res <= 32'd0;
        end else begin
            done_r <= 1'b0;
            if (start) begin
                busy <= 1'b1; cnt <= 6'd31;
                q <= {ua[30:0], ge0}; r <= {31'd0, ua31 && !ub1}; d <= ub; a_in <= remainder;
                neg_q <= sa ^ sb; neg_r <= sa; is_rem <= rem; dz <= dz_w;
            end else if (busy) begin
                if (cnt != 6'd0) begin
                    r <= ge ? diff[31:0] : rs[31:0];
                    q <= {q[30:0], ge};
                    cnt <= cnt - 6'd1;
                end else begin
                    res <= is_rem ? (dz ? a_in : rf) : (dz ? 32'hFFFFFFFF : qf);
                    busy <= 1'b0; done_r <= 1'b1;
                end
            end
        end
    end
    assign DIV_out = res;
    assign DIV_done = done_r;

`ifdef FP_FWD_SHADOW
    // simulation only: the divider as it was (one step per cycle from the cycle after the start, the
    // result behind q / r), run next to this one: the same DIV_done in every cycle and the same result
    // in the cycle it is read
    wire [31:0] ref_out;
    wire ref_done;
    SRTDivider_ref m_ref (.clk(clk), .rst_n(rst_n), .start(start), .remainder(remainder), .divisor(divisor),
                          .MUL_DIV_ctrl(MUL_DIV_ctrl), .DIV_out(ref_out), .DIV_done(ref_done));
    wire v90_bad = DIV_done !== ref_done || (ref_done && DIV_out !== ref_out);
    always @(posedge clk) if (rst_n && v90_bad)
        $display("V90 SHADOW MISMATCH t=%0t divider: done %b ref %b out %h ref %h", $time, DIV_done, ref_done, DIV_out, ref_out);
`endif
endmodule

`ifdef FP_FWD_SHADOW
module SRTDivider_ref (
    input clk,
    input rst_n,
    input start,
    input wire [31:0] remainder,
    input wire [31:0] divisor,
    input wire [2:0] MUL_DIV_ctrl,
    output wire [31:0] DIV_out,
    output wire DIV_done
);
    wire unsign = MUL_DIV_ctrl[0];
    wire rem = MUL_DIV_ctrl[1];
    wire sa = remainder[31] & ~unsign;
    wire sb = divisor[31] & ~unsign;
    wire [31:0] ua = sa ? -remainder : remainder;
    wire [31:0] ub = sb ? -divisor : divisor;

    reg busy, done_r;
    reg [5:0] cnt;
    reg [31:0] q, d, a_in;
    reg [31:0] r;
    reg neg_q, neg_r, is_rem, dz;
    wire [32:0] rs = {r, q[31]};
    wire [32:0] diff = rs - {1'b0, d};
    wire ge = !diff[32];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0; done_r <= 1'b0; cnt <= 6'd0; q <= 32'd0; d <= 32'd0; a_in <= 32'd0; r <= 32'd0;
            neg_q <= 1'b0; neg_r <= 1'b0; is_rem <= 1'b0; dz <= 1'b0;
        end else begin
            done_r <= 1'b0;
            if (start) begin
                busy <= 1'b1; cnt <= 6'd32;
                q <= ua; r <= 32'd0; d <= ub; a_in <= remainder;
                neg_q <= sa ^ sb; neg_r <= sa; is_rem <= rem; dz <= divisor == 32'd0;
            end else if (busy) begin
                r <= ge ? diff[31:0] : rs[31:0];
                q <= {q[30:0], ge};
                cnt <= cnt - 6'd1;
                if (cnt == 6'd1) begin busy <= 1'b0; done_r <= 1'b1; end
            end
        end
    end
    wire [31:0] qf = neg_q ? -q : q;
    wire [31:0] rf = neg_r ? -r : r;
    assign DIV_out = is_rem ? (dz ? a_in : rf) : (dz ? 32'hFFFFFFFF : qf);
    assign DIV_done = done_r;
endmodule
`endif
