`timescale 1ns / 1ps
// Strided block copy (funct3 = 5):
//   for i1 < n1: for i0 < n0: copy L bytes  src + i1*ss1 + i0*ss0  ->  dst + i1*ds1 + i0*ds0
// L, all addresses and strides are multiples of 4 (checked by software). Used for TRANSPOSE
// (last dimension kept) and RESHAPE copies.
module fp_dma (
    input clk, input rst_n,
    input start,
    input [31:0] src, input [31:0] dst, input [19:0] L, input [11:0] n0, input [11:0] n1,
    input [31:0] ss0, input [31:0] ss1, input [31:0] ds0, input [31:0] ds1,
    output reg done,
    output reg [31:0] araddr, output reg [7:0] arlen, output reg arvalid, input arready,
    input [31:0] rdata, input rvalid, output rready,
    output reg [31:0] awaddr, output reg [7:0] awlen, output reg awvalid, input awready,
    output [31:0] wdata, output wlast, output wvalid, input wready,
    input bvalid
);
    localparam S_IDLE = 2'd0, S_RUN = 2'd1, S_FIN = 2'd2;
    reg [1:0] state;

    // FIFO
    reg [31:0] f [0:255];
    reg [7:0] f_wp, f_rp;
    reg [8:0] f_n;                    // words present
    reg [8:0] f_cred;                 // words present + requested
    assign rready = 1'b1;
    wire r_fire = rvalid;

    // read side iterator
    reg [11:0] r_i0, r_i1;
    reg [31:0] r_row, r_col, r_seg;   // row base, segment base, current read address
    reg [17:0] r_left;                // words left in the current segment
    reg r_more;                       // segments remain
    wire [10:0] r_page = 11'd1024 - {1'b0, r_seg[11:2]};
    wire [17:0] r_room = r_page < 11'd64 ? {7'd0, r_page} : 18'd64;
    wire [17:0] r_beats = r_left < r_room ? r_left : r_room;
    wire ar_go = state == S_RUN && !arvalid && r_left != 0 && ({1'b0, f_cred} + {3'd0, r_beats[6:0]}) <= 10'd256;

    // write side iterator
    reg [11:0] w_i0, w_i1;
    reg [31:0] w_row, w_col, w_seg;
    reg [17:0] w_left;
    reg w_more;
    reg [6:0] w_bl;
    reg [15:0] b_pend;
    wire [10:0] w_page = 11'd1024 - {1'b0, w_seg[11:2]};
    wire [17:0] w_room = w_page < 11'd64 ? {7'd0, w_page} : 18'd64;
    wire [17:0] w_beats = w_left < w_room ? w_left : w_room;
    assign wvalid = w_bl != 0 && f_n != 0;
    assign wdata = f[f_rp];
    assign wlast = w_bl == 7'd1;
    wire w_fire = wvalid && wready;
    wire aw_go = state == S_RUN && !awvalid && w_bl == 0 && w_left != 0;
    wire aw_fire = awvalid && awready;

    always @(posedge clk) if (r_fire) f[f_wp] <= rdata;
`ifdef DMA_DEBUG
    reg [15:0] dbg_cnt = 0;
    always @(posedge clk) dbg_cnt <= dbg_cnt + 1'b1;
    always @(posedge clk) if (state != S_IDLE && (dbg_cnt[10:0] == 0 || state == S_FIN))
        $display("dma st=%0d r(i0=%0d i1=%0d left=%0d more=%0d) w(i0=%0d i1=%0d left=%0d bl=%0d more=%0d) f_n=%0d cred=%0d arv=%0d awv=%0d bpend=%0d",
                 state, r_i0, r_i1, r_left, r_more, w_i0, w_i1, w_left, w_bl, w_more, f_n, f_cred, arvalid, awvalid, b_pend);
`endif

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 0;
            araddr <= 0; arlen <= 0; arvalid <= 0; awaddr <= 0; awlen <= 0; awvalid <= 0;
            f_wp <= 0; f_rp <= 0; f_n <= 0; f_cred <= 0;
            r_i0 <= 0; r_i1 <= 0; r_row <= 0; r_col <= 0; r_seg <= 0; r_left <= 0; r_more <= 0;
            w_i0 <= 0; w_i1 <= 0; w_row <= 0; w_col <= 0; w_seg <= 0; w_left <= 0; w_more <= 0; w_bl <= 0; b_pend <= 0;
        end else begin
            done <= 0;
            if (arvalid && arready) arvalid <= 0;
            if (aw_fire) awvalid <= 0;
            b_pend <= b_pend + (aw_fire ? 16'd1 : 16'd0) - (bvalid ? 16'd1 : 16'd0);
            if (r_fire) f_wp <= f_wp + 1'b1;
            if (w_fire) begin f_rp <= f_rp + 1'b1; w_bl <= w_bl - 1'b1; end
            f_n <= f_n + (r_fire ? 9'd1 : 9'd0) - (w_fire ? 9'd1 : 9'd0);
            f_cred <= f_cred + (ar_go ? {2'd0, r_beats[6:0]} : 9'd0) - (w_fire ? 9'd1 : 9'd0);

            case (state)
                S_IDLE: if (start) begin
                    f_wp <= 0; f_rp <= 0; f_n <= 0; f_cred <= 0;
                    r_i0 <= 0; r_i1 <= 0; r_row <= src; r_col <= src; r_seg <= src; r_left <= L[19:2];
                    w_i0 <= 0; w_i1 <= 0; w_row <= dst; w_col <= dst; w_seg <= dst; w_left <= L[19:2];
                    r_more <= 1; w_more <= 1;
                    state <= S_RUN;
                end
                S_RUN: begin
                    // ---- reads ----
                    if (ar_go) begin
                        araddr <= r_seg; arlen <= r_beats[7:0] - 8'd1; arvalid <= 1;
                        r_seg <= r_seg + {12'd0, r_beats, 2'b00};
                        r_left <= r_left - r_beats;
                    end else if (!arvalid && r_left == 0 && r_more) begin
                        // next segment
                        if (r_i0 + 1'b1 < n0) begin
                            r_i0 <= r_i0 + 1'b1; r_col <= r_col + ss0; r_seg <= r_col + ss0; r_left <= L[19:2];
                        end else if (r_i1 + 1'b1 < n1) begin
                            r_i0 <= 0; r_i1 <= r_i1 + 1'b1; r_row <= r_row + ss1; r_col <= r_row + ss1; r_seg <= r_row + ss1;
                            r_left <= L[19:2];
                        end else r_more <= 0;
                    end
                    // ---- writes ----
                    if (aw_go) begin
                        awaddr <= w_seg; awlen <= w_beats[7:0] - 8'd1; awvalid <= 1;
                        w_bl <= w_beats[6:0];
                        w_seg <= w_seg + {12'd0, w_beats, 2'b00};
                        w_left <= w_left - w_beats;
                    end else if (!awvalid && w_bl == 0 && w_left == 0 && w_more) begin
                        if (w_i0 + 1'b1 < n0) begin
                            w_i0 <= w_i0 + 1'b1; w_col <= w_col + ds0; w_seg <= w_col + ds0; w_left <= L[19:2];
                        end else if (w_i1 + 1'b1 < n1) begin
                            w_i0 <= 0; w_i1 <= w_i1 + 1'b1; w_row <= w_row + ds1; w_col <= w_row + ds1; w_seg <= w_row + ds1;
                            w_left <= L[19:2];
                        end else w_more <= 0;
                    end
                    if (!w_more && w_bl == 0 && !awvalid && !r_more && f_n == 0) state <= S_FIN;
                end
                S_FIN: if (b_pend == 0 && !bvalid) begin done <= 1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
