`timescale 1ns / 1ps
// AXI read engine: streams nwords 32-bit words starting at word-aligned addr into a FIFO.
// With stride != 0 the words come from rows of rw words, row i at addr + i * stride
// (stride word aligned); nwords is then the total over all rows.
// Several bursts may be outstanding; a burst is only issued when the FIFO has room for it,
// so R data is always accepted. Bursts never cross a 4 KB boundary.
module fp_reader #(parameter DEPTH_LOG = 8, parameter MAX_BURST = 64) (
    input clk, input rst_n,
    input start,                      // pulse; only while idle
    input [31:0] addr,                // word aligned
    input [31:0] nwords,
    input [11:0] rw,                  // words per row (2-D mode)
    input [31:0] stride,              // byte distance between rows, 0 = contiguous
    output idle,                      // nothing requested, in flight or buffered
    // FIFO head (first word fall through)
    output empty,
    output [31:0] q,
    input pop,
    // AXI AR/R
    output reg [31:0] araddr, output reg [7:0] arlen, output reg arvalid, input arready,
    input [31:0] rdata, input rvalid, output rready
);
    localparam DEPTH = 1 << DEPTH_LOG;
    reg [31:0] mem [0:DEPTH-1];
    reg [DEPTH_LOG-1:0] wp, rp;
    reg [DEPTH_LOG:0] count;          // words in the FIFO
    reg [DEPTH_LOG:0] inflight;       // words requested but not yet received
    reg [DEPTH_LOG:0] room;           // (timing) DEPTH - count - inflight, kept as a register
    reg [31:0] next_addr, left;
    reg [31:0] row_base, rstride;
    reg [11:0] row_left, rw_q;
    reg twod;

    assign rready = 1'b1;
    wire r_fire = rvalid;
    wire do_pop = pop && count != 0;
    assign empty = count == 0;
    assign q = mem[rp];
    // (timing, v89) was left == 0 && inflight == 0 && count == 0 && !arvalid: a 50-bit compare in
    // front of the state machine of the engine (idle -> state -> the enables of rd_addr / rd_nwords
    // / rd_stride). Now from registers:
    //  - left_z, "left == 0", written together with left;
    //  - count + inflight == 0 is room == DEPTH, the top bit of room (room is DEPTH - count -
    //    inflight, never above DEPTH).
    reg left_z;
    assign idle = left_z && room[DEPTH_LOG] && !arvalid;

    wire [10:0] page = 11'd1024 - {1'b0, next_addr[11:2]};
    wire [31:0] room0 = page < MAX_BURST ? {21'd0, page} : MAX_BURST;
    wire [31:0] room1 = twod && {20'd0, row_left} < room0 ? {20'd0, row_left} : room0;
    wire [31:0] beats = left < room1 ? left : room1;
    // (timing, v86) page / room0 / room1 / beats above are only the reference for the simulation
    // check below. The burst size comes from:
    //  - room0_q, room0 as a register: it is a function of next_addr only, so it is written
    //    together with next_addr (from the same next value). MAX_BURST is 64 here: the words to
    //    the end of the page are fewer than 64 only in the last 64 words of the page;
    //  - room0 <= 64 (seven bits), so the two minimums only need the low seven bits of row_left /
    //    left once it is known that their upper bits are zero: rl_far / left_far, registers written
    //    together with row_left / left (rwq_far for rw_q).
    reg [7:0] bq;
    reg left_far, rl_far, rwq_far;
    reg [6:0] room0_q;
    function [6:0] room_of;
        input [9:0] a;                // index of the word in its 4 KB page
        begin room_of = (&a[9:6]) ? 7'd64 - {1'b0, a[5:0]} : 7'd64; end
    endfunction
    wire rl_lt = !rl_far && row_left[6:0] < room0_q;
    wire [6:0] room1s = (twod && rl_lt) ? row_left[6:0] : room0_q;
    wire left_lt = !left_far && left[6:0] < room1s;
    wire [7:0] beats_f = {1'b0, left_lt ? left[6:0] : room1s};
    wire [31:0] left_nx = left - {24'd0, bq};
    wire [11:0] rl_nx = row_left - {4'd0, bq};
    wire [9:0] na_seq = next_addr[11:2] + {2'd0, bq};          // next_addr + 4 * bq
    wire [11:0] na_row = row_base[11:0] + rstride[11:0];       // row_base + rstride
    wire [DEPTH_LOG+1:0] used = count + inflight;
    // (timing) the burst size is registered: it depends only on next_addr / left / row_left, which
    // change at a start or an issue, and the next issue is at least two cycles later (arvalid is
    // high in between; st_d blocks the cycle after a start)
    reg st_d;
    always @(posedge clk) begin bq <= beats_f; st_d <= start; end
    // (timing) was ({1'b0, used} + bq) <= DEPTH: two adders and a compare in front of go, which
    // enables 160 registers. count + inflight only changes by an issued burst (+bq) and a pop (-1)
    // -- a received word moves from inflight to count -- so the free room is a register.
    wire fits = {{(DEPTH_LOG-7){1'b0}}, bq} <= room;
`ifdef VERILATOR
    // (checked from the first reset on: the engine reset is itself derived from a register, so in
    // simulation the very first clock edge comes before it)
    reg sh_rst = 1'b0;
    always @(posedge clk or negedge rst_n) if (!rst_n) sh_rst <= 1'b1;
    always @(posedge clk) if (rst_n && sh_rst && ({1'b0, room} + used != DEPTH ||
                                        fits !== (({1'b0, used} + {{(DEPTH_LOG-6){1'b0}}, bq}) <= DEPTH))) begin
        $display("SHADOW MISMATCH reader room: %d + %d + %d", room, count, inflight); $stop;
    end
    always @(posedge clk) if (rst_n && sh_rst && (MAX_BURST != 64 ||
                                        beats_f !== beats[7:0] || beats[31:8] != 24'd0 ||
                                        room0_q !== room0[6:0] || room0[31:7] != 25'd0 ||
                                        left_far !== (left[31:7] != 25'd0) ||
                                        rl_far !== (row_left[11:7] != 5'd0) ||
                                        rwq_far !== (rw_q[11:7] != 5'd0))) begin
        $display("SHADOW MISMATCH reader beats: %d %d room0 %d %d left %d %b row_left %d %b %b", beats_f, beats, room0_q, room0,
                 left, left_far, row_left, rl_far, rwq_far);
        $stop;
    end
`endif
    wire go = !start && !st_d && !arvalid && !left_z && fits;
`ifdef VERILATOR
    always @(posedge clk) if (rst_n && sh_rst && (left_z !== (left == 0) ||
                                        idle !== (left == 0 && inflight == 0 && count == 0 && !arvalid) ||
                                        go !== (!start && !st_d && !arvalid && left != 0 && fits))) begin
        $display("SHADOW MISMATCH reader idle: left %d %b room %d count %d inflight %d idle %b go %b", left, left_z, room,
                 count, inflight, idle, go);
        $stop;
    end
`endif

    always @(posedge clk) if (r_fire) mem[wp] <= rdata;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wp <= 0; rp <= 0; count <= 0; inflight <= 0; next_addr <= 0; left <= 0;
            room <= DEPTH;
            row_base <= 0; rstride <= 0; row_left <= 0; rw_q <= 0; twod <= 0;
            left_far <= 1'b0; rl_far <= 1'b0; rwq_far <= 1'b0; room0_q <= 7'd64;
            left_z <= 1'b1;
            araddr <= 0; arlen <= 0; arvalid <= 0;
        end else begin
            if (start) begin
                next_addr <= addr; left <= nwords; wp <= 0; rp <= 0;
                row_base <= addr; rstride <= stride; row_left <= rw; rw_q <= rw; twod <= stride != 0;
                left_far <= nwords[31:7] != 25'd0; rl_far <= rw[11:7] != 5'd0; rwq_far <= rw[11:7] != 5'd0;
                room0_q <= room_of(addr[11:2]);
                left_z <= nwords == 32'd0;
            end
            if (arvalid && arready) arvalid <= 1'b0;
            if (go) begin
                araddr <= next_addr; arlen <= bq - 8'd1; arvalid <= 1'b1;
                next_addr <= next_addr + {22'd0, bq, 2'b00};
                left <= left_nx; left_far <= left_nx[31:7] != 25'd0;
                // (v89) left - bq == 0: bq is at most 64, so that is "left[31:7] == 0 and the low
                // seven bits are equal"
                left_z <= !left_far && left[6:0] == bq[6:0];
                room0_q <= room_of(na_seq);
                if (twod) begin
                    if ({4'd0, bq} == row_left) begin
                        row_base <= row_base + rstride; next_addr <= row_base + rstride; row_left <= rw_q;
                        rl_far <= rwq_far; room0_q <= room_of(na_row[11:2]);
                    end else begin row_left <= rl_nx; rl_far <= rl_nx[11:7] != 5'd0; end
                end
            end
            if (r_fire) wp <= wp + 1'b1;
            if (do_pop) rp <= rp + 1'b1;
            count <= count + (r_fire ? 1'b1 : 1'b0) - (do_pop ? 1'b1 : 1'b0);
            inflight <= inflight
                        + (go ? {{(DEPTH_LOG-7){1'b0}}, bq} : {(DEPTH_LOG+1){1'b0}})
                        - (r_fire ? 1'b1 : 1'b0);
            room <= room - (go ? {{(DEPTH_LOG-7){1'b0}}, bq} : {(DEPTH_LOG+1){1'b0}})
                         + (do_pop ? 1'b1 : 1'b0);
        end
    end
endmodule
