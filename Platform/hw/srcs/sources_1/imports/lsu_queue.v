//-----------------------------------------------------------------
// LSU Queue
//-----------------------------------------------------------------
// (Final Project, timing, v91) The same queue with the same outputs in every cycle. Changes:
//  - "empty" and "full" are registers, written together with the count. They were compares of the
//    32-bit count (count == 0, count == DEPTH: three LUT levels) in front of valid_o / accept_o,
//    which lead into the pipeline enables: LDQ count -> ... -> MEM_en -> forwarding selects of EX
//    was the second worst path of the 110 MHz build of v88.
//  - The pointers and the count have the width they need (they were 32 bits wide; their values
//    stay in 0 .. LENGTH - 1 and 0 .. DEPTH).
// The original module is kept below as lsu_queue_ref for the simulation (FP_FWD_SHADOW): it runs
// next to this one on the same inputs and the three outputs are compared in every cycle.

module lsu_queue
#(
    parameter DATASIZE = 32, 
    parameter LENGTH = 32,  // Memory number of queue.
    parameter DEPTH = 8     // Maximal element of queue.
)  
(
    input clk_i,
    input rst_i,
    input [DATASIZE-1:0] data_i,
    input push_i,
    input pop_i,
    
    output [DATASIZE-1:0] data_o,
    output accept_o,                // Push success
    output valid_o                  // Pop success
);

localparam PW = (LENGTH > 1) ? $clog2(LENGTH) : 1;      // pointer width
localparam CW = $clog2(DEPTH + 1);                      // count width (0 .. DEPTH)

reg [DATASIZE-1:0] ram_q[LENGTH-1:0];
reg [PW-1:0] wr_ptr;
// (Final Project, timing, v103) replicated: the read pointer selects every bit of the head entry
// (93 loads; rd_ptr -> load data -> WB result failed in the 130 MHz build of v102, -0.132)
(* max_fanout = 12 *) reg [PW-1:0] rd_ptr;     // (v105: 12 as in the v104b draw)
reg [CW-1:0] count;
reg empty_q;                 // count == 0
reg full_q;                  // count == DEPTH

wire accept = ~full_q;
wire valid  = ~empty_q;
wire do_push = accept && push_i;
wire do_pop  = valid && pop_i;

integer i;

assign data_o = ram_q[rd_ptr];
assign accept_o = accept;
assign valid_o = valid;

always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i) begin
        wr_ptr <= 0;
        rd_ptr <= 0;
        count  <= 0;
        empty_q <= 1'b1;
        full_q  <= (DEPTH == 0);
        for (i = 0; i < LENGTH; i = i + 1) begin
            ram_q[i] <= 0;
        end
    end else begin
        // Push
        if (do_push) begin
            ram_q[wr_ptr] <= data_i;
            wr_ptr <= (wr_ptr == LENGTH - 1) ? 0 : wr_ptr + 1;
        end

        // Pop
        if (do_pop) begin
            rd_ptr <= (rd_ptr == LENGTH - 1) ? 0 : rd_ptr + 1;
        end

        // Count Element. A push alone leaves at least one element (not empty) and fills the queue
        // when DEPTH - 1 were in it; a pop alone leaves room (not full) and empties the queue when
        // one was in it. A push together with a pop changes nothing.
        case ({do_push, do_pop})
            2'b10: begin count <= count + 1; empty_q <= 1'b0; full_q <= (count == DEPTH - 1); end
            2'b01: begin count <= count - 1; full_q <= 1'b0; empty_q <= (count == 1); end
            default: count <= count;
        endcase

    end
end

`ifdef FP_FWD_SHADOW
wire [DATASIZE-1:0] ref_data;
wire ref_accept, ref_valid;
lsu_queue_ref #(.DATASIZE(DATASIZE), .LENGTH(LENGTH), .DEPTH(DEPTH)) u_ref (
    .clk_i(clk_i), .rst_i(rst_i), .data_i(data_i), .push_i(push_i), .pop_i(pop_i),
    .data_o(ref_data), .accept_o(ref_accept), .valid_o(ref_valid)
);
always @(posedge clk_i) if (rst_i && (data_o !== ref_data || accept_o !== ref_accept || valid_o !== ref_valid))
    $display("V91 SHADOW MISMATCH t=%0t lsu_queue: accept %b ref %b valid %b ref %b data %h ref %h count %d", $time,
             accept_o, ref_accept, valid_o, ref_valid, data_o, ref_data, count);
`endif

endmodule

`ifdef FP_FWD_SHADOW
// the original module (simulation reference only)
//-----------------------------------------------------------------
// LSU Queue
//-----------------------------------------------------------------

module lsu_queue_ref
#(
    parameter DATASIZE = 32, 
    parameter LENGTH = 32,  // Memory number of queue.
    parameter DEPTH = 8     // Maximal element of queue.
)  
(
    input clk_i,
    input rst_i,
    input [DATASIZE-1:0] data_i,
    input push_i,
    input pop_i,
    
    output [DATASIZE-1:0] data_o,
    output accept_o,                // Push success
    output valid_o                  // Pop success
);

localparam ADDRSIZE = 32;

reg [DATASIZE-1:0] ram_q[LENGTH-1:0];
reg [ADDRSIZE-1:0] wr_ptr;
reg [ADDRSIZE-1:0] rd_ptr;
reg [ADDRSIZE-1:0] count;

wire empty = (count == 0);
wire full  = (count == DEPTH);
wire accept = ~full;
wire valid  = ~empty;

integer i;

assign data_o = ram_q[rd_ptr];
assign accept_o = accept;
assign valid_o = valid;

always @(posedge clk_i or negedge rst_i) begin
    if (~rst_i) begin
        wr_ptr <= 0;
        rd_ptr <= 0;
        count  <= 0;
        for (i = 0; i < LENGTH; i = i + 1) begin
            ram_q[i] <= 0;
        end
    end else begin
        // Push
        if (accept && push_i) begin
            ram_q[wr_ptr] <= data_i;
            wr_ptr <= (wr_ptr == LENGTH - 1) ? 0 : wr_ptr + 1;
        end

        // Pop
        if (valid && pop_i) begin
            rd_ptr <= (rd_ptr == LENGTH - 1) ? 0 : rd_ptr + 1;
        end

        // Count Element
        case ({accept && push_i, valid && pop_i})
            2'b10: count <= count + 1;
            2'b01: count <= count - 1;
            default: count <= count;
        endcase

    end
end

endmodule
`endif
