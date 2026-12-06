`timescale 1ns / 1ps

// Direct-mapped Branch Target Buffer with per-entry direction prediction.
//
// lookup_pc_i is read combinationally.  When the indexed entry is valid and
// its tag matches, lookup_hit_o is asserted and lookup_target_o contains the
// previously recorded branch target. Conditional-branch entries also carry
// an independent 2-bit saturating counter. Direct jumps are always predicted
// taken after allocation and do not use the counter.
//
// The resolve stage should assert update_en_i for a branch or jump whose
// target is known. JALR must remain excluded because its target is dynamic.
module BTB #(
    // ENTRY_NUM must be a power of two and at least two.
    parameter integer ENTRY_NUM = 32
) (
    input  logic        clk,
    input  logic        rst_n,

    // Fetch/lookup interface
    input  logic [31:0] lookup_pc_i,
    output logic        lookup_hit_o,
    output logic        lookup_predict_taken_o,
    output logic        lookup_is_jump_o,
    output logic [31:0] lookup_target_o,

    // Branch resolution/update interface
    input  logic        update_en_i,
    input  logic [31:0] update_pc_i,
    input  logic [31:0] update_target_i,
    input  logic        update_is_jump_i,
    input  logic        update_taken_i,
    // (Final Project, timing, v92) the same decision for each of the eight values of the three raw
    // compares of the branch unit, and those compares:
    //   update_taken_i == update_taken_d_i[update_cmp_i]
    input  logic [2:0]  update_cmp_i,
    input  logic [7:0]  update_taken_d_i
);

localparam integer INDEX_WIDTH = $clog2(ENTRY_NUM);
localparam integer TAG_WIDTH   = 32 - INDEX_WIDTH - 2;

localparam logic [1:0] STRONGLY_NOT_TAKEN = 2'b00;
localparam logic [1:0] WEAKLY_NOT_TAKEN   = 2'b01;
localparam logic [1:0] WEAKLY_TAKEN       = 2'b10;
localparam logic [1:0] STRONGLY_TAKEN     = 2'b11;

logic                 valid_array  [0:ENTRY_NUM-1];
logic                 is_jump_array[0:ENTRY_NUM-1];
logic [TAG_WIDTH-1:0] tag_array    [0:ENTRY_NUM-1];
logic [31:0]          target_array [0:ENTRY_NUM-1];
logic [1:0]           counter_array[0:ENTRY_NUM-1];
logic [1:0]           update_counter_d;

wire [INDEX_WIDTH-1:0] lookup_index =
    lookup_pc_i[INDEX_WIDTH+1:2];
wire [TAG_WIDTH-1:0] lookup_tag =
    lookup_pc_i[31:INDEX_WIDTH+2];

wire [INDEX_WIDTH-1:0] update_index =
    update_pc_i[INDEX_WIDTH+1:2];
wire [TAG_WIDTH-1:0] update_tag =
    update_pc_i[31:INDEX_WIDTH+2];
wire update_entry_matches = valid_array[update_index] &&
                            (tag_array[update_index] == update_tag) &&
                            !is_jump_array[update_index];

always_comb begin
    lookup_hit_o    = valid_array[lookup_index] &&
                      (tag_array[lookup_index] == lookup_tag) &&
                      (lookup_pc_i[1:0] == 2'b00);
    lookup_is_jump_o = lookup_hit_o && is_jump_array[lookup_index];
    lookup_predict_taken_o = lookup_hit_o &&
                             (is_jump_array[lookup_index] ||
                              counter_array[lookup_index][1]);
    lookup_target_o = lookup_hit_o ? target_array[lookup_index] : 32'b0;
end

always_comb begin
    // A newly allocated conditional branch starts as though a WNT counter
    // had just observed its first resolved outcome. Existing matching
    // conditional entries retain and update their local history.
    if (!update_entry_matches) begin
        update_counter_d = update_taken_i ? WEAKLY_TAKEN
                                          : STRONGLY_NOT_TAKEN;
    end else begin
        case (counter_array[update_index])
            STRONGLY_NOT_TAKEN:
                update_counter_d = update_taken_i ? WEAKLY_NOT_TAKEN
                                                  : STRONGLY_NOT_TAKEN;
            WEAKLY_NOT_TAKEN:
                update_counter_d = update_taken_i ? WEAKLY_TAKEN
                                                  : STRONGLY_NOT_TAKEN;
            WEAKLY_TAKEN:
                update_counter_d = update_taken_i ? STRONGLY_TAKEN
                                                  : WEAKLY_NOT_TAKEN;
            STRONGLY_TAKEN:
                update_counter_d = update_taken_i ? STRONGLY_TAKEN
                                                  : WEAKLY_TAKEN;
            default:
                update_counter_d = update_taken_i ? WEAKLY_TAKEN
                                                  : STRONGLY_NOT_TAKEN;
        endcase
    end
end

// (Final Project, timing, v92) update_counter_d above is only the reference of the simulation check
// now. update_taken_i is the last signal of the cycle (MEM result -> EX forward mux -> 32-bit
// compare -> branch decision); the counter function and the jump select used to sit behind it, in
// front of the data input of the counter RAM (the worst path of the 110 MHz build of v89). The
// write data is now prepared for both outcomes from registers and the entry that is read by
// update_index (ctr_w_t / ctr_w_n), then for each of the eight values of the raw compares
// (ctr_w8), and selected by the compares in one mux. Same data in the same cycle as before.
function automatic logic [1:0] ctr_next(input logic m, input logic [1:0] c, input logic t);
    if (!m) ctr_next = t ? WEAKLY_TAKEN : STRONGLY_NOT_TAKEN;
    else begin
        case (c)
            STRONGLY_NOT_TAKEN: ctr_next = t ? WEAKLY_NOT_TAKEN : STRONGLY_NOT_TAKEN;
            WEAKLY_NOT_TAKEN:   ctr_next = t ? WEAKLY_TAKEN     : STRONGLY_NOT_TAKEN;
            WEAKLY_TAKEN:       ctr_next = t ? STRONGLY_TAKEN   : WEAKLY_NOT_TAKEN;
            default:            ctr_next = t ? STRONGLY_TAKEN   : WEAKLY_TAKEN;
        endcase
    end
endfunction
// (Final Project, timing, v97) In the 125 MHz build of v96 the late input of this mux was no longer
// the compare of the branch unit but the tag compare of the entry: EX pc -> tag RAM -> 25-bit
// compare -> update_entry_matches -> ctr_w_t / ctr_w_n -> ctr_w8 -> mux, 9 logic levels, the worst
// path of that build. The raw result of the tag compare (upd_tag_eq) is now a select of the mux as
// well: the write data is prepared for both of its values and for the eight values of the raw
// compares (ctr_w16), with the rest of the match (a valid entry that is not a jump: upd_cand, two
// early reads by the EX pc) on the data side.
//   update_entry_matches == upd_cand && upd_tag_eq
// Same data in the same cycle as before.
(* keep = "true" *) wire upd_tag_eq = (tag_array[update_index] == update_tag);
wire upd_cand = valid_array[update_index] && !is_jump_array[update_index];
wire [1:0] ctr_w_t1 = update_is_jump_i ? WEAKLY_NOT_TAKEN
                                       : ctr_next(upd_cand, counter_array[update_index], 1'b1);
wire [1:0] ctr_w_n1 = update_is_jump_i ? WEAKLY_NOT_TAKEN
                                       : ctr_next(upd_cand, counter_array[update_index], 1'b0);
wire [1:0] ctr_w_t0 = update_is_jump_i ? WEAKLY_NOT_TAKEN
                                       : ctr_next(1'b0, counter_array[update_index], 1'b1);
wire [1:0] ctr_w_n0 = update_is_jump_i ? WEAKLY_NOT_TAKEN
                                       : ctr_next(1'b0, counter_array[update_index], 1'b0);
// (v98) update_cmp_i is the one compare of the instruction now, repeated in its three bits (0 or 7,
// Backend_top.v resolve_cmp_o): the write data is prepared for the entries 0 and 7 of
// update_taken_d_i only and selected by {tag match, bit 0 of update_cmp_i}, one LUT6 per bit (was
// a 16:1 mux by {tag match, three compares}).
(* keep = "true" *) wire [7:0] ctr_w4;
assign ctr_w4[1:0] = update_taken_d_i[0] ? ctr_w_t0 : ctr_w_n0;     // no tag match, compare 0
assign ctr_w4[3:2] = update_taken_d_i[7] ? ctr_w_t0 : ctr_w_n0;     // no tag match, compare 1
assign ctr_w4[5:4] = update_taken_d_i[0] ? ctr_w_t1 : ctr_w_n1;     // tag match,    compare 0
assign ctr_w4[7:6] = update_taken_d_i[7] ? ctr_w_t1 : ctr_w_n1;     // tag match,    compare 1
wire [1:0] ctr_ws = {upd_tag_eq, update_cmp_i[0]};
wire [1:0] ctr_w = ctr_w4[2*ctr_ws +: 2];
`ifdef FP_FWD_SHADOW
// simulation only: the write data and the decision against the original expressions, every cycle
wire [1:0] ctr_w_ref = update_is_jump_i ? WEAKLY_NOT_TAKEN : update_counter_d;
always @(posedge clk) if (rst_n && (ctr_w !== ctr_w_ref || update_taken_d_i[update_cmp_i] !== update_taken_i))
    $display("V92 SHADOW MISMATCH t=%0t btb counter %b ref %b (en %b jump %b match %b old %b taken %b cmp %b d %b)",
             $time, ctr_w, ctr_w_ref, update_en_i, update_is_jump_i, update_entry_matches,
             counter_array[update_index], update_taken_i, update_cmp_i, update_taken_d_i);
`endif

integer entry;
always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        for (entry = 0; entry < ENTRY_NUM; entry = entry + 1)
            valid_array[entry] <= 1'b0;
    end else if (update_en_i && (update_pc_i[1:0] == 2'b00)) begin
        valid_array[update_index]  <= 1'b1;
    end
end
// (Final Project, area / timing) the payload arrays have no reset; written in a clocked block of
// their own (same condition, never during reset) they map to LUT RAM instead of 1920 flip-flops
// with 32:1 read multiplexers. An entry is only read after valid_array marks it written.
always_ff @(posedge clk) begin
    if (rst_n && update_en_i && (update_pc_i[1:0] == 2'b00)) begin
        is_jump_array[update_index] <= update_is_jump_i;
        tag_array[update_index]    <= update_tag;
        target_array[update_index] <= update_target_i;
        // The value is irrelevant for direct jumps, but initializing it keeps
        // the entry deterministic if its instruction type later changes.
        // (v92) was update_is_jump_i ? WEAKLY_NOT_TAKEN : update_counter_d
        counter_array[update_index] <= ctr_w;
    end
end

endmodule
