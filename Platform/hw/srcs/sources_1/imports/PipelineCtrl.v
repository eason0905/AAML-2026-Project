//-----------------------------------------------------------------
// Pipeline control
//
// Every stall, every pipeline-register enable and every bubble insertion for
// IF -> ID -> EX -> MEM -> WB lives here. Backend_top supplies the raw
// conditions (computed from wires it already has, but not combined into a
// stall decision) and wires the results to the stage registers; it decides
// nothing about flow control itself.
//
// PipelineRegister gates clear by en, so a clear only lands on a cycle the
// stage is actually advancing. That is what makes "hold beats bubble" fall out
// automatically instead of needing explicit priority.
//-----------------------------------------------------------------

module PipelineCtrl(
    // ---- raw conditions ----
    // branch / jump / fence.i redirect, resolved in EX. (Final Project, timing) It arrives as its
    // value for each of the eight values of the raw branch compares (redirect_flush_d_i, from
    // registers) and the compares themselves (br_cmp_i, the last signal of the cycle):
    // redirect_flush == redirect_flush_d_i[br_cmp_i]. Every output that depends on it is
    // prepared per value in the same way and selected by br_cmp_i in one mux.
    input  wire [7:0] redirect_flush_x_i,   // (v67) the per-value redirect_flush with EX_done taken as 1
    input  wire [2:0] br_cmp_i,
    // (v98) the one compare the instruction in EX uses (BranchUnit.v): every table below depends on
    // br_cmp_i only through it, X[br_cmp_i] == br_t_i ? X[7] : X[0]. The outputs are selected by
    // this bit; br_cmp_i is only read by the simulation checks now.
    input  wire br_t_i,
    // (v102) == br_t_i, from a second compare chain (BranchUnit.v): selects ID_en and req_inst_o only
    input  wire br_t2_i,
    input  wire inst_rdy_i,       // the frontend FIFO has an instruction to pop
    input  wire EX_done,          // EX has finished its own work (or holds a bubble)
    input  wire EX_has_result,    // ...and it is a real instruction, not a bubble

    // mem_busy_reg | mem_req -- "now or soon". Only actually blocks admission
    // in combination with buffer_valid_i/ID_is_mem_op_i below (see admit_stall):
    // an independent, non-mem instruction is now allowed to run ahead of a
    // still-in-flight mem access instead of waiting for it, one instruction's
    // worth at a time.
    input  wire mem_busy_i,

    // Raw, un-OR'd MEM.v occupancy (mem_busy_o only, NOT mem_busy_i): gates
    // EX_MEM_Reg's own en so it HOLDS the in-flight mem access's address/
    // mask/store-data/rd/pc/is_impl steady, matching how a textbook 5-stage
    // pipeline's EX/MEM register freezes during a MEM-stage stall.
    input  wire mem_busy_reg_i,

    // High on the exact cycle the in-flight mem op's data becomes valid
    // (MEM.v's mem_writeback_valid_o). mem_busy_reg_i is still 1 on this same
    // cycle (registered, one cycle behind) -- but a PipelineRegister's output
    // only changes on the clock edge, so letting drain/normal_capture's en
    // fire on this cycle too does not corrupt what WB reads this cycle (still
    // the retiring mem op's pre-edge rd/pc_valid). Without this, the pending
    // buffer's drain (and any fresh EX result landing the same cycle mem
    // completes) waited a needless extra cycle past the point it was actually
    // safe to proceed.
    input  wire mem_writeback_valid_i,

    // "Now or soon" for the 1-slot pending buffer (Backend_top.v's
    // m_EX_pending), same idea as mem_busy_i above: buffer_valid itself is
    // registered, so it reads 0 for the entire cycle a result is actually
    // being captured into the buffer (buffer_wr_en) -- without covering that
    // cycle too, a THIRD instruction could sneak into EX right then, since
    // admission would see an (about-to-be-wrong) empty buffer. With the
    // buffer full, a second independent instruction has nowhere to go, so
    // admission has to block same as the traditional model until it drains.
    // Safe to reuse this same "now or soon" signal for drain/normal_capture/
    // MEM_clear below too, not just admit_stall/EX_clear: buffer_wr_en can
    // only ever be 1 while mem_busy_reg_i is ALSO 1 (see Backend_top.v), so
    // wherever mem_busy_reg_i is low -- the only place drain/normal_capture
    // care about this signal's value -- the "soon" term is always already 0
    // and this collapses to plain buffer_valid.
    input  wire buffer_valid_i,

    // Whether the instruction currently sitting in ID (about to be admitted)
    // is itself a mem op. MEM.v can only ever have one request in flight --
    // buffer or no buffer, a second mem op can never be let through while an
    // earlier one is still draining.
    input  wire ID_is_mem_op_i,

    // High while the in-flight mem access is a fast-path op confirmed to be
    // a cache hit (MEM.v's mem_confirmed_hit_o): it retires on a fixed,
    // known schedule (one cycle away), so a second mem op can be admitted
    // right behind it instead of waiting for the full round trip -- riding
    // the same drain timing mem_writeback_valid_i already gives EX_MEM_Reg,
    // no separate buffer slot needed. A miss (unknown duration) or a
    // slow-path op never sets this, so they still fully serialize.
    input  wire mem_confirmed_hit_i,

    // Whether the candidate in ID reads the pending load's own destination
    // register (a genuine load-use hazard): letting it into EX now would read
    // a stale regfile value with no forwarding source, since EX_MEM_Reg's
    // reg_wr_en for the pending load is held at 0 the whole in-flight window
    // (see EX_result_r/EX_MEM_Reg comments in Backend_top.v) and the buffer
    // machinery only knows about EX's own already-computed results, not
    // regfile hazards against a load that hasn't completed yet.
    input  wire ID_load_use_hazard_i,
    // (v87) the same hazard as four nets: == (ID_lu_i[0] & ID_lu_i[1]) | (ID_lu_i[2] & ID_lu_i[3])
    // (Backend_top.v); ID_load_use_hazard_i is only the reference of the simulation check now
    input  wire [3:0] ID_lu_i,

    // High the same cycle a RAS-predicted return departs ID into EX (see
    // RAS.v/Backend_top.v): the front end is being speculatively redirected
    // this cycle, so whatever ID currently holds from the OLD (pre-redirect)
    // fetch stream is wrong-path and must be squashed/not-consumed exactly
    // like a real redirect_flush -- this is never 1 on the same cycle as
    // redirect_flush (RAS.v's predict_valid_o is gated by the same EX_clear
    // that redirect_flush drives, so a real flush this cycle forces it low).
    // (v67) the RAS prediction without its fire term (RAS.v predict_pre_o); the real
    // ras_predict_valid = EX_done & ~ras_clear_o & ras_pre_i
    input  wire ras_pre_i,
    // (v67) buffer_valid_i with EX_done taken as 1 (Backend_top.v buffer_pending_x): used by the
    // admission clears only; drain / normal_capture / MEM_clear keep buffer_valid_i
    input  wire buffer_valid_x_i,

    // ---- frontend handshake ----
    output wire req_inst_o,

    // ---- stage registers ----
    output wire pc_en,
    output wire ID_en,
    output wire ID_en2,           // (v103) == ID_en, a second copy (ID instruction / valid registers)
    output wire ID_clear,
    // (v98) ID_clear == br_t_i ? ID_clear_c1 : ID_clear_c0, for the registers that fold the select
    // into their D logic (ID_Reg.v PipelineRegisterT)
    output wire ID_clear_c1,
    output wire ID_clear_c0,
    output wire EX_en,
    output wire EX_clear_rf,    // (v74) EX clear, redirect part (selected by the branch compare)
    output wire EX_clear_ab,    // (v74) EX clear, admission part (= admit_block_x)
    output wire MEM_en,
    output wire MEM_clear,
    output wire WB_en,
    output wire WB_clear,

    // RAS-only clear -- see the ras_clear assign below.
    output wire ras_clear_o
);

// EX's own stall: purely "has EX finished the instruction it is holding",
// unaffected by mem_busy_i. A mem op that just finished dispatching (its own
// EX_done fires the same cycle mem_busy_i asserts, since mem_busy_i also
// covers "about to become busy") still has to be free to leave EX on that
// cycle -- otherwise it would never depart at all.
wire EX_own_stall = ~EX_done;

assign EX_en    = ~EX_own_stall;

// Admission blocks on a live mem access if there is nowhere for a second
// result to go (buffer already full), OR if the candidate genuinely needs
// the pending load's not-yet-existing result (ID_load_use_hazard_i), OR if
// the candidate is itself a mem op AND the in-flight one isn't a confirmed
// hit -- MEM.v admits only one request at a time regardless of the buffer,
// UNLESS mem_confirmed_hit_i says the in-flight one is retiring on a known,
// fixed schedule, in which case a second mem op can ride that same timing
// (see mem_confirmed_hit_i above). Otherwise (buffer empty, candidate is
// non-mem and independent, or candidate is mem and the in-flight one is a
// confirmed hit) admission proceeds even with mem_busy_i high.
// (Final Project, timing) mem_confirmed_hit_i now comes from the D-cache's last-hit-line predictor
// (dcache_pro hit_pred_o: a registered sufficient condition for a hit, no tag RAM compare), so
// the relax stays out of the tag-compare path; it is never less restrictive than the real hit.
wire confirmed_hit = mem_confirmed_hit_i;
// (Final Project, timing, v67) admit_block with EX_done taken as 1 (buffer_valid_x_i): every use
// below is either ANDed with EX_done or is a clear that is only observed while EX_done = 1 (see
// the *_x comment in Backend_top.v). The two register-only parts are kept as nets so the late
// confirmed_hit meets them in the last LUT.
// (v87) = mem_busy_i & (buffer_valid_x_i | ID_load_use_hazard_i), as one LUT of the four hazard
// nets (the hazard used to be three LUT levels in front of this one)
(* keep = "true" *) wire ab_early;
(* dont_touch = "true" *) pc_ab_early abe (.b(mem_busy_i), .v(buffer_valid_x_i), .l(ID_lu_i), .y(ab_early));
(* keep = "true" *) wire ab_mem   = mem_busy_i & ID_is_mem_op_i;
wire admit_block_x = ab_early | (ab_mem & ~confirmed_hit);
// (v74) the same function once more for the EX clear (the D logic of the cleared EX registers,
// see below), so that those loads are not on the net that drives pc_en / ID_en / req_inst
(* dont_touch = "true" *) pc_admit adm_ex (.e(ab_early), .m(ab_mem), .h(confirmed_hit), .y(EX_clear_ab));

// EX_clear normally only squashes a wrong-path instruction after a redirect.
// It also has to fire here whenever admission is blocked (above): with
// EX_en=1 (the current occupant is leaving) but ID frozen (nothing new is
// allowed in), Exec.v's own registers would otherwise still capture whatever
// ID_pc_valid_out/ID_inst_out currently show -- ID_en=0 only stops ID's OWN
// register from advancing, it does not blank ID's output port. Without this,
// the not-yet-admitted instruction slips into EX anyway and immediately
// fires its own EX_start_o-derived pulses, corrupting whatever MEM.v is
// still working on. Deliberately mirrors admit_stall's condition, not plain
// mem_busy_i: EX must NOT bubble merely because mem is busy any more, since
// an admitted independent instruction has to be free to keep computing.
// (timing) = redirect_flush | admit_block
// (v74) in two parts, ORed in the D logic of the EX registers (Exec.v clear_c): EX_clear_rf is the
// redirect part selected by br_cmp_i, EX_clear_ab (above) the admission part. With the OR in front
// of the select (EX_clear_d[k] = redirect_flush_x_i[k] | admit_block_x) admit_block_x had two LUT
// levels, the select mux and the 50-load EX_clear net behind it.
assign EX_clear_rf = br_t_i ? redirect_flush_x_i[7] : redirect_flush_x_i[0];     // (v98) == redirect_flush_x_i[br_cmp_i]

// RAS-only clear: a pessimistic (never-less-restrictive) version of EX_clear
// that drops the ~mem_confirmed_hit_i qualifier. mem_confirmed_hit_i only
// ever RELAXES admission (lets a second mem op ride a confirmed hit's known,
// fixed schedule) -- treating it as always-0 here can only make ras_clear_o
// fire on a superset of the cycles the real EX_clear does, so RAS can never
// double-fire (push/pop/predict twice) on a stale/frozen ID cycle the real
// admission would have allowed through (see RAS.v's header comment for why
// that would be unsafe). The only cost is a missed RAS push/predict on the
// rare cycle a genuine call/return sits in ID at the exact moment a second
// mem op is riding the confirmed-hit relaxation -- Backend_top.v's
// EX_jalr_mispredicted already treats a stale/wrong RAS stack entry as a
// safe, guaranteed-flush fallback, so this can only ever cost a prediction
// opportunity, never a wrong execution result.
//
// The real payoff: mem_confirmed_hit_i is computed off dcache_hit_i, which
// has to walk the dcache's tag/valid-array compare first -- the one deep,
// slow term in this whole expression. Every other term here (buffer_valid_i,
// ID_is_mem_op_i, ID_load_use_hazard_i, mem_busy_i) is a plain registered
// bit. Dropping it removes that entire dcache-tag-compare depth from RAS's
// clear/predict_valid_o/redirect_valid_o cone, which otherwise lands
// directly on the frontend instruction buffer's wide CE fanout.
// (Final Project, timing) redirect_flush is no longer part of the RAS clear: it is the deepest term
// (EX operand forward -> branch compare -> mispredict). A wrong-path call / return in ID during
// a redirect cycle may now push / pop the RAS; that only costs prediction accuracy (every RAS
// prediction is checked in EX, EX_jalr_mispredicted), redirect_flush still wins over the RAS
// redirect (Backend_top redirect_pc_o) and the same cycle clears ID and EX. The stall terms that
// keep the RAS from acting twice on a frozen ID stay.
// (v67) with EX_done taken as 1: the RAS only acts on fire = EX_en & ~clear
wire ras_clear_x = ab_early | ab_mem;
assign ras_clear_o = ras_clear_x;

// ID_en must also assert on a flush for the usual reason: PipelineRegister's
// clear is subordinate to en, so without this a wrong-path instruction
// sitting in ID while otherwise stalled would never actually be squashed --
// it would just sit frozen and be admitted once the unrelated stall cleared.
assign pc_en    = EX_done & ~admit_block_x;
// (timing) = (~admit_stall) | redirect_flush  and  redirect_flush | ras_predict_valid
// (v67) ~admit_stall = EX_done & ~admit_block_x and redirect_flush_d = EX_done & redirect_flush_x;
// the clear is only observed while ID_en = 1, which implies EX_done = 1, where
// ras_predict_valid = ras_pre_i & ~ras_clear_x
// (v87) one LUT per bit, straight from ab_early / ab_mem / confirmed_hit (was: behind the shared
// admit_block_x net): {8{EX_done}} & ({8{~admit_block_x}} | redirect_flush_x_i)
// (v90) ID_en_d[k] = EX_done & (~admit_block_x | redirect_flush_x_i[k]) is prepared for both values
// of the confirmed hit as well (admit_block_x = ab_early | (ab_mem & ~confirmed_hit)). The hit is
// as late as br_cmp_i (address register -> tag compare of the D-cache -> hit) and used to pass a
// LUT and a net in front of the br_cmp_i mux (+0.006 ns in the 110 MHz build of v87, 71 % routing).
// Now it is the last select of one 16:1 mux (pc_mux16).
(* keep = "true" *) wire [7:0] ID_en_h0;     // the hit is not confirmed
(* keep = "true" *) wire [7:0] ID_en_h1;     // the hit is confirmed
(* keep = "true" *) wire [7:0] req_inst_d;
genvar gk;
generate for (gk = 0; gk < 8; gk = gk + 1) begin : g_adm
    assign ID_en_h1[gk] = EX_done & (~ab_early | redirect_flush_x_i[gk]);
    assign ID_en_h0[gk] = EX_done & (~(ab_early | ab_mem) | redirect_flush_x_i[gk]);
    // (v98) only the entries 0 and 7 are selected (br_t_i): the cells of the other six are gone
    if (gk == 0 || gk == 7) begin : g_rq
        (* dont_touch = "true" *) pc_ireq req (.q(inst_rdy_i), .d(EX_done), .e(ab_early), .m(ab_mem), .h(confirmed_hit),
                                               .r(redirect_flush_x_i[gk]), .y(req_inst_d[gk]));
    end else begin : g_rn
        assign req_inst_d[gk] = inst_rdy_i & EX_done & (~(ab_early | (ab_mem & ~confirmed_hit)) | redirect_flush_x_i[gk]);
    end
end endgenerate
`ifdef FP_FWD_SHADOW
// simulation only: the three restructured nets against the original expressions, in every cycle
wire [2:0] v87_which = {req_inst_d !== ({8{inst_rdy_i & EX_done}} & ({8{~admit_block_x}} | redirect_flush_x_i)),
                        ID_en !== (EX_done & (~admit_block_x | redirect_flush_x_i[br_cmp_i])),
                        ab_early !== (mem_busy_i & (buffer_valid_x_i | ID_load_use_hazard_i))};
wire v87_bad = |v87_which;       // reported by Backend_top.v (this module has no clock)
`endif
(* keep = "true" *) wire [7:0] ID_clear_d = redirect_flush_x_i | {8{ras_pre_i & ~ras_clear_x}};
// (v98) ID_en: one LUT6, the entries 0 and 7 of the two vectors selected by {confirmed hit, br_t_i}
// (was the 16:1 mux by {confirmed hit, br_cmp_i}: four LUT6, two MUXF7, one MUXF8)
(* dont_touch = "true" *) pc_mux4 iem (.c({ID_en_h1[7], ID_en_h1[0], ID_en_h0[7], ID_en_h0[0]}),
                                       .s({confirmed_hit, br_t2_i}), .y(ID_en));   // (v102) br_t2_i
// (v103) the same LUT twice: ID_en drives the pc / pc4 registers, ID_en2 the instruction and valid
// registers (the one net had 99 loads, 1.1 ns of routing behind the select)
(* dont_touch = "true" *) pc_mux4 iem2 (.c({ID_en_h1[7], ID_en_h1[0], ID_en_h0[7], ID_en_h0[0]}),
                                        .s({confirmed_hit, br_t2_i}), .y(ID_en2));
// (v98) ID_clear was an 8:1 mux in front of a net with 98 loads and a LUT at each D input. The ID
// registers get the two entries and br_t_i and select in their D logic (ID_Reg.v); ID_clear itself
// is only read by the simulation now.
assign ID_clear    = br_t_i ? ID_clear_d[7] : ID_clear_d[0];
assign ID_clear_c1 = ID_clear_d[7];
assign ID_clear_c0 = ID_clear_d[0];
`ifdef FP_FWD_SHADOW
// simulation only (v98), every cycle: the selects by br_t_i against the selects by br_cmp_i
// (ID_en: v87_which above); reported by Backend_top.v
wire [2:0] v98_which = {req_inst_o !== req_inst_d[br_cmp_i],
                        EX_clear_rf !== redirect_flush_x_i[br_cmp_i],
                        ID_clear !== ID_clear_d[br_cmp_i]};
wire v98_bad = |v98_which;
`endif

// EX_MEM_Reg is the EX/MEM boundary register for three cases now, not two:
//  - hold:   mem_busy_reg_i high -- frozen, same as before (the in-flight mem
//            access's own address/mask/store-data/rd/pc/is_impl must stay put
//            regardless of what EX itself is doing meanwhile).
//  - drain:  mem_busy_reg_i has just gone low AND the pending buffer holds an
//            undrained result -- capture that buffer's content this cycle
//            (Backend_top.v muxes EX_MEM_Reg's input on buffer_valid_i).
//            Never a bubble here: buffer_valid_i only ever holds an already-
//            genuine EX_has_result, captured back when it was produced.
//  - normal: mem not holding EX_MEM_Reg hostage and the buffer is empty --
//            plain flow-through keyed off EX_en, bubbling on any cycle EX has
//            no real result to offer, exactly as before this round.
// drain and normal_capture are mutually exclusive by construction (one
// requires buffer_valid_i, the other requires ~buffer_valid_i), so MEM_en's
// two terms never fire together.
// mem_hold: truly frozen this cycle -- busy AND not the completion cycle
// itself (see mem_writeback_valid_i above for why en can safely fire on the
// completion cycle).
wire mem_hold = mem_busy_reg_i & ~mem_writeback_valid_i;

wire drain          = buffer_valid_i & ~mem_hold;
wire normal_capture = ~mem_hold & ~buffer_valid_i & EX_en;

assign MEM_en    = drain | normal_capture;
assign MEM_clear = buffer_valid_i ? 1'b0 : ~EX_has_result;

// Bubbles reach WB as MEM_pc_valid = 0, which Writeback already uses to
// suppress the register write, so WB needs no bubble of its own.
assign WB_en    = 1'b1;
assign WB_clear = 1'b0;

// Do not pop the frontend on the cycle a redirect is issued: that entry is
// from the wrong path and is about to be flushed anyway.
//
// Deliberately NOT also gated on ras_redirect_valid_i here (unlike
// ID_clear below): req_inst_o fans out to every entry of the frontend's
// 16-deep instruction buffer (Inst_buf.v's pop_i), so tying it to
// ras_redirect_valid_i -- which depends on EX_clear's full mem-busy/hazard
// chain -- created a 21-logic-level, ~17ns critical path and blew timing
// by -2.8ns (1808 failing endpoints) the first time this was tried. Safe
// to omit: if req_inst_o wrongly pops one stale entry on a RAS-redirect
// cycle, that entry is discarded harmlessly -- ID_clear (below) still
// squashes it from ever becoming a real instruction, and the frontend's
// own ibuf_flush_o (driven by the same redirect_valid_o that carries this
// RAS pulse) discards the rest of the buffer's wrong-path contents anyway.
// Final Project (timing): no longer gated by redirect_flush (EX branch compare -> queue pop was on
// the critical path). An entry popped in the redirect cycle is squashed by ID_clear in that same
// cycle, and the frontend flushes the rest of the queue one cycle later (CPU.v registers the
// redirect and hides the queue from the backend in that cycle).
// (timing) = inst_rdy_i & ID_en, per value of br_cmp_i
// (v67) written out (not through ID_en_d) so the late confirmed_hit is one LUT from req_inst_d
// (v87) req_inst_d: one LUT per bit, see ID_en_d above
assign req_inst_o = br_t2_i ? req_inst_d[7] : req_inst_d[0];     // (v102) br_t2_i     // (v98) == req_inst_d[br_cmp_i]

endmodule

// (Final Project, timing, v74) admit_block_x as a cell of its own, see adm_ex above
// (Final Project, timing, v87) ab_early as a cell of its own: one LUT behind the hazard nets
module pc_ab_early (
    input  wire b,           // mem_busy
    input  wire v,           // buffer_valid_x
    input  wire [3:0] l,     // load-use hazard: (l[0] & l[1]) | (l[2] & l[3])
    output wire y
);
    assign y = b & (v | (l[0] & l[1]) | (l[2] & l[3]));
endmodule

// (Final Project, timing, v90) ID_en: a 16:1 mux as a cell of its own (four LUT6, two MUXF7 and one
// MUXF8 of one slice); the top select bit, the confirmed hit, is the select of the MUXF8
module pc_mux16 (
    input  wire [15:0] c,
    input  wire [3:0] s,
    output wire y
);
    assign y = c[s];
endmodule

// (Final Project, timing, v87) one bit of req_inst_d: the same with inst_rdy
// (Final Project, timing, v98) ID_en: a 4:1 mux as a cell of its own (one LUT6)
module pc_mux4 (
    input  wire [3:0] c,
    input  wire [1:0] s,
    output wire y
);
    assign y = c[s];
endmodule

module pc_ireq (
    input  wire q,     // inst_rdy
    input  wire d,     // EX_done
    input  wire e,     // ab_early
    input  wire m,     // ab_mem
    input  wire h,     // confirmed hit
    input  wire r,     // redirect_flush_x bit
    output wire y
);
    assign y = q & d & (~(e | (m & ~h)) | r);
endmodule

module pc_admit (
    input  wire e,     // ab_early
    input  wire m,     // ab_mem
    input  wire h,     // confirmed hit
    output wire y
);
    assign y = e | (m & ~h);
endmodule
