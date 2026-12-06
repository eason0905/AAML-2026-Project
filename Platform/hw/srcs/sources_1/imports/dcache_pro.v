`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/11/07 00:36:46
// Design Name: 
// Module Name: dcache_pro
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module dcache_pro(
    input clk,
    input rst_n,
    
	// cpu interface //
	input [31:0] cpu_daddr_i,
	// (Final Project, timing, v83) cpu_daddr_i[13:5] in parts: == (cpu_fsel_x_i[g] ? cpu_fidx_i :
	// cpu_sidx_i) for every g (eight copies of MEM's select register), see the set-index muxes
	input [7:0] cpu_fsel_x_i,
	input [8:0] cpu_fidx_i,
	input [17:0] cpu_ftag_i,   // (v85) tag of the fast-path address register, see hit_pred_f_o
	input [8:0] cpu_sidx_i,
    input [31:0]cpu_data_i,
    input [3:0]mask_i,
    input cpu_req_wr,
    input cpu_req_rd,
	output reg [31:0]cpu_data_o,
	// (Final Project, timing, v100) cpu_data_o in parts, for the WB result of MEM:
	//   cpu_data_o[8b+7:8b] == (cpu_be_o[b] ? cpu_bd_o[8b+7:8b] : cpu_raw_o[8b+7:8b])
	// cpu_raw_o: the block RAM outputs behind the word / way select; cpu_be_o, cpu_bd_o: the
	// read-during-write bypass of that word (registers and one mux)
	output [31:0]cpu_raw_o,
	output [3:0]cpu_be_o,
	output [31:0]cpu_bd_o,
    output dcache_rdy_o,
	output reg dcache_data_vld_o,
	output reg [1:0]d_exception,
	output hit_o, // combinational hit/miss for this cycle's request -- for the future MEM stage's hit=no-stall/miss=stall logic
	output hit_pred_o, // (Final Project, timing) early sufficient hit condition: the request is in the line of the last hit / fill
	output hit_pred_f_o, // (v85) the same condition for the line {cpu_ftag_i, cpu_fidx_i}
	
	// MMU interface
	input invalidate_i,
	input flush_i,
	input writeback_i,
	input clean_all_i,       // fence.i: write back every dirty line (level, held until clean_done_o)
	input flush_all_i,       // NPU coherence: like clean_all_i, and invalidate every line (pulse in IDLE)
	output clean_done_o,     // one-cycle pulse when the whole-cache writeback walk has finished
	
	// mem interface //
	output reg [31:0] mem_addr,
	// AR, R
    input rm_rdy,
	input [255:0]rm_data,
	input rm_success,
	input rm_complete,
	output reg rm_vld,
	
	// AW, W
	input wm_rdy,
    output reg [255:0]wm_data,
    output reg wm_vld,
    
    //B
    input wm_success,
    input wm_complete 
);  
    
    // cpu valid
	wire data_vld;
	
	// way parameter //
	wire [17:0] tag_0,tag_1;
	wire [17:0] tag_0_lo, tag_0_hi, tag_1_lo, tag_1_hi;   // the two halves of each tag array (see tag_block18b)
	wire [8:0] idx_ta0, idx_tb0, idx_ta1, idx_tb1;        // tag-array copies of the set index (see dc_ixmux below)
    wire [1:0]cpu_wr;
    reg [1:0]cpu_wr_rec;
    reg [1:0]mem_wr;  
	reg [1:0]wr_vld;
	reg [1:0]wr_dty;
	reg vld_i;
	reg dty_i;
	// (Final Project, timing) kept as nets: late inputs of the one-LUT next-state bits (see nx)
	(* dont_touch = "true" *) wire dty_0;
	(* dont_touch = "true" *) wire dty_1;
    reg [17:0]cache_tag_i;
    reg [8:0]cache_idx_i;
    reg [2:0]cache_ofs_i; 
	reg [3:0]cache_mask;
    reg [31:0]cache_cpu_data_i;
    reg [255:0]cache_mem_data_i;
    wire [17:0]tag_i;
    wire [8:0]idx_i;
    wire [2:0]word_ofs_i;
    reg exception_laf;
    reg exception_saf;
    
    
    wire [31:0]cpu_data_o1,cpu_data_o0;
    wire [255:0]raw_all1,raw_all0;                            // (v100) the block RAM outputs of the ways
    wire [31:0]cpu_bdi_o1,cpu_bdi_o0;                         // (v84) the read data in parts
    wire [3:0]cpu_bwe_o1,cpu_bwe_o0;
    wire [255:0]mem_data_o1,mem_data_o0;
	
	// hold signal //
	reg hold_cpu_wr;
    reg [17:0]hold_tag_i;
    reg [8:0]hold_idx_i;
    reg [2:0]hold_word_ofs;
    reg [31:0]hold_data_i;
    reg [3:0]hold_mask;
    reg hold_match0;
    reg hold_match1;
    reg hold_wb;
	reg hold_flush;
	reg [17:0]hold_tag0;
	reg [17:0]hold_tag1;
	
	// decode address
	assign {tag_i, idx_i, word_ofs_i} = cpu_daddr_i[31:2];
	
    // replacement related parameter  //
    // (Final Project, timing) lru_e: the LRU bit of the request set (read at idx_i, with the pending
    // write bypassed), only meaningful in IDLE. hold_lru: its value in the IDLE cycle of a miss; the
    // LRU bit of that set cannot change before RECOMP, so the refill states use the register.
    wire lru_e;
    reg hold_lru;
	reg do_lru;
    // (Final Project, timing) kept as a net: with it bit 1 of nx is one LUT of five nets
    (* dont_touch = "true" *) wire is_dty;
    assign is_dty = lru_e ? dty_1 : dty_0;

    // hit_miss & replacement policy //
    reg data_o_sel;
	wire vld_0,vld_1;
	wire vld_r0, vld_r1, dty_r0, dty_r1, lru_r;   // raw array outputs (before the pending-write bypass)
    // (Final Project, timing) the hit of each way, valid & (request tag == stored tag), comes
    // from one carry chain per way (dc_tagmatch): the select between the two 256-entry halves of
    // the tag array is folded into the compare LUT of every bit, and the valid bit is the last
    // stage. Same value as vld & (tag_i == tag) with the selected tag. The matches are kept as
    // nets of their own: the next state and the response valid are selected by them in one LUT
    // level (see nx below), and the registers that only need the match take the chain output.
    (* dont_touch = "true" *) wire match1;
    (* dont_touch = "true" *) wire match0;
    (* dont_touch = "true" *) dc_tagmatch u_m1 (.t(tag_i), .lo(tag_1_lo), .hi(tag_1_hi), .sa(idx_ta1[8]), .sb(idx_tb1[8]), .v(vld_1), .m(match1));
    (* dont_touch = "true" *) dc_tagmatch u_m0 (.t(tag_i), .lo(tag_0_lo), .hi(tag_0_hi), .sa(idx_ta0[8]), .sb(idx_tb0[8]), .v(vld_0), .m(match0));
	wire match = match0 | match1;
	wire comp_mode = cpu_req_rd | cpu_req_wr;
    wire hit =  comp_mode & match;
    assign hit_o = hit;

    // (Final Project, timing) last-hit-line predictor. lh_line is a line known to be present: the
    // line of the last IDLE hit or of the last refill (RECOMP). Lines only disappear outside IDLE
    // (refill / walk) or through invalidate / flush / writeback requests, which all clear lh_v,
    // so lh_v & IDLE & (request line == lh_line) implies hit. MEM uses it instead of hit_o for the
    // back-to-back admission relax: no tag RAM read and compare in front of the pipeline stalls.
    reg lh_v;
    reg [26:0] lh_line;
    wire lh_kill = flush_i | writeback_i | invalidate_i | clean_all_i | flush_all_i;
    always@(posedge clk or negedge rst_n)begin
        if(!rst_n) begin lh_v <= 1'b0; lh_line <= 27'd0; end
        else if(cs == RECOMP) begin lh_v <= 1'b1; lh_line <= {hold_tag_i, hold_idx_i}; end
        // (timing) loaded on every request, hit or miss, so nothing here waits for the tag compare:
        // a miss always leaves IDLE, hit_pred_o is 0 outside IDLE (ix_idle) and the first non-IDLE
        // cycle clears lh_v again, so the line of a miss is never used as a prediction
        else if(cs == IDLE && comp_mode && !lh_kill) begin lh_v <= 1'b1; lh_line <= {tag_i, idx_i}; end
        else if(cs != IDLE || lh_kill) lh_v <= 1'b0;
    end
    assign hit_pred_o = lh_v & ix_idle & ({tag_i, idx_i} == lh_line);
    // (Final Project, timing, v85) for the line of MEM's address register: MEM only uses the
    // predictor in the cycle in which its address mux selects that register, and this compare does
    // not wait for the mux
    assign hit_pred_f_o = lh_v & ix_idle & ({cpu_ftag_i, cpu_fidx_i} == lh_line);
	
    
    // FSM parameter //
    parameter IDLE = 0;//000   
	parameter WM = 1;  //001    // 
	parameter WMEND = 2;//010
	parameter RM = 3;   //011
	parameter RMEND = 4;//100
	parameter EXC = 5;  //101
	parameter RECOMP = 6;//110  // Recompare when miss
	parameter CL_SCAN = 7;      // fence.i walk: look for a dirty way at walk_idx
	parameter CL_WM = 8;        // fence.i walk: write that line to memory
	parameter CL_WMEND = 9;     // fence.i walk: wait for the write response, then clear dirty
	parameter CL_DONE = 10;     // fence.i walk: all 512 sets clean

    (* fsm_encoding = "none" *) reg [3:0]cs;
    wire [3:0]ns;
    reg [3:0]ns_o;              // next state of the states other than IDLE
    wire [6:0]nx;               // {data_vld, ix_hold', ix_idle', ns}, see below
    wire st_idle = cs == IDLE;
    wire st_fw = flush_i | writeback_i;
    wire st_ca = clean_all_i | flush_all_i;
	// Final Project (timing): the set index of both ways (tag / valid / dirty LUT RAMs, fanout ~360)
	// selected by registers loaded from ns together with cs (= the decode of cs, one LUT level less)
	(* max_fanout = 40 *) reg ix_idle, ix_walk, ix_hold;
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n) begin ix_idle <= 1'b1; ix_walk <= 1'b0; ix_hold <= 1'b0; end
		else begin
			ix_idle <= nx[4];
			ix_hold <= nx[5];
			// the decode that never depends on the tag compare: the walk states are only entered
			// from IDLE (clean / flush all) or from each other
			ix_walk <= st_idle ? st_ca : (ns_o == CL_SCAN || ns_o == CL_WM || ns_o == CL_WMEND);
		end
	end

	// fence.i whole-cache writeback walk state
	reg [8:0]walk_idx;
	reg walk_way;
	// (Final Project, timing, v105) walk_tag is formed from registers that capture the raw outputs of
	// the tag RAM banks of both ways (and the bank select walk_idx[8], the way) with the enable of the
	// original walk_tag register: request address -> index mux -> tag RAM -> bank / way select ->
	// walk_tag failed in the 130 MHz build of v104 (-0.435). In CL_SCAN the read index of the tag RAMs
	// (both halves) is walk_idx, so the bank select of tag_0 / tag_1 is walk_idx[8].
	reg [17:0] wt_lo0, wt_hi0, wt_lo1, wt_hi1;
	reg wt_b8;
	wire [17:0] walk_tag = walk_way ? (wt_b8 ? wt_hi1 : wt_lo1) : (wt_b8 ? wt_hi0 : wt_lo0);
	// (Final Project, timing) the walk reads valid / dirty through read ports of its own, addressed
	// by walk_idx (a register) instead of the request address mux. walk_dty* are only used in
	// CL_SCAN, where the shared read index is walk_idx as well, so the values are the same.
	wire vld_k0, vld_k1, dty_k0, dty_k1;      // raw walk-port outputs
	wire walk_dty0, walk_dty1;
	// (Final Project, timing, v104) cs == CL_DONE as a register of its own: cs -> decode -> clean done ->
	// WB valid -> WB result failed in the 130 MHz build of v103 (-0.071). CL_DONE is only entered from
	// CL_SCAN when neither way of the set is dirty and the set is the last one (state transfer below).
	reg cl_done_q;
	always @(posedge clk or negedge rst_n) begin
		if (!rst_n) cl_done_q <= 1'b0;
		else cl_done_q <= cs == CL_SCAN && !(walk_dty0 | walk_dty1) && walk_idx == 9'd511;
	end
	assign clean_done_o = cl_done_q;
`ifdef FP_FWD_SHADOW
	// simulation only (v105): the original walk_tag register, compared with the formed value in every
	// cycle (walk_way has the same reset and enable)
	reg [17:0] walk_tag_o;
	always @(posedge clk or negedge rst_n) begin
		if (!rst_n) walk_tag_o <= 0;
		else if (cs == CL_SCAN && (walk_dty0 | walk_dty1)) walk_tag_o <= walk_dty0 ? tag_0 : tag_1;
	end
	always @(posedge clk) if (rst_n && walk_tag !== walk_tag_o)
		$display("V105 SHADOW MISMATCH t=%0t dcache walk tag %h orig %h cs %d idx %d", $time, walk_tag, walk_tag_o, cs, walk_idx);
`endif
`ifdef FP_FWD_SHADOW
	// simulation only (v104), every cycle: the register against the state
	always @(posedge clk) if (rst_n && cl_done_q !== (cs == CL_DONE))
		$display("V104 SHADOW MISMATCH t=%0t dcache clean done %b cs %d", $time, cl_done_q, cs);
`endif
	reg cl_inv;              // current walk also invalidates (flush_all_i)
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n) cl_inv <= 1'b0;
		else if(cs == IDLE) cl_inv <= flush_all_i;
	end

	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			walk_idx <= 0;
			walk_way <= 0;
			wt_lo0 <= 0; wt_hi0 <= 0; wt_lo1 <= 0; wt_hi1 <= 0; wt_b8 <= 0;
		end
		else if(cs == IDLE)
			walk_idx <= 0;
		else if(cs == CL_SCAN)begin
			if(walk_dty0 | walk_dty1)begin
				walk_way <= ~walk_dty0;
				wt_lo0 <= tag_0_lo; wt_hi0 <= tag_0_hi; wt_lo1 <= tag_1_lo; wt_hi1 <= tag_1_hi; wt_b8 <= walk_idx[8];
			end
			else
				walk_idx <= walk_idx + 1;
		end
	end
    //reg skip_wb;
	
	// signal hold //
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			hold_tag0        <= 0;
			hold_tag1        <= 0;
			hold_cpu_wr      <= 0;
			hold_tag_i       <= 0;
			hold_idx_i       <= 0;
			hold_word_ofs	 <= 0;
			hold_data_i      <= 0;
			hold_flush       <= 0;
			hold_wb          <= 0;
			hold_mask        <= 0;
			hold_match0      <= 0;
            hold_match1      <= 0;end
		else if(cs == IDLE)begin 
			hold_tag0        <= tag_0;
			hold_tag1        <= tag_1;
			hold_cpu_wr      <=  cpu_req_wr;
            hold_tag_i       <=  tag_i;
            hold_idx_i       <=  idx_i;
            hold_word_ofs    <=  word_ofs_i;
            hold_data_i      <=  cpu_data_i;
			hold_flush       <=  flush_i;
            hold_wb          <=  writeback_i;
            hold_mask        <=  mask_i; 
            hold_match0      <= match0;
            hold_match1      <= match1;end
    end
    always@(posedge clk) if(cs == IDLE) hold_lru <= lru_e;
    
    // state control //
    always@(posedge clk or negedge rst_n)begin //state update
        if(!rst_n)
            cs <= IDLE;
        else
            cs <= ns;
    end
    
	// state transfer //
	// (Final Project, timing) The next state, the response valid and the two index-select decodes
	// that depend on a hit (nx) are, in IDLE, the original decision idle_f below (kept as the
	// reference: the simulation compares nx against it in every cycle) and outside IDLE oth, which
	// needs no tag compare. Every bit of nx is written so that the late signals (the two tag
	// matches and the two dirty bits) meet in ONE LUT in front of the register, see below.
    // the states other than IDLE (no tag compare)
    always@(*)begin
        ns_o = IDLE;
		case(cs)
			WM : 	if(wm_rdy)
						ns_o = WMEND;
					else
						ns_o = WM;
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						ns_o = (hold_wb | hold_flush) ? IDLE : RM;
					end
				    else if(wm_complete & ~wm_success)
				        ns_o = IDLE;
					else
						ns_o = WMEND;
			RM : 	if(rm_rdy)
						ns_o = RMEND;
					else
						ns_o = RM;
			RMEND : if(rm_complete)begin
						ns_o = rm_success ? RECOMP : IDLE;
					end
					else 
						ns_o = RMEND;
			RECOMP: begin
			            ns_o = IDLE;
			        end               
			CL_SCAN:if(walk_dty0 | walk_dty1)
						ns_o = CL_WM;
					else if(walk_idx == 9'd511)
						ns_o = CL_DONE;
					else
						ns_o = CL_SCAN;
			CL_WM : if(wm_rdy)
						ns_o = CL_WMEND;
					else
						ns_o = CL_WM;
			CL_WMEND: if(wm_complete)   // rescan the same set: the other way may be dirty too
						ns_o = CL_SCAN;
					else
						ns_o = CL_WMEND;
			CL_DONE: ns_o = IDLE;
			default:ns_o = IDLE;
		endcase
	end
	// response valid of the states other than IDLE: a finished flush / writeback, or RECOMP
	wire dv_o = (cs == WMEND) ? (wm_complete & wm_success & (hold_wb | hold_flush)) : (cs == RECOMP);
	wire [6:0] oth = {dv_o, ns_o == WM || ns_o == WMEND || ns_o == RM || ns_o == RMEND || ns_o == RECOMP,
	                  ns_o == IDLE, ns_o};
	// (timing) Late inputs: match1 / match0 (tag RAM -> compare chain) and dty_1 / dty_0 (index
	// mux -> LUT RAM -> pending-write bypass). With h = "a way matches" and x = "a matching way is
	// dirty", idle_f is, bit by bit:
	//   [6] response valid : flush/writeback (no clean-all): ~x | else invalidate: 1 | else lookup: h
	//   [5] WM or RM next  : flush/writeback: x | lookup: ~h              (never with clean-all)
	//   [4] IDLE next      : flush/writeback: ~x | lookup: h | invalidate or no request: 1   (")
	//   [3:0] next state   : clean-all: CL_SCAN (0111) | flush/writeback: x ? WM (0001) : IDLE |
	//                        lookup miss: victim dirty ? WM (0001) : RM (0011) | else IDLE
	// Everything else (state, request kind, oth) is known early and is packed into two code bits
	// per nx bit, kept as nets: "a b" = 00: 0, 01: 1, 10: first late term, 11: second late term.
	// A bit is then a function of exactly six nets (match1, match0, dty_1, dty_0, a, b): one LUT.
	wire e_ca = st_idle & st_ca;                                           // clean / flush all
	wire e_x  = st_idle & ~st_ca & st_fw;                                  // flush / writeback of a line
	wire e_n  = st_idle & ~st_ca & ~st_fw & ~invalidate_i & comp_mode;     // lookup (read / write)
	wire e_h  = st_idle & ~st_fw & ~invalidate_i & comp_mode;              // lookup, also beside a clean-all (response valid)
	wire e_q  = st_idle & ~st_ca & ~st_fw & (invalidate_i | ~comp_mode);   // stays in IDLE whatever the arrays hold
	wire e_vi = st_idle & ~st_fw & invalidate_i;                           // invalidate: always answered
	(* dont_touch = "true" *) wire kx;      // bits 5 / 4 / 0 take a late term
	(* dont_touch = "true" *) wire ka6;     // bit 6 takes a late term
	(* dont_touch = "true" *) wire kb6;
	(* dont_touch = "true" *) wire kb5;
	(* dont_touch = "true" *) wire kb4;
	(* dont_touch = "true" *) wire kb0;
	(* dont_touch = "true" *) wire k1c;     // bit 1 is set whatever the arrays hold
	(* dont_touch = "true" *) wire k1n;     // bit 1 is set on a miss with a clean victim
	assign kx  = e_x | e_n;
	assign ka6 = e_x | e_h;
	assign kb6 = e_x | e_vi | (~st_idle & oth[6]);
	assign kb5 = e_x | (~st_idle & oth[5]);
	assign kb4 = e_x | e_q | (~st_idle & oth[4]);
	assign kb0 = e_x | e_ca | (~st_idle & oth[0]);
	assign k1c = e_ca | (~st_idle & oth[1]);
	assign k1n = e_n;
	wire nx_h = match1 | match0;                             // a way matches
	wire nx_x = (match1 & dty_1) | (match0 & dty_0);         // a matching way is dirty
	assign nx[6] = ka6 ? (kb6 ? ~nx_x : nx_h) : kb6;
	assign nx[5] = kx  ? (kb5 ? nx_x : ~nx_h) : kb5;
	assign nx[4] = kx  ? (kb4 ? ~nx_x : nx_h) : kb4;
	assign nx[3] = ~st_idle & oth[3];
	assign nx[2] = e_ca | (~st_idle & oth[2]);
	assign nx[1] = k1c | (k1n & ~match1 & ~match0 & ~is_dty);
	assign nx[0] = kx  ? (kb0 ? nx_x : ~nx_h) : kb0;
`ifdef FP_FWD_SHADOW
	// simulation only: the original formulation (compare of the selected tag, decision function
	// of the two matches), checked against the chain matches and the candidate select every cycle
	function [6:0] idle_f;
		input m1, m0;                      // tag match of way 1 / way 0 (valid included)
		input ca, fw, inv, cm, d1, d0, isd;
		reg [3:0] n;
		reg dv;
		begin
			if(ca)
				n = CL_SCAN;
			else if(fw)
				n = (m1 & d1 | m0 & d0) ? WM : IDLE;
			else if(inv | (cm & (m1 | m0)) | !cm)
				n = IDLE;
			else if(isd)
				n = WM;
			else
				n = RM;
			if(fw)
				dv = n == IDLE;
			else if(inv)
				dv = 1'b1;
			else
				dv = cm & (m1 | m0);
			idle_f = {dv, n == WM || n == RM, n == IDLE, n};
		end
	endfunction
	wire sh_ix_bad;                    // the set-index copies against the old two-mux formula (below)
	wire sh_rd_bad;                    // the read data against the old mux order (below)
	wire sh_m1 = vld_1 & (tag_i == tag_1);
	wire sh_m0 = vld_0 & (tag_i == tag_0);
	wire [6:0] sh_nx = st_idle ? idle_f(sh_m1, sh_m0, st_ca, st_fw, invalidate_i, comp_mode, dty_1, dty_0, is_dty) : oth;
	reg dc_shadow_err /* verilator public */;
	always @(posedge clk or negedge rst_n) begin
		if (!rst_n) dc_shadow_err <= 1'b0;
		else if (match1 != sh_m1 || match0 != sh_m0 || nx != sh_nx || sh_ix_bad || sh_rd_bad) begin
			if (!dc_shadow_err)
				$display("DC SHADOW MISMATCH match=%b%b exp=%b%b nx=%h exp=%h cs=%d ixbad=%b rdbad=%b", match1, match0, sh_m1, sh_m0, nx, sh_nx, cs, sh_ix_bad, sh_rd_bad);
			dc_shadow_err <= 1'b1;
		end
	end
`endif
	assign ns = nx[3:0];
	assign data_vld = nx[6];

    always@(*)begin
        do_lru = 0;
        vld_i = 0;
        wr_vld = 2'b00;
        cpu_wr_rec = 2'b00;
        dty_i = 0;
        wr_dty = 2'b00;
        mem_wr = 2'b00;
        {exception_saf,exception_laf} = 0;
		case(cs)
			// (Final Project, timing) the valid / dirty / LRU writes decided in IDLE need the tag
			// compare; they are not issued here but one cycle later from registers (a_* / p_* below).
			// The data write of an IDLE hit is cpu_wr below, the response valid is part of nx.
			WMEND: 	if(wm_complete & wm_success)begin //update cache block&status
						wr_dty = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {hold_lru, ~hold_lru};
						wr_vld = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						//dty_i = 0;
					end
				    else if(wm_complete & ~wm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			RMEND : if(rm_complete & rm_success)begin
					    mem_wr = {hold_lru, ~hold_lru};
						wr_dty = mem_wr;
						wr_vld = mem_wr;
						vld_i = 1;
					end
				    else if(rm_complete & ~rm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			CL_WMEND: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty = {walk_way, ~walk_way};
			CL_SCAN: if(cl_inv & ~(walk_dty0 | walk_dty1)) begin
						// flush_all: this set holds no dirty line any more -> drop both ways
						wr_vld = 2'b11;
						vld_i = 0;
					end
			RECOMP: begin
                        //cpu_wr = {(hold_tag_i == tag_1) & hold_cpu_wr, (hold_tag_i == tag_0) & hold_cpu_wr};
                        cpu_wr_rec = {hold_lru & hold_cpu_wr, ~hold_lru & hold_cpu_wr};
                        do_lru = 1;
                        dty_i  = hold_cpu_wr;
                        wr_dty = cpu_wr_rec;
			        end            
		endcase
	end
	// data write of an IDLE store hit: everything but the tag compare first (a_w*), then one AND
	(* dont_touch = "true" *) wire a_w;
	assign a_w = st_idle & ~st_fw & ~invalidate_i & cpu_req_wr;
	assign cpu_wr = {match1 & a_w, match0 & a_w} | cpu_wr_rec;
	
	always@(posedge clk or negedge rst_n)begin
	   if(!rst_n)begin
            d_exception <= 0;
	   end
	   else begin
	       d_exception <= {exception_saf,exception_laf};
	   end
	end

    
	// Define cache input
	always@(*)begin
		if(cs == IDLE)begin
			cache_tag_i = tag_i;
			cache_idx_i = idx_i;
			cache_ofs_i = word_ofs_i;
			cache_mask = mask_i;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = cpu_data_i;end
		else if(cs == WM)begin //RO cache, tag & data
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == WMEND)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RM)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RMEND)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
		else if(cs == CL_SCAN || cs == CL_WM || cs == CL_WMEND)begin
			cache_tag_i = walk_tag;
			cache_idx_i = walk_idx;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == RECOMP)begin
			cache_tag_i = hold_tag_i;
			cache_idx_i = hold_idx_i;
			cache_ofs_i = hold_word_ofs;
			cache_mask = hold_mask;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = hold_data_i;end
		else begin
			cache_tag_i = 0;
			cache_idx_i = 0;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
	end
	
	
	// WM/RM setting
	always@(*)begin
       rm_vld = 0;
       wm_vld = 0;
       wm_data = 0;
       mem_addr = 0;
	   if(cs == WM)begin
	       wm_vld = 1;
			if(hold_flush | hold_wb)begin
			   wm_data = hold_match1 ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {hold_match1 ? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {hold_match1 ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
			else begin
			   wm_data = hold_lru ? mem_data_o1 : mem_data_o0;
			   mem_addr = {hold_lru ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
	   end
	   else if(cs == CL_WM)begin
	       wm_vld = 1;
	       wm_data = walk_way ? mem_data_o1 : mem_data_o0;
	       mem_addr = {walk_tag, walk_idx, 5'd0};
	   end
	   else if(cs == RM)begin
	       rm_vld = 1;
	       mem_addr = {hold_tag_i,hold_idx_i,5'd0};
	   end
    end

	// output logic
    assign dcache_rdy_o = (cs == IDLE);
    
    // always@(posedge clk or negedge rst_n)begin
        // if(!rst_n)
            // data_o_sel <= 0;
        // else 
			// data_o_sel <= match1;
    // end
    
    // (Final Project, timing) the way of the read data is the tag-compare result of the request
    // cycle, registered: the data is consumed one cycle later with the request address still held
    // (as the live word select already requires), and no tag / valid write happens in between on
    // a hit or after RECOMP, so it equals the live match1 of that cycle without a second tag read.
    reg data_o_sel_q;
    always@(posedge clk) data_o_sel_q <= match1;
    always@(*)begin
            cpu_data_o = rd_mux;
    end
    // (Final Project, timing, v84 / v100) The read data in three parts:
    //   rd_raw   the block RAM outputs behind ONE 16:1 mux per bit (word of the line, way): four
    //            LUT6, two MUXF7 and the MUXF8 of one slice, all selects from registers
    //   rd_be / rd_bd   the read-during-write bypass registers of the selected word and way
    //            (registers only, ready long before the block RAM outputs)
    //   bit = be ? bd : raw
    // -- the same value as the old orders (v84: word select per way, then way select and bypass
    // in one LUT; before: bypass per bank, word select, way select). The WB result of MEM takes
    // the parts, so that a block RAM bit meets the bypass in the LUT in front of the register.
    (* keep = "true" *) wire [3:0]  rd_be = data_o_sel_q ? cpu_bwe_o1 : cpu_bwe_o0;
    (* keep = "true" *) wire [31:0] rd_bd = data_o_sel_q ? cpu_bdi_o1 : cpu_bdi_o0;
    wire [31:0] rd_raw;
    (* dont_touch = "true" *) dc_wmux16 #(.LO(0),  .W(16)) u_rsel_lo (.s(rd_ofs_ma), .w(data_o_sel_q), .a(raw_all0), .b(raw_all1), .y(rd_raw[15:0]));
    (* dont_touch = "true" *) dc_wmux16 #(.LO(16), .W(16)) u_rsel_hi (.s(rd_ofs_mb), .w(data_o_sel_q), .a(raw_all0), .b(raw_all1), .y(rd_raw[31:16]));
    wire [31:0] rd_e = {{8{rd_be[3]}}, {8{rd_be[2]}}, {8{rd_be[1]}}, {8{rd_be[0]}}};
    wire [31:0] rd_mux = (rd_e & rd_bd) | (~rd_e & rd_raw);
    assign cpu_raw_o = rd_raw;
    assign cpu_be_o = rd_be;
    assign cpu_bd_o = rd_bd;
`ifdef FP_FWD_SHADOW
    assign sh_rd_bad = rd_mux != (data_o_sel_q ? cpu_data_o1 : cpu_data_o0);
`endif
	
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			dcache_data_vld_o <= 0;
		else
			dcache_data_vld_o <= data_vld; 
	end
    

    
    // instance construction //
    // (Final Project, timing) delayed status writes. The valid / dirty / LRU write enables used to
    // come straight from the tag compare (address mux -> tag RAM -> compare -> hit -> RAM WE, the
    // longest path of the SoC). Now the cycle that decides a write only registers
    //   - the terms that need no compare (a_*: request kind; wr_* / do_lru of the non-IDLE states),
    //   - the compare results and dirty bits (p_m, p_dty), the write data and the set index,
    // and the write itself happens in the next cycle from these registers (we_*), into dual-port
    // LUT RAMs at p_idx. A read of the same set in that cycle takes the pending value (bypass in
    // parallel with the tag read), so every reader sees exactly what it saw before.
    wire a_vf = st_idle & flush_i;                                    // flush: drop a clean matching line
    wire a_vi = st_idle & ~st_fw & invalidate_i;                      // invalidate: drop the matching line
    wire a_d  = st_idle & ~st_fw & (invalidate_i | cpu_req_wr);       // dirty write of the matching way
    wire a_l  = st_idle & ~st_fw & ~invalidate_i & comp_mode;         // LRU toggle on a hit
    reg p_avf = 1'b0, p_avi = 1'b0, p_ad = 1'b0, p_al = 1'b0, p_bl = 1'b0;
    reg [1:0] p_m = 2'b00, p_dty = 2'b00, p_bv = 2'b00, p_bd = 2'b00;
    reg p_vd = 1'b0, p_dd = 1'b0, p_ld = 1'b0;
    reg [8:0] p_idx = 9'd0;
    wire [8:0] idx_p;
    always@(posedge clk)begin
        p_avf <= a_vf; p_avi <= a_vi; p_ad <= a_d; p_al <= a_l;
        p_m <= {match1, match0};
        p_dty <= {dty_1, dty_0};
        p_bv <= wr_vld; p_bd <= wr_dty; p_bl <= do_lru;       // non-IDLE states only (see the case above)
        p_vd <= vld_i;                                        // 1 only for the refill (RMEND)
        p_dd <= st_idle ? (~invalidate_i & cpu_req_wr) : dty_i;
        p_ld <= st_idle ? ~lru_e : ~hold_lru;
        p_idx <= idx_p;
    end
    wire [1:0] we_vld = (({2{p_avf}} & ~p_dty) | {2{p_avi}}) & p_m | p_bv;
    wire [1:0] we_dty = {2{p_ad}} & p_m | p_bd;
    wire we_lru = p_al & (p_m[1] | p_m[0]) | p_bl;
    wire p_same = p_idx == idx_p;             // this cycle reads the set of the pending write
    assign vld_0 = (we_vld[0] & p_same) ? p_vd : vld_r0;
    assign vld_1 = (we_vld[1] & p_same) ? p_vd : vld_r1;
    assign dty_0 = (we_dty[0] & p_same) ? p_dd : dty_r0;
    assign dty_1 = (we_dty[1] & p_same) ? p_dd : dty_r1;
    assign lru_e = (we_lru & (p_idx == idx_i)) ? p_ld : lru_r;
    wire p_same_k = p_idx == walk_idx;        // the walk port reads the set of the pending write
    assign walk_dty0 = ((we_vld[0] & p_same_k) ? p_vd : vld_k0) & ((we_dty[0] & p_same_k) ? p_dd : dty_k0);
    assign walk_dty1 = ((we_vld[1] & p_same_k) ? p_vd : vld_k1) & ((we_dty[1] & p_same_k) ? p_dd : dty_k1);
    dc_dpram1 lru_arr(.clk(clk), .we(we_lru), .wa(p_idx), .d(p_ld), .ra(idx_i), .q(lru_r));
	
    // (Final Project, timing) the set index mux is replicated: one copy per array group (data,
    // tag lower / upper half, valid+dirty) of each way, so no copy drives more than ~80 LUT-RAM
    // address pins (one shared copy drove ~350). All copies compute the same value.
    wire [8:0] cache_idx_f, idx_v0, idx_v1;       // (idx_ta* / idx_tb* are declared at the top)
    // (Final Project, timing, v83) ONE LUT in front of the array address pins. The set index used
    // to pass two muxes in a row: MEM's address mux (fast path / MMU path), then the mux by state
    // here (IDLE: request index | walk states: walk_idx | miss states: hold_idx_i | else 0). Now
    //  - the index of the states other than IDLE is a register of its own (nq*, one copy per array
    //    group), loaded with the value that three-way select takes in the NEXT cycle. That value
    //    needs no tag compare: leaving IDLE, the cache either starts the walk (st_ca: walk_idx
    //    becomes 0) or works on the set of the request (the index hold_idx_i loads in the same
    //    cycle); outside IDLE the next state ns_o is known without a compare, and walk_idx only
    //    moves in CL_SCAN. (When the next state is IDLE the register is not selected.)
    //  - MEM's mux arrives in parts: a registered select (cpu_fsel_x_i) and the two address
    //    registers behind it,
    // so every copy is  y = ix_idle ? (fsel ? fidx : sidx) : nq  -- five registers into one LUT,
    // the same value as before in every cycle (checked against the old formula in simulation).
    // (Final Project, timing, v96) nq_d was
    //   st_idle ? (st_ca ? 0 : idx_i) : nq_walk ? walk_idx_n : oth[5] ? hold_idx_i : 0
    // with nq_walk = "ns_o is a walk state" and walk_idx_n = walk_idx (+ 1 in CL_SCAN without a
    // dirty way). In CL_SCAN the dirty bits of the walk (walk_idx -> dirty RAM -> pending-write
    // bypass) went through ns_o (dirty ? CL_WM : last set ? CL_DONE : CL_SCAN), nq_walk / oth[5]
    // and the mux: three LUT levels behind "dirty". State by state the value is
    //   CL_SCAN           dirty ? walk_idx : walk_idx + 1     (after the last set, 511 + 1 = 0 in
    //                     nine bits, the old value for ns_o = CL_DONE)
    //   CL_WM, CL_WMEND   walk_idx                            (ns_o is a walk state, no increment)
    //   CL_DONE           0
    //   miss states       "ns_o is a miss state" ? hold_idx_i : 0   (nq_hold below: the decisions
    //                     of ns_o for WM / WMEND / RM / RMEND, RECOMP always goes to IDLE)
    // so the two late signals, the request index idx_i and "dirty", meet in the LUT in front of
    // the register: nq_d = nq_si_k ? idx_i : (nq_dty_k ? nq_p_k : nq_q_k), everything else from
    // registers. Same value in every cycle (compared with the old expression in simulation).
    reg nq_hold;
    always @(*) begin
        case (cs)
            WM, RM:  nq_hold = 1'b1;
            WMEND:   nq_hold = ~(wm_complete & (~wm_success | hold_wb | hold_flush));
            RMEND:   nq_hold = ~(rm_complete & ~rm_success);
            default: nq_hold = 1'b0;
        endcase
    end
    wire nq_scan = cs == CL_SCAN;
    wire [8:0] nq_o = (cs == CL_WM || cs == CL_WMEND) ? walk_idx : nq_hold ? hold_idx_i : 9'd0;
    (* keep = "true" *) wire nq_si_k  = st_idle & ~st_ca;
    (* keep = "true" *) wire nq_dty_k = walk_dty0 | walk_dty1;
    (* keep = "true" *) wire [8:0] nq_p_k = nq_scan ? walk_idx : nq_o;         // a way is dirty
    (* keep = "true" *) wire [8:0] nq_q_k = nq_scan ? walk_idx + 9'd1 : nq_o;         // no way is dirty
    wire [8:0] nq_d = nq_si_k ? idx_i : (nq_dty_k ? nq_p_k : nq_q_k);
`ifdef FP_FWD_SHADOW
    // simulation only, every cycle: the old expression
    wire nq_walk0 = ns_o == CL_SCAN || ns_o == CL_WM || ns_o == CL_WMEND;
    wire [8:0] walk_idx_n0 = (cs == CL_SCAN && !(walk_dty0 | walk_dty1)) ? walk_idx + 9'd1 : walk_idx;
    wire [8:0] nq_d0 = st_idle ? (st_ca ? 9'd0 : idx_i) : nq_walk0 ? walk_idx_n0 : oth[5] ? hold_idx_i : 9'd0;
    wire v96_nq_bad = nq_d !== nq_d0;
`endif
    (* dont_touch = "true" *) reg [8:0] nq0, nq1, nq2, nq3, nq4, nq5, nq6, nq7;
    always @(posedge clk) begin
        nq0 <= nq_d; nq1 <= nq_d; nq2 <= nq_d; nq3 <= nq_d;
        nq4 <= nq_d; nq5 <= nq_d; nq6 <= nq_d; nq7 <= nq_d;
    end
    (* dont_touch = "true" *) dc_ixmux5 ixm_d   (.s_idle(ix_idle), .s_fast(cpu_fsel_x_i[0]), .a(cpu_fidx_i), .b(cpu_sidx_i), .n(nq0), .y(cache_idx_f));
    (* dont_touch = "true" *) dc_ixmux5 ixm_ta0 (.s_idle(ix_idle), .s_fast(cpu_fsel_x_i[1]), .a(cpu_fidx_i), .b(cpu_sidx_i), .n(nq1), .y(idx_ta0));
    (* dont_touch = "true" *) dc_ixmux5 ixm_tb0 (.s_idle(ix_idle), .s_fast(cpu_fsel_x_i[2]), .a(cpu_fidx_i), .b(cpu_sidx_i), .n(nq2), .y(idx_tb0));
    (* dont_touch = "true" *) dc_ixmux5 ixm_v0  (.s_idle(ix_idle), .s_fast(cpu_fsel_x_i[3]), .a(cpu_fidx_i), .b(cpu_sidx_i), .n(nq3), .y(idx_v0));
    (* dont_touch = "true" *) dc_ixmux5 ixm_ta1 (.s_idle(ix_idle), .s_fast(cpu_fsel_x_i[4]), .a(cpu_fidx_i), .b(cpu_sidx_i), .n(nq4), .y(idx_ta1));
    (* dont_touch = "true" *) dc_ixmux5 ixm_tb1 (.s_idle(ix_idle), .s_fast(cpu_fsel_x_i[5]), .a(cpu_fidx_i), .b(cpu_sidx_i), .n(nq5), .y(idx_tb1));
    (* dont_touch = "true" *) dc_ixmux5 ixm_v1  (.s_idle(ix_idle), .s_fast(cpu_fsel_x_i[6]), .a(cpu_fidx_i), .b(cpu_sidx_i), .n(nq6), .y(idx_v1));
    (* dont_touch = "true" *) dc_ixmux5 ixm_p   (.s_idle(ix_idle), .s_fast(cpu_fsel_x_i[7]), .a(cpu_fidx_i), .b(cpu_sidx_i), .n(nq7), .y(idx_p));
`ifdef FP_FWD_SHADOW
    // simulation only: the old two muxes
    wire [8:0] sh_ix = ix_idle ? idx_i : ix_walk ? walk_idx : ix_hold ? hold_idx_i : 9'd0;
    assign sh_ix_bad = cache_idx_f != sh_ix || idx_ta0 != sh_ix || idx_tb0 != sh_ix || idx_v0 != sh_ix ||
                       idx_ta1 != sh_ix || idx_tb1 != sh_ix || idx_v1 != sh_ix || idx_p != sh_ix;
`endif
    // (Final Project, timing, v73) the word select of the read-data mux, one register per way.
    // The read data is only used in the cycle in which dcache_data_vld_o answers a read request
    // (store, flush, writeback and invalidate responses carry no read data). The cache is back in
    // IDLE in that cycle, so the select used to be the word offset of the address at the cache
    // input (word_ofs_i) of that cycle. For a read the requester keeps that address from the cycle
    // before (MEM holds the instruction in its stage until the response, the MMU path its address
    // register), so the offset registered one cycle earlier is the same value, without the address
    // mux of MEM in front of the read-data mux. (For the other responses the address may have
    // moved on; cpu_data_o then differs from the old select, and nothing reads it.)
    // (v100) rd_ofs0 / rd_ofs1 select the bypass registers of the ways; the 16:1 mux of the block
    // RAM outputs has two copies of its own (bits [15:0], bits [31:16])
    (* dont_touch = "true" *) reg [2:0] rd_ofs0;
    (* dont_touch = "true" *) reg [2:0] rd_ofs1;
    (* dont_touch = "true" *) reg [2:0] rd_ofs_ma;
    (* dont_touch = "true" *) reg [2:0] rd_ofs_mb;
    always @(posedge clk) begin
        rd_ofs_ma <= word_ofs_i;
        rd_ofs_mb <= word_ofs_i;
        rd_ofs0 <= word_ofs_i;
        rd_ofs1 <= word_ofs_i;
    end
    way_32Bx512 way0(
        .clk(clk),
        .cpu_wr(cpu_wr[0]),
        .mem_wr(mem_wr[0]),
		.wr_vld(we_vld[0]),
		.wr_dty(we_dty[0]),
		.vld_i(p_vd),
		.dty_i(p_dd),
		.index_w(p_idx),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_f),
        .index_ta(idx_ta0),
        .index_tb(idx_tb0),
        .index_v(idx_v0),
        .index_k(walk_idx),
        .vld_k(vld_k0),
        .dty_k(dty_k0),
        .word_offset(cache_ofs_i),
        .rd_offset(rd_ofs0),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_o(cpu_data_o0),
        .raw_all_o(raw_all0), .cpu_bwe_o(cpu_bwe_o0), .cpu_bdi_o(cpu_bdi_o0),
        .mem_data_o(mem_data_o0),
        .vld_o(vld_r0),
        .dty_o(dty_r0),
        .tag_o(tag_0),
        .tag_lo_o(tag_0_lo),
        .tag_hi_o(tag_0_hi)
    );
    
    way_32Bx512 way1(
        .clk(clk),
        .cpu_wr(cpu_wr[1]),
        .mem_wr(mem_wr[1]),
		.wr_vld(we_vld[1]),
		.wr_dty(we_dty[1]),
		.vld_i(p_vd),
		.dty_i(p_dd),
		.index_w(p_idx),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_f),
        .index_ta(idx_ta1),
        .index_tb(idx_tb1),
        .index_v(idx_v1),
        .index_k(walk_idx),
        .vld_k(vld_k1),
        .dty_k(dty_k1),
        .word_offset(cache_ofs_i),
        .rd_offset(rd_ofs1),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_o(cpu_data_o1),
        .raw_all_o(raw_all1), .cpu_bwe_o(cpu_bwe_o1), .cpu_bdi_o(cpu_bdi_o1),
        .mem_data_o(mem_data_o1),
        .vld_o(vld_r1),
        .dty_o(dty_r1),
        .tag_o(tag_1),
        .tag_lo_o(tag_1_lo),
        .tag_hi_o(tag_1_hi)
    );
endmodule

// hit of one way of dcache_pro: v & (t == (s ? hi : lo)), as the carry out of x + 1 with
// x = {v, per-bit equality}: all ones exactly when the way is valid and every tag bit matches.
// One LUT per tag bit (request bit, the two halves of the stored bit, the half select) on one
// carry chain; sa / sb are the two copies of the select (set index bit 8), one per 9-bit group.
module dc_tagmatch(
    input [17:0] t,
    input [17:0] lo,
    input [17:0] hi,
    input sa,
    input sb,
    input v,
    output m
);
    wire [18:0] x;
    assign x[8:0]   = ~(t[8:0]  ^ (sa ? hi[8:0]  : lo[8:0]));
    assign x[17:9]  = ~(t[17:9] ^ (sb ? hi[17:9] : lo[17:9]));
    assign x[18]    = v;
    wire [19:0] s = {1'b0, x} + 20'd1;
    assign m = s[19];
endmodule

// set-index mux of dcache_pro (instantiated once per array group, kept apart with dont_touch):
// the request index in IDLE (fast path / MMU path address register), else the registered index
// of the other states. One LUT per bit.
module dc_ixmux5(
    input s_idle,
    input s_fast,
    input [8:0] a,
    input [8:0] b,
    input [8:0] n,
    output [8:0] y
);
    assign y = s_idle ? (s_fast ? a : b) : n;
endmodule

// 512 x 1 LUT RAM with a separate write address (valid / dirty / LRU arrays of dcache_pro)
module dc_dpram1(
    input clk,
    input we,
    input [8:0] wa,
    input d,
    input [8:0] ra,
    output q
);
    (* ram_style = "distributed" *) reg ram [0:511];
    integer i;
    initial begin
        for (i = 0; i < 512; i = i + 1) ram[i] = 1'b0;
    end
    always @(posedge clk) if (we) ram[wa] <= d;
    assign q = ram[ra];
endmodule

// word and way select of the D-cache read data: 16:1 per bit (the eight words of the line in both
// ways), written as four 4:1 muxes and three 2:1 muxes (four LUT6, the two MUXF7 and the MUXF8 of
// one slice). Bits [LO + W - 1 : LO] of the word.
module dc_wmux16 #(parameter LO = 0, parameter W = 16)(
    input [2:0] s,              // word of the line
    input w,                    // way
    input [255:0] a,            // way 0: word k in [32 k + 31 : 32 k]
    input [255:0] b,            // way 1
    output [W-1:0] y
);
    genvar i;
    generate
        for (i = 0; i < W; i = i + 1) begin : bit_g
            wire q0 = s[1] ? (s[0] ? a[32 * 3 + LO + i] : a[32 * 2 + LO + i]) : (s[0] ? a[32 * 1 + LO + i] : a[LO + i]);
            wire q1 = s[1] ? (s[0] ? a[32 * 7 + LO + i] : a[32 * 6 + LO + i]) : (s[0] ? a[32 * 5 + LO + i] : a[32 * 4 + LO + i]);
            wire q2 = s[1] ? (s[0] ? b[32 * 3 + LO + i] : b[32 * 2 + LO + i]) : (s[0] ? b[32 * 1 + LO + i] : b[LO + i]);
            wire q3 = s[1] ? (s[0] ? b[32 * 7 + LO + i] : b[32 * 6 + LO + i]) : (s[0] ? b[32 * 5 + LO + i] : b[32 * 4 + LO + i]);
            wire f0 = s[2] ? q1 : q0;
            wire f1 = s[2] ? q3 : q2;
            assign y[i] = w ? f1 : f0;
        end
    endgenerate
endmodule
