`timescale 1ns / 1ps

module CPU(
    input         clk,
(* mark_debug = "true" *)    input         rst_n,

    //---------------------------------------------------
    // I-Cache Bus (256-bit)
    //---------------------------------------------------
    input         ibus_rm_rdy,
    input         ibus_rm_success,
    input         ibus_rm_complete,
    input [255:0] ibus_rm_data,
    output        ibus_req_rm,
    output [31:0] ibus_rm_addr,

    //---------------------------------------------------
    // D-Cache Bus (256-bit)
    //---------------------------------------------------
    output [31:0]  dbus_rm_addr,
    input          dbus_rm_rdy,
    input  [255:0] dbus_rm_data,
    input          dbus_rm_success,
    input          dbus_rm_complete,
    output         dbus_rm_vld,
    
    input          dbus_wm_rdy,
    output [255:0] dbus_wm_data,
    output         dbus_wm_vld,
    input          dbus_wm_success,
    input          dbus_wm_complete,

    //---------------------------------------------------
    // MMIO AXI4-Lite Interface
    //---------------------------------------------------
    output        m_axi_lite_awvalid,
    input         m_axi_lite_awready,
    output [31:0] m_axi_lite_awaddr,
    output        m_axi_lite_wvalid,
    input         m_axi_lite_wready,
    output [31:0] m_axi_lite_wdata,
    output [ 3:0] m_axi_lite_wstrb,
    input         m_axi_lite_bvalid,
    output        m_axi_lite_bready,
    input  [ 1:0] m_axi_lite_bresp,
    output        m_axi_lite_arvalid,
    input         m_axi_lite_arready,
    output [31:0] m_axi_lite_araddr,
    input         m_axi_lite_rvalid,
    output        m_axi_lite_rready,
    input  [31:0] m_axi_lite_rdata,
    input  [ 1:0] m_axi_lite_rresp,

    //---------------------------------------------------
    // NPU Interface
    //---------------------------------------------------
    output [31:0] npu_rs1,
    output [31:0] npu_rs2,
    input  [31:0] npu_out,
    output        npu_start,
    input         npu_done,
    output [3:0]  npu_funct3,
    output [31:0] npu_funct7,

    // NPU -> D-cache coherence (Final Project): whole-cache write back + invalidate
    input         npu_flush_req,    // NPU holds this high until npu_flush_ack
    output        npu_flush_ack     // one-cycle pulse: the D-cache walk has finished
);

    wire        cpu_req_inst;
    wire        cpu_inst_rdy;
    wire [31:0] cpu_inst_pc;
    wire [31:0] cpu_inst_data;
    wire        cpu_inst_pred_taken;

    wire        cpu_redirect_valid;
    wire [31:0] cpu_redirect_pc;
    // Final Project (timing): the redirect reaches the frontend one cycle after the backend
    // resolves it (EX branch compare -> frontend queue / PC was the critical path). In that cycle
    // the queue still holds wrong-path instructions: the backend sees no instruction (inst_rdy
    // masked), so nothing from the wrong path can enter ID; one cycle more branch penalty.
    reg         redir_q;
    reg  [31:0] redir_pc_q;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin redir_q <= 1'b0; redir_pc_q <= 32'd0; end
        else begin redir_q <= cpu_redirect_valid; redir_pc_q <= cpu_redirect_pc; end
    end

    wire        cpu_invalidate;
    wire        cpu_invalid_complete;

    // Final Project (timing): 2-entry skid buffer between the instruction queue and decode. The
    // queue is popped whenever the skid has room (registered count), so the decode stall (D-cache
    // hit -> admit stall) no longer reaches the frontend queue in the same cycle. The skid is
    // emptied on a redirect (an instruction popped in that cycle is wrong-path and dropped) and
    // on an I-cache invalidate (like the queue).
    wire        be_req;                // decode takes the skid head
    reg  [1:0]  sk_n;
    reg         sk_rp, sk_wp;
    reg  [31:0] sk_pc0, sk_pc1, sk_in0, sk_in1;
    reg         sk_pt0, sk_pt1;
    wire        fe_pop = cpu_inst_rdy && !redir_q && sk_n != 2'd2;
    wire        be_take = be_req && sk_n != 2'd0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin sk_n <= 2'd0; sk_rp <= 1'b0; sk_wp <= 1'b0; end
        // (timing) emptied one cycle after the redirect (redir_q): in that cycle nothing is pushed
        // (fe_pop needs !redir_q) and decode sees no instruction (inst_rdy masked), so the
        // wrong-path entries pushed in the redirect cycle itself are dropped before anyone reads them
        else if (redir_q || cpu_invalidate) begin sk_n <= 2'd0; sk_rp <= 1'b0; sk_wp <= 1'b0; end
        else begin
            if (fe_pop) sk_wp <= ~sk_wp;
            if (be_take) sk_rp <= ~sk_rp;
            sk_n <= sk_n + (fe_pop ? 2'd1 : 2'd0) - (be_take ? 2'd1 : 2'd0);
        end
    end
    always @(posedge clk) begin
        if (fe_pop && !sk_wp) begin sk_pc0 <= cpu_inst_pc; sk_in0 <= cpu_inst_data; sk_pt0 <= cpu_inst_pred_taken; end
        if (fe_pop &&  sk_wp) begin sk_pc1 <= cpu_inst_pc; sk_in1 <= cpu_inst_data; sk_pt1 <= cpu_inst_pred_taken; end
    end
    wire        cpu_ifetch_hold;       // fence.i: I-cache refills wait for the D-cache writeback walk
    wire        fe_req_rm;

    wire        cpu_resolve_valid;
    wire        cpu_resolve_is_branch;
    wire        cpu_resolve_is_jump;
    wire        cpu_resolve_taken;
    wire [2:0]  cpu_resolve_cmp;       // (v92) raw compares and the decision per compare value, for the BTB
    wire [7:0]  cpu_resolve_taken_d;
    wire [31:0] cpu_resolve_pc;
    wire [31:0] cpu_resolve_target;

    Frontend_top u_Frontend (
        .clk              (clk),
        .rst_n            (rst_n),

        .redirect_valid_i (redir_q),
        .redirect_pc_i    (redir_pc_q),
        .resolve_valid_i  (cpu_resolve_valid),
        .resolve_is_branch_i(cpu_resolve_is_branch),
        .resolve_is_jump_i(cpu_resolve_is_jump),
        .resolve_taken_i  (cpu_resolve_taken),
        .resolve_cmp_i    (cpu_resolve_cmp),
        .resolve_taken_d_i(cpu_resolve_taken_d),
        .resolve_pc_i     (cpu_resolve_pc),
        .resolve_target_i (cpu_resolve_target),
        .invalidate_i     (cpu_invalidate),
        .invalid_complete (cpu_invalid_complete),
        
        .req_inst_i       (fe_pop),
        .inst_rdy_o       (cpu_inst_rdy),
        .inst_pc_o        (cpu_inst_pc),
        .inst_o           (cpu_inst_data),
        .inst_pred_taken_o(cpu_inst_pred_taken),

        .rm_rdy           (ibus_rm_rdy & ~cpu_ifetch_hold),
        .rm_success       (ibus_rm_success),
        .rm_complete      (ibus_rm_complete),
        .rm_data          (ibus_rm_data),
        .req_rm           (fe_req_rm),
        .rm_addr          (ibus_rm_addr)
    );

    Backend_top u_Backend (
        .clk              (clk),
        .rst_n            (rst_n),

        .inst_rdy_i       (sk_n != 2'd0 && !redir_q),
        .inst_pc_i        (sk_rp ? sk_pc1 : sk_pc0),
        .inst_i           (sk_rp ? sk_in1 : sk_in0),
        .inst_pred_taken_i(sk_rp ? sk_pt1 : sk_pt0),
        .req_inst_o       (be_req),
        
        .redirect_valid_o (cpu_redirect_valid),
        .redirect_pc_o    (cpu_redirect_pc),
        .invalidate_o     (cpu_invalidate),
        .invalid_complete_i(cpu_invalid_complete),
        .ifetch_hold_o    (cpu_ifetch_hold),
        .resolve_valid_o  (cpu_resolve_valid),
        .resolve_is_branch_o(cpu_resolve_is_branch),
        .resolve_is_jump_o(cpu_resolve_is_jump),
        .resolve_taken_o  (cpu_resolve_taken),
        .resolve_cmp_o    (cpu_resolve_cmp),
        .resolve_taken_d_o(cpu_resolve_taken_d),
        .resolve_pc_o     (cpu_resolve_pc),
        .resolve_target_o (cpu_resolve_target),

        .dbus_rm_addr       (dbus_rm_addr),
        .dbus_rm_rdy        (dbus_rm_rdy),
        .dbus_rm_data       (dbus_rm_data),
        .dbus_rm_success    (dbus_rm_success),
        .dbus_rm_complete   (dbus_rm_complete),
        .dbus_rm_vld        (dbus_rm_vld),
        
        .dbus_wm_rdy        (dbus_wm_rdy),
        .dbus_wm_data       (dbus_wm_data),
        .dbus_wm_vld        (dbus_wm_vld),
        .dbus_wm_success    (dbus_wm_success),
        .dbus_wm_complete   (dbus_wm_complete),
        
        .m_axi_lite_awvalid (m_axi_lite_awvalid),
        .m_axi_lite_awready (m_axi_lite_awready),
        .m_axi_lite_awaddr  (m_axi_lite_awaddr),
        .m_axi_lite_wvalid  (m_axi_lite_wvalid),
        .m_axi_lite_wready  (m_axi_lite_wready),
        .m_axi_lite_wdata   (m_axi_lite_wdata),
        .m_axi_lite_wstrb   (m_axi_lite_wstrb),
        .m_axi_lite_bvalid  (m_axi_lite_bvalid),
        .m_axi_lite_bready  (m_axi_lite_bready),
        .m_axi_lite_bresp   (m_axi_lite_bresp),
        .m_axi_lite_arvalid (m_axi_lite_arvalid),
        .m_axi_lite_arready (m_axi_lite_arready),
        .m_axi_lite_araddr  (m_axi_lite_araddr),
        .m_axi_lite_rvalid  (m_axi_lite_rvalid),
        .m_axi_lite_rready  (m_axi_lite_rready),
        .m_axi_lite_rdata   (m_axi_lite_rdata),
        .m_axi_lite_rresp   (m_axi_lite_rresp),

        .rs1_o            (npu_rs1),
        .rs2_o            (npu_rs2),
        .NPU_out          (npu_out),
        .NPU_start        (npu_start),
        .NPU_done         (npu_done),
        .funct3_o         (npu_funct3),
        .funct7_o         (npu_funct7),
        .npu_flush_req_i  (npu_flush_req),
        .npu_flush_ack_o  (npu_flush_ack)
    );

    assign ibus_req_rm = fe_req_rm & ~cpu_ifetch_hold;

endmodule
