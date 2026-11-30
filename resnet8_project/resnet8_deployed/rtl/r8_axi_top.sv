`timescale 1ns/1ps
// R8 accelerator AXI shell (interface version 1, see docs/INTERFACE.md):
// AXI4-Lite registers, AXI4-Stream loader (S_AXIS, one 32-byte record per
// beat), AXI4-Stream activation dump (M_AXIS) and a level interrupt.
module r8_axi_top import r8_pkg::*; (
  input  logic         aclk,
  input  logic         aresetn,
  // AXI4-Lite
  input  logic [7:0]   s_axi_awaddr,
  input  logic [2:0]   s_axi_awprot,
  input  logic         s_axi_awvalid,
  output logic         s_axi_awready,
  input  logic [31:0]  s_axi_wdata,
  input  logic [3:0]   s_axi_wstrb,
  input  logic         s_axi_wvalid,
  output logic         s_axi_wready,
  output logic [1:0]   s_axi_bresp,
  output logic         s_axi_bvalid,
  input  logic         s_axi_bready,
  input  logic [7:0]   s_axi_araddr,
  input  logic [2:0]   s_axi_arprot,
  input  logic         s_axi_arvalid,
  output logic         s_axi_arready,
  output logic [31:0]  s_axi_rdata,
  output logic [1:0]   s_axi_rresp,
  output logic         s_axi_rvalid,
  input  logic         s_axi_rready,
  // loader stream
  input  logic [255:0] s_axis_tdata,
  input  logic [31:0]  s_axis_tkeep,
  input  logic         s_axis_tlast,
  input  logic         s_axis_tvalid,
  output logic         s_axis_tready,
  // dump stream
  output logic [255:0] m_axis_tdata,
  output logic [31:0]  m_axis_tkeep,
  output logic         m_axis_tlast,
  output logic         m_axis_tvalid,
  input  logic         m_axis_tready,
  output logic         irq
);
  localparam logic [7:0] R_ID = 8'h00, R_CONFIG = 8'h04, R_CONTROL = 8'h08, R_STATUS = 8'h0C,
    R_ERROR = 8'h10, R_IRQ_EN = 8'h14, R_IRQ_ST = 8'h18, R_LOAD_KIND = 8'h20, R_LOAD_ADDR = 8'h24,
    R_LOAD_COUNT = 8'h28, R_LOAD_BEATS = 8'h2C, R_DUMP_ADDR = 8'h30, R_DUMP_COUNT = 8'h34,
    R_DUMP_BEATS = 8'h38, R_MMIO_DATA = 8'h3C, R_RUN_PC = 8'h40, R_RUN_MAX = 8'h44,
    R_WATCHDOG = 8'h48, R_RUN_CYCLES = 8'h50, R_FEED = 8'h54, R_PASSES = 8'h58, R_PPU = 8'h5C,
    R_RUNS = 8'h60, R_PEEK_ADDR = 8'h64, R_SCRATCH = 8'h68, R_RESULT0 = 8'h80, R_RESULT6 = 8'h98;
  localparam int C_START = 0, C_LOAD = 1, C_DUMP = 2, C_RESET = 3, C_PEEK = 5;

  logic rst_hard, soft_q, rst;
  assign rst_hard = !aresetn;
  assign rst = rst_hard || soft_q;     // soft reset: registers/parameters kept

  // ----------------------------------------------------------- core
  logic              core_start, core_idle, core_fault, core_done, core_res_pulse;
  logic [7:0]        core_err;
  logic [4:0]        core_pc;
  logic [WORD_W-1:0] core_result, xr_data;
  logic [31:0]       c_cycles, c_feed, c_pass, c_ppu;
  logic              ld_we;
  logic [1:0]        ld_kind;
  logic [WMEM_AW-1:0] ld_ptr;
  logic [255:0]      ld_data;
  logic              xr_en;
  logic [ACT_AW-1:0] xr_addr;
  logic [4:0]        run_pc;
  logic [5:0]        run_max;
  logic [31:0]       watchdog;

  r8_core u_core (
    .clk(aclk), .rst, .start(core_start), .start_pc(run_pc), .max_instr(run_max), .watchdog,
    .idle(core_idle), .faulted(core_fault), .done_pulse(core_done), .err_bits(core_err), .pc(core_pc),
    .result(core_result), .result_pulse(core_res_pulse),
    .cnt_run_cycles(c_cycles), .cnt_feed(c_feed), .cnt_pass(c_pass), .cnt_ppu(c_ppu),
    .ld_we, .ld_kind, .ld_addr(ld_ptr), .ld_data, .xr_en, .xr_addr, .xr_data);

  // ---------------------------------------------------- registers
  logic [1:0]        load_kind;
  logic [WMEM_AW-1:0] load_addr;
  logic [14:0]       load_count;
  logic [ACT_AW-1:0] dump_addr, peek_addr;
  logic [12:0]       dump_count;
  logic [3:0]        irq_en, irq_st;
  logic [31:0]       scratch, runs, load_beats, dump_beats;
  logic [7:0]        stream_err;
  logic              run_busy, run_done, load_done, dump_done, peek_done;
  logic [WORD_W-1:0] result_q;

  // loader state
  logic              ld_armed, ld_drain;
  logic [14:0]       ld_left;
  logic [255:0]      mm_beat;
  logic [2:0]        mm_word;
  // dump state
  logic              dp_armed;
  logic [12:0]       dp_issued, dp_sent;
  logic [ACT_AW-1:0] dp_ptr;
  logic [1:0]        dp_rv;          // read pipeline valid (MEM_LAT = 2)
  logic [1:0]        dp_rl;          // read pipeline last
  logic [WORD_W:0]   fifo [4];       // {last, word}
  logic [1:0]        f_rd, f_wr;
  logic [2:0]        f_cnt;
  logic              f_push, f_pop;
  logic [2:0]        f_inflight;
  // peek
  logic [1:0]        pk_v;

  logic [31:0]       status, errors;
  assign errors = {16'b0, stream_err, core_err};
  assign status = {11'b0, core_pc, 7'b0, peek_done, |errors, dump_done, load_done, run_done,
                   dp_armed, ld_armed, run_busy,
                   core_idle && !ld_armed && !dp_armed && !run_busy};
  assign irq = |(irq_st & irq_en);

  // ------------------------------------------------------ AXI-Lite
  logic        aw_have, w_have;
  logic [7:0]  aw_q;
  logic [31:0] w_q;
  logic [3:0]  ws_q;
  logic        do_write;
  logic [31:0] wval;
  logic        can_cmd;
  logic [5:0]  cmd_bits;

  assign s_axi_awready = !aw_have && !s_axi_bvalid;
  assign s_axi_wready  = !w_have && !s_axi_bvalid;
  assign s_axi_arready = !s_axi_rvalid;
  assign do_write = aw_have && w_have && !s_axi_bvalid;
  always_comb begin
    wval = '0;
    for (int b = 0; b < 4; b++) if (ws_q[b]) wval[b*8 +: 8] = w_q[b*8 +: 8];
  end
  assign cmd_bits = {wval[C_PEEK], 1'b0, wval[C_RESET], wval[C_DUMP], wval[C_LOAD], wval[C_START]};
  assign can_cmd = core_idle && !run_busy && !ld_armed && !dp_armed && pk_v == 0;
  // A CONTROL write carries exactly one command; SOFT_RESET is always accepted.
  logic cmd_ok;
  assign cmd_ok = do_write && aw_q == R_CONTROL && cmd_bits != 0 && (cmd_bits & (cmd_bits - 1)) == 0 &&
                  (wval[C_RESET] || can_cmd) &&
                  !(wval[C_LOAD] && (load_count == 0 ||
                    16'(load_addr) + 16'(load_count) > 16'(kind_depth(load_kind)))) &&
                  !(wval[C_DUMP] && (dump_count == 0 || 14'(dump_addr) + 14'(dump_count) > 14'(ACT_DEPTH)));

  function automatic logic [31:0] read_reg(input logic [7:0] a);
    logic [31:0] v;
    v = '0;
    case (a)
      R_ID:         v = IFACE_ID;
      R_CONFIG:     v = {8'(PROG_DEPTH), 8'(NBUF), 8'(COLS), 8'(ROWS)};
      R_STATUS:     v = status;
      R_ERROR:      v = errors;
      R_IRQ_EN:     v = {28'b0, irq_en};
      R_IRQ_ST:     v = {28'b0, irq_st};
      R_LOAD_KIND:  v = {30'b0, load_kind};
      R_LOAD_ADDR:  v = 32'(load_addr);
      R_LOAD_COUNT: v = 32'(load_count);
      R_LOAD_BEATS: v = load_beats;
      R_DUMP_ADDR:  v = 32'(dump_addr);
      R_DUMP_COUNT: v = 32'(dump_count);
      R_DUMP_BEATS: v = dump_beats;
      R_RUN_PC:     v = 32'(run_pc);
      R_RUN_MAX:    v = 32'(run_max);
      R_WATCHDOG:   v = watchdog;
      R_RUN_CYCLES: v = c_cycles;
      R_FEED:       v = c_feed;
      R_PASSES:     v = c_pass;
      R_PPU:        v = c_ppu;
      R_RUNS:       v = runs;
      R_PEEK_ADDR:  v = 32'(peek_addr);
      R_SCRATCH:    v = scratch;
      default: begin
        if (a >= R_RESULT0 && a <= R_RESULT6 && a[1:0] == 2'b00) begin
          for (int i = 0; i < 7; i++)
            if (a == R_RESULT0 + 8'(4*i)) v = (i == 6) ? {16'b0, result_q[207:192]} : result_q[i*32 +: 32];
        end
      end
    endcase
    return v;
  endfunction

  function automatic logic readable(input logic [7:0] a);
    case (a)
      R_ID, R_CONFIG, R_STATUS, R_ERROR, R_IRQ_EN, R_IRQ_ST, R_LOAD_KIND, R_LOAD_ADDR,
      R_LOAD_COUNT, R_LOAD_BEATS, R_DUMP_ADDR, R_DUMP_COUNT, R_DUMP_BEATS, R_RUN_PC, R_RUN_MAX,
      R_WATCHDOG, R_RUN_CYCLES, R_FEED, R_PASSES, R_PPU, R_RUNS, R_PEEK_ADDR, R_SCRATCH: return 1'b1;
      default: return a >= R_RESULT0 && a <= R_RESULT6 && a[1:0] == 2'b00;
    endcase
  endfunction

  function automatic logic [WMEM_AW:0] kind_depth(input logic [1:0] k);
    case (k)
      K_PROG:   return (WMEM_AW+1)'(PROG_DEPTH);
      K_WEIGHT: return (WMEM_AW+1)'(WMEM_DEPTH);
      K_PARAM:  return (WMEM_AW+1)'(PMEM_DEPTH);
      default:  return (WMEM_AW+1)'(ACT_DEPTH);
    endcase
  endfunction

  // ------------------------------------------------- beat sources
  logic         ax_beat, mm_beat_v, beat_v, beat_last_ok, beat_keep_ok, beat_last;
  logic [255:0] beat_data;
  assign s_axis_tready = 1'b1;
  assign ax_beat = s_axis_tvalid;
  assign beat_v = ax_beat || mm_beat_v;
  assign beat_data = ax_beat ? s_axis_tdata : mm_beat;
  assign beat_last = ax_beat ? s_axis_tlast : (ld_left == 15'd1);
  assign beat_keep_ok = ax_beat ? (s_axis_tkeep == '1) : 1'b1;
  assign beat_last_ok = beat_last == (ld_left == 15'd1);

  assign ld_we   = beat_v && ld_armed && !ld_drain && beat_keep_ok && beat_last_ok;
  assign ld_kind = load_kind;
  assign ld_data = beat_data;

  // ------------------------------------------------------- dump
  assign f_push = dp_rv[1];
  assign f_pop  = m_axis_tvalid && m_axis_tready;
  assign m_axis_tvalid = f_cnt != 0;
  assign m_axis_tdata  = {{(256-WORD_W){1'b0}}, fifo[f_rd][WORD_W-1:0]};
  assign m_axis_tkeep  = '1;
  assign m_axis_tlast  = fifo[f_rd][WORD_W];
  assign f_inflight = 3'(dp_rv[0]) + 3'(dp_rv[1]);
  assign xr_en   = 1'b1;
  assign xr_addr = dp_armed ? dp_ptr : peek_addr;

  always_ff @(posedge aclk) begin
    if (rst_hard) begin
      aw_have <= 0; w_have <= 0; aw_q <= 0; w_q <= 0; ws_q <= 0;
      s_axi_bvalid <= 0; s_axi_bresp <= 0; s_axi_rvalid <= 0; s_axi_rresp <= 0; s_axi_rdata <= 0;
      load_kind <= 0; load_addr <= 0; load_count <= 0; dump_addr <= 0; dump_count <= 0;
      peek_addr <= 0; run_pc <= 0; run_max <= 0; watchdog <= 32'd100_000_000; irq_en <= 0;
      scratch <= 0;
    end else begin
      if (s_axi_awvalid && s_axi_awready) begin aw_q <= s_axi_awaddr; aw_have <= 1; end
      if (s_axi_wvalid && s_axi_wready) begin w_q <= s_axi_wdata; ws_q <= s_axi_wstrb; w_have <= 1; end
      if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 0;
      if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 0;
      if (s_axi_arvalid && s_axi_arready) begin
        s_axi_rvalid <= 1;
        s_axi_rdata <= read_reg(s_axi_araddr);
        s_axi_rresp <= readable(s_axi_araddr) ? 2'b00 : 2'b10;
      end
      if (do_write) begin
        aw_have <= 0; w_have <= 0; s_axi_bvalid <= 1; s_axi_bresp <= 2'b00;
        case (aw_q)
          R_CONTROL:    if (!cmd_ok) s_axi_bresp <= 2'b10;
          R_IRQ_EN:     irq_en <= wval[3:0];
          R_IRQ_ST:     ;
          R_LOAD_KIND:  if (can_cmd) load_kind <= wval[1:0]; else s_axi_bresp <= 2'b10;
          R_LOAD_ADDR:  if (can_cmd) load_addr <= wval[WMEM_AW-1:0]; else s_axi_bresp <= 2'b10;
          R_LOAD_COUNT: if (can_cmd) load_count <= wval[14:0]; else s_axi_bresp <= 2'b10;
          R_DUMP_ADDR:  if (can_cmd) dump_addr <= wval[ACT_AW-1:0]; else s_axi_bresp <= 2'b10;
          R_DUMP_COUNT: if (can_cmd) dump_count <= wval[12:0]; else s_axi_bresp <= 2'b10;
          R_MMIO_DATA:  if (!ld_armed || ld_drain) s_axi_bresp <= 2'b10;
          R_RUN_PC:     if (can_cmd) run_pc <= wval[4:0]; else s_axi_bresp <= 2'b10;
          R_RUN_MAX:    if (can_cmd) run_max <= wval[5:0]; else s_axi_bresp <= 2'b10;
          R_WATCHDOG:   if (can_cmd) watchdog <= wval; else s_axi_bresp <= 2'b10;
          R_PEEK_ADDR:  if (can_cmd) peek_addr <= wval[ACT_AW-1:0]; else s_axi_bresp <= 2'b10;
          R_SCRATCH:    scratch <= wval;
          default:      s_axi_bresp <= 2'b10;
        endcase
      end
    end
  end

  assign core_start = cmd_ok && wval[C_START];

  always_ff @(posedge aclk) begin
    if (rst_hard || soft_q) begin
      run_busy <= 0; run_done <= 0; load_done <= 0; dump_done <= 0; peek_done <= 0;
      ld_armed <= 0; ld_drain <= 0; ld_left <= 0; ld_ptr <= 0; mm_word <= 0; mm_beat_v <= 0;
      dp_armed <= 0; dp_issued <= 0; dp_sent <= 0; dp_rv <= 0; dp_rl <= 0;
      f_rd <= 0; f_wr <= 0; f_cnt <= 0; pk_v <= 0; stream_err <= 0; irq_st <= 0;
      load_beats <= 0; dump_beats <= 0;
      if (rst_hard) begin runs <= 0; result_q <= '0; end
      soft_q <= 0;
    end else begin
      logic [3:0] irq_set;
      irq_set = '0;
      soft_q <= cmd_ok && wval[C_RESET];
      mm_beat_v <= 1'b0;
      // run
      if (core_start) begin run_busy <= 1; run_done <= 0; end
      if (core_done) begin run_busy <= 0; run_done <= 1; runs <= runs + 1; irq_set[0] = 1'b1; end
      if (core_res_pulse) result_q <= core_result;
      if (core_fault && run_busy) begin run_busy <= 0; irq_set[3] = 1'b1; end
      // load arm
      if (cmd_ok && wval[C_LOAD]) begin
        ld_armed <= 1; ld_drain <= 0; ld_left <= load_count; ld_ptr <= load_addr;
        load_done <= 0; load_beats <= 0; mm_word <= 0;
      end
      // MMIO beat assembly
      if (do_write && aw_q == R_MMIO_DATA && ld_armed && !ld_drain) begin
        mm_beat[mm_word*32 +: 32] <= wval;
        mm_word <= mm_word + 1;
        if (mm_word == 3'd7) mm_beat_v <= 1'b1;
      end
      // beats
      if (beat_v) begin
        if (!ld_armed) begin
          if (ax_beat) begin stream_err[E_STRAY-8] <= 1; irq_set[3] = 1'b1; end
        end else if (ld_drain) begin
          if (beat_last) begin ld_drain <= 0; ld_armed <= 0; end
        end else if (!beat_keep_ok || !beat_last_ok) begin
          if (!beat_keep_ok) stream_err[E_KEEP-8] <= 1;
          if (!beat_last_ok) stream_err[E_LAST-8] <= 1;
          irq_set[3] = 1'b1;
          if (beat_last) ld_armed <= 0; else ld_drain <= 1;
        end else begin
          ld_ptr <= ld_ptr + 1; ld_left <= ld_left - 1; load_beats <= load_beats + 1;
          if (ld_left == 15'd1) begin ld_armed <= 0; load_done <= 1; irq_set[1] = 1'b1; end
        end
      end
      // dump
      if (cmd_ok && wval[C_DUMP]) begin
        dp_armed <= 1; dp_ptr <= dump_addr; dp_issued <= 0; dp_sent <= 0; dump_done <= 0; dump_beats <= 0;
      end
      dp_rv <= {dp_rv[0], 1'b0};
      dp_rl <= {dp_rl[0], 1'b0};
      if (dp_armed && dp_issued != dump_count && (f_cnt + f_inflight) < 3'd4) begin
        dp_rv[0] <= 1'b1; dp_rl[0] <= dp_issued + 1 == dump_count;
        dp_issued <= dp_issued + 1; dp_ptr <= dp_ptr + 1;
      end
      if (f_push) begin fifo[f_wr] <= {dp_rl[1], xr_data}; f_wr <= f_wr + 1; end
      if (f_pop) begin
        f_rd <= f_rd + 1; dp_sent <= dp_sent + 1; dump_beats <= dump_beats + 1;
        if (m_axis_tlast) begin dp_armed <= 0; dump_done <= 1; irq_set[2] = 1'b1; end
      end
      f_cnt <= f_cnt + 3'(f_push) - 3'(f_pop);
      // peek
      pk_v <= {pk_v[0], cmd_ok && wval[C_PEEK]};
      if (cmd_ok && wval[C_PEEK]) peek_done <= 0;
      if (pk_v[1]) begin result_q <= xr_data; peek_done <= 1; end
      // interrupt status: write-one-to-clear; same-cycle events win
      irq_st <= ((do_write && aw_q == R_IRQ_ST) ? (irq_st & ~wval[3:0]) : irq_st) | irq_set;
    end
  end
endmodule
