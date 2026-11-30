`timescale 1ns/1ps
// Full-network R8 engine: program sequencer, 27x26 weight-stationary MXU
// (unchanged ws_mxu), tiled weight/parameter/activation memories, per-column
// INT32 cross-K accumulators and a 26-lane requantizer.
//
// Instruction semantics are defined by model/r8hw.py (HwModel):
//   CONV: for ocg { for ky,kx { for icg { one MXU pass over all Ho*Wo output
//         positions, acc[pos][c] (+)= x_word . tile } }  requant acc -> dst }
//   ADD : acc[a] = rq(A[a], m0, s0) ; dst[a] = relu_sat(rq(B[a], m1, s1) + acc[a])
//   POOL: dst[g] = sat(rq(sum_p src[p*G+g], m0, s0))
//   END : latch act[result_addr] as the result word
// All on-chip memory reads have MEM_LAT = 2 cycles.
module r8_core import r8_pkg::*; (
  input  logic                   clk,
  input  logic                   rst,
  // run control
  input  logic                   start,
  input  logic [4:0]             start_pc,
  input  logic [5:0]             max_instr,
  input  logic [31:0]            watchdog,
  output logic                   idle,
  output logic                   faulted,
  output logic                   done_pulse,
  output logic [7:0]             err_bits,
  output logic [4:0]             pc,
  output logic [WORD_W-1:0]      result,
  output logic                   result_pulse,
  output logic [31:0]            cnt_run_cycles,
  output logic [31:0]            cnt_feed,
  output logic [31:0]            cnt_pass,
  output logic [31:0]            cnt_ppu,
  // parameter / activation loads (accepted only while idle)
  input  logic                   ld_we,
  input  logic [1:0]             ld_kind,
  input  logic [WMEM_AW-1:0]     ld_addr,
  input  logic [255:0]           ld_data,
  // external activation read (only while idle), data MEM_LAT cycles later
  input  logic                   xr_en,
  input  logic [ACT_AW-1:0]      xr_addr,
  output logic [WORD_W-1:0]      xr_data
);
  typedef enum logic [4:0] {
    S_IDLE, S_FETCH, S_DECODE, S_CHECK, S_END_RD, S_END_WAIT,
    S_C_MXU, S_C_PLOAD, S_C_REQ, S_C_DRAIN,
    S_A1, S_A1_DRAIN, S_A2, S_A2_DRAIN, S_POOL, S_POOL_DRAIN,
    S_NEXT, S_FAULT
  } state_t;
  state_t state;

  // ---------------------------------------------------------------- program
  logic [255:0] prog_mem [PROG_DEPTH];
  logic [255:0] instr;
  always_ff @(posedge clk) begin
    if (ld_we && ld_kind == K_PROG && state == S_IDLE) prog_mem[ld_addr[4:0]] <= ld_data;
  end

  // decoded fields (instr is a register loaded in S_FETCH)
  logic [3:0]  f_op;
  logic        f_relu, f_k3, f_s2, f_pt, f_pl;
  logic [1:0]  f_src, f_src2, f_dst;
  logic [7:0]  f_magic, f_h, f_w, f_ho, f_wo, f_gin, f_gout;
  logic [15:0] f_wbase, f_pbase;
  logic [30:0] f_m0, f_m1;
  logic [5:0]  f_s0, f_s1;
  logic [ACT_AW-1:0] f_raddr;
  assign f_op    = instr[3:0];
  assign f_relu  = instr[4];
  assign f_k3    = instr[5];
  assign f_s2    = instr[6];
  assign f_pt    = instr[7];
  assign f_pl    = instr[8];
  assign f_src   = instr[17:16];
  assign f_src2  = instr[19:18];
  assign f_dst   = instr[21:20];
  assign f_magic = instr[31:24];
  assign f_h     = instr[39:32];
  assign f_w     = instr[47:40];
  assign f_ho    = instr[55:48];
  assign f_wo    = instr[63:56];
  assign f_gin   = instr[71:64];
  assign f_gout  = instr[79:72];
  assign f_wbase = instr[111:96];
  assign f_pbase = instr[127:112];
  assign f_m0    = instr[158:128];
  assign f_s0    = instr[165:160];
  assign f_s1    = instr[173:168];
  assign f_m1    = instr[222:192];
  assign f_raddr = instr[224+ACT_AW-1:224];

  // derived sizes (registered in S_DECODE)
  logic [15:0] n_out;        // Ho*Wo
  logic [15:0] n_in;         // H*W*Gin
  logic [15:0] n_dst;        // Ho*Wo*Gout
  logic [15:0] n_hw;         // H*W
  logic [7:0]  passes;       // taps*Gin per output-channel group
  logic [ACT_AW-1:0] src_base, src2_base, dst_base;
  assign src_base  = {f_src,  10'd0};
  assign src2_base = {f_src2, 10'd0};
  assign dst_base  = {f_dst,  10'd0};

  // ------------------------------------------------------------- memories
  logic                 w_re;
  logic [WMEM_AW-1:0]   w_raddr;
  logic [WORD_W-1:0]    w_rdata;
  r8_sdp_ram #(.W(WORD_W), .D(WMEM_DEPTH), .LAT(MEM_LAT), .STYLE("ultra")) u_wmem (
    .clk, .we(ld_we && ld_kind == K_WEIGHT && state == S_IDLE), .waddr(ld_addr),
    .wdata(ld_data[WORD_W-1:0]), .re(1'b1), .raddr(w_raddr), .rdata(w_rdata));

  logic [PMEM_AW-1:0]   p_raddr;
  logic [71:0]          p_rdata;
  r8_sdp_ram #(.W(72), .D(PMEM_DEPTH), .LAT(MEM_LAT), .STYLE("block")) u_pmem (
    .clk, .we(ld_we && ld_kind == K_PARAM && state == S_IDLE), .waddr(ld_addr[PMEM_AW-1:0]),
    .wdata(ld_data[71:0]), .re(1'b1), .raddr(p_raddr), .rdata(p_rdata));

  logic                 a_we;
  logic [ACT_AW-1:0]    a_waddr, a_raddr;
  logic [WORD_W-1:0]    a_wdata, a_rdata;
  r8_sdp_ram #(.W(WORD_W), .D(ACT_DEPTH), .LAT(MEM_LAT), .STYLE("ultra")) u_amem (
    .clk, .we(a_we), .waddr(a_waddr), .wdata(a_wdata), .re(1'b1), .raddr(a_raddr), .rdata(a_rdata));
  assign xr_data = a_rdata;

  logic                 acc_we    [COLS];
  logic [ACC_AW-1:0]    acc_waddr [COLS];
  logic [31:0]          acc_wdata [COLS];
  logic [ACC_AW-1:0]    acc_raddr [COLS];
  logic [31:0]          acc_rdata [COLS];
  for (genvar c = 0; c < COLS; c++) begin : g_acc
    r8_sdp_ram #(.W(32), .D(BUF_WORDS), .LAT(MEM_LAT), .STYLE("block")) u_acc (
      .clk, .we(acc_we[c]), .waddr(acc_waddr[c]), .wdata(acc_wdata[c]),
      .re(1'b1), .raddr(acc_raddr[c]), .rdata(acc_rdata[c]));
  end

  // ------------------------------------------------------------------ MXU
  logic signed [7:0]  mxu_pixel [ROWS];
  logic               mxu_valid, mxu_first, mxu_wen;
  logic signed [7:0]  mxu_wrow  [COLS];
  logic signed [31:0] mxu_out   [COLS];
  logic               mxu_out_v [COLS];
  ws_mxu #(.ROWS(ROWS), .COLS(COLS)) u_mxu (
    .clk, .rst, .pixel_in(mxu_pixel), .pixel_valid_in(mxu_valid), .new_pass_start_in(mxu_first),
    .weight_load_enable(mxu_wen), .weight_load_in(mxu_wrow),
    .partial_sum_out(mxu_out), .partial_sum_valid_out(mxu_out_v));

  // ------------------------------------------------------ pass scheduling
  // Weight loader (WL) and feeder (FD) overlap: tile p+1 shifts into w_next
  // once pass p has issued FEED_GUARD vectors; pass p+1 starts SETTLE+1
  // cycles after the last row of tile p+1 issues and after pass p ends.
  logic        wl_busy, fd_busy;
  logic [4:0]  wl_row;
  logic [7:0]  wl_count, fd_count;
  logic [2:0]  wl_since;
  logic [5:0]  fd_age;
  logic [WMEM_AW-1:0] wptr;
  logic [15:0] fd_pos;
  logic [7:0]  fd_oy, fd_ox;
  logic [1:0]  fd_ky, fd_kx;
  logic [7:0]  fd_ig;
  logic        wl_go, fd_go, mxu_phase;
  assign mxu_phase = state == S_C_MXU;
  assign wl_go = mxu_phase && !wl_busy && wl_count < passes && wl_count == fd_count &&
                 (fd_count == 0 || fd_age >= 6'(FEED_GUARD));
  assign fd_go = mxu_phase && !fd_busy && !wl_busy && fd_count + 8'd1 == wl_count &&
                 wl_since >= 3'(SETTLE);

  // feed pipeline: F1 window coordinates, F2 linear position, F3 address
  logic        f1_v, f1_first, f2_v, f2_first, f2_inb, f3_v, f3_first, f3_inb;
  logic signed [9:0] f1_iy, f1_ix;
  logic [7:0]  f1_ig, f2_ig;
  logic [15:0] f2_lin;
  logic [ACT_AW-1:0] f3_addr;
  logic        f4_v, f4_first, f4_inb, f5_v, f5_first, f5_inb;
  // weight pipeline: W1..W3 address delay, then RAM
  logic        w1_v, w2_v, w3_v, w4_v, w5_v;
  logic [WMEM_AW-1:0] w1_a, w2_a, w3_a;

  assign w_raddr   = w3_a;
  assign mxu_wen   = w5_v;
  assign mxu_valid = f5_v;
  assign mxu_first = f5_v && f5_first;
  for (genvar c = 0; c < COLS; c++) begin : g_wrow
    assign mxu_wrow[c] = $signed(w_rdata[c*8 +: 8]);
  end
  for (genvar r = 0; r < ROWS; r++) begin : g_pix
    if (r < LANES) begin : g_lane
      assign mxu_pixel[r] = (f5_v && f5_inb) ? $signed(a_rdata[r*8 +: 8]) : 8'sd0;
    end else begin : g_zero
      assign mxu_pixel[r] = 8'sd0;
    end
  end

  // ------------------------------------------------------------- capture
  logic [15:0] cap_cnt  [COLS];
  logic [7:0]  cap_pass [COLS];
  logic        cap_v1 [COLS], cap_v2 [COLS], cap_f1 [COLS], cap_f2 [COLS];
  logic [ACC_AW-1:0] cap_a1 [COLS], cap_a2 [COLS];
  logic signed [31:0] cap_r1 [COLS], cap_r2 [COLS];
  logic        cap_all, cap_over;
  always_comb begin
    cap_all = 1'b1;
    cap_over = 1'b0;
    for (int c = 0; c < COLS; c++) begin
      if (cap_pass[c] != passes) cap_all = 1'b0;
      if (mxu_out_v[c] && (!mxu_phase || cap_pass[c] >= passes)) cap_over = 1'b1;
    end
  end

  // ------------------------------------------------------------ PPU feed
  logic [15:0] sq_idx, sq_n;          // stream source index / count
  logic [7:0]  sq_g;                  // pool group
  logic [15:0] sq_p;                  // pool position
  logic        sq_busy;
  logic [ACT_AW-1:0] sq_raddr, sq_waddr;
  logic        s1_v, s2_v, s1_last, s2_last, s1_first, s2_first;
  logic [ACT_AW-1:0] s1_wa, s2_wa;
  logic [7:0]  ocg;
  logic [PMEM_AW-1:0] pptr;
  logic [5:0]  pl_issue, pl_recv;
  logic        pl_v1, pl_v2;
  logic [4:0]  pl_i1, pl_i2;
  logic signed [31:0] lane_bias [LANES];
  logic [30:0] lane_mult [LANES];
  logic [5:0]  lane_shift [LANES];
  logic signed [31:0] pool_sum [LANES];
  logic [4:0]  drain;

  logic               ppu_v, ppu_wide, ppu_relu;
  logic [ACT_AW-1:0]  ppu_wa;
  logic signed [31:0] ppu_x [LANES], ppu_add [LANES];
  logic [30:0]        ppu_m [LANES];
  logic [5:0]         ppu_s [LANES];
  logic               po_v, po_wide;
  logic [ACT_AW-1:0]  po_wa;
  logic [WORD_W-1:0]  po_y8;
  logic [31:0]        po_y32 [LANES];

  r8_ppu u_ppu (
    .clk, .rst, .in_valid(ppu_v), .in_wide(ppu_wide), .in_relu(ppu_relu), .in_waddr(ppu_wa),
    .in_x(ppu_x), .in_m(ppu_m), .in_s(ppu_s), .in_addend(ppu_add),
    .out_valid(po_v), .out_wide(po_wide), .out_waddr(po_wa), .out_y8(po_y8), .out_y32(po_y32));

  always_comb begin
    ppu_v    = 1'b0;
    ppu_wide = state == S_A1 || state == S_A1_DRAIN;
    ppu_relu = f_relu;
    ppu_wa   = s2_wa;
    for (int l = 0; l < LANES; l++) begin
      ppu_x[l]   = $signed(a_rdata[l*8 +: 8]);
      ppu_add[l] = '0;
      ppu_m[l]   = f_m0;
      ppu_s[l]   = f_s0;
    end
    case (state)
      S_C_REQ, S_C_DRAIN: begin
        ppu_v = s2_v;
        for (int l = 0; l < LANES; l++) begin
          ppu_x[l] = $signed(acc_rdata[l]) + lane_bias[l];
          ppu_m[l] = lane_mult[l];
          ppu_s[l] = lane_shift[l];
        end
      end
      S_A1, S_A1_DRAIN: ppu_v = s2_v;
      S_A2, S_A2_DRAIN: begin
        ppu_v = s2_v;
        for (int l = 0; l < LANES; l++) begin
          ppu_m[l]   = f_m1;
          ppu_s[l]   = f_s1;
          ppu_add[l] = $signed(acc_rdata[l]);
        end
      end
      S_POOL, S_POOL_DRAIN: begin
        ppu_v = s2_v && s2_last;
        for (int l = 0; l < LANES; l++)
          ppu_x[l] = (s2_first ? 32'sd0 : pool_sum[l]) + $signed(a_rdata[l*8 +: 8]);
      end
      default: ;
    endcase
  end

  // ------------------------------------------------- memory port muxing
  always_comb begin
    a_raddr = xr_addr;
    case (state)
      S_C_MXU:                  a_raddr = f3_addr;
      S_A1, S_A2, S_POOL:       a_raddr = sq_raddr;
      S_END_RD:                 a_raddr = f_raddr;
      default:                  a_raddr = xr_addr;
    endcase
    a_we    = 1'b0;
    a_waddr = po_wa;
    a_wdata = po_y8;
    if (state == S_IDLE) begin
      a_we    = ld_we && ld_kind == K_ACT;
      a_waddr = ld_addr[ACT_AW-1:0];
      a_wdata = ld_data[WORD_W-1:0];
    end else if (po_v && !po_wide) begin
      a_we = 1'b1;
    end
    for (int c = 0; c < COLS; c++) begin
      acc_raddr[c] = mxu_phase ? cap_cnt[c][ACC_AW-1:0] : sq_idx[ACC_AW-1:0];
      if (cap_v2[c]) begin
        acc_we[c]    = 1'b1;
        acc_waddr[c] = cap_a2[c];
        acc_wdata[c] = cap_f2[c] ? cap_r2[c] : cap_r2[c] + $signed(acc_rdata[c]);
      end else begin
        acc_we[c]    = po_v && po_wide;
        acc_waddr[c] = po_wa[ACC_AW-1:0];
        acc_wdata[c] = po_y32[c];
      end
    end
  end

  // ------------------------------------------------------ sequencing
  logic [5:0]  n_exec;
  logic [31:0] run_cycles;
  logic        end_wait;
  logic        fields_ok;
  logic        sq_issue;

  assign idle    = state == S_IDLE;
  assign faulted = state == S_FAULT;
  assign cnt_run_cycles = run_cycles;
  assign p_raddr = pptr + PMEM_AW'(pl_issue);
  assign sq_issue = sq_busy && (state == S_C_REQ || state == S_A1 || state == S_A2 || state == S_POOL);

  always_comb begin
    fields_ok = 1'b1;
    case (f_op)
      OP_CONV: begin
        if (f_gin == 0 || f_gout == 0 || f_h == 0 || f_w == 0 || f_ho == 0 || f_wo == 0) fields_ok = 1'b0;
        if (n_out > 16'(BUF_WORDS) || n_dst > 16'(BUF_WORDS) || n_in > 16'(BUF_WORDS)) fields_ok = 1'b0;
        if (f_src == f_dst || passes > 8'd63) fields_ok = 1'b0;
      end
      OP_ADD: begin
        if (n_in == 0 || n_in > 16'(BUF_WORDS) || f_src == f_dst || f_src2 == f_dst) fields_ok = 1'b0;
      end
      OP_POOL: begin
        if (n_in == 0 || n_in > 16'(BUF_WORDS) || f_src == f_dst) fields_ok = 1'b0;
      end
      default: ;
    endcase
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      state <= S_IDLE;
      pc <= '0; n_exec <= '0; err_bits <= '0;
      done_pulse <= 1'b0; result_pulse <= 1'b0; result <= '0;
      run_cycles <= '0; cnt_feed <= '0; cnt_pass <= '0; cnt_ppu <= '0;
      wl_busy <= 1'b0; fd_busy <= 1'b0; sq_busy <= 1'b0;
      f1_v <= 0; f2_v <= 0; f3_v <= 0; f4_v <= 0; f5_v <= 0;
      w1_v <= 0; w2_v <= 0; w3_v <= 0; w4_v <= 0; w5_v <= 0;
      s1_v <= 0; s2_v <= 0; pl_v1 <= 0; pl_v2 <= 0;
      for (int c = 0; c < COLS; c++) begin cap_v1[c] <= 0; cap_v2[c] <= 0; end
    end else begin
      done_pulse   <= 1'b0;
      result_pulse <= 1'b0;
      if (state != S_IDLE && state != S_FAULT) begin
        run_cycles <= run_cycles + 1;
        if (watchdog != 0 && run_cycles >= watchdog) begin
          err_bits[E_WATCHDOG] <= 1'b1; state <= S_FAULT;
        end
      end

      // ---------------- weight loader
      if (wl_go) begin
        wl_busy <= 1'b1; wl_row <= '0;
      end
      w1_v <= wl_busy;
      w1_a <= wptr + WMEM_AW'(ROWS - 1) - WMEM_AW'(wl_row);
      w2_v <= w1_v; w2_a <= w1_a;
      w3_v <= w2_v; w3_a <= w2_a;
      w4_v <= w3_v; w5_v <= w4_v;
      if (wl_busy) begin
        if (wl_row == 5'(ROWS - 1)) begin
          wl_busy <= 1'b0; wl_count <= wl_count + 1; wptr <= wptr + WMEM_AW'(ROWS);
          wl_since <= '0;
        end else begin
          wl_row <= wl_row + 1;
        end
      end else if (wl_since != 3'd7) begin
        wl_since <= wl_since + 1;
      end

      // ---------------- feeder
      if (fd_age != 6'd63) fd_age <= fd_age + 1;
      if (fd_go) begin
        fd_busy <= 1'b1; fd_pos <= '0; fd_oy <= '0; fd_ox <= '0; fd_age <= '0;
        fd_count <= fd_count + 1; cnt_pass <= cnt_pass + 1;
      end
      f1_v <= fd_busy;
      f1_first <= fd_pos == 0;
      f1_iy <= $signed({2'b00, (f_s2 ? {fd_oy[6:0], 1'b0} : fd_oy)}) + $signed({8'b0, fd_ky}) - $signed({9'b0, f_pt});
      f1_ix <= $signed({2'b00, (f_s2 ? {fd_ox[6:0], 1'b0} : fd_ox)}) + $signed({8'b0, fd_kx}) - $signed({9'b0, f_pl});
      f1_ig <= fd_ig;
      f2_v <= f1_v; f2_first <= f1_first; f2_ig <= f1_ig;
      f2_inb <= f1_iy >= 0 && f1_ix >= 0 && f1_iy < $signed({2'b00, f_h}) && f1_ix < $signed({2'b00, f_w});
      f2_lin <= 16'(f1_iy[7:0] * f_w) + 16'(f1_ix[7:0]);
      f3_v <= f2_v; f3_first <= f2_first; f3_inb <= f2_inb;
      f3_addr <= src_base + ACT_AW'(f2_lin * f_gin) + ACT_AW'(f2_ig);
      f4_v <= f3_v; f4_first <= f3_first; f4_inb <= f3_inb;
      f5_v <= f4_v; f5_first <= f4_first; f5_inb <= f4_inb;
      if (fd_busy) begin
        cnt_feed <= cnt_feed + 1;
        if (fd_pos + 1 == n_out) begin
          fd_busy <= 1'b0;
          if (fd_ig + 1 == f_gin) begin
            fd_ig <= '0;
            if (!f_k3 || fd_kx == 2'd2) begin
              fd_kx <= '0;
              fd_ky <= (!f_k3 || fd_ky == 2'd2) ? 2'd0 : fd_ky + 1;
            end else begin
              fd_kx <= fd_kx + 1;
            end
          end else begin
            fd_ig <= fd_ig + 1;
          end
        end
        fd_pos <= fd_pos + 1;
        if (fd_ox + 1 == f_wo) begin
          fd_ox <= '0; fd_oy <= fd_oy + 1;
        end else begin
          fd_ox <= fd_ox + 1;
        end
      end

      // ---------------- capture: read-modify-write per column
      for (int c = 0; c < COLS; c++) begin
        cap_v1[c] <= mxu_phase && mxu_out_v[c] && cap_pass[c] < passes;
        cap_a1[c] <= cap_cnt[c][ACC_AW-1:0];
        cap_f1[c] <= cap_pass[c] == 0;
        cap_r1[c] <= mxu_out[c];
        cap_v2[c] <= cap_v1[c]; cap_a2[c] <= cap_a1[c]; cap_f2[c] <= cap_f1[c]; cap_r2[c] <= cap_r1[c];
        if (mxu_phase && mxu_out_v[c] && cap_pass[c] < passes) begin
          if (cap_cnt[c] + 1 == n_out) begin
            cap_cnt[c] <= '0; cap_pass[c] <= cap_pass[c] + 1;
          end else begin
            cap_cnt[c] <= cap_cnt[c] + 1;
          end
        end
      end
      if (cap_over && state != S_FAULT) begin
        err_bits[E_CAPTURE] <= 1'b1; state <= S_FAULT;
      end

      // ---------------- parameter lane load
      pl_v1 <= state == S_C_PLOAD && pl_issue < 6'(LANES);
      pl_i1 <= pl_issue[4:0];
      pl_v2 <= pl_v1; pl_i2 <= pl_i1;
      if (state == S_C_PLOAD && pl_issue < 6'(LANES)) pl_issue <= pl_issue + 1;
      if (pl_v2) begin
        lane_bias[pl_i2]  <= $signed(p_rdata[31:0]);
        lane_mult[pl_i2]  <= p_rdata[62:32];
        lane_shift[pl_i2] <= p_rdata[69:64];
        pl_recv <= pl_recv + 1;
      end

      // ---------------- PPU source stream
      s1_v <= sq_issue;
      s1_wa <= sq_waddr;
      s1_first <= sq_p == 0;
      s1_last <= sq_p + 1 == n_hw;
      s2_v <= s1_v; s2_wa <= s1_wa; s2_first <= s1_first; s2_last <= s1_last;
      if ((state == S_POOL || state == S_POOL_DRAIN) && s2_v) begin
        for (int l = 0; l < LANES; l++) pool_sum[l] <= ppu_x[l];
      end
      if (ppu_v) cnt_ppu <= cnt_ppu + 1;
      if (sq_issue) begin
        sq_idx <= sq_idx + 1;
        case (state)
          S_C_REQ: sq_waddr <= sq_waddr + ACT_AW'(f_gout);
          S_A1, S_A2: begin
            sq_raddr <= sq_raddr + 1; sq_waddr <= sq_waddr + 1;
          end
          S_POOL: begin
            // read src + p*G + g; the group's sum is written to dst + g
            if (sq_p + 1 == n_hw) begin
              sq_p <= '0; sq_g <= sq_g + 1;
              sq_raddr <= src_base + ACT_AW'(sq_g) + 1;
              sq_waddr <= dst_base + ACT_AW'(sq_g) + 1;
            end else begin
              sq_p <= sq_p + 1;
              sq_raddr <= sq_raddr + ACT_AW'(f_gin);
            end
          end
          default: ;
        endcase
        if (sq_idx + 1 == sq_n) sq_busy <= 1'b0;
      end

      // ---------------- main sequencer
      case (state)
        S_IDLE: begin
          if (start) begin
            state <= S_FETCH; pc <= start_pc; n_exec <= '0; err_bits <= '0;
            run_cycles <= '0; cnt_feed <= '0; cnt_pass <= '0; cnt_ppu <= '0;
          end
        end
        S_FETCH: begin
          instr <= prog_mem[pc];
          state <= S_DECODE;
        end
        S_DECODE: begin
          n_out  <= 16'(f_ho * f_wo);
          n_hw   <= 16'(f_h * f_w);
          n_in   <= 16'(f_h * f_w * f_gin);
          n_dst  <= 16'(f_ho * f_wo * f_gout);
          passes <= f_k3 ? 8'(f_gin * 9) : f_gin;
          if (f_magic != MAGIC || f_op > OP_POOL) begin
            err_bits[E_OPCODE] <= 1'b1; state <= S_FAULT;
          end else begin
            state <= S_CHECK;
          end
        end
        S_CHECK: begin
          if (!fields_ok) begin
            err_bits[E_FIELDS] <= 1'b1; state <= S_FAULT;
          end else begin
            case (f_op)
              OP_END: begin state <= S_END_RD; end_wait <= 1'b0; end
              OP_CONV: begin
                ocg <= '0; wptr <= f_wbase[WMEM_AW-1:0]; pptr <= f_pbase[PMEM_AW-1:0];
                state <= S_C_MXU;
                wl_count <= '0; fd_count <= '0; wl_since <= 3'd7; fd_age <= 6'd63;
                fd_ky <= '0; fd_kx <= '0; fd_ig <= '0;
                for (int c = 0; c < COLS; c++) begin cap_cnt[c] <= '0; cap_pass[c] <= '0; end
              end
              OP_ADD: begin
                state <= S_A1; sq_busy <= 1'b1; sq_idx <= '0; sq_n <= n_in; sq_p <= '0;
                sq_raddr <= src_base; sq_waddr <= '0;
              end
              default: begin // OP_POOL
                state <= S_POOL; sq_busy <= 1'b1; sq_idx <= '0; sq_n <= 16'(n_hw * f_gin);
                sq_p <= '0; sq_g <= '0; sq_raddr <= src_base; sq_waddr <= dst_base;
              end
            endcase
          end
        end
        S_END_RD: begin
          // a_raddr = result address in this state; data valid 2 cycles later
          state <= S_END_WAIT; end_wait <= 1'b0;
        end
        S_END_WAIT: begin
          end_wait <= 1'b1;
          if (end_wait) begin
            result <= a_rdata; result_pulse <= 1'b1; done_pulse <= 1'b1; state <= S_IDLE;
          end
        end
        S_C_MXU: begin
          if (fd_count == passes && !fd_busy && !f5_v && cap_all) begin
            state <= S_C_PLOAD; pl_issue <= '0; pl_recv <= '0;
          end
        end
        S_C_PLOAD: begin
          if (pl_recv == 6'(LANES)) begin
            pptr <= pptr + PMEM_AW'(LANES);
            state <= S_C_REQ; sq_busy <= 1'b1; sq_idx <= '0; sq_n <= n_out; sq_p <= '0;
            sq_waddr <= dst_base + ACT_AW'(ocg);
          end
        end
        S_C_REQ: if (!sq_busy) begin state <= S_C_DRAIN; drain <= '0; end
        S_C_DRAIN: begin
          drain <= drain + 1;
          if (drain == 5'(MEM_LAT + PPU_LAT + 2)) begin
            if (ocg + 1 == f_gout) begin
              state <= S_NEXT;
            end else begin
              ocg <= ocg + 1; state <= S_C_MXU;
              wl_count <= '0; fd_count <= '0; wl_since <= 3'd7; fd_age <= 6'd63;
              fd_ky <= '0; fd_kx <= '0; fd_ig <= '0;
              for (int c = 0; c < COLS; c++) begin cap_cnt[c] <= '0; cap_pass[c] <= '0; end
            end
          end
        end
        S_A1: if (!sq_busy) begin state <= S_A1_DRAIN; drain <= '0; end
        S_A1_DRAIN: begin
          drain <= drain + 1;
          if (drain == 5'(MEM_LAT + PPU_LAT + 2)) begin
            state <= S_A2; sq_busy <= 1'b1; sq_idx <= '0; sq_n <= n_in;
            sq_raddr <= src2_base; sq_waddr <= dst_base;
          end
        end
        S_A2: if (!sq_busy) begin state <= S_A2_DRAIN; drain <= '0; end
        S_A2_DRAIN: begin
          drain <= drain + 1;
          if (drain == 5'(MEM_LAT + PPU_LAT + 2)) state <= S_NEXT;
        end
        S_POOL: if (!sq_busy) begin state <= S_POOL_DRAIN; drain <= '0; end
        S_POOL_DRAIN: begin
          drain <= drain + 1;
          if (drain == 5'(MEM_LAT + PPU_LAT + 2)) state <= S_NEXT;
        end
        S_NEXT: begin
          n_exec <= n_exec + 1;
          if (max_instr != 0 && n_exec + 1 == max_instr) begin
            done_pulse <= 1'b1; state <= S_IDLE;
          end else if (pc == 5'(PROG_DEPTH - 1)) begin
            err_bits[E_PC] <= 1'b1; state <= S_FAULT;
          end else begin
            pc <= pc + 1; state <= S_FETCH;
          end
        end
        default: ; // S_FAULT: wait for reset
      endcase
    end
  end
endmodule
