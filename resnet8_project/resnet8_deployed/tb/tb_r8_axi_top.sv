`timescale 1ns/1ps
// Full-network bit-exact testbench for r8_axi_top (interface v1).
// Fixtures: model/gen_fixtures.py -> tb/vectors/ in the run directory.
// Every activation-memory write of every instruction is compared, in order,
// against the tiled golden model (all intermediate tensors, pooled vector and
// logits); results are also read back through RESULT registers and M_AXIS.
module tb_r8_axi_top;
  import r8_pkg::*;
  localparam string VEC = "tb/vectors/";
  localparam int MAXF = 8;

  logic aclk = 0;
  always #5 aclk = ~aclk;          // 100 MHz
  logic aresetn = 0;
  logic [7:0]   s_axi_awaddr = 0, s_axi_araddr = 0;
  logic [2:0]   s_axi_awprot = 0, s_axi_arprot = 0;
  logic         s_axi_awvalid = 0, s_axi_awready, s_axi_wvalid = 0, s_axi_wready;
  logic [31:0]  s_axi_wdata = 0, s_axi_rdata;
  logic [3:0]   s_axi_wstrb = 4'hf;
  logic [1:0]   s_axi_bresp, s_axi_rresp;
  logic         s_axi_bvalid, s_axi_bready = 0, s_axi_arvalid = 0, s_axi_arready;
  logic         s_axi_rvalid, s_axi_rready = 0;
  logic [255:0] s_axis_tdata = 0, m_axis_tdata;
  logic [31:0]  s_axis_tkeep = 0, m_axis_tkeep;
  logic         s_axis_tlast = 0, s_axis_tvalid = 0, s_axis_tready;
  logic         m_axis_tlast, m_axis_tvalid, m_axis_tready = 0;
  logic         irq;
  r8_axi_top dut (.*);

  // ------------------------------------------------------------ fixtures
  logic [255:0] prog_m [32];
  logic [255:0] wt_m   [WMEM_DEPTH];
  logic [255:0] pr_m   [PMEM_DEPTH];
  logic [255:0] frame_m [1024];
  logic [255:0] trace_m [8192];
  logic [31:0]  meta [64];
  string        fnames [MAXF];
  int n_prog, n_w, n_p, n_frames;
  int checked_words = 0, checked_runs = 0, dump_words = 0;

  task automatic require(input string path);
    int fd;
    fd = $fopen(path, "r");
    if (fd == 0) $fatal(1, "missing fixture %s", path);
    $fclose(fd);
  endtask

  // ------------------------------------------------------------ AXI-Lite
  task automatic axil_write(input logic [7:0] a, input logic [31:0] d, input logic [1:0] want = 2'b00);
    @(negedge aclk);
    s_axi_awaddr = a; s_axi_awvalid = 1; s_axi_wdata = d; s_axi_wvalid = 1;
    fork
      begin do @(posedge aclk); while (!s_axi_awready); @(negedge aclk); s_axi_awvalid = 0; end
      begin do @(posedge aclk); while (!s_axi_wready);  @(negedge aclk); s_axi_wvalid = 0; end
    join
    while (!s_axi_bvalid) @(negedge aclk);
    if (s_axi_bresp !== want) $fatal(1, "write %h data %h: bresp %b want %b", a, d, s_axi_bresp, want);
    s_axi_bready = 1; @(posedge aclk); @(negedge aclk); s_axi_bready = 0;
  endtask

  task automatic axil_read(input logic [7:0] a, output logic [31:0] d, input logic [1:0] want = 2'b00);
    @(negedge aclk); s_axi_araddr = a; s_axi_arvalid = 1;
    do @(posedge aclk); while (!s_axi_arready);
    @(negedge aclk); s_axi_arvalid = 0;
    while (!s_axi_rvalid) @(negedge aclk);
    d = s_axi_rdata;
    if (s_axi_rresp !== want) $fatal(1, "read %h: rresp %b", a, s_axi_rresp);
    s_axi_rready = 1; @(posedge aclk); @(negedge aclk); s_axi_rready = 0;
  endtask

  task automatic wait_status(input int bitn, input int max_polls = 400000);
    logic [31:0] v, e;
    int i;
    bit hit;
    hit = 0;
    for (i = 0; i < max_polls && !hit; i++) begin
      axil_read(8'h0C, v);
      if (v[7]) begin
        axil_read(8'h10, e);
        $fatal(1, "unexpected error, STATUS %h ERROR %h", v, e);
      end
      if (v[bitn]) hit = 1;
      else repeat (20) @(negedge aclk);
    end
    if (!hit) $fatal(1, "timeout waiting STATUS bit %0d", bitn);
  endtask

  task automatic expect_error(input logic [31:0] bits);
    logic [31:0] v;
    axil_read(8'h10, v);
    if ((v & bits) != bits) $fatal(1, "ERROR %h lacks %h", v, bits);
    axil_read(8'h0C, v);
    if (!v[7]) $fatal(1, "STATUS.error not set");
    axil_write(8'h08, 32'h8);            // soft reset
    axil_read(8'h10, v);
    if (v != 0) $fatal(1, "soft reset left ERROR %h", v);
    axil_read(8'h0C, v);
    if (v[0] !== 1'b1) $fatal(1, "not idle after soft reset: %h", v);
  endtask

  // ------------------------------------------------------------ AXI-Stream
  logic [31:0] lfsr = 32'hACE1_2345;
  logic stall_en = 1;
  always @(negedge aclk) begin
    lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
    m_axis_tready = !stall_en || lfsr[0] || lfsr[4];
  end

  // send n beats from a source array (0 prog, 1 weights, 2 params, 3 frame)
  task automatic send_beats(input int src, input int n, input bit gaps = 1);
    for (int i = 0; i < n; i++) begin
      @(negedge aclk);
      if (gaps && lfsr[2] && lfsr[7]) begin
        s_axis_tvalid = 0;
        repeat (1 + lfsr[9:8]) @(negedge aclk);
      end
      case (src)
        0: s_axis_tdata = prog_m[i];
        1: s_axis_tdata = wt_m[i];
        2: s_axis_tdata = pr_m[i];
        default: s_axis_tdata = frame_m[i];
      endcase
      s_axis_tkeep = '1; s_axis_tlast = (i == n - 1); s_axis_tvalid = 1;
      do @(posedge aclk); while (!s_axis_tready);
    end
    @(negedge aclk); s_axis_tvalid = 0; s_axis_tlast = 0;
  endtask

  task automatic load(input int kind, input int addr, input int n, input int src, input bit mmio = 0);
    axil_write(8'h20, kind);
    axil_write(8'h24, addr);
    axil_write(8'h28, n);
    axil_write(8'h08, 32'h2);
    if (mmio) begin
      for (int i = 0; i < n; i++)
        for (int w = 0; w < 8; w++) axil_write(8'h3C, pr_m[i][w*32 +: 32]);
    end else begin
      send_beats(src, n);
    end
    wait_status(5);
  endtask

  // ------------------------------------------------- write-trace checker
  int  trace_pos = 0, trace_len = 0, trace_on = 0, trace_limit = 0;
  always @(posedge aclk) begin
    if (trace_on && dut.u_core.a_we && !dut.u_core.idle) begin
      logic [255:0] e;
      if (trace_pos >= trace_limit) $fatal(1, "extra activation write at %h", dut.u_core.a_waddr);
      e = trace_m[trace_pos];
      if (dut.u_core.a_waddr !== e[219:208] || dut.u_core.a_wdata !== e[207:0])
        $fatal(1, "trace %0d (instr %0d): wrote addr %h data %h, want addr %h data %h", trace_pos,
               e[231:224], dut.u_core.a_waddr, dut.u_core.a_wdata, e[219:208], e[207:0]);
      trace_pos++;
      checked_words++;
    end
  end

  // ---------------------------------------------- M_AXIS dump checker
  logic [207:0] dump_expect [4096];
  int dump_n = 0, dump_got = 0;
  always @(posedge aclk) begin
    if (m_axis_tvalid && m_axis_tready) begin
      if (dump_got >= dump_n) $fatal(1, "extra dump beat");
      if (m_axis_tkeep !== '1 || m_axis_tdata[255:208] !== '0) $fatal(1, "bad dump keep/pad");
      if (m_axis_tdata[207:0] !== dump_expect[dump_got])
        $fatal(1, "dump beat %0d: %h want %h", dump_got, m_axis_tdata[207:0], dump_expect[dump_got]);
      if (m_axis_tlast !== (dump_got == dump_n - 1)) $fatal(1, "bad dump TLAST at %0d", dump_got);
      dump_got++; dump_words++;
    end
  end
  logic [255:0] held;
  logic was_stalled = 0;
  always @(posedge aclk) begin
    if (was_stalled && (!m_axis_tvalid || m_axis_tdata !== held)) $fatal(1, "M_AXIS changed under backpressure");
    was_stalled = m_axis_tvalid && !m_axis_tready;
    held = m_axis_tdata;
  end

  task automatic dump(input int addr, input int n);
    dump_n = n; dump_got = 0;
    axil_write(8'h30, addr);
    axil_write(8'h34, n);
    axil_write(8'h08, 32'h4);
    wait_status(6);
    if (dump_got != n) $fatal(1, "dump: %0d of %0d beats", dump_got, n);
  endtask

  // ---------------------------------------------------------- run frame
  task automatic run_frame(input int f, input int max_instr = 0);
    string fn;
    logic [31:0] v, cyc, feed, passes, ppu;
    int tl;
    fn = fnames[f];
    require({VEC, "frame_", fn, ".mem"});
    require({VEC, "trace_", fn, ".mem"});
    $readmemh({VEC, "frame_", fn, ".mem"}, frame_m);
    $readmemh({VEC, "trace_", fn, ".mem"}, trace_m);
    tl = meta[4 + 3*f];
    load(3, 0, 1024, 3);
    trace_pos = 0;
    trace_limit = (max_instr == 1) ? meta[5 + 3*f] : tl;
    trace_on = 1;
    axil_write(8'h44, max_instr);
    axil_write(8'h08, 32'h1);
    wait_status(4);
    trace_on = 0;
    if (trace_pos != trace_limit) $fatal(1, "%s: %0d writes, want %0d", fn, trace_pos, trace_limit);
    axil_read(8'h50, cyc); axil_read(8'h54, feed); axil_read(8'h58, passes); axil_read(8'h5C, ppu);
    if (max_instr == 0) begin
      logic [255:0] last;
      last = trace_m[tl - 1];
      for (int i = 0; i < 7; i++) begin
        logic [31:0] want;
        axil_read(8'h80 + 8'(4*i), v);
        want = (i == 6) ? {16'b0, last[207:192]} : last[i*32 +: 32];
        if (v !== want) $fatal(1, "%s RESULT%0d %h want %h", fn, i, v, want);
      end
      dump_expect[0] = last[207:0];
      dump(meta[6 + 3*f], 1);
      $display("frame %-8s OK: %0d writes bit-exact, logits %h, cycles %0d feed %0d passes %0d ppu %0d",
               fn, trace_pos, last[79:0], cyc, feed, passes, ppu);
    end else begin
      for (int i = 0; i < trace_limit; i++) dump_expect[i] = trace_m[i][207:0];
      dump(1024, trace_limit);   // conv0 output lives in buffer 1
      $display("frame %-8s conv0-only run OK (%0d writes) and %0d-word M_AXIS dump, cycles %0d",
               fn, trace_pos, trace_limit, cyc);
    end
    checked_runs++;
  endtask

  // --------------------------------------------------------------- tests
  initial begin : main
    logic [31:0] v;
    $readmemh({VEC, "meta.mem"}, meta);
    $readmemh({VEC, "prog.mem"}, prog_m);
    $readmemh({VEC, "weights.mem"}, wt_m);
    $readmemh({VEC, "params.mem"}, pr_m);
    n_prog = meta[0]; n_w = meta[1]; n_p = meta[2]; n_frames = meta[3];
    begin
      int fd, k;
      fd = $fopen({VEC, "frames.txt"}, "r");
      if (fd == 0) $fatal(1, "missing frames.txt");
      for (k = 0; k < n_frames; k++) begin
        string line;
        if ($fgets(line, fd) == 0) $fatal(1, "frames.txt too short");
        fnames[k] = line.substr(0, line.len() - 1);
        while (fnames[k].len() > 0 && fnames[k][fnames[k].len()-1] < 8'd33)
          fnames[k] = fnames[k].substr(0, fnames[k].len() - 2);
      end
      $fclose(fd);
    end
    repeat (8) @(negedge aclk); aresetn = 1;
    repeat (4) @(negedge aclk);

    // identity and register rules
    axil_read(8'h00, v); if (v !== IFACE_ID) $fatal(1, "ID %h", v);
    axil_read(8'h04, v); if (v !== 32'h20041A1B) $fatal(1, "CONFIG %h", v);
    axil_read(8'h0C, v); if (v !== 32'h1) $fatal(1, "reset STATUS %h", v);
    axil_read(8'h4C, v, 2'b10);                       // unmapped read
    axil_write(8'h4C, 0, 2'b10);                      // unmapped write
    axil_write(8'h08, 32'h3, 2'b10);                  // two commands
    axil_write(8'h28, 0); axil_write(8'h08, 32'h2, 2'b10);   // zero-length load
    axil_write(8'h20, 0); axil_write(8'h24, 30); axil_write(8'h28, 3);
    axil_write(8'h08, 32'h2, 2'b10);                  // program overflow
    axil_write(8'h30, 4095); axil_write(8'h34, 2); axil_write(8'h08, 32'h4, 2'b10);
    axil_write(8'h3C, 1, 2'b10);                      // MMIO data while not armed
    axil_write(8'h68, 32'hC0FFEE01); axil_read(8'h68, v); if (v !== 32'hC0FFEE01) $fatal(1, "scratch");

    // stream errors and recovery
    begin
      @(negedge aclk); s_axis_tdata = '1; s_axis_tkeep = '1; s_axis_tlast = 1; s_axis_tvalid = 1;
      @(negedge aclk); s_axis_tvalid = 0; s_axis_tlast = 0;
      expect_error(32'h400);                          // stray beat
      axil_write(8'h20, 3); axil_write(8'h24, 0); axil_write(8'h28, 2); axil_write(8'h08, 32'h2);
      @(negedge aclk); s_axis_tkeep = 32'h7FFF_FFFF; s_axis_tlast = 0; s_axis_tvalid = 1;
      @(negedge aclk); s_axis_tkeep = '1; s_axis_tlast = 1;
      @(negedge aclk); s_axis_tvalid = 0; s_axis_tlast = 0;
      expect_error(32'h100);                          // bad keep, drained to TLAST
      axil_write(8'h20, 3); axil_write(8'h24, 0); axil_write(8'h28, 3); axil_write(8'h08, 32'h2);
      @(negedge aclk); s_axis_tkeep = '1; s_axis_tlast = 1; s_axis_tvalid = 1;
      @(negedge aclk); s_axis_tvalid = 0; s_axis_tlast = 0;
      expect_error(32'h200);                          // early TLAST
    end

    // an all-zero instruction (no magic) at pc 31 faults; soft reset recovers
    axil_write(8'h20, 0); axil_write(8'h24, 31); axil_write(8'h28, 1); axil_write(8'h08, 32'h2);
    for (int w = 0; w < 8; w++) axil_write(8'h3C, 0);
    wait_status(5);
    axil_write(8'h40, 31); axil_write(8'h08, 32'h1);
    repeat (20) @(negedge aclk);
    expect_error(32'h1);
    axil_write(8'h40, 0);

    // parameters: program and weights by AXIS, channel parameters by MMIO words
    load(0, 0, n_prog, 0);
    load(1, 0, n_w, 1);
    load(2, 0, n_p, 2, 1);
    axil_read(8'h2C, v); if (v != n_p) $fatal(1, "LOAD_BEATS %0d", v);
    axil_write(8'h14, 32'hF);                          // all interrupts enabled

    // frames (warm parameter reuse between them)
    for (int f = 0; f < n_frames; f++) begin
      run_frame(f);
      if (!irq) $fatal(1, "IRQ not raised after run");
      axil_write(8'h18, 32'hF);
      if (irq) $fatal(1, "IRQ not cleared");
    end

    // stop after conv0 and dump its 1024-word output under backpressure
    run_frame(0, 1);

    // watchdog fault, then soft reset mid-run, then a clean warm rerun
    axil_write(8'h48, 2000); axil_write(8'h44, 0); axil_write(8'h08, 32'h1);
    repeat (2100) @(negedge aclk);
    expect_error(32'h4);
    axil_write(8'h48, 32'd100_000_000);
    axil_write(8'h08, 32'h1);
    repeat (5000) @(negedge aclk);
    axil_write(8'h08, 32'h8);
    axil_read(8'h0C, v); if (v[1] || !v[0]) $fatal(1, "soft reset did not stop the run: %h", v);
    run_frame(n_frames - 1);

    axil_read(8'h60, v);
    $display("PASS tb_r8_axi_top: %0d runs, %0d activation words bit-exact, %0d dump words, RUNS=%0d",
             checked_runs, checked_words, dump_words, v);
    $finish;
  end

  initial begin
    #400ms $fatal(1, "global timeout");
  end
endmodule
