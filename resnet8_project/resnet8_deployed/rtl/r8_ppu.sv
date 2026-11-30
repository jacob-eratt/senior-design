`timescale 1ns/1ps
// Post-processing unit: LANES parallel requantizers, PPU_LAT-stage pipeline.
//   p    = x * m                      (signed 32 x unsigned 31 -> 64)
//   r    = (|p| + (s ? 1 << (s-1) : 0)) >> s     (round half away from zero)
//   y    = sign(p) * r + addend       (wide, signed)
//   y8   = clamp(y, relu ? 0 : -128, 127);  y32 = y[31:0]
// Control (valid, wide, relu, waddr) travels with the data.
module r8_ppu import r8_pkg::*; (
  input  logic                    clk,
  input  logic                    rst,
  input  logic                    in_valid,
  input  logic                    in_wide,
  input  logic                    in_relu,
  input  logic [ACT_AW-1:0]       in_waddr,
  input  logic signed [31:0]      in_x      [LANES],
  input  logic [30:0]             in_m      [LANES],
  input  logic [5:0]              in_s      [LANES],
  input  logic signed [31:0]      in_addend [LANES],
  output logic                    out_valid,
  output logic                    out_wide,
  output logic [ACT_AW-1:0]       out_waddr,
  output logic [WORD_W-1:0]       out_y8,
  output logic [31:0]             out_y32   [LANES]
);
  logic             v_pipe    [PPU_LAT];
  logic             wide_pipe [PPU_LAT];
  logic             relu_pipe [PPU_LAT];
  logic [ACT_AW-1:0] addr_pipe [PPU_LAT];

  always_ff @(posedge clk) begin
    if (rst) begin
      for (int i = 0; i < PPU_LAT; i++) v_pipe[i] <= 1'b0;
    end else begin
      v_pipe[0] <= in_valid;
      for (int i = 1; i < PPU_LAT; i++) v_pipe[i] <= v_pipe[i-1];
    end
    wide_pipe[0] <= in_wide;
    relu_pipe[0] <= in_relu;
    addr_pipe[0] <= in_waddr;
    for (int i = 1; i < PPU_LAT; i++) begin
      wide_pipe[i] <= wide_pipe[i-1];
      relu_pipe[i] <= relu_pipe[i-1];
      addr_pipe[i] <= addr_pipe[i-1];
    end
  end

  assign out_valid = v_pipe[PPU_LAT-1];
  assign out_wide  = wide_pipe[PPU_LAT-1];
  assign out_waddr = addr_pipe[PPU_LAT-1];

  for (genvar l = 0; l < LANES; l++) begin : g_lane
    // Stage numbering matches PPU_LAT = 9.
    logic signed [31:0] x1, a1, a2, a3, a4, a5, a6, a7;
    logic signed [31:0] m1;
    logic [5:0]         s1, s2, s3, s4, s5, s6;
    (* use_dsp = "yes" *) logic signed [63:0] p2;
    logic signed [63:0] p3, p4;
    logic               n5, n6, n7;
    logic [63:0]        mag5, sum6, sh7;
    logic signed [65:0] y8;
    logic signed [7:0]  q9;
    logic [31:0]        w9;
    logic signed [7:0]  lo;

    always_ff @(posedge clk) begin
      x1 <= in_x[l];  m1 <= {1'b0, in_m[l]};  s1 <= in_s[l];  a1 <= in_addend[l];
      p2 <= x1 * m1;                           s2 <= s1;  a2 <= a1;
      p3 <= p2;                                s3 <= s2;  a3 <= a2;
      p4 <= p3;                                s4 <= s3;  a4 <= a3;
      n5 <= p4[63];
      mag5 <= p4[63] ? 64'(-p4) : 64'(p4);     s5 <= s4;  a5 <= a4;
      n6 <= n5;
      sum6 <= mag5 + ((s5 == 0) ? 64'd0 : (64'd1 << (s5 - 6'd1)));
      s6 <= s5;  a6 <= a5;
      n7 <= n6;
      sh7 <= sum6 >> s6;                       a7 <= a6;
      y8 <= (n7 ? -$signed({2'b00, sh7}) : $signed({2'b00, sh7})) + 66'(a7);
    end

    assign lo = relu_pipe[PPU_LAT-2] ? 8'sd0 : -8'sd128;

    always_ff @(posedge clk) begin
      if (y8 > 66'sd127) q9 <= 8'sd127;
      else if (y8 < 66'(lo)) q9 <= lo;
      else q9 <= y8[7:0];
      w9 <= y8[31:0];
    end

    assign out_y8[l*8 +: 8] = q9;
    assign out_y32[l]       = w9;
  end
endmodule
