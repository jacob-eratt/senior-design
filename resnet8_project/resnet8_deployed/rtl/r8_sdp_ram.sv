`timescale 1ns/1ps
// Simple dual-port RAM, one clock: write port + read port with LAT registered
// read stages (address at edge t -> data valid after edge t+LAT-1, i.e. visible
// LAT cycles after the address is presented). No reset on the array.
module r8_sdp_ram #(
  parameter int    W     = 32,
  parameter int    D     = 1024,
  parameter int    LAT   = 2,
  parameter string STYLE = "block"
) (
  input  logic                 clk,
  input  logic                 we,
  input  logic [$clog2(D)-1:0] waddr,
  input  logic [W-1:0]         wdata,
  input  logic                 re,
  input  logic [$clog2(D)-1:0] raddr,
  output logic [W-1:0]         rdata
);
  logic [W-1:0] rd;

  if (STYLE == "ultra") begin : g_ultra
    (* ram_style = "ultra" *) logic [W-1:0] mem [D];
    always_ff @(posedge clk) begin
      if (we) mem[waddr] <= wdata;
      if (re) rd <= mem[raddr];
    end
  end else if (STYLE == "distributed") begin : g_dist
    (* ram_style = "distributed" *) logic [W-1:0] mem [D];
    always_ff @(posedge clk) begin
      if (we) mem[waddr] <= wdata;
      if (re) rd <= mem[raddr];
    end
  end else begin : g_block
    (* ram_style = "block" *) logic [W-1:0] mem [D];
    always_ff @(posedge clk) begin
      if (we) mem[waddr] <= wdata;
      if (re) rd <= mem[raddr];
    end
  end

  if (LAT == 1) begin : g_lat1
    assign rdata = rd;
  end else begin : g_latn
    logic [W-1:0] pipe [LAT-1];
    always_ff @(posedge clk) begin
      pipe[0] <= rd;
      for (int i = 1; i < LAT-1; i++) pipe[i] <= pipe[i-1];
    end
    assign rdata = pipe[LAT-2];
  end
endmodule
