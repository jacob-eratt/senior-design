`timescale 1ns/1ps
// Shared constants of the full-network R8 accelerator, interface version 1.
// The executable contract is model/r8hw.py; docs/INTERFACE.md describes it.
package r8_pkg;
  localparam logic [31:0] IFACE_ID = 32'h52384E01;
  localparam int ROWS       = 27;            // MXU reduction lanes
  localparam int COLS       = 26;            // MXU output channels
  localparam int LANES      = 26;            // INT8 lanes per activation word
  localparam int WORD_W     = LANES * 8;     // 208-bit activation/weight row
  localparam int BUF_WORDS  = 1024;
  localparam int NBUF       = 4;
  localparam int ACT_DEPTH  = BUF_WORDS * NBUF;
  localparam int ACT_AW     = 12;
  localparam int WMEM_DEPTH = 12288;
  localparam int WMEM_AW    = 14;
  localparam int PMEM_DEPTH = 1024;
  localparam int PMEM_AW    = 10;
  localparam int PROG_DEPTH = 32;
  localparam int ACC_AW     = 10;
  localparam int MEM_LAT    = 2;             // every on-chip RAM read: address -> data
  localparam int PPU_LAT    = 9;             // requantizer lane pipeline depth
  localparam int FEED_GUARD = 30;            // vectors before the next tile may shift
  localparam int SETTLE     = 2;             // idle edges between last weight row and swap
  localparam logic [7:0] MAGIC = 8'hA5;

  typedef enum logic [3:0] {OP_END = 4'd0, OP_CONV = 4'd1, OP_ADD = 4'd2, OP_POOL = 4'd3} op_t;
  typedef enum logic [1:0] {K_PROG = 2'd0, K_WEIGHT = 2'd1, K_PARAM = 2'd2, K_ACT = 2'd3} kind_t;

  // Error bits (ERROR register). Core bits 0..7, stream bits 8..15.
  localparam int E_OPCODE   = 0;
  localparam int E_FIELDS   = 1;
  localparam int E_WATCHDOG = 2;
  localparam int E_CAPTURE  = 3;
  localparam int E_PC       = 4;
  localparam int E_KEEP     = 8;
  localparam int E_LAST     = 9;
  localparam int E_STRAY    = 10;
endpackage
