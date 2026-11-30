# R8 accelerator system contract — interface version 1 (`ID = 0x52384E01`)

The executable definition is `model/r8hw.py` (`compile_model`, `HwModel`, `encode_*`). The RTL is `rtl/r8_*.sv`. `tb/tb_r8_axi_top.sv` checks this contract.

## Clocks, addresses, interrupts (KV260 build)

| Item | Value |
| --- | --- |
| Accelerator AXI4-Lite | `0xA000_0000`, 64 KiB window (8-bit decoded offsets) |
| AXI DMA (simple mode, MM2S + S2MM, 256-bit streams) | `0xA001_0000`, 64 KiB |
| Accelerator/DMA clock | `pl_clk0` 100 MHz. HP0_FPD 128-bit at `pl_clk1` 200 MHz through SmartConnect |
| HPM0_FPD | 128-bit (overlay `config-afi <14 0xa00>`) |
| Interrupts `pl_ps_irq0` | bit0 MM2S → SPI 89, bit1 S2MM → SPI 90, bit2 accelerator `irq` (level) → SPI 91 |

## Memories (PL)

| Kind | `LOAD_KIND` | Depth | Word | Beat layout (32 bytes, little-endian) |
| --- | --- | --- | --- | --- |
| Program | 0 | 32 | 256 b | 8 × u32 instruction words (below) |
| Weight rows | 1 | 12288 | 26 × INT8 | bytes 0..25 = row, 27 rows per tile |
| Channel params | 2 | 1024 | bias i32, mult u31, shift u6 | bytes 0..3 bias, 4..7 multiplier, 8 shift |
| Activations | 3 | 4 × 1024 | 26 × INT8 | bytes 0..25 = lanes 0..25 |

Activation word for tensor HxWxC in buffer `b`: address `b*1024 + (y*W + x)*G + g`, lane `l` = channel `g*26+l`, `G = ceil(C/26)`. Unused lanes are zero. The frame input is buffer 0 with pixel `(y,x)` at word `y*32+x` and lanes 0..2 holding quantized R, G and B, `q = round_half_away(x*127/255)`.

Weight tile order is ocg → ky → kx → icg. Tile row `r` holds input channel `icg*26+r` and tile column `c` holds output channel `ocg*26+c`. Row 26 is zero. Params are 26 entries per (layer, ocg). For unused lanes the bias and multiplier are 0 and the shift is 1.

## Instruction (8 × u32)

| Word | Bits |
| --- | --- |
| w0 | [3:0] op (0 END, 1 CONV, 2 ADD, 3 POOL), [4] relu, [5] 3×3, [6] stride 2, [7] pad_top, [8] pad_left, [17:16] src, [19:18] src2, [21:20] dst, [31:24] magic `0xA5` |
| w1 | H, W, Ho, Wo (bytes) |
| w2 | [7:0] Gin, [15:8] Gout |
| w3 | [15:0] weight row base, [31:16] param base |
| w4 | m0 (ADD branch A, POOL) |
| w5 | [5:0] s0, [13:8] s1 |
| w6 | m1 (ADD branch B) |
| w7 | END: activation address of the result word |

Semantics are bit-exact with `IntegerModel.run`:
- **CONV/dense:** For each output position the hardware accumulates INT32, wrapping modulo 2³², over every (ky, kx, icg) tile. It then computes `x = acc + bias`, `p = x*m` (64 b), `r = (|p| + 2^(s-1)) >> s` with the sign restored, and `clamp(r, relu?0:-128, 127)`. Dense is a 1×1 CONV on a 1×1 image with Gin=4.
- **ADD:** `acc[a] = rq(A[a], m0, s0)` (wide), then `dst[a] = clamp(rq(B[a], m1, s1) + acc[a], 0, 127)`.
- **POOL:** `dst[g] = clamp(rq(Σ_p src[p*G+g], m0, s0), -128, 127)`.
- Out-of-bounds window taps read zero. TensorFlow SAME stride-2 padding is bottom/right only, so `pad_top = pad_left = 0`.

## Registers (offset, access)

| Off | Name | Description |
| --- | --- | --- |
| 00 | ID (RO) | `0x52384E01` |
| 04 | CONFIG (RO) | `{PROG_DEPTH=32, NBUF=4, COLS=26, ROWS=27}` = `0x20041A1B` |
| 08 | CONTROL (WO) | exactly one bit per write: 0 START, 1 LOAD_ARM, 2 DUMP_ARM, 3 SOFT_RESET, 5 PEEK. An invalid or ill-timed command returns SLVERR |
| 0C | STATUS (RO) | 0 idle, 1 run busy, 2 load armed, 3 dump armed, 4 run done, 5 load done, 6 dump done, 7 error, 8 peek done, [20:16] pc |
| 10 | ERROR (RO) | 0 bad opcode/magic, 1 bad fields, 2 watchdog, 3 capture overflow, 4 pc overflow, 8 TKEEP, 9 TLAST, 10 stray beat. Cleared only by SOFT_RESET |
| 14/18 | IRQ_EN / IRQ_ST (W1C) | 0 run done, 1 load done, 2 dump done, 3 error. `irq = |(EN & ST)` |
| 20/24/28 | LOAD_KIND / LOAD_ADDR / LOAD_COUNT | beats. Arming fails with SLVERR if count is 0 or addr+count exceeds the depth |
| 2C | LOAD_BEATS (RO) | beats accepted |
| 30/34 | DUMP_ADDR / DUMP_COUNT | activation words. addr+count ≤ 4096 |
| 38 | DUMP_BEATS (RO) | |
| 3C | MMIO_DATA (WO) | DMA-free load path. Every 8 writes form one beat |
| 40/44 | RUN_PC / RUN_MAX | start instruction. Stop after N instructions (0 = run to END) |
| 48 | WATCHDOG | run cycle limit, 0 = off. Reset value is 100,000,000 (1 s) |
| 50..60 | RUN_CYCLES, FEED, PASSES, PPU, RUNS (RO) | hardware counters at 100 MHz |
| 64 | PEEK_ADDR | PEEK copies this activation word into RESULT |
| 68 | SCRATCH | R/W |
| 80..98 | RESULT0..6 (RO) | 26 lanes from END (logits in lanes 0..9) or PEEK |

Configuration registers are writable only while idle. Unmapped offsets return SLVERR.

## Streams

- **S_AXIS (loader):** Every beat is one 32-byte record with `TKEEP` all ones and `TLAST` on beat `LOAD_COUNT`. Wrong `TKEEP` or an early or missing `TLAST` sets ERROR and disarms the loader. The loader then discards beats through the next `TLAST`, so the DMA never hangs. Beats that arrive while the loader is unarmed are discarded and set ERROR bit 10. `TREADY` is always 1.
- **M_AXIS (dump):** sends `DUMP_COUNT` beats, `TDATA[207:0]` = word, the rest zero, `TKEEP` all ones, `TLAST` on the final beat. Data stays stable under backpressure because it comes from a 4-entry FIFO with credit-based reads.

## Host transaction

1. **Once per bitstream/boot:** SOFT_RESET, then load the program (15 beats), weights (8397) and params (572). The image SHA-256 is `bebff1d2…0124` (`build/fixtures/fixtures.json`).
2. **Per frame:**
   1. LOAD kind 3 at addr 0, count 1024 (32 KiB MM2S).
   2. START, then wait for RUN_DONE through the IRQ or a poll.
   3. Read RESULT0..2. Lanes 0..9 are the INT8 logits.
3. **Recovery:** after any error or timeout, terminate the DMA and SOFT_RESET. A soft reset keeps every parameter memory and configuration register, so warm reuse continues without reloading.
