# Full INT8 ResNet-8 on the AMD KV260: project report

This report explains what we started from, what was changed and added in RTL, how the host software works, and what was measured on the board. Every number here comes from a real run on the KV260, the XSim testbench or the Vivado reports, unless it is marked as a *model estimate*. Evidence files are under [`evidence/`](evidence/).

**Summary.**
- The whole frozen ResNet-8 now runs inside the FPGA fabric (PL), from a quantized 32×32×3 image to the 10 class logits. That covers 9 convolutions, 3 residual adds, the 8×8 average pool and the dense layer.
- The ARM CPU only crops, resizes and quantizes the image, then reads back 10 numbers.
- On the board the network takes **0.69 ms of FPGA compute**, **0.84 ms** including the Linux driver and DMA, and **1.35 ms** from a decoded image to the answer.
- That is **15.6× faster** than an optimized 4-core C implementation on the same chip's CPU and **337×** faster than the Python reference.
- Every output of every layer is **bit-exact** with the golden integer model.

---

## 1. Starting point: what we had

| Item | State before this work |
| --- | --- |
| Model | Frozen INT8 ResNet-8 (CIFAR-10) exported to `live_demo/model/*.bin`, plus the golden NumPy integer model `live_demo/resnet8/integer.py`. A CPU-only demo (`classify.py`) worked on a PC. |
| Compute RTL | `brainstorming/conv0/arch3_ws_tpu_27x26/rtl/`: a **27×26 weight-stationary systolic array** (`ws_pe` → `ws_column` → `ws_array` → `ws_mxu`, with input skew). That is 702 signed INT8 MACs with INT32 partial sums. |
| Wrapper RTL | `ws_axi_top` and friends: an AXI-Lite/AXI-Stream **single-tile engine**. One call loads one 27×26 weight tile and 1–64 input vectors and returns the raw INT32 dot products. |
| What the tile engine could *not* do | No convolution windowing or padding. No accumulation across tiles. No bias, requantization, ReLU, residual add, pooling or dense. No storage of activations between layers. The host had to do im2col, split every layer into 27-term × 26-channel tiles, sum partial results and requantize. |
| Data movement | The loader unpacked **1 byte per clock**. The output packer sent **1 INT32 per clock**. Modeled tile time was 38–45 µs for 64 vectors, of which only 1.46 µs was compute. |
| Implementation | Routed at 100 MHz: 702 DSP, 33,339 LUT, 85,605 FF, 9 BRAM36. **95.08 % of CLBs occupied**, setup WNS +0.184 ns. |
| Board | Bitstream and XSA existed. A bare-metal A53 test (`cpu/tpu_test.c`) was written but never run on the board. **No Linux driver and no FPGA inference had ever been run on the KV260.** |

*Model estimate:* running the full network through the old tile engine needs about **752 tile transactions per frame**. At the 38–45 µs modeled per transaction, that is ≈ **29–34 ms per frame** of FPGA time alone, before the host's im2col and accumulation work.

---

## 2. What we built in RTL

### 2.1 Approach

We kept the proven compute core and replaced everything around it:

* **Reused unchanged:** `ws_pe`, `ws_column`, `ws_array`, `ws_skew`, `ws_mxu` and `ws_pkg`, the 27×26 array. Their historical testbenches were re-run first and pass 4/4 (`evidence/sim/legacy_regression.log`). Their SHA-256 hashes are recorded in `hardware/BUILD_INFO.txt`.
* **Replaced:** the single-tile AXI wrapper (`ws_axi_*`, `ws_axis_loader`, `ws_tile_engine`, `ws_axis_output`). It is now a full-network engine that keeps all weights and intermediate activations **on chip** and executes a small program, one instruction per layer.

### 2.2 Block diagram

```mermaid
flowchart LR
  subgraph PS["Zynq UltraScale+ PS (4x Cortex-A53, Linux)"]
    APP["Python app<br/>crop, resize, quantize"] --> DRV["r8accel.ko<br/>ioctl driver"]
  end
  DRV -- "AXI-Lite regs<br/>0xA000_0000" --> REGS
  DRV -- "dmaengine" --> DMA["AXI DMA 0xA001_0000<br/>256-bit streams"]
  DMA -- "S_AXIS: program, weights,<br/>params, frame" --> LOADER
  DUMP -- "M_AXIS: layer dumps" --> DMA
  subgraph ACC["r8_axi_top (PL, 100 MHz)"]
    REGS["AXI-Lite registers<br/>counters, watchdog, IRQ"]
    LOADER["S_AXIS loader<br/>1 beat (32 B) per clock"]
    DUMP["M_AXIS dump"]
    subgraph CORE["r8_core"]
      SEQ["Program sequencer<br/>CONV / ADD / POOL / END"]
      WMEM["Weight URAM<br/>12,288 x 26 B<br/>311 tiles"]
      AMEM["Activation URAM<br/>4 buffers x 1024 x 26 B"]
      FEED["Window feeder<br/>3x3 / 1x1, stride 1/2,<br/>SAME zero padding"]
      MXU["ws_mxu 27x26<br/>(unchanged)"]
      ACCU["26 INT32 cross-K<br/>accumulator banks (BRAM)"]
      PPU["PPU: 26-lane requantizer<br/>bias, x mult, round, shift,<br/>ReLU, residual add, pool"]
      PMEM["Channel params<br/>bias / mult / shift"]
    end
  end
  LOADER --> WMEM & AMEM & PMEM & SEQ
  AMEM --> FEED --> MXU --> ACCU --> PPU --> AMEM
  WMEM --> MXU
  PMEM --> PPU
  AMEM --> DUMP
```

### 2.3 New and modified RTL files ([`../rtl/`](../rtl/))

| File | Lines | Status | What it does |
| --- | --- | --- | --- |
| `r8_core.sv` | 606 | **new** | The full-network engine: program sequencer, weight/activation/parameter memories, window feeder, cross-K accumulators, and PPU control for ADD and POOL. |
| `r8_ppu.sv` | 92 | **new** | A 26-lane requantizer: `(acc + bias) × mult` (64-bit), round-half-away, variable right shift, ReLU/INT8 saturation or wide output, optional addend (for the residual add). |
| `r8_axi_top.sv` | 336 | **new** (replaces `ws_axi_top`/`ws_axi_regs`/`ws_axis_loader`/`ws_axis_output`/`ws_tile_engine`) | AXI4-Lite register file and a **one-beat-per-clock** S_AXIS loader with TKEEP/TLAST checking and drain-on-error. Also the M_AXIS dump with backpressure-safe FIFO, an MMIO-only load path, PEEK/RESULT registers, hardware counters, watchdog and level IRQ. |
| `r8_axi_bd.v` | 105 | **new** (replaces `ws_axi_bd.v`) | Verilog wrapper so IP Integrator can instantiate the SystemVerilog top. |
| `r8_pkg.sv` | 38 | **new** | Sizes: 27×26 array, 4 activation buffers, memory depths, interface ID `0x52384E01`. |
| `r8_sdp_ram.sv` | 51 | **new** | Inference template for simple-dual-port RAM with a 2-cycle read latency, mapped to URAM/BRAM. |
| `ws_*.sv` (6 files) | – | **unchanged** | The 27×26 weight-stationary array, in `brainstorming/conv0/arch3_ws_tpu_27x26/rtl/`. |

### 2.4 Key design decisions and modifications

1. **Keep everything on chip.** All 311 weight tiles (8,397 rows × 26 B) live in 12 URAMs and are loaded **once**. Intermediate activations ping-pong among 4 on-chip buffers of 1,024 words × 26 channels. The residual-branch input stays in its buffer until the add consumes it. Per frame, only the 32 KiB input frame goes in and 10 bytes come out.
2. **Program-driven, not hard-wired.** `model/r8hw.py` compiles the 14 exported layer descriptors into **15 instructions** (CONV, ADD, POOL, END). These encode shapes, strides, padding, buffer numbers and weight/param base addresses. The RTL has no knowledge of ResNet-8 itself. Truncated runs (`RUN_MAX`) let the host dump any intermediate layer, which is how per-layer correctness is checked on the board.
3. **Convolution mapping onto the 27×26 array.** One **pass** streams every output position of a layer through one 27×26 weight tile. That tile holds one kernel tap (ky, kx), one group of up to 26 input channels (rows) and 26 output channels (columns). The loop order is `ocg → ky → kx → icg`.
   - The window feeder reads **one 26-channel activation word per clock**, so the array is fed every cycle.
   - Out-of-bounds taps read as zero. This implements TensorFlow SAME padding, including the bottom/right-only padding of the stride-2 layers.
   - Partial sums from every pass are added into **26 per-column INT32 accumulator banks**, so the reduction across K stays in the PL.
   - After the last pass, the PPU applies bias, multiplier and shift and writes INT8 results back into an activation buffer.
4. **Weight double-buffering.** While one pass streams, the next tile is shifted into the array's `w_next` registers behind a 30-vector guard, so weight loading overlaps compute. The array is fed on **81.5 %** of all cycles of a frame (56,324 of 69,100).
5. **Residual add, pooling and dense reuse the same hardware.**
   - **ADD** runs in two PPU phases. Branch A is requantized to a wide INT32 into the accumulators; branch B is requantized and added, then ReLU and saturation are applied. This matches the golden model exactly: no clipping happens before the add.
   - **POOL** sums the 64 positions per channel and requantizes.
   - **Dense 104→10** is a 1×1 convolution on a 1×1 image with four input-channel groups.
6. **Faster, safer interface.**
   - The loader takes a full 256-bit DMA beat per clock, 32× the old one byte per clock.
   - Errors (bad TKEEP or TLAST, stray beats, bad instruction fields, watchdog, PC overflow) are latched in an ERROR register and the stream is drained, so DMA never hangs.
   - SOFT_RESET recovers while **keeping all loaded parameters**.
   - The full register and packet contract is in [`INTERFACE.md`](INTERFACE.md) (interface version 1).
7. **SoC changes** (`scripts/build_r8_soc.tcl`):
   - Same base addresses as before.
   - AXI DMA in simple mode with 256-bit streams.
   - Accelerator and DMA at 100 MHz (`pl_clk0`). HP0 at 128-bit/200 MHz through SmartConnect.
   - **HPM0_FPD widened to 128 bits** to match the Kria overlay's `config-afi` setting. A 32-bit setting garbles register reads under Linux.
   - Three interrupts (MM2S, S2MM, accelerator) concatenated into `pl_ps_irq0`.

### 2.5 Resources and timing (Vivado 2024.2, routed, `xck26-sfvc784-2LV-c`)

| | Old tile engine | **New full-network SoC** (accelerator alone) |
| --- | --- | --- |
| LUT | 33,339 | **30,616** (23,595) |
| FF | 85,605 | **47,748** (35,236) |
| DSP | 702 | **811** (811: 702 array + PPU/requant) |
| BRAM36 | 9 | **37** (28) |
| URAM | 0 | **12** (12) |
| Occupied CLBs | 95.08 % | **46.3 %** |
| Setup WNS / hold WHS | +0.184 / +0.010 ns | **+1.260 / +0.010 ns** |
| On-chip power (vectorless estimate) | – | 3.24 W (2.94 W dynamic) |

The new design does much more work yet uses fewer LUTs and FFs and half the CLBs. That is because storage moved from flip-flops into URAM/BRAM and the wide unpacking muxes were removed. CDC: the only crossings are inside the SmartConnect clock converter (200→100 MHz). DRC: advisory warnings only. Reports are in [`../hardware/reports/`](../hardware/reports/).

### 2.6 How the RTL was verified before going to hardware

1. **Tiled Python model** (`model/r8hw.py`, `HwModel`). An instruction-accurate model of the exact tiling, accumulation and requantization. It matched `IntegerModel.run` on 7 frames × 14 layers, all 186,498 intermediate bytes (`evidence/sim/check_hw_model.log`).
2. **XSim full-network testbench** (`tb/tb_r8_axi_top.sv`). It drives AXI-Lite and AXI-Stream like the DMA and runs 4 distinct frames: sample, edge, checker, noise. It checks **all 7,173 activation words written per frame** against the golden fixtures, plus logits via registers and M_AXIS. It also covers backpressure on dumps, TKEEP/TLAST errors, watchdog, soft reset mid-run and warm reruns (`evidence/sim/sim_tb_r8_axi_top_4frames.log`). Simulated cycle count: 69,100 per frame, the same number later measured on silicon.
3. **Legacy regression.** The original array testbenches still pass with the unchanged `ws_*` files.

---

## 3. Host software: how we worked it out and how it works now

### 3.1 Choosing the software path

The KV260 runs **Kria Ubuntu 22.04** (kernel `5.15.0-1075-xilinx-zynqmp`) on its four Cortex-A53 cores. We inspected the board first: kernel, `xmutil`/dfx-mgr, the FPGA manager, and the Xilinx AXI DMA driver. Since the OS already had everything needed, we used standard Linux pieces **instead of Vitis**:

| Need | Solution |
| --- | --- |
| Put our bitstream into the FPGA at runtime | dfx-mgr app `r8accel` (`r8_kv260.bit.bin` + device-tree overlay + `shell.json`), loaded with `xmutil loadapp r8accel` |
| Tell Linux what is in the PL | `sw/overlay/r8_kv260.dtso`: accelerator registers, AXI DMA channels (`xlnx,axi-dma-1.00.a`), the 3 interrupts and clocks |
| Move data | The kernel's own `xilinx_dma` dmaengine driver |
| Safe user access, DMA-able buffers, timeouts | Our small platform driver `sw/kernel/r8accel.c` (446 lines), exposing `/dev/r8accel` |
| Application | Python (NumPy, Pillow, OpenCV are all preinstalled on the board) through `ioctl` |

Vitis is only needed for bare-metal programs, HLS or the XRT runtime, and none of those are used. The bare-metal test from the old project was not needed for bring-up.

### 3.2 The driver (`r8accel.ko`)

- It allocates **coherent DMA buffers** on the DMA channel's device, so user pointers are never handed to hardware.
- It maps the register window.
- It offers these ioctls:

| ioctl | Purpose |
| --- | --- |
| `LOAD` | Copy a blob (program, weights, params or activations) from the user into the DMA buffer, arm the loader, MM2S, and wait for LOAD_DONE |
| `INFER` | One-call inference: frame (3,072 B) → pack 1,024 beats → MM2S → START → wait for the RUN_DONE IRQ → read RESULT (logits) |
| `RUN` | Run from `start_pc` for `max_instr` instructions (used for per-layer checks) |
| `DUMP` | Arm the dump, S2MM N activation words, copy them to the user |
| `RESET`, `RDREG`/`WRREG` | Soft reset and register access |

Every wait has a timeout. On timeout or error the driver terminates the DMA channels and issues SOFT_RESET, and the weights stay loaded. All of these are tested on the board.

### 3.3 Per-frame flow

```mermaid
sequenceDiagram
  participant App as Python app (A53)
  participant K as r8accel.ko
  participant D as AXI DMA
  participant F as FPGA r8_core
  Note over App,F: once: program 15 beats + weights 8,397 beats + params 572 beats (287 KB, ~29 ms)
  App->>App: centre crop, LANCZOS 32x32, quantize (q = round(x*127/255))
  App->>K: ioctl(INFER, 3,072-byte frame)
  K->>D: MM2S 1,024 beats (32 KiB) -> activation buffer 0
  K->>F: START
  F->>F: 15 instructions, 69,100 cycles (0.691 ms)
  F-->>K: RUN_DONE interrupt
  K->>F: read RESULT0..2
  K-->>App: 10 INT8 logits + cycle counters
  App->>App: argmax / softmax for display
```

### 3.4 Bring-up problems found on the real board and their fixes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `xilinx-vdma: unable to request IRQ (-EBUSY)` | The base Kria device tree has a `generic-uio` node `fabric@a0000000` that claims PL IRQ 0 and our register window | The install script unbinds it at runtime (not persistent) and binds the DMA |
| Kernel warning: 3,264-byte stack frame | Frame staging buffer on the stack | Moved into the device struct, which the mutex protects |
| `Image.Resampling` missing | The board has Pillow 9.0 | `pil_compat()` aliases the identical LANCZOS filter |
| Per-layer self-test "FAIL block1_conv2" | **Test harness bug**: buffer 0 (the input) is reused by a later layer, and truncated runs didn't reload the frame | Reload the frame before every truncated run; the hardware was correct |
| Apps needed `sudo` | `/dev/r8accel` was root-only | The install script gives group `video` access (runtime only) |
| 21 ms preprocessing for a 480×320 photo | `Image.fromarray` on a non-contiguous NumPy crop | Make the crop contiguous first: identical output on 106 images, 3× faster (640×480: 45 → 14 ms) |

### 3.5 User-space programs ([`../sw/app/`](../sw/app/))

| Program | Purpose |
| --- | --- |
| `r8board.py` | Python binding of the driver (ioctl structs, parameter upload, `infer`, `run`, `dump`) |
| `r8_demo.py` | **Interactive demo shell**: class names, random images, your own files, whole test set, `bench`, `serve` (HTML report) |
| `r8_classify.py` | Visual per-image cards in the terminal: input with crop box, 32×32 FPGA input, 10 probability bars, timing breakdown, hardware counters, golden check. Also accuracy, confusion matrix, annotated PNGs and an HTML report |
| `r8_bench.py` | CPU-only vs FPGA benchmark (5 backends, 100 images, bit-exactness checked) |
| `r8_layers.py` | Layer-by-layer FPGA vs CPU comparison with per-layer dumps |
| `r8_selftest.py` | Board self-test: per-layer dumps, 7 frames × N runs, MMIO path, forced watchdog fault and recovery, DMA throughput |
| `r8_camera.py` | USB webcam demo (`--camera 0`), video file, or single image |
| `r8_view.py` | Terminal PNG viewer for SSH sessions |
| `cpu_ref/r8cpu.c/.py` | The CPU-only baselines: C (gcc -O3, OpenMP) and NumPy GEMM, both bit-exact |

---

## 4. Results

### 4.1 Correctness

| Check | Result |
| --- | --- |
| Per-layer tensors on the board: all 14 layers dumped through S2MM | **bit-exact** |
| Logits, 7 synthetic and real frames × 200 runs on the board | **bit-exact on every run** |
| 100 CIFAR-10 test images + `sample.png` | **101/101 bit-exact**, top-1 accuracy **86/100** (the frozen model's own accuracy; the FPGA adds no error) |
| All 4 CPU baselines vs golden | bit-exact |
| Forced watchdog fault → reset → warm rerun | recovers, bit-exact, no parameter reload |

### 4.2 Whole-network speed: CPU only vs FPGA

On the board, 100 images. Network = INT8 frame in memory → 10 logits in memory; the FPGA figure includes the driver, DMA and result read. End-to-end adds crop, resize and quantize. Source: `evidence/board/r8_bench.md`.

| Backend | Network median | p95 | End-to-end | Frames/s | GOP/s | FPGA faster by |
| --- | --- | --- | --- | --- | --- | --- |
| **FPGA (this design)** | **0.840 ms** | 0.922 ms | **1.35 ms** | **1181** | 77.6 (94.2 PL only) | – |
| C, 4× A53 cores (OpenMP) | 13.09 ms | 14.07 ms | 13.83 ms | 75 | 4.97 | **15.6×** |
| C, 1× A53 core | 37.74 ms | 38.63 ms | 38.46 ms | 26 | 1.73 | 45× |
| NumPy integer reference | 283 ms | 285 ms | 285 ms | 3.5 | 0.23 | 337× |
| NumPy float32 GEMM | 343 ms | 343 ms | 343 ms | 2.9 | 0.19 | 408× |

* **The fair baseline is the 4-core C.** It does the same INT8 arithmetic, compiled for the A53 and parallelized. It is auto-vectorized, not a hand-tuned NEON library such as XNNPACK, which might be 2–3× faster still.
* **The CPU is free during FPGA inference.** The app process used 16 % of one core, because it sleeps until the interrupt. The 4-core C run used 379 %.
* **Cold start:** 287,488 B of parameters are uploaded once in 28.9 ms. The weights' DMA itself takes 0.11–0.20 ms, at 1.7–2.4 GB/s.

### 4.3 Layer-by-layer comparison

FPGA columns are pure PL compute from the hardware cycle counters at 100 MHz. CPU columns are the same layer timed in the C and NumPy models. Source: `evidence/board/r8_layers.md`.

| Layer | Output | MACs | PL cycles | PL µs | Array utilization | C 1-core ms | C 4-core ms | NumPy ms | FPGA vs C 4-core | Bit-exact |
|---|---|---|---|---|---|---|---|---|---|---|
| conv0 | 32x32x26 | 718,848 | 10,385 | 103.8 | 10% | 2.40 | 0.94 | 8.3 | 9.1× | ✓ |
| block1_conv1 | 32x32x26 | 6,230,016 | 10,385 | 103.8 | 85% | 6.68 | 2.01 | 34.9 | 19.4× | ✓ |
| block1_conv2 | 32x32x26 | 6,230,016 | 10,385 | 103.8 | 85% | 6.69 | 2.00 | 34.0 | 19.3× | ✓ |
| block1_add | 32x32x26 | – | 2,082 | 20.8 | – | 0.56 | 0.56 | 3.7 | 26.8× | ✓ |
| block2_conv1 (s2) | 16x16x52 | 3,115,008 | 5,406 | 54.1 | 82% | 3.44 | 1.12 | 20.1 | 20.6× | ✓ |
| block2_conv2 | 16x16x52 | 6,230,016 | 10,032 | 100.3 | 88% | 5.84 | 1.74 | 55.0 | 17.3× | ✓ |
| block2_shortcut (1×1 s2) | 16x16x52 | 346,112 | 1,294 | 12.9 | 38% | 1.11 | 0.51 | 4.2 | 39.2× | ✓ |
| block2_add | 16x16x52 | – | 1,058 | 10.6 | – | 0.35 | 0.35 | 2.1 | 33.2× | ✓ |
| block3_conv1 (s2) | 8x8x104 | 3,115,008 | 5,468 | 54.7 | 81% | 3.09 | 1.03 | 29.1 | 18.9× | ✓ |
| block3_conv2 | 8x8x104 | 6,230,016 | 10,148 | 101.5 | 87% | 5.35 | 1.62 | 84.4 | 16.0× | ✓ |
| block3_shortcut (1×1 s2) | 8x8x104 | 346,112 | 1,308 | 13.1 | 38% | 0.81 | 0.41 | 3.6 | 31.0× | ✓ |
| block3_add | 8x8x104 | – | 546 | 5.5 | – | 0.25 | 0.25 | 1.4 | 46.7× | ✓ |
| avgpool | 1x1x104 | – | 275 | 2.8 | – | 0.74 | 0.73 | 0.5 | 267× | ✓ |
| logits (dense) | 1x1x10 | 1,040 | 322 | 3.2 | – | 0.51 | 0.52 | 0.5 | 162× | ✓ |
| **total** | | **32,562,192** | **69,094** | **690.9** | **67%** | 37.83 | 13.80 | 281.7 | **20.0×** | **all ✓** |

What the table shows:
* **The 3×3 convolutions with ≥26 input channels keep the array 81–88 % busy** and run 16–21× faster than 4 CPU cores. They are 75 % of all PL cycles. The ceiling is 26/27 = 96 %, because row 27 of the array is unused when a tile holds one tap of 26 channels.
* **conv0 is the outlier at 10 %.** It has only 3 input channels (RGB), so each tap uses 3 of the 27 array rows, yet it still needs one clock per output position per tap: 9 × 1,024 + overhead ≈ 10.4k cycles. Packing all 27 RGB taps into one tile (27 rows = 3×3×3) would cut it to about 1/9. That is the single biggest remaining optimization, worth about 9 k cycles (13 % of the frame).
* **The 1×1 stride-2 shortcuts reach 38 %.** They are short passes (256 or 64 positions), so pipeline fill and drain overhead dominates.
* **Add, pool and dense run in the PPU.** They take 6 % of PL time.
* The per-layer cycles sum to 69,094. The other 6 cycles of the 69,100 single run are the END instruction.

### 4.4 Peak vs achieved

| | Value |
| --- | --- |
| Theoretical peak (702 MACs × 2 ops × 100 MHz) | 140.4 GOP/s |
| Achieved inside the PL (32.56 M MACs / 0.691 ms) | **94.2 GOP/s (67 %)** |
| Achieved including Linux driver and DMA (0.840 ms) | 77.6 GOP/s |
| Best CPU (C, 4 cores) | 4.97 GOP/s |

---

## 5. Remaining work and known limits

* **USB camera demo.** The code (`r8_camera.py`) is ready, but it has not been run because no camera was attached. See [`RUN_DEMO.md`](RUN_DEMO.md).
* **Not persistent across reboot (by design, to avoid changing boot configuration).** After a reboot, `install_on_kv260.sh` must be run again. It reloads the bitstream app and module, unbinds the conflicting UIO node and sets permissions.
* **Performance headroom:**
  - conv0 tap packing (≈ −13 % of cycles);
  - a 200 MHz accelerator clock: the routed design has +1.26 ns of setup slack at 100 MHz, so this would need a timing-closure effort;
  - batching frames to hide the ~0.15 ms per-frame driver overhead.
* **Lint:** slang reports style-only warnings in the new RTL. They were left untouched so the RTL hashes still match the routed bitstream.
