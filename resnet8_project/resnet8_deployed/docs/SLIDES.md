---
marp: true
theme: default
paginate: true
title: Full INT8 ResNet-8 on the AMD KV260
---

<!-- Slide deck in Marp markdown. View in VS Code with the "Marp for VS Code" extension, or export:
     npx @marp-team/marp-cli docs/SLIDES.md --pptx   (or --pdf). Details: PROJECT_REPORT.md -->

# Full INT8 ResNet-8 on the AMD KV260

The whole CIFAR-10 ResNet-8 runs in the FPGA fabric. Results are bit-exact with the golden model.

- **0.69 ms** FPGA compute per image, **0.84 ms** with Linux driver + DMA
- **15.6×** faster than 4 ARM cores running optimized C, **337×** faster than the Python reference
- 14/14 layers and 101/101 test images **bit-exact**, top-1 accuracy 86/100

---

## Where we started

- A proven **27×26 INT8 weight-stationary systolic array** (702 MACs)
- Wrapped as a **single-tile engine**: one 27×26 weight tile × ≤64 vectors → raw INT32 dot products
- No convolution, accumulation, requantization, residuals or pooling. The host would do everything else
- Loader 1 byte/clock, output 1 INT32/clock, **95 % CLBs** used, WNS +0.18 ns
- Never run on the board; no Linux driver
- *Model estimate:* ~752 tile calls ≈ 29–34 ms per image + host work

---

## What we built (RTL)

| Kept unchanged | New |
| --- | --- |
| `ws_pe/column/array/skew/mxu` (27×26 array) | `r8_core.sv`: program sequencer, on-chip memories, window feeder, cross-K accumulators |
| | `r8_ppu.sv`: 26-lane requantizer, ReLU, residual add, pooling |
| | `r8_axi_top.sv`: registers, 32 B/clock loader, dump stream, errors, watchdog, IRQ |

- All **weights on chip** (311 tiles in URAM, loaded once), **activations on chip** (4 buffers)
- **15-instruction program** compiled from the exported layer descriptors (`model/r8hw.py`)
- Weight double-buffering: the array is fed **81.5 %** of cycles

---

## Hardware results (Vivado 2024.2, 100 MHz)

| | Old tile engine | New full network |
| --- | --- | --- |
| LUT / FF | 33.3k / 85.6k | **30.6k / 47.7k** |
| DSP / BRAM36 / URAM | 702 / 9 / 0 | 811 / 37 / 12 |
| CLBs occupied | 95 % | **46 %** |
| Setup slack | +0.18 ns | **+1.26 ns** |

Verified by: an instruction-accurate Python model, an XSim full-network testbench on 4 frames (every activation word checked), and the legacy array testbenches.

---

## Host software: Linux, no Vitis needed

- Kria Ubuntu 22.04 on 4× Cortex-A53
- `xmutil loadapp r8accel` loads the bitstream + **device-tree overlay** at runtime
- Kernel's **xilinx_dma** driver + our **`r8accel.ko`** (coherent DMA buffers, ioctls, timeouts, recovery)
- Python apps through `/dev/r8accel`: demo shell, visual classifier, benchmark, per-layer check, self-test, camera

Per image: crop/resize/quantize (CPU) → 32 KiB DMA → START → IRQ → 10 logits

---

## Board bring-up issues we fixed

- Base device tree's UIO node held our IRQ → install script releases it at runtime
- Driver stack frame warning → buffer moved into the device struct
- Pillow 9.0 on the board → compatibility shim (same filter)
- "Layer 3 mismatch" → **test-harness bug** (input buffer reused), not hardware
- Slow preprocessing of big photos → contiguous crop, 3× faster, identical output

---

## CPU only vs FPGA (100 images, all bit-exact)

| Backend | Latency | Frames/s | FPGA faster |
| --- | --- | --- | --- |
| **FPGA** | **0.84 ms** | **1181** | – |
| C, 4 cores | 13.1 ms | 75 | **15.6×** |
| C, 1 core | 37.7 ms | 26 | 45× |
| Python/NumPy reference | 283 ms | 3.5 | 337× |

The CPU is free during FPGA inference (16 % of one core, waiting on the interrupt). PL compute reaches 94 GOP/s, 67 % of the 140 GOP/s peak.

---

## Layer by layer (PL cycles vs CPU)

| Layer | PL µs | Array util | C 4-core ms | Speedup |
| --- | --- | --- | --- | --- |
| conv0 (3 input ch.) | 104 | 10 % | 0.94 | 9× |
| block1 conv ×2 | 104 each | 85 % | 2.0 each | 19× |
| block2/3 conv (3×3) | 54–101 | 81–88 % | 1.0–1.7 | 16–21× |
| 1×1 shortcuts | 13 | 38 % | 0.4–0.5 | 31–39× |
| add / pool / dense | 3–21 | PPU | 0.25–0.7 | 27–267× |
| **total** | **691** | **67 %** | **13.8** | **20×** |

**Next optimization:** pack conv0's 27 RGB taps into one tile, saving ~13 % of cycles.

---

## Demo

```
ssh ubuntu@<board-ip>
cd ~/r8/resnet8_deployed/sw/app
python3 r8_demo.py        # try: cat, ship, bench, all, serve
```

- Remaining: live USB-camera run (code ready)
- Step-by-step guide: `docs/RUN_DEMO.md`
