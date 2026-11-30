# resnet8_deployed: full INT8 ResNet-8 on the AMD KV260 FPGA

The complete frozen CIFAR-10 ResNet-8 runs inside the KV260's programmable logic. A quantized 32×32×3 image goes in and 10 INT8 logits come out, bit-exact with the golden integer model. Ubuntu on the board's ARM cores drives it through a small Linux driver and Python apps.

| Result (measured on the board) | |
| --- | --- |
| FPGA compute per image | **0.691 ms** (69,100 cycles at 100 MHz, 94 GOP/s) |
| Image → answer, incl. driver + DMA | **0.84 ms** (network), **1.35 ms** (from a decoded image) |
| vs optimized C on all 4 ARM cores | **15.6× faster** (13.1 ms) |
| vs the Python reference model | 337× faster (283 ms) |
| Correctness | 14/14 layers and 101/101 images bit-exact; top-1 86/100 on CIFAR-10 test images |

## Start here

| Document | What's in it |
| --- | --- |
| [docs/RUN_DEMO.md](docs/RUN_DEMO.md) | **How to run the demo**: connect to the board, load the accelerator, run the demos, use your own images, camera, troubleshooting |
| [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) | **Full write-up**: what we started with, the RTL changes, the host software, and results (speedup, layer-by-layer, resources) |
| [docs/SLIDES.md](docs/SLIDES.md) | The same story as a slide deck (Marp markdown; export to PPTX/PDF with `npx @marp-team/marp-cli docs/SLIDES.md --pptx`) |
| [docs/INTERFACE.md](docs/INTERFACE.md) | Hardware/software contract: register map, memories, instruction format, stream rules, host transaction |
| [docs/ENGINEERING_LOG.md](docs/ENGINEERING_LOG.md) | Tools and versions, what was written, every failure and fix, human steps |

**Quick demo** (board already set up, IP may differ):
```bash
ssh ubuntu@10.248.235.83
ls /dev/r8accel || sudo ~/r8/resnet8_deployed/sw/deploy/install_on_kv260.sh   # only after a reboot
cd ~/r8/resnet8_deployed/sw/app && python3 r8_demo.py                       # type: cat, ship, bench, all, serve
```

## Folder layout

```
resnet8_deployed/
├── rtl/                 new accelerator RTL (r8_core, r8_ppu, r8_axi_top, r8_axi_bd, r8_pkg, r8_sdp_ram)
│                        + reuses the unchanged 27x26 array in ../brainstorming/conv0/arch3_ws_tpu_27x26/rtl/ws_*.sv
├── tb/                  full-network XSim testbench (tb_r8_axi_top.sv)
├── model/               r8hw.py: layer compiler, weight tiler, instruction-accurate HW model, encoders;
│                        fixture generator and model-vs-oracle check
├── scripts/             Vivado SoC build (build_r8_soc.tcl/.sh), XSim runners, legacy regression
├── hardware/            routed bitstream (.bit, .bit.bin), XSA, SHA256SUMS, BUILD_INFO.txt, all reports
├── sw/
│   ├── overlay/         device-tree overlay + shell.json (dfx-mgr app "r8accel")
│   ├── kernel/          r8accel.ko Linux driver (dmaengine, ioctls) + uapi header
│   ├── deploy/          install_on_kv260.sh (on board), classify_on_board.sh (from PC)
│   └── app/             r8board.py (driver binding), r8_demo / r8_classify / r8_bench / r8_layers /
│                        r8_selftest / r8_camera / r8_view, r8_viz.py, cpu_ref/ (C + NumPy CPU baselines)
├── test_images/         sample.png + 100 labelled CIFAR-10 test images (10 per class)
└── docs/                report, run guide, slides, interface, log, evidence/{sim,build,board}
```
**Dependency:** `../live_demo/` holds the exported model (`model/*.bin`, manifest with SHA-256 hashes) and the golden `resnet8` integer package. The code finds it at `resnet8_project/live_demo`.

## Verification gates

| Gate | Result | Evidence |
| --- | --- | --- |
| Model export hashes / CPU golden | PASS (`sample.png` → ship; every manifest SHA-256 verified) | `docs/evidence/sim/fixtures.json` |
| Historical 27×26 array testbenches (unchanged RTL) | PASS 4/4 | `docs/evidence/sim/legacy_regression.log` |
| Tiled Python model vs golden | PASS: 7 frames × 14 layers, 186,498 bytes | `docs/evidence/sim/check_hw_model.log` |
| RTL full network in XSim | PASS: 4 frames, 7,173 activation words each, plus error, backpressure, watchdog and reset cases | `docs/evidence/sim/sim_tb_r8_axi_top_4frames.log` |
| Vivado 2024.2 route + bitstream | PASS: WNS +1.260 ns, WHS +0.010 ns | `hardware/`, `docs/evidence/build/vivado_build.log` |
| Linux overlay + driver on the KV260 | PASS (Ubuntu 22.04.4, kernel 5.15.0-1075-xilinx-zynqmp) | `docs/evidence/board/` |
| Board inference | PASS: 14 per-layer dumps bit-exact, 7 frames × 200 runs bit-exact, fault recovery | `docs/evidence/board/r8_selftest_board.*` |
| 100 CIFAR-10 images on the board | PASS: 101/101 bit-exact, 86/100 correct | `docs/evidence/board/r8_classify_cifar100.*`, `r8_report_cifar100.html` |
| CPU vs FPGA benchmark | FPGA 0.84 ms vs C 13.1 ms (4 cores) | `docs/evidence/board/r8_bench.*` |
| Layer-by-layer | 14/14 bit-exact, per-layer cycles and speedups | `docs/evidence/board/r8_layers.*` |
| USB camera demo | **not run yet** (no camera attached); code ready | `sw/app/r8_camera.py` |

## Reproduce (Windows PC + WSL, Vivado 2024.2)

```bash
python model/check_hw_model.py                     # tiled model vs golden
scripts/legacy_regression.sh                       # historical array testbenches (XSim)
scripts/sim_r8.sh sample,edge,checker,noise        # full-network XSim testbench (~6 min)
scripts/build_r8_soc.sh 8                          # Vivado build -> hardware/ (~53 min)
```
The scripts default to this PC's Vivado and Python paths. Override them with `VIVADO_BIN=...` and `PYTHON=...`. The board-side install is in [docs/RUN_DEMO.md](docs/RUN_DEMO.md), sections 2 and 8.

*Provenance note:* this folder was developed as `r8_fpga/` and renamed before publishing. `hardware/BUILD_INFO.txt` and some logs still show the old path. The RTL hashes in `BUILD_INFO.txt` match the files here.
