# AI engineering record

Agent: ChipAgents. Host: Windows 11 with WSL2. Tools: Vivado/XSim 2024.2 (SW Build 5239630), bootgen 2024.2, Python 3.12 (`.venv-resnet`, NumPy, Pillow). Worktree: `.vivado/publish_test_interface` on branch `test_interface`. The user authorized XSim simulation and Vivado builds, board access over SSH and, at the end, publishing to GitHub on the new branch `resnet8-deployed` (based on `test_interface` @ 54497b6). The development folder `r8_fpga/` was renamed `resnet8_deployed/` for publishing.

## Agent-written components
- `model/r8hw.py`: compiler from layer descriptors to a program plus tiled weight and parameter images, the instruction-level hardware model and the beat encoders. Also `frames.py`, `check_hw_model.py` and `gen_fixtures.py`.
- `rtl/r8_pkg.sv`, `r8_sdp_ram.sv`, `r8_ppu.sv`, `r8_core.sv`, `r8_axi_top.sv` and `r8_axi_bd.v`. The `ws_*` MXU is reused unchanged.
- `tb/tb_r8_axi_top.sv` and the scripts `xsim_run.sh`, `legacy_regression.sh`, `sim_r8.sh`, `build_r8_soc.tcl` and `build_r8_soc.sh`.
- `sw/kernel/r8accel.c` with its uapi header and Makefile, `sw/overlay/r8_kv260.dtso` with `shell.json`, the apps `sw/app/r8board.py`, `r8_selftest.py` and `r8_camera.py`, and `sw/deploy/install_on_kv260.sh`.

## Failures and fixes
1. **XSim plusargs.** `cmd.exe` split them at `=`, so `VEC_DIR=` broke. Fix: the vectors are copied into `<run>/tb/vectors`.
2. **Historical `tb_ws_axi_top` failed at first** ("Result 0 mismatch"). This was isolated to an XSim 2024.2 miscompile: two automatic-function calls in one expression made `golden(0,0)` return 301752 instead of 67620. A reproducer is in `docs/evidence/xsim_function_bug_repro.sv`. The DUT value was correct. The test passed when run from a sed-patched copy that uses temporaries, and the historical file was not modified. Lesson applied to new TBs: one function call per expression.
3. **Tiled model off by one in the residual add.** NumPy object-array shifts caused it. Fix: exact int64 arithmetic (|p| < 2^62).
4. **New TB:**
   - The AXIS driver kept TVALID high through gaps, which duplicated beats. Fixed.
   - The POOL field check compared against `8'(1024)` = 0, which raised a spurious E_FIELDS. RTL fixed.
   - An XSim kernel crash came from a block-local declaration in a polling loop. Restructured.
   - XSim treated `"\r"` as `r`, which truncated `checker` to `checke`. The missing fixture was silently skipped and the run reused the previous frame. Fixed with a byte compare, and fixtures are now required: the TB stops with a fatal error if one is missing. The 4-frame run was then repeated, and all 4 frames are now genuinely distinct.
5. **Build restart.** The first Vivado build was cancelled to switch HPM0_FPD from 32 to 128 bits. The Kria overlays' `config-afi <14 0xa00>` sets 128-bit, and a 32-bit setting would garble register reads under Linux. The orphaned `vivado.exe` was killed with `taskkill`.

## Board bring-up (KV260, Ubuntu 22.04.4, kernel 5.15.0-1075-xilinx-zynqmp)
Human step: the owner provided SSH credentials. The agent installed a dedicated ed25519 key (password used once, never stored) and copied `r8_fpga` and `live_demo` with tar/scp.
6. The module build warned about a 3,264-byte stack frame (3 KiB frame staging). Fix: the buffer moved into the device struct, which the mutex protects.
7. `xilinx-vdma: unable to request IRQ 61 (-EBUSY)`. The base device tree node `fabric@a0000000` (`generic-uio`) owns pl_ps_irq0[0], non-shared. Fix: the install script unbinds it at runtime and binds `a0010000.dma`. This is not persistent.
8. The board has Pillow 9.0.1, which lacks `Image.Resampling`. Fix: `r8hw.pil_compat()` aliases the identical LANCZOS filter. `live_demo` is unchanged.
9. The first board self-test reported "FAIL layer block1_conv2". The cause was a harness bug: buffer 0 (the input) is reused for block1_conv1's output, and truncated runs did not reload the frame. Fixed by reloading before every truncated run. The hardware was correct; conv0 and block1_conv1 had already matched.
10. Result: everything passes on silicon. Evidence is in `docs/evidence/board/`.

11. Manual-image path (no camera): `r8_classify.py` (batch files/dirs, annotated PNGs, CSV, CPU timing), `make_cifar_samples.py` and the host wrapper `classify_on_board.sh`. The install script now gives group `video` access to `/dev/r8accel` at runtime (the owner approved one sudo `chgrp` on the running board), so the apps run without sudo. The first annotated image clipped its timing text; fixed by shortening it. Result: 101/101 bit-exact, 86/100 CIFAR top-1, CPU 283.6 ms against 1.53 ms FPGA end to end.

12. Visual and interactive tools: `r8_viz.py` (ANSI 24-bit half-block images, probability/timing bars, confusion matrix, HTML report), `r8_demo.py` shell, `r8_view.py`, and a rewritten `r8_classify.py`. An ANSI-to-PNG reconstruction showed the crop outline vanishing when downscaled; fixed by drawing it after scaling.
13. Preprocessing profile: `Image.fromarray` on a non-contiguous crop slice cost 14.5 ms of 21 ms for a 480×320 image. `r8_camera.center_input` now makes the crop contiguous first. Output is identical to `classify.center_input` on 106 images from 32×32 to 1920×1080, and `r8_bench.py` checks this on every run. A 640×480 frame drops from 45 ms to 14 ms.
14. CPU baselines in `cpu_ref/`: C kernels (gcc -O3 -mcpu=cortex-a53, OpenMP) and an exact float32 im2col GEMM. All 15 compared tensors matched bit-for-bit. Benchmark: FPGA 0.840 ms network-only against C 13.09 ms (4 cores) and 37.74 ms (1 core), and the NumPy reference at 283 ms.

15. Layer-by-layer comparison `r8_layers.py`. Program prefixes are run and S2MM-dumped on the board. Δ`RUN_CYCLES` per layer is compared with C (1/4 cores) and NumPy per-layer times. All 14 layers are bit-exact. Per-layer cycles sum to 69,094 of the 69,100 full run (6 cycles are END). 3×3 convs reach 81–88 % array utilisation; conv0 reaches 10 % (3 input channels).
16. Publishing: renamed `r8_fpga` → `resnet8_deployed` and grouped evidence into `docs/evidence/{sim,build,board}`. Wrote `PROJECT_REPORT.md`, `RUN_DEMO.md` and `SLIDES.md`. Every RUN_DEMO command was re-run on the board from the new path: self-test without sudo, the demo tools, and the host wrapper. `build_r8_soc.tcl` was left untouched, including its old-path comment, so its recorded hash still matches; all RTL, Tcl and bitstream hashes were re-verified.

## Not verified yet
- USB camera demo: no camera was attached (`/dev/video*` absent). Human step: plug a UVC camera (and DisplayPort for the window) into the KV260.
- A standalone Vitis A53 bare-metal test for the new XSA has not been written. The MMIO load path (`MMIO_DATA`) and `RESULT` registers allow a DMA-free bring-up from any environment.
- Lint (slang) reports style-only warnings in the new RTL: signed/unsigned comparisons against parameters, enum/logic case comparisons and useless casts. They were left unchanged so the RTL hashes in `hardware/BUILD_INFO.txt` still match the routed bitstream.
