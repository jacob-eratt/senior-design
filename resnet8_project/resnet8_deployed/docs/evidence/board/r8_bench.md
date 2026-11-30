# ResNet-8 on KV260: CPU-only vs FPGA

ZynqMP KV260 revB, Ubuntu 22.04.4 LTS, kernel 5.15.0-1075-xilinx-zynqmp, 4x Cortex-A53 @ 1333 MHz (userspace), PL 100 MHz, bitstream sha256 `2448c24b61055229`. 100 images, 32,562,192 MACs/frame. All backends produce bit-identical logits.

| Backend | Network median | Network p95 | End-to-end median | Frames/s | GOP/s | CPU busy | FPGA speedup | Bit-exact |
|---|---|---|---|---|---|---|---|---|
| FPGA (this design) | 0.840 ms | 0.922 ms | 1.350 ms | 1180.7 | 77.56 | 16% | 1.0x | 100/100 |
| C, 4x A53 cores | 13.090 ms | 14.066 ms | 13.832 ms | 75.4 | 4.97 | 379% | 15.6x | 100/100 |
| C, 1x A53 core | 37.745 ms | 38.633 ms | 38.463 ms | 26.4 | 1.73 | 100% | 45.0x | 100/100 |
| NumPy float32 GEMM | 342.532 ms | 343.065 ms | 343.350 ms | 2.9 | 0.19 | 100% | 407.9x | 10/10 |
| NumPy integer ref | 282.942 ms | 284.907 ms | 284.879 ms | 3.5 | 0.23 | 100% | 337.0x | 10/10 |

FPGA PL run: 69,100 cycles = 0.691 ms (94.2 GOP/s, 67% MAC utilisation). Cold parameter upload 28.9 ms.

Timer boundaries: (time.perf_counter on the A53):   network     quantized INT8 32x32x3 frame in memory -> 10 INT8 logits in memory.               For fpga this includes the ioctl, frame packing, MM2S DMA, PL run and result read.   end-to-end  decoded RGB image -> class index, adding centre crop + LANCZOS resize + quantize.   throughput  back-to-back frames over the whole image set, one process, frames/s.
