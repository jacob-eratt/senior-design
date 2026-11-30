# ResNet-8 demo

This demo runs the frozen INT8 ResNet-8 export on the CPU and displays its top CIFAR-10 class for a still image, video, or USB webcam crop. The white outline identifies the crop being classified. The model assigns a label to that crop. Its ten classes are airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. For the live demo, hold a printed class image or toy close to the center of the frame and use the bundled still image as a fallback. Scores are model probabilities and can be high for unfamiliar scenes.

The bundled model uses the existing repository's `resnet8-int8-v1` export. The binary loader verifies its hashes. The included image is CIFAR-10 test record 1 (ship), selected as a known-good demo input. This sample illustrates the pipeline and does not estimate live-camera accuracy.

## Run it

From this directory, use Python 3 with NumPy and Pillow. On the original Windows checkout you can use `..\..\..\..\.venv-resnet\Scripts\python.exe` in place of `python`.

```text
python classify.py --image sample.png
python classify.py --camera 0
python classify.py --video demo.mp4
python classify.py --camera 0 --headless --frames 10
```

For a new environment, install `requirements.txt` using `python -m pip install -r requirements.txt`. The camera and video modes also need OpenCV. A desktop Python environment can use `python -m pip install opencv-python`; Ubuntu on the KV260 can use the distribution's `python3-opencv`, `python3-numpy` and `python3-pil` packages with system Python. On a headless board, use `--headless` from SSH or serial and check `ls /dev/video*` for capture devices. For a local OpenCV window, use Q or Esc to exit. The displayed timer measures only inference and score calculation.

## Prepare a real frame for the existing FPGA build

```text
python prepare_conv0.py sample.png conv0_packets
```

This writes the existing wrapper's 702-byte term-major INT8 weight packet and sixteen numbered 1,728-byte input packets. Each input packet holds 64 SAME-padded 3x3x3 patches. `expected_raw.bin` contains the concatenated little-endian INT32 results in spatial order, 6,656 bytes per tile. The CPU adds the folded bias, applies the exported requantization and ReLU, and checks the resulting 26,624 INT8 bytes against the integer network reference.

The packet tool prepares fixtures on a host. To test a captured hardware frame, concatenate the sixteen returned packets in tile order and run `python prepare_conv0.py sample.png checked_packets --returned captured.bin`. The checked RTL interface still needs application code to send the prepared packets and capture the returns.

## Deployment scope

- For the immediate demo, run the full CPU classifier and show the FPGA hardware separately with the routed build or, if the board is ready, the standalone tile golden test. CPU classification on KV260 Ubuntu follows the same script once camera and Python dependencies are ready.
- For a live hybrid demo, capture frames under Ubuntu, send Conv0 patches through a Linux DMA path for this design, then run the remaining layers on the CPU. The branch's standalone A53 application uses a Vitis BSP, while the Ubuntu path needs an overlay or matching device description, a DMA driver path and DMA-safe buffers. Validate a static full frame through the FPGA before adding camera traffic.
- For full-network acceleration, reuse the array across tiled layers and keep INT32 partial sums across reduction tiles. Add bias/requantization, residual alignment and addition, pooling and dense handling, plus data orchestration. Validate intermediate layer tensors, route the integrated design and measure end to end on the board.
