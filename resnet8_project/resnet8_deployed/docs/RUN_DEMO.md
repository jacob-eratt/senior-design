# How to run the KV260 ResNet-8 demo (step by step)

Everything is already installed on the board under `~/r8/`:
- `~/r8/resnet8_deployed`: this folder
- `~/r8/live_demo`: the model and golden reference

You only need to **connect**, **load the accelerator if the board was rebooted**, and **run**.

---

## 0. What you need

* KV260 powered on, with an Ethernet cable on the same network as your PC.
* A terminal with 24-bit colour so images show properly, e.g. **Windows Terminal** (PowerShell or WSL) or the VS Code terminal.
* The board login: user `ubuntu`, with the password you set on the board. This file does not store the password.

## 1. Connect to the board

The last known IP was **`10.248.235.83`**. It can change after a reboot if the network uses DHCP.

```bash
ssh ubuntu@10.248.235.83
```
From WSL on the PC that was used for development you can also use the key login, which needs no password:
```bash
ssh -i ~/.ssh/kria_r8 ubuntu@10.248.235.83
```

**If the IP changed** (`ssh: connect ... timed out`):
* With a monitor and keyboard on the board: log in and run `hostname -I`.
* Or use the USB serial console. Plug the KV260 micro-USB into the PC; it shows up as several COM ports in Windows Device Manager → Ports, and the Linux console is usually the second one. Open it with PuTTY at **115200 baud**, press Enter, log in and run `hostname -I`.
* Or look for the board's DHCP lease on the router.

If ssh warns `REMOTE HOST IDENTIFICATION HAS CHANGED` (new IP or re-imaged board): `ssh-keygen -R <ip>`, then connect again.

## 2. Load the accelerator (needed after every reboot)

Check whether it is already loaded:
```bash
ls -l /dev/r8accel
```
* If you see `crw-rw---- 1 root video ... /dev/r8accel`, it is loaded. Go to step 3.
* If you see `No such file or directory`, the board was rebooted. Load it, about 30 s:
  ```bash
  sudo ~/r8/resnet8_deployed/sw/deploy/install_on_kv260.sh
  ```
  It checks the bitstream hashes, loads the FPGA app `r8accel` (bitstream + device tree), builds and inserts the driver, and gives your user access. The last lines should show `/dev/r8accel` and `Next: ...`.

Quick health check, about 20 s. Every line should say PASS:
```bash
cd ~/r8/resnet8_deployed/sw/app
python3 r8_selftest.py --repeat 20 --json /tmp/selftest.json
```

## 3. Run the demos

All commands run from `~/r8/resnet8_deployed/sw/app`:
```bash
cd ~/r8/resnet8_deployed/sw/app
```

### 3a. Interactive demo (best for showing people)
```bash
python3 r8_demo.py
```
Then type commands at the `r8>` prompt:

| Type | What happens |
| --- | --- |
| `cat`, `dog`, `ship`, `horse`, `truck`, `car`, `plane`, `bird`, `deer`, `frog` | A random CIFAR-10 test image of that class is classified by the FPGA. You see the image, the 10 class probabilities, the timing breakdown, hardware counters and the CPU bit-exact check |
| `random` / `next` | A random image, or the next one in order |
| `~/some_photo.jpg` | Classify your own image (any size; the centre square is used) |
| `all` | All 100 test images: table, accuracy (86/100) and confusion matrix |
| `bench` | Times the last image on FPGA vs C on 4 cores vs C on 1 core vs Python, with bars |
| `info` | Hardware counters and status registers |
| `serve` | Starts a web page with every image classified so far. Open the printed URL, e.g. `http://10.248.235.83:8000/report.html`, in your PC's browser |
| `q` | Quit |

A good 2-minute script: `cat`, `ship`, `plane`, `bench`, `all`, `serve`.

### 3b. One-shot commands
```bash
python3 r8_classify.py ../../test_images/sample.png                 # one image, full visual card
python3 r8_classify.py ../../test_images/cifar10/ --out ~/out       # 100 images + ~/out/report.html + annotated PNGs
python3 r8_bench.py                                                 # CPU-only vs FPGA benchmark (~2 min)
python3 r8_layers.py                                                # layer-by-layer FPGA vs CPU, with per-layer bit-exact check
python3 r8_selftest.py --repeat 200                                 # full self-test incl. fault recovery
```

## 4. Use your own images

* **From the internet**, on the board: `wget -O ~/dog.jpg "<image url>"`, then `python3 r8_classify.py ~/dog.jpg`.
* **From your PC**, in a *PC* terminal, not the ssh session:
  ```bash
  scp my_photo.jpg ubuntu@10.248.235.83:~/
  ```
  Then, on the board: `python3 r8_classify.py ~/my_photo.jpg`.
* **One command from the PC** (WSL, in the repo). This copies the images, classifies them and brings the results back to `./r8_results/`:
  ```bash
  cd resnet8_project/resnet8_deployed
  R8_BOARD=ubuntu@10.248.235.83 ./sw/deploy/classify_on_board.sh my_photo.jpg some_folder/
  ```
* The network only knows the 10 CIFAR classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. Keep the object centred and filling the frame.

## 5. Looking at images and results

* In the ssh terminal: `python3 r8_view.py ~/out/cat_0000_fpga.png`.
* In your PC's browser: on the board run `python3 -m http.server -d ~/out 8000`, then open `http://<board-ip>:8000/report.html`. Or use `serve` inside `r8_demo.py`.
* On a monitor plugged into the board's DisplayPort: `eog file.png` from the board's desktop.
* Copy to the PC: `scp ubuntu@<board-ip>:~/out/report.html .`

## 6. USB webcam (when you have one)

1. Plug the webcam into a KV260 USB port and check it is detected:
   ```bash
   ls /dev/video*          # expect /dev/video0
   v4l2-ctl --list-devices # optional (sudo apt install v4l-utils)
   ```
2. Headless (prints the class and timing for each frame over ssh):
   ```bash
   python3 r8_camera.py --camera 0 --headless --frames 300 --csv ~/cam.csv
   ```
3. With a DisplayPort monitor: open a terminal *on the board's desktop* and run
   `python3 r8_camera.py --camera 0`. It shows a live preview with the crop box, the FPGA class and the latency. Press `q` to quit.

## 7. Troubleshooting

| Problem | Fix |
| --- | --- |
| `/dev/r8accel: No such file` | The board was rebooted. Run step 2 |
| `Permission denied: '/dev/r8accel'` | Run `install_on_kv260.sh` again (it sets group `video`), or log out and in. Check `id` shows `video` |
| `xmutil loadapp` fails, "app already loaded" | `sudo xmutil unloadapp`, then rerun the install script |
| A run reports a timeout or error | The driver already resets the accelerator automatically. If it repeats: `sudo rmmod r8accel` and rerun the install script |
| Images look like gibberish characters | Your terminal lacks 24-bit colour. Use Windows Terminal, or add `--color never` |
| `serve` page doesn't load | Same network? Try another port: `serve 8080`. Firewalls on guest Wi-Fi may block it |
| `python3` import errors on a fresh board | `sudo apt install python3-numpy python3-pil python3-opencv device-tree-compiler build-essential linux-headers-$(uname -r)` |

## 8. Setting up a board from scratch (only if `~/r8` is gone)

On the PC, in WSL:
```bash
git clone -b resnet8-deployed git@github.com:jacob-eratt/senior-design.git
cd senior-design/resnet8_project
tar --exclude=resnet8_deployed/docs/evidence -czf /tmp/r8.tgz resnet8_deployed live_demo
scp /tmp/r8.tgz ubuntu@<board-ip>:~/
```
On the board:
```bash
mkdir -p ~/r8 && tar -xzf ~/r8.tgz -C ~/r8
sudo apt install -y python3-numpy python3-pil python3-opencv device-tree-compiler build-essential linux-headers-$(uname -r)
sudo ~/r8/resnet8_deployed/sw/deploy/install_on_kv260.sh
cd ~/r8/resnet8_deployed/sw/app && python3 r8_selftest.py --repeat 20
```
Tested with Kria Ubuntu 22.04.4, kernel `5.15.0-1075-xilinx-zynqmp`. The install script builds the driver against whatever kernel is running.

## 9. Rebuilding the hardware (optional, Windows PC with Vivado 2024.2)

From WSL in `resnet8_project/resnet8_deployed`:
```bash
VIVADO_BIN=/mnt/c/<path>/Vivado/2024.2/bin scripts/build_r8_soc.sh 8   # ~53 min; writes hardware/*.bit, .bit.bin, .xsa, reports
PYTHON=<python with numpy> scripts/sim_r8.sh sample,edge,checker,noise  # full-network XSim testbench, ~6 min
```
Then copy the new `hardware/` to the board and rerun `install_on_kv260.sh`.
