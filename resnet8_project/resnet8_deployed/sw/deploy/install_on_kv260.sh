#!/usr/bin/env bash
# Run ON the KV260 (Ubuntu 22.04, Kria kernel) from the copied resnet8_project tree:
#   sudo ./resnet8_deployed/sw/deploy/install_on_kv260.sh
# Installs the dfx-mgr app "r8accel" (bitstream + overlay) under /lib/firmware/xilinx,
# builds r8accel.ko for the running kernel, loads the app and the module.
# It does not change the boot configuration: the app is loaded on demand with
# xmutil and is gone after reboot until loaded again.
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"      # resnet8_deployed
app=/lib/firmware/xilinx/r8accel
echo "kernel: $(uname -r)"; cat /etc/os-release | grep PRETTY_NAME || true
command -v dtc >/dev/null || apt-get install -y device-tree-compiler
command -v xmutil >/dev/null || { echo "xmutil missing: install xlnx-firmware/dfx-mgr (Kria Ubuntu)"; exit 1; }
if [[ ! -d /lib/modules/$(uname -r)/build ]]; then
  apt-get install -y build-essential "linux-headers-$(uname -r)"
fi
(cd "$here/hardware" && sha256sum -c --ignore-missing SHA256SUMS)
mkdir -p "$app"
dtc -@ -I dts -O dtb -o "$app/r8_kv260.dtbo" "$here/sw/overlay/r8_kv260.dtso"
cp "$here/hardware/r8_kv260.bit.bin" "$app/r8_kv260.bit.bin"
cp "$here/sw/overlay/shell.json" "$app/shell.json"
make -C "$here/sw/kernel"
xmutil unloadapp || true
xmutil loadapp r8accel
sleep 1
# The Kria Ubuntu base device tree has a generic-uio "fabric@a0000000" node that
# holds pl_ps_irq0[0] (SPI 89, non-shared) and overlaps our register window.
# Release it at runtime (not persistent) so xilinx_dma can take its IRQ.
if [[ -e /sys/bus/platform/drivers/uio_pdrv_genirq/a0000000.fabric ]]; then
  echo a0000000.fabric > /sys/bus/platform/drivers/uio_pdrv_genirq/unbind
fi
if [[ ! -e /sys/bus/platform/drivers/xilinx-vdma/a0010000.dma ]]; then
  echo a0010000.dma > /sys/bus/platform/drivers/xilinx-vdma/bind
fi
rmmod r8accel 2>/dev/null || true
insmod "$here/sw/kernel/r8accel.ko"
sleep 0.5
# Let members of "video" (the default Kria user is one) use the accelerator without sudo. Runtime only.
chgrp video /dev/r8accel && chmod 0660 /dev/r8accel
dmesg | grep -iE "r8accel|xilinx-vdma|axi-dma|fpga" | tail -n 20
ls -l /dev/r8accel
echo "Next: cd $here/sw/app && python3 r8_selftest.py --repeat 200   (or python3 r8_classify.py <images>)"
