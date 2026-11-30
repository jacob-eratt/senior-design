#!/usr/bin/env bash
# Run the batch Vivado build from WSL/Git-Bash into a fresh timestamped directory,
# then hash the outputs. Usage: scripts/build_r8_soc.sh [jobs]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
vivado_bin="${VIVADO_BIN:-/mnt/c/Users/Ibrah/Desktop/Vivado/2024.2/bin}"
stamp="$(date +%Y%m%d_%H%M%S)"
build="$here/build/vivado_$stamp"
logdir="$here/build/logs"; mkdir -p "$logdir"
log="$logdir/vivado_$stamp.log"
cd "$here/build"
cmd.exe /c "$(wslpath -w "$vivado_bin")\\vivado.bat" -mode batch -nojournal -log "$(wslpath -w "$log")" \
  -source "$(wslpath -w "$here/scripts/build_r8_soc.tcl")" -tclargs "$(wslpath -w "$build")" "${1:-8}"
grep -q "R8_SOC_BUILT" "$log"
cd "$here/hardware"
cmd.exe /c "$(wslpath -w "$vivado_bin")\\bootgen.bat" -arch zynqmp -process_bitstream bin -image bitstream.bif -w on > /dev/null
sha256sum r8_kv260.bit r8_kv260.bit.bin r8_kv260.xsa > SHA256SUMS
{
  echo "build_dir: build/vivado_$stamp"
  echo "log: build/logs/vivado_$stamp.log"
  echo "vivado: $(grep -m1 "# Vivado v" "$log" | cut -c3-) $(grep -m1 "# SW Build" "$log" | cut -c3-); bit.bin via bootgen -process_bitstream bin"
  echo "date: $(date -Iseconds)"
  echo "rtl sha256:"
  (cd "$here" && sha256sum rtl/*.sv rtl/*.v ../brainstorming/conv0/arch3_ws_tpu_27x26/rtl/ws_{pkg,pe,column,array,skew,mxu}.sv scripts/build_r8_soc.tcl)
} > BUILD_INFO.txt
cat SHA256SUMS
