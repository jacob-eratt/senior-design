#!/usr/bin/env bash
# Regenerate fixtures and run the full-network XSim testbench.
# Usage: scripts/sim_r8.sh [frame list, default sample,edge,checker,noise]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
tpu="$here/../brainstorming/conv0/arch3_ws_tpu_27x26/rtl"
py="${PYTHON:-/mnt/c/Users/Ibrah/Desktop/ECE_364D/senior-design/.venv-resnet/Scripts/python.exe}"
frames="${1:-sample,edge,checker,noise}"
(cd "$here/model" && "$py" gen_fixtures.py --frames "$frames")
"$here/scripts/xsim_run.sh" tb_r8_axi_top --vectors "$here/build/fixtures" -- \
  "$tpu/ws_pkg.sv" "$tpu/ws_pe.sv" "$tpu/ws_column.sv" "$tpu/ws_array.sv" "$tpu/ws_skew.sv" "$tpu/ws_mxu.sv" \
  "$here/rtl/r8_pkg.sv" "$here/rtl/r8_sdp_ram.sv" "$here/rtl/r8_ppu.sv" "$here/rtl/r8_core.sv" \
  "$here/rtl/r8_axi_top.sv" "$here/tb/tb_r8_axi_top.sv"
