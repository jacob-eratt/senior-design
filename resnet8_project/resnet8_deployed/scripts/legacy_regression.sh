#!/usr/bin/env bash
# Re-run the historical arch3 PE/column/MXU/AXI-tile testbenches with XSim (unchanged sources).
set -uo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
tpu="$here/../brainstorming/conv0/arch3_ws_tpu_27x26"
py="${PYTHON:-/mnt/c/Users/Ibrah/Desktop/ECE_364D/senior-design/.venv-resnet/Scripts/python.exe}"
vec="$here/build/legacy_vectors"
mkdir -p "$vec"
(cd "$tpu" && "$py" model/gen_pe_vectors.py --out "$(wslpath -w "$vec")" && \
  "$py" model/gen_column_vectors.py --out "$(wslpath -w "$vec")" && \
  "$py" model/gen_mxu_vectors.py --out "$(wslpath -w "$vec")") || exit 1
core=("$tpu"/rtl/ws_pkg.sv "$tpu"/rtl/ws_pe.sv "$tpu"/rtl/ws_column.sv "$tpu"/rtl/ws_array.sv "$tpu"/rtl/ws_skew.sv "$tpu"/rtl/ws_mxu.sv)
axi=("$tpu"/rtl/ws_axi_pkg.sv "$tpu"/rtl/ws_axi_regs.sv "$tpu"/rtl/ws_axis_loader.sv "$tpu"/rtl/ws_tile_engine.sv "$tpu"/rtl/ws_axis_output.sv "$tpu"/rtl/ws_axi_top.sv)
status=0
for tb in tb_ws_pe tb_ws_column tb_ws_mxu; do
  echo "== $tb"; "$here/scripts/xsim_run.sh" "$tb" --vectors "$vec" -- "${core[@]}" "$tpu/tb/$tb.sv" || status=1
done
# XSim 2024.2 miscomputes two automatic-function calls inside one expression
# (golden(0,0) returned 301752 instead of 67620). Run a copy whose golden()
# uses temporaries; the historical testbench file stays unchanged.
fix="$here/build/legacy_tb"; mkdir -p "$fix"
sed 's/for (int r = 0; r < 27; r++) acc += input_value(p,r)\*weight_value(r,c);/for (int r = 0; r < 27; r++) begin int a, b; a = input_value(p,r); b = weight_value(r,c); acc += a*b; end/' \
  "$tpu/tb/tb_ws_axi_top.sv" > "$fix/tb_ws_axi_top.sv"
grep -q "int a, b;" "$fix/tb_ws_axi_top.sv" || { echo "workaround not applied"; exit 1; }
echo "== tb_ws_axi_top"; "$here/scripts/xsim_run.sh" tb_ws_axi_top -- "${core[@]}" "${axi[@]}" "$fix/tb_ws_axi_top.sv" || status=1
exit $status
