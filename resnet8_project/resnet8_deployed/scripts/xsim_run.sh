#!/usr/bin/env bash
# Non-project Vivado XSim run from WSL or Git-Bash on the Windows host.
# Usage: scripts/xsim_run.sh <tb_top> [--vectors DIR] [--define D]... -- <source files...>
# --vectors copies DIR to <run dir>/tb/vectors (cmd.exe splits plusargs at '=').
# Logs land in build/sim_<tb_top>/; exit status 0 only if the log has "PASS <tb_top>:".
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
vivado_bin="${VIVADO_BIN:-/mnt/c/Users/Ibrah/Desktop/Vivado/2024.2/bin}"
tb="$1"; shift
vectors=""; defines=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  case "$1" in
    --vectors) vectors="$(cd "$2" && pwd)"; shift 2 ;;
    --define) defines+=("-d" "$2"); shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
shift
work="$here/build/sim_$tb"
rm -rf "$work"; mkdir -p "$work"
srcs=()
for f in "$@"; do srcs+=("$(wslpath -w "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")")"); done
cd "$work"
if [[ -n "$vectors" ]]; then mkdir -p tb && cp -r "$vectors" tb/vectors; fi
win() { cmd.exe /c "$(wslpath -w "$vivado_bin")\\$1.bat" "${@:2}"; }
win xvlog -sv "${defines[@]}" "${srcs[@]}" > xvlog.out 2>&1 || { tail -40 xvlog.out; exit 1; }
win xelab -debug off --timescale 1ns/1ps -s "${tb}_snap" "$tb" > xelab.out 2>&1 || { tail -40 xelab.out; exit 1; }
win xsim "${tb}_snap" -R > xsim.out 2>&1 || true
tail -25 xsim.out
grep -q "PASS ${tb}:" xsim.out && ! grep -qiE "^(fatal|error):" xsim.out
