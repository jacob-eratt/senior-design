#!/usr/bin/env bash
# Run on the HOST (WSL/Linux): send images to the KV260, classify them on the FPGA,
# and copy the annotated results back.
#   ./classify_on_board.sh photo.jpg more/*.png some_dir/ [-- extra r8_classify.py args]
# Env: R8_BOARD (default ubuntu@10.248.235.83), R8_KEY (default ~/.ssh/kria_r8),
#      R8_RESULTS (local output dir, default ./r8_results).
# The board must have the app loaded (sudo ./resnet8_deployed/sw/deploy/install_on_kv260.sh after each reboot).
set -euo pipefail
board=${R8_BOARD:-ubuntu@10.248.235.83}
key=${R8_KEY:-$HOME/.ssh/kria_r8}
results=${R8_RESULTS:-./r8_results}
ssh_=(ssh -i "$key" -o BatchMode=yes "$board")
imgs=(); extra=()
while (($#)); do
  if [[ $1 == -- ]]; then shift; extra=("$@"); break; fi
  imgs+=("$1"); shift
done
((${#imgs[@]})) || { sed -n 2,8p "$0"; exit 2; }
"${ssh_[@]}" 'test -e /dev/r8accel' || {
  echo "/dev/r8accel missing: on the board run  sudo ~/r8/resnet8_deployed/sw/deploy/install_on_kv260.sh"; exit 1; }
"${ssh_[@]}" 'rm -rf ~/r8_inbox ~/r8_results && mkdir -p ~/r8_inbox'
for p in "${imgs[@]}"; do
  if [[ -d $p ]]; then
    find "$p" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.bmp' -o -iname '*.webp' \) \
      -exec scp -i "$key" -q {} "$board:r8_inbox/" \;
  else
    scp -i "$key" -q "$p" "$board:r8_inbox/"
  fi
done
tty_=(); [[ -t 1 ]] && tty_=(-t)
ssh -i "$key" -o BatchMode=yes "${tty_[@]}" "$board" "test -w /dev/r8accel || { echo '/dev/r8accel not writable: rerun install_on_kv260.sh (grants group video)'; exit 1; }
cd ~/r8/resnet8_deployed/sw/app && python3 r8_classify.py ~/r8_inbox --out ~/r8_results --csv ~/r8_results/results.csv ${extra[*]:-}" && rc=0 || rc=$?
mkdir -p "$results"
scp -i "$key" -q -r "$board:r8_results/." "$results/"
echo "annotated images + results.csv in $results"
exit $rc
