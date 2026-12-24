#!/usr/bin/env bash
# Try sdcwatch's experimental ROCm support on an AMD GPU machine.
#
# sdcwatch was never run on AMD hardware. This script is the first test. It needs a
# clone of the repo (it runs tests/ and benchmarks/, which pip does not install),
# and a ROCm build of PyTorch with its Triton. From the clone:
#   pip install -e ".[dev]"                  # includes pytest
#   export HIP_VISIBLE_DEVICES=0,1           # the GPUs you are allowed to load
#   bash scripts/run_v030_amd_check.sh
# The current directory does not matter when you give the script's path in the clone.
# A copy of the script outside the clone works if you start it inside the clone.
#
# About 10 to 20 minutes. Everything that matters lands in ONE file,
# results/v030_amd_check.txt, to paste back. Full logs of each step are kept next
# to it (results/v030_amd_*.log). A failing step does not stop the script: each
# step's exit code is in the file.
set -uo pipefail

is_clone() { [[ -f "$1/sdcwatch/__init__.py" && -d "$1/tests" && -f "$1/benchmarks/train_overhead.py" ]]; }

PY=${PYTHON:-python}
if [[ "$PY" == */* && "$PY" != /* ]]; then PY="$PWD/$PY"; fi  # a relative path must survive the cd below
ROOT=$(cd "$(dirname "$0")/.." && pwd)
if ! is_clone "$ROOT"; then  # a copy of the script: use the clone we are in, if any
  ROOT=$PWD
  while [[ "$ROOT" != / ]] && ! is_clone "$ROOT"; do ROOT=$(dirname "$ROOT"); done
fi
if ! is_clone "$ROOT"; then
  echo "This script needs a full clone of the sdcwatch repo, not only the pip package or a copy of the script:" >&2
  echo "  git clone https://github.com/Rrocketter/sdcwatch" >&2
  echo "  bash sdcwatch/scripts/run_v030_amd_check.sh" >&2
  exit 1
fi
cd "$ROOT" || exit 1
OUT=results/v030_amd_check.txt
if [[ -z "${HIP_VISIBLE_DEVICES:-}${ROCR_VISIBLE_DEVICES:-}${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set HIP_VISIBLE_DEVICES first, so the script only uses GPUs you are allowed to load." >&2
  exit 1
fi
unset TRITON_INTERPRET
export PY  # the bash -c steps below use it
if ! "$PY" -c 'import pytest' 2>/dev/null; then
  echo "$PY cannot import pytest, which the test suite step needs. Install it first:" >&2
  echo "  $PY -m pip install pytest" >&2
  exit 1
fi
mkdir -p results
: > "$OUT"
N=0
FAILED=()

log() { printf '%s\n' "$*" | tee -a "$OUT"; }

# step "title" KEEP command...  (same as in run_v020_gpu_check.sh)
step() {
  local title=$1 keep=$2
  shift 2
  N=$((N + 1))
  local logf
  logf=$(printf 'results/v030_amd_%02d.log' "$N")
  log ""
  log "=== $N. $title"
  log "\$ $*"
  local t0=$SECONDS
  "$@" > "$logf" 2>&1
  local rc=$?
  if [[ "$keep" == all ]]; then
    cat "$logf" >> "$OUT"
  else
    if [[ $(wc -l < "$logf") -gt $keep ]]; then
      echo "[... first lines cut, full log in $logf ...]" >> "$OUT"
    fi
    tail -n "$keep" "$logf" >> "$OUT"
  fi
  log "--- exit code $rc, $((SECONDS - t0)) s"
  echo "    (exit code $rc)"
  [[ $rc -ne 0 ]] && FAILED+=("$N. $title (exit $rc)")
  return 0
}

log "sdcwatch AMD (ROCm) check, $(date -u '+%Y-%m-%d %H:%M UTC')"
log "commit $(git rev-parse --short HEAD 2>/dev/null) $([[ -n "$(git status --porcelain 2>/dev/null)" ]] && echo '(with local changes)')"
log "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-} ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-}"

step "Environment" all bash -c "
  rocm-smi --showproductname --showtemp --showpower 2>/dev/null || echo 'rocm-smi not found'
  \"\$PY\" -c 'import sdcwatch, torch, triton; print(\"sdcwatch\", sdcwatch.__version__, \"torch\", torch.__version__, \"hip\", torch.version.hip, \"triton\", triton.__version__, \"gpus\", torch.cuda.device_count()); [print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).gcnArchName) for i in range(torch.cuda.device_count())]'
"

step "Full test suite" 40 "$PY" -m pytest -q -rfE tests/

step "Self-test, default options" all "$PY" -m sdcwatch selftest --quick

step "Self-test, every dtype and every pattern" all "$PY" -m sdcwatch selftest --quick --dtype all --patterns all

step "Health check, 2 minutes, every dtype and pattern" all \
  "$PY" -m sdcwatch check --seconds 120 --dtype all --patterns all --json results/v030_amd_check.json

step "Health check, same again (the digests must not change between runs)" all bash -c "
  \"\$PY\" -m sdcwatch check --seconds 20 --json results/v030_amd_check_a.json > /dev/null &&
  \"\$PY\" -m sdcwatch check --seconds 20 --json results/v030_amd_check_b.json > /dev/null &&
  \"\$PY\" -c '
import json
a, b = (json.load(open(f\"results/v030_amd_check_{x}.json\")) for x in \"ab\")
same = [d[\"digests\"] for d in a[\"devices\"]] == [d[\"digests\"] for d in b[\"devices\"]]
print(\"digests equal across runs:\", same); raise SystemExit(0 if same else 1)'
"

step "Training-step cost of the forward and backward checks on TinyGPT" 30 \
  "$PY" benchmarks/train_overhead.py --size medium --out results/v030_amd_train_medium.md

step "Burn-in, 3 one-minute cycles" all \
  "$PY" -m sdcwatch burnin --hours 0.04 --cycle-minutes 1 --jsonl results/v030_amd_burnin.jsonl

log ""
if [[ ${#FAILED[@]} -eq 0 ]]; then
  log "ALL STEPS PASSED"
else
  log "FAILED STEPS:"
  for f in "${FAILED[@]}"; do log "  $f"; done
fi
log "Paste $OUT back."
