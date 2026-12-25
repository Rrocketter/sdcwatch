#!/usr/bin/env bash
# Validate capture and replay on a real NVIDIA machine before 0.4.0 is released.
#
# Run from the repo root, with the package and its extras installed:
#   pip install -e ".[dev,nvml]"
#   export CUDA_VISIBLE_DEVICES=0,1,2        # the GPUs you are allowed to load
#   bash scripts/run_v040_gpu_check.sh
#
# Everything lands in results/v040_gpu_check.txt, with the full log of each step
# next to it. A failing step does not stop the script. Temporary captures (about
# 6 GB) go to CAPTURE_DIR, /tmp by default, and are removed at the end.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES first, so the script only uses GPUs you are allowed to load." >&2
  exit 1
fi
mkdir -p results
OUT=results/v040_gpu_check.txt
unset TRITON_INTERPRET
export TRITON_DEFAULT_FP_FUSION=1
PY=${PYTHON:-python}
DIR=${CAPTURE_DIR:-/tmp}
FIRST=${CUDA_VISIBLE_DEVICES%%,*}
: > "$OUT"
N=0
FAILED=()

log() { printf '%s\n' "$*" | tee -a "$OUT"; }

step() {  # step "title" command...
  local title=$1 logf rc t0=$SECONDS
  shift
  N=$((N + 1))
  logf=$(printf 'results/v040_%02d.log' "$N")
  log ""
  log "=== $N. $title"
  "$@" > "$logf" 2>&1
  rc=$?
  tail -n 120 "$logf" >> "$OUT"
  log "--- exit code $rc, $((SECONDS - t0)) s"
  [[ $rc -ne 0 ]] && FAILED+=("$N. $title (exit $rc)")
  return 0
}

log "sdcwatch capture and replay GPU check, $(date -u '+%Y-%m-%d %H:%M UTC')"
log "commit ${COMMIT:-$(git rev-parse --short HEAD 2>/dev/null)}, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

step "Environment" bash -c "
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,temperature.gpu --format=csv &&
  $PY -c 'import sdcwatch, torch, triton, safetensors as s; print(sdcwatch.__version__, sdcwatch.__file__, \"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"triton\", triton.__version__, \"safetensors\", s.__version__, \"gpus\", torch.cuda.device_count())'
"
step "Self-test" "$PY" -m sdcwatch selftest --quick
step "Replay: controls, and false results on healthy GPUs" "$PY" -u scripts/replay_check.py --dir "$DIR"
for size in medium large; do
  step "Cost of capture in training, $size" env CUDA_VISIBLE_DEVICES="$FIRST" \
    "$PY" benchmarks/capture_overhead.py --size "$size" --dir "$DIR" --out "results/v040_capture_$size.md"
done
step "Full test suite" "$PY" -m pytest -q -rfE tests/

log ""
if [[ ${#FAILED[@]} -eq 0 ]]; then
  log "=== All steps exited with code 0."
else
  log "=== Steps that did not exit with code 0:"
  for f in "${FAILED[@]}"; do log "  $f"; done
fi
[[ ${#FAILED[@]} -eq 0 ]]
