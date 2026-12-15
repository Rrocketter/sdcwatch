#!/usr/bin/env bash
# Validate sdcwatch 0.2.0 on a real GPU machine before it is released.
#
# Run from the repo root, with the package and its extras installed:
#   pip install -e ".[dev,nvml]"
#   export CUDA_VISIBLE_DEVICES=0,1,2        # the GPUs you are allowed to load
#   bash scripts/run_v020_gpu_check.sh
#
# About 25 to 50 minutes on 3x RTX A4000, depending on the Triton compile cache.
# Most of it is the test suite and run_overhead_check.sh.
# Everything that matters lands in ONE file, results/v020_gpu_check.txt, to paste
# back. Full logs of each step are kept next to it (results/v020_*.log).
# A failing step does not stop the script: each step's exit code is in the file.
#
# Optional: SDCWATCH_DOCKER=1 also builds the container image and runs the
# self-test in it on the same GPUs (needs the NVIDIA Container Toolkit; the image
# is about 6 GB and is not pushed anywhere).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
OUT=results/v020_gpu_check.txt
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES first, so the script only uses GPUs you are allowed to load." >&2
  exit 1
fi
unset TRITON_INTERPRET
export TRITON_DEFAULT_FP_FUSION=1
PY=${PYTHON:-python}
: > "$OUT"
N=0
FAILED=()

log() { printf '%s\n' "$*" | tee -a "$OUT"; }

# step "title" KEEP command...
# Runs the command with its full output in results/v020_<n>.log. Copies the whole
# log (KEEP=all) or its last KEEP lines into $OUT, then the exit code and time.
step() {
  local title=$1 keep=$2
  shift 2
  N=$((N + 1))
  local logf
  logf=$(printf 'results/v020_%02d.log' "$N")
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

log "sdcwatch v0.2.0 GPU check, $(date -u '+%Y-%m-%d %H:%M UTC')"
log "commit $(git rev-parse --short HEAD 2>/dev/null) $([[ -n "$(git status --porcelain 2>/dev/null)" ]] && echo '(with local changes)')"
log "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

step "Environment" all bash -c "
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,temperature.gpu,clocks.max.sm,power.limit --format=csv
  $PY -c 'import sdcwatch, torch, triton; print(\"sdcwatch\", sdcwatch.__version__, \"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"triton\", triton.__version__, \"gpus\", torch.cuda.device_count())'
  $PY -c 'import pynvml; print(\"nvidia-ml-py: installed\")' 2>/dev/null || echo 'nvidia-ml-py: MISSING, so the sensor readings are not tested. Run: pip install nvidia-ml-py'
"

step "Full test suite" 40 "$PY" -m pytest -q -rfE tests/

step "Self-test, default options (same as 0.1.1)" all "$PY" -m sdcwatch selftest --quick

step "Self-test, every dtype and every pattern" all \
  "$PY" -m sdcwatch selftest --quick --dtype all --patterns all --json results/v020_selftest_all.json

step "2 minute check, every dtype and every pattern" all \
  "$PY" -m sdcwatch check --seconds 120 --dtype all --patterns all --json results/v020_check_all.json

step "Per-pattern limits: clean noise, limit, and the injected flip" all "$PY" - <<'EOF'
import json
check = json.load(open("results/v020_check_all.json"))
st = json.load(open("results/v020_selftest_all.json"))
target = next(d for d in st["devices"] if d["index"] == st["injected_on"])
print("Limit = 64x clean noise of the median GPU, at most 8 (0.1.1 rule, one limit per pattern).")
print("Headroom = limit / worst clean ratio of the 2 minute check (must be > 1).")
print("Margin = injected flip ratio / limit, from the self-test (must be > 1).\n")
print(f"{'pattern':<18} {'noise':>9} {'limit':>9} {'clean max':>10} {'headroom':>9} {'flip':>10} {'margin':>9}  caught")
worst_head = worst_margin = float("inf")
for g, lim in check["limits"].items():
    clean = max(d["by_pattern"][g]["max_ratio"] for d in check["devices"] if g in d["by_pattern"])
    s = target["by_pattern"].get(g, {})
    flip, slim = s.get("max_ratio", float("nan")), st["limits"].get(g, float("nan"))
    head = lim / clean if clean else float("inf")
    margin = flip / slim if slim else float("inf")
    worst_head, worst_margin = min(worst_head, head), min(worst_margin, margin)
    noise = check["noise"].get(g)
    noise = float("nan") if noise is None else noise
    print(f"{g:<18} {noise:>9.3g} {lim:>9.3g} {clean:>10.3g} {head:>9.3g} {flip:>10.3g} "
          f"{margin:>9.3g}  {'yes' if s.get('checksum_failures') else 'NO'}")
print(f"\nlowest headroom {worst_head:.3g}, lowest margin {worst_margin:.3g}")
print("\nSensors (2 minute check):")
for d in check["devices"]:
    print(f"  GPU {d['index']}: {d['sensors'] or check.get('sensors_note')}")
EOF

step "Speed: 0.1.1 against 0.2.0 on all visible GPUs" all "$PY" - <<'EOF'
# 0.1.1 runs from its own git commit (c77fdf7 holds the v0.1.1 package code), in a temporary folder, so the comparison is
# with the released code on the same GPUs and at the same time, not a number from
# another day. 0.2.0 runs twice: as released (a worker process per GPU when there
# are two or more) and with threads, to show what the processes are for.
import json, os, subprocess, sys, tempfile
from sdcwatch.healthcheck import run_check

print("bf16, default pattern, 2048 x 2048, 30 s each.")
runs = {}
with tempfile.TemporaryDirectory() as tmp:
    src = subprocess.run(["git", "archive", "c77fdf7", "sdcwatch"], capture_output=True)
    if src.returncode == 0:
        subprocess.run(["tar", "-x", "-C", tmp], input=src.stdout, check=True)
        out = os.path.join(tmp, "r.json")
        subprocess.run([sys.executable, "-m", "sdcwatch", "check", "--seconds", "30", "--json", out],
                       cwd=tmp, capture_output=True)
        if os.path.exists(out):
            rep = json.load(open(out))
            runs["0.1.1"] = [(d["index"], d["tflops"], d["status"], d["digests"]) for d in rep["devices"]]
    if "0.1.1" not in runs:
        print("0.1.1 could not run from git commit c77fdf7 (is this a full clone?); comparing 0.2.0 only.")
for label, workers in (("0.2.0", "auto"), ("0.2.0 threads", "thread")):
    rep = run_check(seconds=30, dtype="bf16", workers=workers)
    runs[label] = [(d.index, d.tflops, d.status, d.digests) for d in rep.devices]
for label, devs in runs.items():
    print(f"{label:<14} " + "  ".join(f"GPU {i}: {t:6.2f} TFLOP/s ({st})" for i, t, st, _ in devs))
if "0.1.1" in runs:
    old, new = runs["0.1.1"], runs["0.2.0"]
    print("speedup per GPU over 0.1.1: " + "  ".join(f"{n[1] / max(o[1], 1e-9):.2f}x" for o, n in zip(old, new)))
    print("same outputs as 0.1.1 (digests):", all(o[3] == n[3] for o, n in zip(old, new)))
print("same outputs, processes and threads (digests):",
      all(a[3] == b[3] for a, b in zip(runs["0.2.0"], runs["0.2.0 threads"])))
EOF

step "Torch backend on the GPU, every dtype and pattern (for information)" all \
  "$PY" -m sdcwatch selftest --quick --backend torch --dtype all --patterns all

step "scripts/run_overhead_check.sh (in-run monitor cost, unchanged in 0.2.0)" 15 bash scripts/run_overhead_check.sh
for f in results/profile_bf16_medium.md results/profile_bf16_medium_graph.md results/profile_bf16_large.md \
         results/gpu_bf16_medium_fused.md; do
  log ""
  log "--- $f"
  if [[ -f "$f" ]]; then cat "$f" >> "$OUT"; else log "(missing)"; fi
done

if [[ "${SDCWATCH_DOCKER:-0}" == 1 ]]; then
  step "Container: build" 5 docker build -t sdcwatch:v020-test .
  step "Container: self-test on the GPUs" all \
    docker run --rm --gpus "\"device=$CUDA_VISIBLE_DEVICES\"" sdcwatch:v020-test \
    selftest --quick --dtype all --patterns all
fi

log ""
if [[ ${#FAILED[@]} -eq 0 ]]; then
  log "=== All steps exited with code 0."
else
  log "=== Steps that did not exit with code 0:"
  for f in "${FAILED[@]}"; do log "  $f"; done
fi
log "Paste back the whole file: $OUT"
