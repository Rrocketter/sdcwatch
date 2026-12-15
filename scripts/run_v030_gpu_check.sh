#!/usr/bin/env bash
# Validate sdcwatch 0.3.0 on a real GPU machine before it is released.
#
# Run from the repo root (a full git clone: the script runs 0.2.0 from git for
# comparison), with the package and its extras installed:
#   pip install -e ".[dev,nvml]"
#   export CUDA_VISIBLE_DEVICES=0,1,2        # the GPUs you are allowed to load
#   bash scripts/run_v030_gpu_check.sh
#
# About 45 to 75 minutes on 3x RTX A4000, depending on the Triton compile cache;
# 10 minutes of it is the burn-in. The overhead benchmarks use the first GPU in
# CUDA_VISIBLE_DEVICES. Everything that matters lands in ONE file,
# results/v030_gpu_check.txt, to paste back. Full logs of each step are kept next
# to it (results/v030_*.log). A failing step does not stop the script: each step's
# exit code is in the file.
#
# Optional: SDCWATCH_DOCKER=1 also builds the container image and runs the
# self-test in it on the same GPUs (needs the NVIDIA Container Toolkit).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
OUT=results/v030_gpu_check.txt
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES first, so the script only uses GPUs you are allowed to load." >&2
  exit 1
fi
unset TRITON_INTERPRET
export TRITON_DEFAULT_FP_FUSION=1
PY=${PYTHON:-python}
FIRST=${CUDA_VISIBLE_DEVICES%%,*}
OLD=81606da  # the 0.2.0 release commit
: > "$OUT"
N=0
FAILED=()

log() { printf '%s\n' "$*" | tee -a "$OUT"; }

# step "title" KEEP command...
# Runs the command with its full output in results/v030_<n>.log. Copies the whole
# log (KEEP=all) or its last KEEP lines into $OUT, then the exit code and time.
step() {
  local title=$1 keep=$2
  shift 2
  N=$((N + 1))
  local logf
  logf=$(printf 'results/v030_%02d.log' "$N")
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

log "sdcwatch v0.3.0 GPU check, $(date -u '+%Y-%m-%d %H:%M UTC')"
log "commit $(git rev-parse --short HEAD 2>/dev/null) $([[ -n "$(git status --porcelain 2>/dev/null)" ]] && echo '(with local changes)')"
log "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (overhead benchmarks on GPU $FIRST)"

OLDSRC=$(mktemp -d)
trap 'rm -r "$OLDSRC"' EXIT
if ! git archive "$OLD" sdcwatch benchmarks | tar -x -C "$OLDSRC"; then
  log "WARNING: could not extract 0.2.0 ($OLD) from git, so the before/after steps compare nothing."
fi

step "Environment" all bash -c "
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,temperature.gpu,clocks.max.sm,power.limit --format=csv
  $PY -c 'import sdcwatch, torch, triton; print(\"sdcwatch\", sdcwatch.__version__, \"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"triton\", triton.__version__, \"gpus\", torch.cuda.device_count())'
  $PY -c 'import pynvml; print(\"nvidia-ml-py: installed\")' 2>/dev/null || echo 'nvidia-ml-py: MISSING, so the sensor readings are not tested. Run: pip install nvidia-ml-py'
"

step "Full test suite" 40 "$PY" -m pytest -q -rfE tests/

step "Backward and attention checks on the GPU, test by test" 40 \
  "$PY" -m pytest -v -rfE tests/test_backward.py tests/test_attention.py

step "Self-test, default options" all "$PY" -m sdcwatch selftest --quick

step "Self-test, every dtype and every pattern" all \
  "$PY" -m sdcwatch selftest --quick --dtype all --patterns all --json results/v030_selftest_all.json

step "2 minute check, every dtype and every pattern" all \
  "$PY" -m sdcwatch check --seconds 120 --dtype all --patterns all --json results/v030_check_all.json

step "Per-pattern limits: clean noise, limit, and the injected flip" all "$PY" - <<'EOF'
import json
check = json.load(open("results/v030_check_all.json"))
st = json.load(open("results/v030_selftest_all.json"))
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

step "Health check speed and digests: 0.2.0 against 0.3.0 on all visible GPUs" all "$PY" - "$OLDSRC" <<'EOF'
import json, os, subprocess, sys
old_src = sys.argv[1]
print("bf16, default pattern, 2048 x 2048, 30 s each.")
runs = {}
for label, cwd in (("0.2.0", old_src), ("0.3.0", os.getcwd())):
    out = os.path.join(os.getcwd(), f"results/v030_speed_{label}.json")
    if os.path.exists(out):
        os.remove(out)
    subprocess.run([sys.executable, "-m", "sdcwatch", "check", "--seconds", "30", "--json", out],
                   cwd=cwd, capture_output=True)
    if os.path.exists(out):
        rep = json.load(open(out))
        runs[label] = [(d["index"], d["tflops"], d["status"], d["digests"]) for d in rep["devices"]]
    else:
        print(f"{label} did not run")
for label, devs in runs.items():
    print(f"{label:<6} " + "  ".join(f"GPU {i}: {t:6.2f} TFLOP/s ({st})" for i, t, st, _ in devs))
if len(runs) == 2:
    old, new = runs["0.2.0"], runs["0.3.0"]
    print("speed per GPU vs 0.2.0: " + "  ".join(f"{n[1] / max(o[1], 1e-9):.2f}x" for o, n in zip(old, new)))
    print("same outputs as 0.2.0 (digests):", all(o[3] == n[3] for o, n in zip(old, new)))
EOF

step "In-run monitor overhead (eager): 0.2.0 against 0.3.0, TinyGPT medium and large" 4 bash -c "
  export CUDA_VISIBLE_DEVICES=$FIRST
  for s in medium large; do
    (cd '$OLDSRC' && $PY benchmarks/profile_overhead.py --dtype bf16 --size \$s --out '$PWD'/results/v030_profile_0.2.0_\$s.md) &&
    $PY benchmarks/profile_overhead.py --dtype bf16 --size \$s --out results/v030_profile_0.3.0_\$s.md || exit 1
  done
  echo done
"
step "In-run monitor overhead (CUDA graph replay, 0.3.0 only: it crashed in 0.2.0)" 4 \
  env CUDA_VISIBLE_DEVICES="$FIRST" "$PY" benchmarks/profile_overhead.py --dtype bf16 --size medium --cuda-graph \
  --out results/v030_profile_0.3.0_medium_graph.md
for f in results/v030_profile_0.2.0_medium.md results/v030_profile_0.3.0_medium.md \
         results/v030_profile_0.2.0_large.md results/v030_profile_0.3.0_large.md \
         results/v030_profile_0.3.0_medium_graph.md; do
  log ""
  log "--- $f"
  if [[ -f "$f" ]]; then cat "$f" >> "$OUT"; else log "(missing)"; fi
done

step "Training step cost of the forward and backward checks" all bash -c "
  export CUDA_VISIBLE_DEVICES=$FIRST
  $PY benchmarks/train_overhead.py --dtype bf16 --size medium --out results/v030_train_medium.md &&
  $PY benchmarks/train_overhead.py --dtype bf16 --size large --out results/v030_train_large.md
"

step "AttentionCheck cost and false alarms (inference)" all bash -c "
  export CUDA_VISIBLE_DEVICES=$FIRST
  $PY benchmarks/attention_overhead.py --dtype bf16 --size medium --out results/v030_attention_medium.md &&
  $PY benchmarks/attention_overhead.py --dtype bf16 --size large --out results/v030_attention_large.md
"

step "Monitor recall and false alarms (bf16 medium, fused)" 25 env CUDA_VISIBLE_DEVICES="$FIRST" \
  "$PY" benchmarks/run_benchmark.py --device cuda --dtype bf16 --size medium --fused \
  --out results/v030_benchmark_bf16_medium_fused.md

step "Burn-in: 10 minutes, 2 minute cycles, every dtype and pattern" all \
  "$PY" -m sdcwatch burnin --hours 0.17 --cycle-minutes 2 --jsonl results/v030_burnin.jsonl --json results/v030_burnin.json

if [[ "${SDCWATCH_DOCKER:-0}" == 1 ]]; then
  step "Container: build" 5 docker build -t sdcwatch:v030-test .
  step "Container: self-test on the GPUs" all \
    docker run --rm --gpus "\"device=$CUDA_VISIBLE_DEVICES\"" sdcwatch:v030-test \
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
