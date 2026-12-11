#!/usr/bin/env bash
# Is the kernel correct on this GPU, and how much does the in-run check cost?
# Pick the GPU first, for example:  export CUDA_VISIBLE_DEVICES=0
# About 20 to 30 minutes on one RTX A4000. Results land in results/.
set -euo pipefail
mkdir -p results
if [[ "${CUDA_VISIBLE_DEVICES:-}" == "" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES first, so the script only uses a GPU you are allowed to load." >&2
  exit 1
fi
unset TRITON_INTERPRET
export TRITON_DEFAULT_FP_FUSION=1

# 0. Correctness on GPU (the in-kernel compare uses atomics). Stop if anything fails.
python -m pytest -q tests/ 2>&1 | tee results/pytest_gpu.log

# 1. Where the overhead goes: eager (normal PyTorch) and CUDA graph replay
python benchmarks/profile_overhead.py --dtype bf16 --size medium --out results/profile_bf16_medium.md
python benchmarks/profile_overhead.py --dtype bf16 --size medium --cuda-graph --out results/profile_bf16_medium_graph.md
python benchmarks/profile_overhead.py --dtype bf16 --size large --out results/profile_bf16_large.md

# 2. Recall and false alarms (bf16 medium)
python benchmarks/run_benchmark.py --device cuda --dtype bf16 --size medium --fused --out results/gpu_bf16_medium_fused.md

echo "Done. Everything is in results/."
