#!/usr/bin/env bash
# Full GPU benchmark suite. Run from the repo root on a machine with 3 or more NVIDIA GPUs.
# Pick the GPUs first, for example:  export CUDA_VISIBLE_DEVICES=0,1,2
# About 60 to 90 minutes on 3x RTX A4000. Results land in results/.
set -euo pipefail
mkdir -p results
if [[ "${CUDA_VISIBLE_DEVICES:-}" == "" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES first, so the suite only uses GPUs you are allowed to load." >&2
  exit 1
fi
unset TRITON_INTERPRET
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | tee results/gpu_info.csv
python -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, 'gpus', torch.cuda.device_count())" | tee -a results/gpu_info.csv

# 0. Correctness of the Triton kernels on a real GPU. Stop if anything fails.
python -m pytest -q tests/ 2>&1 | tee results/pytest_gpu.log

# 1. Health check and self-test
sdcwatch selftest --quick | tee results/selftest.log
sdcwatch check --seconds 120 --json results/healthcheck.json | tee results/healthcheck.log

# 2. Single GPU: unfused and fused checks on the same faults.
python benchmarks/run_benchmark.py --device cuda --dtype bf16 --size medium --fused --out results/gpu_bf16_medium_fused.md
python benchmarks/run_benchmark.py --device cuda --dtype fp32 --size medium --fused --out results/gpu_fp32_medium_fused.md
python benchmarks/run_benchmark.py --device cuda --dtype fp32 --size medium --tf32 --fused --out results/gpu_tf32_medium_fused.md
python benchmarks/run_benchmark.py --device cuda --dtype bf16 --size large --trials 200 --fused --out results/gpu_bf16_large_fused.md

# 3. Multi-GPU: name the bad GPU during data-parallel training (needs 3+ GPUs for the majority vote).
N=$(python -c "import torch; print(torch.cuda.device_count())")
torchrun --nproc_per_node "$N" benchmarks/ddp_replica_check.py --device cuda --dtype bf16 --size medium --trials 200 --min-bit 7 --fused --out results/ddp_gpu_bf16_highbits_fused.md
torchrun --nproc_per_node "$N" benchmarks/ddp_replica_check.py --device cuda --dtype bf16 --size medium --trials 200 --fused --out results/ddp_gpu_bf16_uniform_fused.md
torchrun --nproc_per_node "$N" benchmarks/ddp_replica_check.py --device cuda --dtype fp32 --size small --trials 200 --fused --out results/ddp_gpu_fp32_uniform_fused.md

echo "Done. Everything is in results/."
