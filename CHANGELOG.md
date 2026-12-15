# Changelog

## 0.2.0 (2026-12-14)

More ways to stress the math, a faster loop, and a container image.

- `--patterns`: new inputs for the check. `ones` (every output is exact), `alternating` (signs that cancel inside each dot product and across each row), `large` and `small` (exponents near the top and bottom of each dtype's range), and `denormal` (half the inputs subnormal). `random`, the old inputs, stays the default with the same bits. `--patterns all` runs every one.
- `--dtype all`: checks bf16, fp16 and fp32 in the same run.
- Each dtype and pattern now has its own checksum limit, set by the 0.1.1 rule (64x the clean noise of the median GPU, at most 8). A pattern with more clean noise can no longer loosen the limit for the others. The report prints a table of every limit.
- `sdcwatch selftest` flips one bit in every dtype and pattern it runs, and passes only if the checksum catches each one. The flip now lands on the largest output of its row, so the result no longer depends on the value that happens to sit at a fixed position. It is still a flip that makes the output nearly vanish, the hard case: a limit as loose as the one in 0.1.0 would fail it. On the torch backend in bf16 and fp16, whose checksum only sees rounded outputs, the flip makes the output larger instead.
- GPU temperature, SM and memory clocks, and power draw are recorded with each result, read through NVML once a second while the check runs. Install `nvidia-ml-py` (or `pip install "sdcwatch[nvml]"`) to get them. Without it, and on non-NVIDIA devices, the check runs the same and says why there are no readings. The readings are not part of the shared summary.
- Faster check loop, about 1.4x on 3x RTX A4000 (29 to 30 TFLOP/s per GPU, against 20.7 for 0.1.1 on the same machine, in bf16). Results stay on the GPU and are read once every 32 runs instead of after every run, and with two or more GPUs each GPU runs in its own worker process. Every run is still checked against the same limit and the same reference output, and the outputs are bit-identical to 0.1.1.
- A Dockerfile and a workflow that builds the image and runs the self-test in it. The image is not published yet.
- Shared summary, schema 2: adds `patterns` and `limits`. `cross_gpu_flag` now comes from the vote itself, not from the reason text.
- Fixed: after a check of several GPUs, `run_check` left the calling thread's current CUDA device on the last GPU, so a later Triton kernel call on `cuda:0` from the same thread failed. The device is now restored.
- Backends can implement `checked_matmul_into()` to leave the ratio on the device. Backends that only implement `checked_matmul()` still work.

## 0.1.1 (2026-12-12)

First run on real GPUs (3x RTX A4000): all 62 tests passed, and a 2 minute check passed on all three GPUs with no false alarms and bit-identical results across GPUs. It also found a bug, fixed here.

- Fixed: the health check used a fixed checksum limit of 8. At 2048 x 2048 the noise estimate is so loose that a flipped bit scored only 1.4, so the checksum missed it (the repeat test still caught it). The limit is now set at the start of each run to 64x the clean noise of the median GPU, at most 8. On the A4000s that is about 0.06, and the same flip scores about 25x over it.
- Fixed: `sdcwatch selftest` passed if any test caught the flip. It now passes only if the checksum catches it.
- The report and the shared summary now include the clean noise and how the limit was set. `--threshold` still sets a fixed limit.
- Triton's floating point fusion is pinned on, so results do not change when Triton 3.10 changes its default. This also silences Triton's warning.

## 0.1.0 (2026-12-11)

First public release.

- `sdcwatch check`: a few-minute health check for every GPU on a machine. Three tests on every result: an ABFT checksum on the fp32 accumulator, a repeat test (same inputs must give the same bits), and a vote across GPUs of the same model that names the odd one out. Exit code 0 when all GPUs pass, 1 when any fails, 2 on errors. `--json` saves the full report.
- `sdcwatch selftest`: flips one bit on purpose and confirms the check catches it on the right GPU.
- In-run detection for PyTorch: `ABFTMonitor` (fused Triton kernel or a plain hook), `ReplicaChecker` for data-parallel training, `WeightFingerprint`, `CanaryCheck`, `ActivationStats`.
- Backends: `triton` (fused kernel, NVIDIA GPUs) and `torch` (any device PyTorch supports). New hardware needs one new backend class.
- The kernel compiles once per GPU, one GPU at a time, before the timed run starts. This avoids a race in Triton's compile cache and keeps compile time out of the time budget.
- Opt-in result sharing, off by default. Every field is listed in docs/TELEMETRY.md.
- Examples for running the check daily at low priority: a Kubernetes CronJob and a systemd timer.
- Tests run on CPU in CI, including the Triton kernel through the Triton interpreter.

Known limits: the `check` command has only been tested on CPU so far. Detection numbers in the README come from 3x RTX A4000.
