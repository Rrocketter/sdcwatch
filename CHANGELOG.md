# Changelog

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
