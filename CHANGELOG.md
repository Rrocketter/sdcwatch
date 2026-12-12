# Changelog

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
