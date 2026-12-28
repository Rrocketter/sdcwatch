# Changelog

## 0.3.6 (2026-12-28)

The default check now works with PyTorch 2.8 to 2.14. **Older versions of sdcwatch reported healthy GPUs as FAILED there, because the kernel did not compile.** The health check also finds more faults that are there from the start of a check, most of all in bf16, and `--backend torch` no longer reports healthy GPUs as bad.

- Fixed: the Triton kernel did not compile with PyTorch 2.8.0 to 2.14.1 (Triton 3.4 to 3.8), and the check reported that as a failed GPU. Of the nine versions tested, 0.3.5 works only with 2.15.0. A small change makes the kernel compile on all of them, and the results with 2.15.0 are bit-identical. The README lists the tested versions.
- Fixed: a software error is no longer reported as a failed GPU. Every GPU first runs the kernel once on a tiny input. If it does not compile, the torch backend is used and the report says so, and with `--backend triton` the command stops with exit code 2. An operation that PyTorch does not support, such as fp16 on a CPU with PyTorch 2.1, is listed as not tested.
- Changed: out of memory is now `COULD NOT RUN` and an error that does not show its cause is `COULD NOT FINISH`. Both exit with 2 and are not a pass. In the JSON the `status` of a device can be `not_run` or `not_finished`. Before, both were `fail` with exit code 1.
- New: a GPU that gives no answer for 5 minutes is reported as failed. Before, the check waited forever.
- CUDA errors while a GPU runs are still failures. So is any other error that only some GPUs of the same model give, except out of memory and a process that was killed from outside.
- Fixed: a wrong output that was there from the start could still pass in bf16. Yiheng Gao found a case on an H100: a sign flip at output (1389, 2038) of random case #3, bf16, size 2048, which turned +0.992 into -0.992 on every run. The warm-up compared only the 32 rows with the largest row-sum error with the CPU reference, and this row ranked about 274th, because the rounding of 2048 bf16 outputs moves a row sum as much as the fault did. The warm-up now compares every output, up to size 2048. The new tests fail on 0.3.5 with this exact case.
- On an RTX A4000 at size 2048, with random flips in the kernel that were present from the start, bf16 sign flips found went from 92.7% to 99.7%, and flips of the highest mantissa bit from 66.6% to 99.2%. fp16 gained 0.4 and 2.7 points, and fp32 did not change. With the default Triton backend, no clean input was reported wrong. `NOTES-v0.3.6.md` has the full table and what is still missed.
- Above size 2048, where a full reference is slow on machines with few CPU cores, the warm-up ranks the rows by the sums of 64-column blocks and compares the worst 32 rows. At size 4096 that finds 97.7% of the bf16 sign flips (91.4% before) and 90.0% of the mantissa flips (50.3% before).
- Fixed: `--backend torch`, which is also used when Triton is not installed, reported healthy GPUs as wrong at many sizes, mostly in bf16 and also at the default burn-in size 1024. On an RTX A4000 0.3.5 did this at 77 of 223 sizes in bf16 and 3 in fp16. At some shapes cuBLAS rounds more than once inside one product, which the CPU reference does not allow, and in the `ones` pattern the same rounding in every output could add up past the checksum limit. The backend now asks PyTorch for the bf16 or fp16 product in fp32 and rounds it once. It is still the bf16 or fp16 multiply on the tensor cores. The same 223 sizes now pass in every dtype and pattern, and no limit was made wider. This needs PyTorch 2.8 or newer.
- With PyTorch 2.1 to 2.7, the torch backend leaves out bf16 (and fp16 below size 1024) at sizes where the GPU library rounds more than once, and says so. On those versions, CPUs and Apple GPUs, `ones` is left out at sizes that bf16 or fp16 cannot hold, such as 1027, where a healthy Mac or CPU used to fail. The report lists what was not tested (`skipped` in the JSON). If nothing is left to test, the command stops with exit code 2.
- The checksum of the torch backend finds more on NVIDIA GPUs with PyTorch 2.8 or newer, because the rounding is no longer in the row sums: at size 2048, 100% of the bf16 sign flips (35.9% before) and 99.9% of the flips of the highest mantissa bit (14.3% before). A checked bf16 multiply takes 1.3 to 1.6 times as long and needs 1.2 to 1.5 times the extra memory. The Triton backend and its results did not change.
- Known limits: the `small` pattern in fp16 finds few faults that are there from the start. With PyTorch 2.1.0 the Triton kernel does not compile, so the torch backend is used. PyTorch 2.2 to 2.7 were not tested. The first check of a command starts about 5 s later, because of the tiny run.
- The CPU reference is made once per input pair and used for every GPU. The default check starts about 0.6 s later than before, and a check of every dtype and pattern at size 2048 about 4 s later (10 s with 4 CPU threads).

## 0.3.5 (2026-12-26)

Result sharing is on by default again.

- Changed: result sharing is on by default again, as in 0.3.1 to 0.3.3. `sdcwatch check` sends an anonymous summary to the project's server, and the first run that shares prints a one-line notice, unless you already saw it in 0.3.1 to 0.3.3. Turn it off with `SDCWATCH_TELEMETRY=0`, `DO_NOT_TRACK=1` or `sdcwatch telemetry off`. It stays off in CI, and it stays off if you turned it off before.

## 0.3.4 (2026-12-26)

Result sharing is now off unless you turn it on.

- Changed: versions 0.3.1 to 0.3.3 sent an anonymous summary of each `sdcwatch check` to the project's server by default. Now a check sends nothing unless you ask for it with `--share`, `sdcwatch telemetry on` or `SDCWATCH_TELEMETRY=1`. If you never chose, upgrading turns sharing off. If you turned it on yourself, it stays on. `SDCWATCH_TELEMETRY=0` and `DO_NOT_TRACK=1` still win over everything else.
- README: it said `--share` prints the summary. It sends it.

## 0.3.3 (2026-12-25)

Four fixes for jobs that use captured CUDA graphs with the fused monitor. Other jobs get the same results as before.

- Fixed: replaying a captured CUDA graph could overwrite unrelated tensors on the GPU. If a larger checked layer ran after the capture, the monitor freed the scratch buffer the graph still pointed to, and PyTorch gave that memory to someone else. On an RTX A4000, one replay changed 49,168 values in other tensors. This affects 0.3.2 and earlier, and only jobs that use CUDA graphs with the fused monitor.
- Fixed: a graph replay can now run at the same time as other checked layers, which was the known limit in 0.3.2. Layers in a graph take their scratch buffer from the graph's own memory instead of sharing one.
- Fixed: `ABFTMonitor.flush()` skipped the results of a replayed CUDA graph unless a checked layer had also run outside the graph since the last flush. A job that only replayed graphs got no reports at all, whatever the GPU computed. `flush()` now always reads the results.
- Fixed: `ABFTMonitor.refresh()` replaced the checksums a captured graph pointed to. Later replays read freed memory, which could raise false alarms or hide a fault. The checksums are now updated in place, so graphs stay valid after a weight update.
- README: how to use the monitor with CUDA graphs. Only the fused monitor checks a replay.

## 0.3.2 (2026-12-25)

The monitor now gives right answers when several CUDA streams on one GPU run checked layers at once.

- Fixed: the fused monitor gave wrong answers when two CUDA streams on one GPU ran checked layers at the same time. The layers shared one scratch buffer, so they could raise false alarms, and afterwards the check could stay silent until the process ended. On an RTX A4000, 16 of 20 rounds raised a false alarm and 236 of 320 large faults were missed afterwards. Each stream now has its own buffer, and both numbers are 0. Ordinary PyTorch code that runs its layers on one stream, which is the default, was not affected. The lookup costs about 7 us of host time per layer.
- Known limit: captured CUDA graphs still share one buffer with each other and with the default stream. Replaying a graph while other checked layers run on another stream of the same GPU can give the same false alarms and missed faults. Run them one after the other, or leave the monitor off for one of them.

## 0.3.1 (2026-12-24)

A machine whose GPUs PyTorch cannot see no longer passes, and a GPU that is wrong from the start no longer sets its own limit.

- Fixed: `check`, `selftest` and `burnin` tested the CPU when PyTorch saw no GPU, and `check` then printed "All devices passed." Cristian Di Pietrantonio hit this on a node with AMD MI250X GPUs and a CUDA build of PyTorch ([issue #3](https://github.com/Rrocketter/sdcwatch/issues/3)). The three commands now test nothing and exit with code 2 when there is no accelerator. The CPU is only tested with `--device cpu`. `run_check()` in Python still falls back to the CPU.
- The error prints the torch version, `torch.version.cuda` and `torch.version.hip`. If the machine has an AMD GPU and PyTorch is a CUDA build, or the reverse, it says so and names the build to install.
- On a Mac, the commands now test the Apple GPU (MPS) by default. They used to test the CPU unless `--device mps` was given. Every dtype and pattern was tested on a real Apple GPU, at matrix sizes up to 4096, with no false failures.
- The last line names what was tested: "All 4 GPUs passed.", "CPU passed. No GPU was tested.", "1 of 4 GPUs FAILED." The burn-in and self-test lines do the same, and burn-in no longer calls a CPU "GPU 0". Scripts that look for "All devices passed." should use the exit code. The JSON report has a new `device_type` field, which is not part of the shared summary.
- `scripts/run_v030_amd_check.sh` works from any directory, stops at the start if pytest is missing, and says so when it is run without a clone of the repo.
- The test suite passes where `/tmp` is mounted noexec, as on many clusters. Five tests wrote small programs to the temporary directory and ran them, so the AMD script's test step would have reported false failures there.
- README: it said every number came from RTX A4000s. It now says which results came from which GPUs.
- Fixed: a fault that was there from the start of a check could set its own limit and pass. The warm-up measured the clean noise on the GPU it was checking, so an output that was wrong on every run raised the noise and the limit with it. Yiheng Gao found this on an H100 with a sign-bit flip. The warm-up now checks its outputs against a float64 reference on the CPU (every row at small sizes, else the 32 rows whose sums are furthest off) before it trusts them. A GPU that fails this is marked failed, with the output that was wrong, and its noise is not used.
- The calibrated limit is now 8x the clean noise instead of 64x, still at most 8. On an H100 at bf16 2048, Yiheng Gao measured detection rising from 75% to 92% at 8x, with no false alarms on 512 clean input pairs. Healthy GPUs repeat their warm-up ratio exactly, so the margin only covers differences between GPUs. `scripts/sweep_margin.py` measures the headroom on your GPUs.
- Result sharing is now on by default and goes to https://sdcwatch-telemetry.sdcwatch.workers.dev. Turn it off with `SDCWATCH_TELEMETRY=0`, `DO_NOT_TRACK=1`, or `sdcwatch telemetry off`. It stays off in CI. The first run that shares prints a one-line notice.
- New `sdcwatch telemetry on` and `sdcwatch telemetry off`.
- `server/`: the results collector (Cloudflare Worker + D1) and a private dashboard. It does not store IP addresses or request headers.

## 0.3.0 (2026-12-15)

A cheaper in-run monitor, checks for the backward pass and attention, a burn-in mode, and experimental AMD support.

- The fused monitor costs less: 1.07x on TinyGPT medium in bf16 inference against 1.15x for 0.2.0, measured on the same RTX A4000 in one session (large: 1.06x against 1.07x). Most of the old cost was host time. After the first call, the compiled Triton kernel is now launched directly, skipping Triton's argument binding, and the in-kernel path no longer adds a forward hook to each Linear. `SDCWATCH_FAST_LAUNCH=0` turns the direct launch off.
- `ABFTMonitor(..., check_backward=True)`: both gradient matmuls of every Linear go through the checked kernel too, with mismatches logged as `abft_bwd` and the layer name. Off by default. A training step costs 1.16x plain PyTorch on TinyGPT large with both checks (1.06x with the forward check alone), and 1.44x on the smaller, launch-bound TinyGPT medium (1.08x).
- `AttentionCheck`: a sampled check of `torch.nn.functional.scaled_dot_product_attention`. Each call recomputes one (batch, head) slice in fp32 and compares it with the fast kernel's output, with limits calibrated per call site. The slice moves on with every call, so coverage builds up over calls rather than being complete on each one. Causal and explicit masks, custom scales and grouped query attention are handled; calls with dropout are skipped. 1.04x on TinyGPT large and 1.09x on medium, with no false alarms.
- `sdcwatch burnin --hours H`: check cycles back to back for hours, every dtype and pattern by default, with the matrix size taking turns (1024, 2048, 4096). Limits are set on the first clean cycle at each size and kept, so a GPU that drifts as it heats up cannot loosen them. One JSON line per cycle (`--jsonl`), a stop at the first failure unless `--keep-going`, and a summary on Ctrl-C.
- `run_check(limits=...)` takes a checksum limit per dtype and pattern, for example from an earlier report.
- AMD GPUs through ROCm, experimental: AMD tile configs, IEEE math for fp32 (most AMD GPUs have no TF32), and Triton's normal launch path. This has not run on AMD hardware. `scripts/run_v030_amd_check.sh` is the first test. Reports name the ROCm version (`rocm` in `host`) in place of `cuda`.
- `FaultInjector` has two new fault kinds, `grad_input` and `grad_weight`, which flip a bit in the next backward pass.
- The checksum vectors are built without fp32 and absolute-value copies of each weight, about 4x faster and bit-identical. This was most of the forward check's cost in training, where `refresh()` rebuilds them after every step.
- Fixed: when the health check's parent process was stopped or killed (SIGTERM from a scheduler, SIGKILL), its GPU worker processes kept loading the GPUs until their deadline, which can be an hour away. Workers now stop as soon as the parent goes, and leave Ctrl-C to the parent, so Ctrl-C no longer prints a traceback from every worker. `sdcwatch burnin` treats SIGTERM like Ctrl-C and still prints its summary.
- Fixed: `ABFTMonitor.flush()` failed when no fused check had run yet, which broke `benchmarks/profile_overhead.py --cuda-graph`.
- The health check is unchanged: the same speed and the same output bits as 0.2.0.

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
