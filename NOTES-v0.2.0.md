# v0.2.0 working notes

Choices made while building 0.2.0, where the request left room, and what the GPU run showed. The user-facing summary is in CHANGELOG.md, and the reasoning that will last is in docs/DESIGN.md sections 9 and 12 to 14.

## GPU run

`scripts/run_v020_gpu_check.sh` ran on a shared lab server on 2026-12-14: 3x RTX A4000 (GPUs 0, 1 and 3; GPU 2 was busy), driver 595.58.03, torch 2.15.0+cu132, Triton 3.9.0, Python 3.11, nvidia-ml-py installed.

- Test suite: 108 passed, none skipped. The first run found two failures, fixed since: the current-device bug below, and the default-inputs pin test.
- Self-test, default options and every dtype and pattern: passed. The checksum caught the flip in all 18 dtype/pattern groups, and no other GPU was flagged.
- 2 minute check, every dtype and pattern: passed on all three GPUs. Every clean ratio was exactly the warm-up noise, so each limit had 64x headroom. The lowest self-test margin (flip ratio / limit) was 95x, for fp16 `small`. The Triton flips scored 5.0 to 64, as the CPU model predicted.
- Sensors: 126 samples per GPU in 2 minutes. 51 to 80 C, SM clock 1440 to 1905 MHz, memory clock 6501 MHz, 40 to 137 W.
- Speed, bf16, default pattern, 30 s, all three GPUs at once: 0.1.1 20.7 TFLOP/s per GPU, 0.2.0 29 to 30, 0.2.0 with threads 12.8. The digests match 0.1.1 exactly.
- `--dtype all` runs at about 9 TFLOP/s per GPU, because fp32 uses IEEE math on CUDA cores, not tensor cores.
- `run_overhead_check.sh` fails in its CUDA graph benchmark (`benchmarks/profile_overhead.py --cuda-graph`): `detectors.py` line 280, `self._res` is None in `flush()`. 0.1.1 fails the same way on that node, and 0.2.0 does not touch the in-run monitor, so it is left for a later release. The first benchmark of that script ran.

## Patterns

- Names: `random` (the 0.1.1 inputs, still the default, same bits), `ones`, `alternating`, `large`, `small`, `denormal`. "Large and small exponents" became two patterns, so each gets its own limit and its own line in the report.
- `alternating`: x[m, k] has sign (-1)^(m+k) and w[n, k] has sign (-1)^n, with Gaussian magnitudes. Products alternate along K, so every dot product cancels, and outputs alternate along N, so every row sum cancels too. Exact ±1 values were rejected: they make outputs exactly 0, and a flipped exponent bit on 0.0 is invisible to any checksum.
- `large` and `small` multiply x and w each by a power of two per dtype: +24 and -28 for bf16 and fp32, +5 and -6 for fp16. Powers of two are exact, so the mantissas match the random inputs. The limits: fp16 overflows at 65504; the fp32 checksum sums of 2048 x 2048 products must not overflow; outputs must stay far above the `1e-30` floor in the ratio; and the torch backend's `norm()` of an output row must not overflow in fp32 on a GPU (y^2 times N under 2^127).
- `denormal`: half the entries of x and of w are subnormal in the input dtype, and the rest normal. Making all inputs subnormal was rejected, because tensor cores and CUDA cores may treat subnormals differently. In bf16 and fp32 the products would then sit below the ratio floor, or differ between the two sides of the checksum and raise a false alarm on a healthy GPU. With half and half, a flush-to-zero difference is far below the noise in bf16 and fp32, and in fp16 (whose subnormals are normal fp32 numbers) the subnormals still count in full. Whether a GPU flushes or not can change the outputs, but the same model always does the same thing, so the repeat test and the vote are not affected.
- The test for the default inputs compares them with a copy of the 0.1.1 generator, not with stored hashes. CPU `torch.randn` gives different values on different machines: the last fp32 bit differed between macOS arm64 and Linux arm64, and on the x86 GPU node even the bf16 values differed. All GPUs of one check share one host, so the check is not affected, but digests from different hosts cannot be compared.

## One limit per dtype and pattern (the per-pattern limit)

The same 0.1.1 rule (64x the clean noise of the median GPU, at most 8) now runs once per dtype and pattern pair instead of once overall. Without that, the noisiest pattern would set the one limit and weaken every other pattern. A test shows that a pattern with extra noise leaves the `random` limit unchanged. With the default options there is one group, so the limit is exactly what 0.1.1 computed. The pairs inside `random` still share one limit, as in 0.1.1.

The JSON report keeps `threshold` (now the loosest limit) and `clean_noise` (the largest group noise) for compatibility, and adds `limits`, `noise`, `patterns`, `cases` and per-device `by_pattern`.

## Self-test

- One flip per dtype and pattern, on the group's first case, in the second pass over the cases. With the default options that is still one flip, so the counts in old tests did not change.
- Site: the largest output of row size // 3, instead of the fixed (size // 3, size // 5). The fixed site put a small output under the flip for some patterns. A CPU model of the kernel's ratio at 2048 gave 0.39 for `alternating` and 0.54 for fp16 `small`, under 10x the 0.056 limit the A4000s had. The same model gives 1.4 for the 0.1.1 site, which matches what the A4000s measured, so the model is trustworthy.
- Bit, Triton and torch fp32: bit 28 when it is set (the 0.1.x flip), else the highest exponent bit that is set. Both shrink the output by 2^32 or more, so it nearly vanishes. A first version kept bit 28 everywhere, but the largest output of a `random` row is 2 or more, where bit 28 is 0, so the flip made it 2^32 times larger. The self-test would then pass even with the fixed limit of 8 from 0.1.0, and it would stop proving what 0.1.1 made it prove. A test now checks that these flips shrink the output. Model ratios at 2048, every dtype: `random` 7.4, `alternating` 5.0, `small` 7.6, `large` 8.3, `denormal` 15, `ones` 64. The first three are under 8, so a 0.1.0-style limit fails the self-test again. Against a 0.056 limit, the weakest margin is 89x.
- Bit, torch bf16 and fp16: the torch backend in bf16 and fp16 now flips the highest exponent bit that is 0, which makes the output larger. At 2048 on CPU the old bit 13 was not caught for bf16 `small` (4.2 against a limit of 8) or bf16 `denormal` (5.9). 0.1.1 had the same gap: its fixed site scores about 1.8 there. The torch backend checks the rounded output, so in bf16 its limit hits the cap of 8, which the README already calls out. fp32 on the torch backend keeps bit 28.

Torch backend, CPU, 2048 x 2048, every pattern (flip ratio / limit):

| | random | ones | alternating | large | small | denormal |
|---|---|---|---|---|---|---|
| fp32 | 353 | 6e5 | 301 | 496 | 398 | 747 |
| bf16 | 16 | 1e6 | 16 | 16 | 16 | inf |
| fp16 | 134 | 2e6 | 132 | 27 | 256 | inf |

No clean run reached its limit. The highest clean ratio relative to its limit was bf16 `denormal`: 0.51 against 8.

## --dtype all

Every dtype's cases go into the same timed loop, not one timed run per dtype, so a single 2 minute budget covers all three. The report's `dtype` becomes `bf16,fp16,fp32`. `run_check` also takes a comma-separated list. GPU memory for `--dtype all --patterns all` at 2048 is about 0.9 GB for inputs and reference outputs, so the README now says "about 1 GB" for that case.

## NVML sensors

- New optional extra `sdcwatch[nvml]` = `nvidia-ml-py` (NVIDIA's official binding, imported as `pynvml`). It is not a required dependency. The Docker image installs it.
- Sampled by the main process about once a second while the GPU workers run, plus once at the start. The report keeps min and max per metric: temperature, SM clock, memory clock, power. Min and max show heating and throttling and keep the JSON small.
- GPUs are matched to NVML by UUID, then PCI bus ID, and by index only when `CUDA_VISIBLE_DEVICES` is unset. The UUID is used only for matching and is never written to the report.
- Not in the shared summary. That kept the telemetry opt-in question simple: nothing new about the site is shared. TELEMETRY.md says so.
- Readings never change pass or fail.

## Fewer syncs

- A batch of 32 runs. Each run writes its checksum ratio into a slot of a device buffer (the Triton kernel already does `atomic_max` into `res[slot]`), and its repeat-test result into a second buffer. One `.tolist()` per batch reads both. Every run is still compared with its limit and bit for bit with its reference output.
- The kernel tile config is unchanged, because changing it changes the bits, the noise and the cross-GPU digests. So the gain is limited to the idle time between runs. The repeat-test compare still reads the output and the reference once per run; that cost was there before (inside `torch.equal`).
- The kernel's `slot` argument is marked `do_not_specialize`. Triton 3.9 otherwise compiles one kernel for slot 1, one for multiples of 16 and one for everything else. Only slot 0 runs in the warm-up, so the other two would have compiled inside the timed loop, in every GPU thread at once: the compile-cache race the warm-up exists to avoid. `slot` only offsets an atomic address, so the output bits do not change. The interpreter never compiles, so CPU tests cannot see this. A test checks the decorator in compiled mode.
- `run_check(sync_every=1)` waits for the GPU after every run, as 0.1.x did. It is for tests only. It is not a full 0.1.1 baseline: on three GPUs it did 10.2 TFLOP/s per GPU against 20.7 for 0.1.1, because 0.2.0 does more host work per run. The GPU script compares with the real 0.1.1 code (from git commit c77fdf7) instead.
- Worker processes. On one GPU alone, batching gave 30.2 TFLOP/s against 24.5 for 0.1.1. On three GPUs at once, threads fell to 12.7, because they share Python's interpreter lock. A run's host work takes about 240 us on that node (a 2.2 GHz Xeon E5-2630 v4): the Triton launch about 236 us and the repeat-test bookkeeping about 90 us. Three separate single-GPU processes each did 30 to 31, which confirmed the cause. So `run_check` starts one worker process per GPU when there are two or more GPUs, and keeps a thread for one device or a CPU. `run_check(workers="thread")` keeps the old path.
- The workers are started with `subprocess`, not `multiprocessing`. multiprocessing's spawn runs the caller's main script again in each worker. The first version did that, and it failed for a script read from stdin (`python -`). A script without a `__main__` guard would also have broken. Each worker gets its arguments and the deadline on stdin and sends pickled messages on stdout. A worker makes its own inputs from the seeds, so 600 MB of inputs do not go through a pipe. That only works because all workers run on the same host as the parent.
- New backend method `checked_matmul_into()`. The base class falls back to `checked_matmul()`, so outside backends keep working, but without the speedup.

## Container

- `python:3.12-slim`, then `pip install ".[nvml]"`, which pulls the PyPI build of PyTorch. On x86-64 that build ships CUDA and Triton. On arm64 (tested locally) it was the CUDA 13.2 build with Triton 3.9. The image is about 6 GB. gcc is included because Triton compiles its launcher at run time. It runs as a non-root user, with `ENTRYPOINT sdcwatch` and `CMD check`.
- The workflow (`.github/workflows/container.yml`) runs on changes to the package or the Dockerfile, frees disk space on the runner, builds with `push: false`, and runs `--version`, an import check, and the CPU self-test of every dtype and pattern. It has read-only permissions and no registry login. actionlint passed on it.
- Not done on purpose: no push, no registry, no tag. Publishing later needs a login step, `packages: write`, and `push: true`.

## Other changes

- The first GPU run of the test suite found a bug that 0.1.1 also had: the warm-up left the calling thread's current CUDA device on the last GPU. Triton launches on the current device, so a later kernel call on `cuda:0` from that thread failed. The warm-up now uses `torch.cuda.device()`, which restores the device.

- The shared summary is now schema 2, with `patterns` and `limits`. `cross_gpu_flag` comes from a new `vote_flagged` field. It used to check whether any reason contained the word "pattern", and the new checksum reasons now contain that word.
- Two existing tests changed: the telemetry key set (two new keys), and the warm-up test (it now passes cases and reads noise per group).
- CITATION.cff has date-released 2026-12-14. Change it if the release goes out on another day, and the date in CHANGELOG.md with it.
- Not changed: the README "Status: early" line still says the check has only been tested on CPU. That was already out of date after 0.1.1.
