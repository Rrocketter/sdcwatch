# v0.4.0 working notes

Capture and replay: what ran on real GPUs, what it showed, and what is still open. The user-facing summary is in CHANGELOG.md, and the reasoning that will last is in docs/DESIGN.md section 20.

## GPU run

`scripts/run_v040_gpu_check.sh` ran on blpc1 on 2026-12-25 at commit c7a4364: 3x RTX A4000 (GPUs 0, 1 and 3; another user had a process on GPU 2), driver 595.58.03, torch 2.15.0+cu132, Triton 3.9.0, Python 3.11, safetensors 0.8.0. The run was limited to two CPU threads at the lowest priority, on a host with a load of about 18 on 40 cores. Every step exited with code 0. After 0.3.2 was merged and the CUDA graph fix below went in, the whole script ran again the same day at 3cea825: every step passed again, with the same counts for faults and healthy captures and costs within the ranges below. That run's test suite had 303 passed, 4 skipped. It ran a third time that day at 603c638, with all of 0.3.3 merged: every step passed, with the same counts and costs within the ranges below, and 304 tests passed, 5 skipped.

- Test suite: 298 passed, 4 skipped.
- One fault injected while a job ran, in fp32, bf16 and fp16, through plain PyTorch and through the kernel: 6 of 6 ended as WRONG AT CAPTURE with exit code 3.
- One GPU made faulty during replay, by a large error, a lowest-bit error, or a lowest-bit error in one run out of 50: 6 of 6 ended with exit code 1 and named that GPU and no other.
- Healthy GPUs: 1,840 captures from 16 small jobs, all PASS. None was accused and none was inconclusive. The jobs covered the three dtypes, TF32, autocast, a second CUDA stream busy during the job, shapes the kernel had not tuned yet, and inputs that cancel (sum |x||w| up to 156x that of Gaussian inputs).
- Each GPU alone gave the same bits as all three together: 1,536 outputs compared, no difference. Replaying without the GPU that made the capture ended as INCONCLUSIVE, as it should.
- An hour under load, run separately: `sdcwatch replay --seconds 3600` on 32 medium bf16 captures (half through plain PyTorch, half through the kernel), GPUs 1 and 3 at about 80 C. All 32 passed: 19,146,368 runs, and not one output changed. The least tested capture ran 85,377 times on a device.

These captures come from a few small models with random tokens on one GPU model, so they are not independent samples of what customers run. They do answer the question the design left open: cuBLAS gave the job and the replay the same bits every time.

## What capture costs

Training step in bf16 (forward, backward, SGD, `refresh()`), four layers captured:

| | TinyGPT medium | TinyGPT large |
|---|---|---|
| Plain PyTorch | 37 ms | 246 ms |
| Monitor alone | 1.07x to 1.22x | 1.06x |
| Monitor and capture, nothing saved | 1.19x to 1.29x | 1.07x to 1.08x |
| Capture every N steps, between saves | 1.00x to 1.01x | 1.01x |
| Extra time for a step that saves four layers | 0.8 s | 2.1 s |
| Extra GPU memory for the held copies | 64 MiB | 128 MiB |

The ranges are medians from several runs. On the medium model the monitor rows are limited by the host, which was busy. `cap.step()` has to read the monitor before the optimizer changes the weights, so the GPU waits there for the host to launch the optimizer and the new checksums. That wait and the copies are the cost.

## Bugs the run found

- A tenth of a 28 TB array is 2.8 TB, so capture refused to save anything with 2.6 TB free. The reserve is now at most 100 GB.
- An injected fault made a job diverge, and replay reported the NaN weights as memory corruption. It no longer does.
- A weight that turned inf in memory passed the checksum comparison, because the tolerance became inf too.
- A capture full of NaN could PASS. It is now INCONCLUSIVE.
- Found while reviewing the 0.3.2 stream fix, and present in every release so far: a captured CUDA graph kept pointing at the monitor's shared scratch buffer after a larger layer had replaced it, so a replay wrote over other tensors. Layers in a graph now have their own buffer. The two tests for it fail on 0.3.2.
- Found while merging 0.3.3, where `refresh()` started to update the checksums in place: calling `refresh()` between the forward pass and `cap.step()` made corrupted weights look unchanged. Capture now keeps its own copy of the checksums.

## Still open

- A CUDA graph replay runs no Python, so capture has no inputs to save for it. If the monitor flags a replay, that is counted in `skipped.json` and logged, but nothing is captured.
- No real faulty GPU has been captured or replayed. Every fault above was simulated.
- One GPU model, one PyTorch version, one node.
- The container image does not include `safetensors`, so it cannot run `replay`. Captures are readable by their owner only, and the image runs as another user, so that needs thought as well.
