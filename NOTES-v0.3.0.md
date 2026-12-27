# v0.3.0 working notes

Choices made while building 0.3.0, where the request left room, and what the GPU run showed. The user-facing summary is in CHANGELOG.md, and the reasoning that will last is in docs/DESIGN.md sections 15 to 19.

The request was all four roadmap items: cut the in-run monitor's cost, a burn-in mode, attention and the backward pass, and AMD support. There was no AMD machine to test on, so AMD ships as experimental.

## GPU run

`scripts/run_v030_gpu_check.sh` ran on a shared lab server on 2026-12-15: 3x RTX A4000 (GPUs 0, 1 and 3; GPU 2 was busy with another user's job), driver 595.58.03, torch 2.15.0+cu132, Triton 3.9.0, Python 3.11, nvidia-ml-py installed. The host is a 2.2 GHz Xeon that was also running other jobs (load about 18 on 40 cores), which matters for host-bound numbers. Every step exited with code 0.

- Test suite: 145 passed, none skipped. The backward and attention tests pass on the GPU as well as on CPU.
- Self-test, default options and every dtype and pattern: passed. The checksum caught the flip in all 18 groups. The lowest margin (flip ratio / limit) was 95.3x, for fp16 `small`, the same as 0.2.0.
- 2 minute check, every dtype and pattern: passed on all three GPUs with 64x headroom in every group. 49 to 81 C, 40 to 136 W.
- Health check speed, bf16, 30 s, all three GPUs: 0.2.0 29.1 to 30.1 TFLOP/s per GPU, 0.3.0 the same, and the digests are identical. The check is limited by the GPU, so the faster launch does not show here.
- Monitor overhead, bf16 inference, 0.2.0 and 0.3.0 one after the other on GPU 0: TinyGPT medium 1.15x to 1.07x, large 1.07x to 1.06x. CUDA graph replay (0.3.0 only, since it crashed in 0.2.0): 1.06x on medium. Earlier measurements during the work put host time per launch at 126 us before and 82 us after.
- Training step, bf16 (forward, backward, SGD, `refresh()`): medium 1.08x with the forward check and 1.44x with forward and backward; large 1.06x and 1.16x.
- `AttentionCheck`, bf16 inference: medium 1.09x (every=4: 1.05x), large 1.04x (every=4: 1.03x). No false alarms; calibrated limits 5.0 to 5.5.
- Monitor recall benchmark, bf16 medium, fused: 100% of severe and 95% of small faults, 0 false alarms in 100 clean runs, the same as before.
- Burn-in, 10 minutes, 2 minute cycles, every dtype and pattern: 5 cycles passed on all three GPUs, about 950,000 runs each, up to 83 C and 140 W.

## Monitor overhead

- The profile showed the GPU was not the problem: with the fused check, total GPU busy time was no higher than plain PyTorch. The cost was Triton's Python launch path and the forward hook.
- Direct launch: after the first call for a key, the monitor launches Triton's compiled kernel itself. The key covers everything Triton specializes on (pointer dtypes and 16-byte alignment, integers equal to 1 or divisible by 16, and 64-bit offsets), plus the device, constants, warps and stages. The first call for a key still goes through Triton, so compilation and caching stay Triton's job. If the compiled object lacks the expected attributes in some other Triton version, the cache is skipped. `SDCWATCH_FAST_LAUNCH=0` turns it off.
- `triton.cdiv` cost about 10 us per call on that host, so plain integer division replaced it on the launch path.
- The "fused check + store re-read" row of `profile_overhead.py` ranged from 1.23x to 1.60x across runs on the busy host, with no change to that code path. `run_benchmark.py` put the same mode at 1.06x. It is an opt-in diagnostic mode and is left as is.

## Backward check

- Opt-in, because it is real GPU work: the checked kernel is slower than cuBLAS on transposed operands, and the row sums of x are an extra pass over the activations every step.
- The checksum vectors use strided views of W and x, so nothing is copied. `_pick_config` tunes the backward shapes like any other shape.
- The bias gradient is a plain sum and is not checked.
- A gradient in a different dtype than the weight (mixed precision with autocast) falls back to plain matmuls for that layer, because the kernel needs matching dtypes.
- Fault kinds `grad_input` and `grad_weight` reuse the accumulator fault of the forward kernel, so the test flips the same kind of bit in each matmul.
- `column_sums()` was the forward check's main training cost too, so it was fixed in its own commit: `sum(dtype=torch.float32)` and `vector_norm(ord=1, dtype=torch.float32)` give the same bits as summing a float32 copy for a contiguous tensor (checked on GPU for bf16, fp16 and fp32 and several shapes), with no copies. For a transposed (strided) view the sum can differ in the last bit, which is within the checksum's noise. The CPU path still sums in float64.

## AttentionCheck

- Sampled recompute, not a checksum, because fused attention never stores the scores. An exact check would need our own attention kernel, which is out of scope for 0.3.0.
- It patches `torch.nn.functional.scaled_dot_product_attention` while attached. `remove()` restores it, also after an exception in a `with` block. If something else patched the function after us, our wrapper stays in that chain but stops checking, and a later `remove()` unwraps it.
- Ratio: max |fast - reference| over eps of the output dtype times the row's largest reference value. Rows that are fully masked are NaN on both sides and count as matching.
- Call sites are grouped by query and key shapes, dtype and causality. Uncalibrated sites use `tau=64`.
- The slice is picked by indexing, not `reshape`, because a model's q, k and v are often strided views and `reshape` would copy the whole tensor. That copy took the medium-model cost from 1.09x to 1.16x before the fix.
- PyTorch's causal mask is aligned to the top left (`tril(0)`), also when the query is shorter than the keys. The check uses the same.

## Burn-in

- Each cycle is a normal `run_check`, so all its tests apply. Default cycle length 5 minutes, sizes 1024, 2048 and 4096 in turn, every dtype and pattern.
- Limits per size, set on the first clean cycle at that size. If that first cycle fails, the next cycle at that size calibrates again.
- Exit codes: 1 on a failure, 130 when stopped with Ctrl-C or SIGTERM, else 0.
- Stopping, tested on a shared lab server with 3 GPU workers: Ctrl-C to the whole process group, SIGINT to the parent only, and SIGTERM to the parent only. Each ended in 1 to 3 s with exit code 130 and the summary, with no workers left and the GPU memory freed. Before the fix, SIGTERM to the parent left all three workers at 100% GPU until the end of their cycle, and a group Ctrl-C printed a traceback from each worker.
- When testing this from a script, start Python with the default SIGINT handler: bash starts background jobs of a non-interactive script with SIGINT ignored, and Python then ignores Ctrl-C too.
- An unplanned 1 hour burn-in (the Ctrl-C test lost its ssh link before it sent the signal) ran 44 cycles on all three GPUs, about 3.6 million runs each, up to 83 C, with no failures.
- A cycle runs a little longer than its budget (2:15 for a 2 minute cycle on the A4000s), because each cycle runs its own warm-up before the timed part.

## AMD (ROCm)

- Detection: `torch.version.hip`. ROCm GPUs are `cuda` devices in PyTorch, so no other path changes.
- Tile configs: num_stages 2 for Triton's AMD pipeliner, warps sized with AMD's wavefronts in mind (64 lanes on Instinct GPUs, 32 on Radeon). Triton's AMD backend defaults to 2 stages and allows TF32 only on gfx942 (MI300), which is why fp32 stays IEEE. The health check's fixed AMD config means AMD digests never equal NVIDIA ones, which is fine because the vote compares GPUs of one model.
- fp32 is always IEEE on ROCm, and the monitor's TF32 setting is ignored there, in the kernel and in the checksum vectors alike, so the two cannot disagree.
- The direct launch is skipped on ROCm, because it was only tested against Triton's NVIDIA launcher.
- Sensors still need NVML, so there are no readings on AMD; the report says why, as in 0.2.0.
- The tests patch `torch.version.hip` on CPU. `scripts/run_v030_amd_check.sh` runs the test suite, the self-tests, a 2 minute check of every dtype and pattern, a digest stability check, the training cost benchmark and a short burn-in, into one results file.
