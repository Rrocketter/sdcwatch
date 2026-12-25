# Design notes

Why sdcwatch works the way it does. Each section is one decision, what we picked, and what we gave up.

## 1. Check the accumulator, not the stored output

ABFT (algorithm-based fault tolerance) for a matmul `y = x W^T` uses one identity: the row sums of `y` equal `x . c`, where `c` holds the column sums of `W`. Compare the two and any wrong multiply or add in a row shows up.

The first version computed the row sums from `y` after it was written to memory. In fp32 that works well. In bf16 it barely works, because `y` has already been rounded to 8 mantissa bits, and that rounding noise is larger than most real faults. Calibrated, it caught 75% of severe faults and 4% of minor ones in bf16.

The fused kernel computes the row sums from the fp32 accumulator inside the matmul, before rounding. Both sides of the comparison are now fp32, so the noise floor is fp32 rounding in every precision, about 10,000x lower than bf16. Same faults, same model: 100% of severe and 95% of minor.

Cost: we replace cuBLAS with our own Triton matmul. In bf16 it runs at 0.97x to 0.99x cuBLAS speed. In fp32 IEEE it is slower (1.32x), so for pure fp32 the unfused check is still the better choice.

## 2. Store `c` at attach time

`c` (the column sums of the weights) is computed once when the monitor attaches, not on every forward pass. That makes the check catch corrupted weights too: if a weight bit flips in memory, `y` changes but the stored `c` does not, so the sums disagree. The price is that training code must call `refresh()` after each optimizer step, because the weights change on purpose.

## 3. One kernel launch per layer

The first fused version launched a second small kernel per layer to compare the sums, and spent 1.3 ms of a 10.5 ms forward pass on host time (Python and launches), plus 1.4 ms because all the `x . c` work sat on one column of tiles.

Now every tile does an equal slice of the `x . c` work after its main loop, and the last tile to finish each row block (found with an atomic counter) adds up all the parts and writes the worst ratio into one device buffer with `atomic_max`. No second launch. Results stay on the GPU until `flush()`, which reads every layer with one sync.

Details that matter for correctness: a `debug_barrier` before the counter increment so the partial sums are visible, `.cg` loads so the last tile reads from L2 and never a stale L1 line from an earlier layer, and an `atomic_xchg` that resets the counter so one shared scratch buffer serves every layer.

## 4. Calibrate the threshold per layer

The textbook error bound for floating point sums is about 1,000x looser than the real clean error. Using it means missing most faults. So the monitor runs some clean batches first, records the worst ratio per layer, and sets each layer's limit to 8x that. Across every benchmark so far this gave zero false alarms on 100 clean runs. Proving that over 10,000+ runs is still on the to-do list, and it matters more than any recall number: a tool that flags healthy GPUs gets uninstalled.

The health check calibrates too, at the start of each run. Version 0.1.0 used a fixed limit of 8 instead, because clean ratios stayed below 0.5 in every test. The first run on real GPUs showed why that was wrong: the noise estimate grows with matrix size much faster than the real rounding error, so at 2048 x 2048 a flipped bit that zeroed one output scored only 1.4, while clean runs scored 0.00087. The repeat test caught the flip, but the checksum did not. Now each GPU runs every test pattern once before the timed run, the limit is set to a multiple of the clean noise of the median GPU (so one faulty GPU cannot loosen it), and it is never above 8. The multiple was 64x until the change described below, and is now 8x. This works because the kernel config is fixed: a healthy GPU gives the exact same ratio for a pattern on every run. `sdcwatch selftest` now passes only if the checksum itself catches the flipped bit.

Since 0.2.0 the limit is set per dtype and input pattern, with the same rule. See section 12.

## 5. Fixed kernel config in the health check

The in-run monitor autotunes the tile size per matrix shape for speed. The health check does not. It uses one fixed config on every GPU, so two healthy GPUs of the same model run the exact same sequence of floating point operations and produce bit-identical output. That is what makes the repeat test and the cross-GPU vote possible. It costs some speed, which does not matter for a check that runs for two minutes.

## 6. Majority vote with exact integer digests

To name the bad GPU in data-parallel training, every rank hashes its weights after each step and the ranks compare. The digest is a sum of the raw integer bit patterns. Integer addition wraps modulo 2^64 and is associative, so the result is identical on every rank no matter what order the GPU reduces in. A float sum would not be.

The odd one out is named by majority vote, so naming needs 3 or more ranks. With 2 ranks that disagree we flag both, because there is no way to tell which one is wrong.

A compute fault inside one GPU's forward pass is different. Its bad gradient gets averaged into every replica by all-reduce, so all copies stay identical and the digest sees nothing. Only a check on that GPU during the step (the ABFT monitor) can name it. Recovery means rolling back to the last checkpoint, because every copy of the model is now wrong.

## 7. Triton instead of CUDA C

Triton kernels are Python, short enough to read in one sitting, and Triton also compiles for AMD GPUs. CUDA C would be faster to tune but would lock the project to NVIDIA and be much harder for outside contributors to review. For a tool people run on their own clusters, being easy to audit matters.

## 8. A backend interface for other chips

Everything specific to one kind of hardware sits behind one small class in `sdcwatch/backends/base.py`: list the devices, precompute the column sums, run a checked matmul and return the ratio. The health check, the report and the vote do not know which chip they run on. A TPU or Trainium backend is one new file. The `torch` backend already runs on anything PyTorch supports, with a weaker check, so there is always a fallback.

## 9. Fault injection is part of the product

You cannot test a detector for rare hardware faults by waiting for them. So injection is built in at every level: bit flips in weights, in stored outputs, and inside the kernel's accumulator at a chosen step of the K loop. `sdcwatch selftest` uses the same mechanism so any user can confirm, on their own machine, that the check catches a real flip and blames the right GPU.

The self-test flips one bit per dtype and pattern, at the largest output of row `size // 3`. In 0.1.x the site was fixed, so the margin over the limit depended on the value that happened to sit there. The flip must make that output nearly vanish, not grow: a flip that makes an output huge passes even a loose limit. The Triton backend therefore flips bit 28 of the fp32 accumulator when it is set (the 0.1.x flip), and otherwise the highest exponent bit that is set. Either way the output shrinks by 2^32 or more. That is the hard case, the flip that the fixed limit of 0.1.0 missed: at 2048 x 2048 these flips score about 5 to 15, under 8, while the calibrated limit on the A4000s was about 0.06. The torch backend checks bf16 and fp16 outputs only after rounding, and there a flip that shrinks the output can stay under the limit at size 2048. That is its known weakness, so in those two dtypes it flips the highest exponent bit that is 0, which makes the output larger. How often random flips are caught is measured by the benchmarks, not by the self-test.

## 10. Result sharing is opt-in

Many open source infra tools collect anonymous usage data by default with an opt-out. We chose opt-in. The people we most want running sdcwatch are cloud operators, and their first question is "what does this send off my cluster." The honest answer has to be "nothing, unless you ask it to." The payload is a short, documented JSON object with no hostnames or identifiers, and it prints in full when no server is set, so anyone can read exactly what would be sent. See [TELEMETRY.md](TELEMETRY.md).

## 11. Read-only and no root

The health check only touches its own GPU memory. It does not need root, does not load kernel modules, does not reset GPUs, and does not write files unless asked. That keeps the trust bar low enough that an operator can try it without a security review.

## 12. Input patterns, each with its own limit

Random Gaussian inputs exercise the common case. Faulty hardware can be picky, so `--patterns` adds inputs that push other corners of the math: all ones (every output exact), signs that alternate so each dot product and each row sum cancels, exponents near the top and bottom of each dtype's range, and subnormal inputs. `--dtype all` runs bf16, fp16 and fp32 in the same loop.

Each dtype and pattern pair gets its own checksum limit, by the calibration rule above: a multiple of the clean noise of the median GPU, at most 8. With one shared limit, the noisiest pattern would set it, and every other pattern would lose sensitivity. This is safe for the same reason as before: the kernel config is fixed, so a healthy GPU gives the same ratio for each input on every run.

Two choices keep the new patterns from raising false alarms:

- The large and small patterns scale by a power of two per dtype. fp16 tops out at 65504, so its scale is much smaller than for bf16 and fp32. The scales also keep the fp32 checksum sums of 2048 x 2048 products from overflowing, and keep them far above the `1e-30` floor in the ratio's denominator, where the check would stop being relative.
- In the subnormal pattern, half the entries of x and w are subnormal and the rest are normal. In bf16 and fp32, a product with a subnormal factor is many orders of magnitude below the checksum noise. A GPU that flushes subnormals to zero in the tensor cores but not in the CUDA cores still passes. In fp16 the subnormals are normal fp32 numbers, so there they count in full.

## 13. Read results once per batch

Through 0.1.x, the health check waited for the GPU twice per run: once to read the checksum ratio and once for the bit-for-bit repeat test. While Python launched the next run, the GPU sat idle. Now each run writes its ratio into one slot of a small buffer on the GPU (the kernel already folds its ratio in with `atomic_max`), and its repeat-test result into a second buffer. The host reads both with one sync every 32 runs. Then it counts failures exactly as before. Every run is still checked against the same limit and the same reference output. The tile config is unchanged, because changing it would change the bits and the noise.

The one-sync-per-batch path is `Backend.checked_matmul_into()`. A backend without it falls back to `checked_matmul()`, which waits, so it still works.

Batching alone made one GPU faster (30 TFLOP/s against 24.5 on an RTX A4000) but three GPUs slower, because the GPUs ran in threads of one Python process. The host work of a run, mostly the Triton launch, takes about 240 us on the 2.2 GHz Xeon we tested on, and only one thread can hold Python's interpreter lock at a time. In 0.1.x each thread let go of the lock while it waited for the GPU, so the waiting hid part of the problem. Without the waits, three threads did about 13 TFLOP/s each. So with two or more GPUs, each GPU now runs in its own worker process. The workers are started with `subprocess` and import only sdcwatch: `multiprocessing` would run the caller's main script again in each worker. Each worker builds the inputs from the same seeds, loads the kernels the warm-up compiled, and starts when the parent sends the deadline. The parent samples the sensors and collects the results. On 3x RTX A4000 each GPU then does 29 to 30 TFLOP/s, 1.4x what 0.1.1 did on the same machine, and the outputs are bit-identical to 0.1.1.

## 14. GPU sensors are optional and stay local

Temperature, clocks and power help explain a failure: a GPU that fails only when hot, or that throttles. They are read through NVML (the `nvidia-ml-py` package), which is optional. Without it, on ROCm, on Apple GPUs and on CPUs, the check runs the same and the report says why there are no readings. The main process samples about once a second while the GPU workers run, so NVML calls never sit in the checked loop. NVML numbers GPUs across the whole machine and ignores `CUDA_VISIBLE_DEVICES`, so GPUs are matched by UUID, then by PCI bus ID.

The readings go into the local report and its JSON. They are not in the shared summary. Temperature and power can say something about a site's cooling and power setup, and the summary should hold only what is needed to count failures.

## 15. Launch the compiled kernel directly

In 0.2.0 the fused monitor cost about 18% of a TinyGPT medium forward pass in bf16, and the GPU was not the reason: its busy time with the check was no higher than without. The cost was host time. Triton's Python launch path binds the arguments and works out which compiled variant to use on every call, about 125 us per launch on a 2.2 GHz Xeon, and a forward hook on every Linear added torch's slow hook path on top.

Since 0.3.0, after the first call for a given set of shapes, dtypes, flags and tile config, the monitor keeps Triton's compiled kernel and launches it directly. The cache key holds everything Triton specializes on: pointer dtypes and 16-byte alignment, integers equal to 1 or divisible by 16, and whether an offset needs 64 bits. The bookkeeping moved into the patched forward, so there is no hook on the in-kernel path, and the per-layer kernel arguments are built once. Host time per launch fell to about 80 us. A test checks that the direct launch and Triton's own dispatch give the same bits; `SDCWATCH_FAST_LAUNCH=0` turns the direct launch off. The direct launch is only tried on NVIDIA GPUs.

## 16. Check the backward pass with the same kernel

A Linear layer's backward pass is two more matrix multiplies, so the same checksum covers it with no new kernel:

- `dL/dx = dL/dy W` is `abft_linear(dL/dy, W^T)`. Its checksum vector is the row sums of W, stored with the forward checksums and updated by `refresh()`.
- `dL/dW = dL/dy^T x` is `abft_linear(dL/dy^T, x^T)`. Its checksum vector is the row sums of x, computed in each backward pass, because x changes every step.

Both use strided views, so nothing is copied. Each multiply has its own slot in the result buffer, so calibration, `flush()` and the events work as for the forward check. The bias gradient is a plain sum and is not checked. It is off by default (`check_backward=True`), because it is real GPU work: the checked multiplies are slower than cuBLAS on transposed operands, and the row sums of x are an extra pass over the activations.

Building that sum was also the largest part of the forward check's own training cost. `column_sums()` copied each weight to fp32, then again for its absolute value, after every optimizer step. It now sums with `dtype=torch.float32` and uses `vector_norm(ord=1)`, which gives the same bits for a contiguous tensor with no copies, about 4x faster.

## 17. Attention: sample and recompute, not a checksum

Fused attention kernels never store the score matrix, so there is nowhere to put a checksum without writing our own attention kernel, and a slower kernel of our own would defeat the point. `AttentionCheck` instead recomputes one (batch, head) slice of each `scaled_dot_product_attention` call in fp32 with plain matmuls and softmax, and compares it with the fast kernel's output. The slice moves on with every call, so every head of a call site is covered after batch x heads calls. Limits are calibrated per call site (shape, dtype and causality), as for the monitor, and the results wait on the GPU until `flush()`.

This is a sampled check: one call sees 1 / (batch x heads) of the output. A unit that is always wrong is found within one pass over the heads; a fault that comes and goes is found over many steps, not on the step it happens. The docs say so, because it is a weaker promise than the matmul checksum makes.

## 18. Burn-in keeps its limits

`sdcwatch burnin` runs check cycles back to back for hours, with matrix sizes taking turns. Each cycle is an ordinary `run_check`, so everything in sections 4 to 14 applies. The one change: the first clean cycle at each size sets the limits for that size, and every later cycle at that size reuses them (`run_check(limits=...)`). Otherwise a GPU that drifts as it heats up would re-calibrate itself a little looser every cycle. Limits are per size because the clean noise depends on the size.

## 19. AMD through ROCm

A ROCm build of PyTorch shows AMD GPUs as `cuda` devices and ships its own Triton, so the same kernel and the same code paths apply. What changes: tile configs for AMD wavefronts (64 lanes on Instinct GPUs, 32 on Radeon) and Triton's AMD pipeliner, fp32 always in IEEE math (Triton allows TF32 only on MI300 and refuses the setting on other AMD GPUs), and Triton's normal dispatch in place of the direct launch. None of this has run on AMD hardware yet, so it is marked experimental, and `scripts/run_v030_amd_check.sh` is the first test for anyone with an AMD machine.

### Calibration that the GPU under test cannot fool (after 0.3.0)

Yiheng Gao ran sdcwatch on an H100 next to V-ABFT and found two problems with the limits.

1. A fault that is there from the start sets its own limit. The warm-up measured the clean noise on the same GPU it was about to check. A sign-bit flip that was wrong on every run raised that noise, the limit rose with it (up to the cap of 8), and the check passed. The median of several GPUs helps only when there are several GPUs, and the cap only when the flip is large. Now the warm-up checks its outputs against a float64 reference on the CPU before it trusts them. A full reference costs as much as the check, so it checks the 32 rows whose sums are furthest from the exact sums, element by element. The calibrated noise is the worst row of the checksum, so a fault that raises it is in one of those rows. The tolerance is a worst-case rounding bound (output eps plus K x fp32 eps x sum |x||w|), so a healthy GPU never fails it. A GPU that fails it is marked failed and left out of the noise.
2. 64x had no false-alarm target behind it. At bf16 2048 on the H100, 8x raised detection from 75% to 92% with no false alarms on 512 clean Gaussian pairs. The check can afford 8x because its inputs and kernel config are fixed: a healthy GPU repeats its warm-up ratio exactly (every clean ratio in the 0.2.0 and 0.3.0 GPU runs equalled the warm-up noise), so the margin only covers differences between GPUs. `scripts/sweep_margin.py` measures that headroom on new hardware.

Not changed yet: the noise estimate itself is a sum of |x||w|, which cannot see sign cancellation. In the health check this is harmless, since each limit is measured on the inputs it then checks. It matters for limits reused on other data, such as the in-run `ABFTMonitor`, which calibrates on clean batches and then checks new ones. V-ABFT models the rounding error from the mean and variance of the inputs instead, which accounts for cancellation. That is the planned next step.

## 20. Replay the job's own inputs

Synthetic patterns miss a unit that is only wrong for certain operands. `Capture` saves what a job really multiplied, and `sdcwatch replay` runs it again on every GPU.

**Two triggers.** The monitor reads its results at `flush()`, long after the layer ran, so a mismatch trigger has to keep copies of the inputs and outputs on the GPU until the end of the step. The limit it triggers on scales with sum |x||w|. When x and w cancel, that sum is large compared with the output, and the limit is loose in the same proportion. Replay therefore reports the excess: how much larger sum |x||w| is than for Gaussian inputs with outputs of the same size. Captures taken every N steps do not depend on that limit.

**The weights must be the ones that were used.** They are too large to copy on every step, so they are read in `step()`. A digest of their bits, taken in the forward pass, must still match. If the optimizer ran first, the capture is dropped and counted instead of being saved with weights that would make a healthy GPU look wrong.

**When different bits count as a fault.** Within a replay, a GPU must repeat its own bits, and GPUs of one model must agree. The output saved by the job is held to the same standard only for the sdcwatch kernel, on the same GPU model with the same software versions. cuBLAS does not promise the same bits when a job uses several CUDA streams, so there a difference inside the rounding bound makes the result inconclusive, not failed.

**Split sums.** By default PyTorch lets cuBLAS split a bf16 or fp16 matmul and add the parts in that dtype. On inputs that cancel, a healthy GPU can then fall outside the fp32 rounding bound. Replay sets the job's own flags again, and an output that only a split sum could explain is inconclusive, neither a failure nor a pass.

**A fault that does not come back is not a pass.** It gets its own result and exit code 3. So does a capture replayed without the GPU it came from, a mismatch that could not be saved, and inputs or weights that hold NaN or inf, because almost any output is right there. Exit code 1 is kept for a GPU that was caught during replay.

**Capture must not hurt the job.** Files are written under a temporary name and renamed, so a killed job leaves nothing that replay would accept, and every file is checked against its SHA-256 when it is read. A tenth of the disk stays free, but at most 100 GB: on a 28 TB array with 2.6 TB free, the plain 10% rule refused every capture. Errors inside capture are logged and counted, never raised.

What it cannot see: inputs that were already wrong when they reached the layer, faults that need heat or a neighbouring job, copies between GPUs, and number formats the kernel does not support. NVFP4 would need the packed values and scales, and the serving library's own kernel to rerun them, because unpacking to bf16 tests different circuits.
