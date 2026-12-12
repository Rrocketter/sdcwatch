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

The health check calibrates too, at the start of each run. Version 0.1.0 used a fixed limit of 8 instead, because clean ratios stayed below 0.5 in every test. The first run on real GPUs showed why that was wrong: the noise estimate grows with matrix size much faster than the real rounding error, so at 2048 x 2048 a flipped bit that zeroed one output scored only 1.4, while clean runs scored 0.00087. The repeat test caught the flip, but the checksum did not. Now each GPU runs every test pattern once before the timed run, the limit is set to 64x the clean noise of the median GPU (so one faulty GPU cannot loosen it), and it is never above 8. This works because the kernel config is fixed: a healthy GPU gives the exact same ratio for a pattern on every run. `sdcwatch selftest` now passes only if the checksum itself catches the flipped bit.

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

## 10. Result sharing is opt-in

Many open source infra tools collect anonymous usage data by default with an opt-out. We chose opt-in. The people we most want running sdcwatch are cloud operators, and their first question is "what does this send off my cluster." The honest answer has to be "nothing, unless you ask it to." The payload is a short, documented JSON object with no hostnames or identifiers, and it prints in full when no server is set, so anyone can read exactly what would be sent. See [TELEMETRY.md](TELEMETRY.md).

## 11. Read-only and no root

The health check only touches its own GPU memory. It does not need root, does not load kernel modules, does not reset GPUs, and does not write files unless asked. That keeps the trust bar low enough that an operator can try it without a security review.
