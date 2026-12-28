# Notes for 0.3.6

## The case

Yiheng Gao found a fault on an H100 that 0.3.5 passes: a sign flip at output (1389, 2038) of random case #3, bf16, size 2048, on every run. The value goes from +0.992 to -0.992. `_verify_output` compared only the 32 rows whose sums were furthest from the exact sums.

An RTX A4000 with the same flip in the fp32 accumulator of the kernel gives the same result. 0.3.5 passes. The clean checksum ratio of the case is 0.00087, the ratio with the fault is 0.27, and the limit that 0.3.5 then sets from it is 2.16.

Rank of the row (1 is the most suspicious) by row-sum error:

| Output | By row-sum error | Divided by the expected error of the row |
|---|---|---|
| Exact result rounded to bf16, sign flipped | 273 | 289 |
| A4000 kernel output, sign flipped | 275 | 288 |

Yiheng Gao suggested dividing each row by its expected error. That does not find this case, on the CPU or on the GPU. The expected error (the bf16 rounding of each output, added in quadrature) is between 1.11 and 1.30 for all 2048 rows, so dividing by it hardly changes the order.

## The fix

Up to size 2048 every output is compared with a float64 product from the CPU. The reference and the tolerance are made once per case and used for every GPU. The tolerance is the same as in 0.3.5.

Above size 2048 the rows are ranked by their worst 64-column block sum, and the worst 32 rows are compared. A full reference at 4096 was tried first. With every dtype and pattern it made the warm-up 24 s longer with 20 CPU threads and 60 s longer with 4, and the rule was to stay under 30 s. It costs some detection. With the same bf16 faults at size 4096, a full reference finds 99.7% of the sign flips and 95.7% of the mantissa flips, and the block ranking finds 97.7% and 90.0%. `FULL_VERIFY_SIZE` in `healthcheck.py` sets where it starts.

Seconds in the warm-up, one A4000, Xeon E5-2630 v4, other jobs running on the machine:

| Size | CPU threads | bf16 random (4 cases): 0.3.5 | 0.3.6 | every dtype and pattern (27 cases): 0.3.5 | 0.3.6 |
|---|---|---|---|---|---|
| 1024 | 20 | 0.06 | 0.16 | 0.42 | 1.04 |
| 1024 | 4 | 0.12 | 0.28 | 0.77 | 1.78 |
| 2048 | 20 | 0.21 | 0.80 | 1.49 | 5.69 |
| 2048 | 4 | 0.39 | 1.77 | 2.51 | 12.06 |
| 4096 | 20 | 0.96 | 1.00 | 6.88 | 7.86 |
| 4096 | 4 | 1.71 | 2.14 | 12.01 | 11.70 |

`sdcwatch burnin` runs the warm-up in every cycle, so each cycle at size 2048 gets 4 to 10 s longer.

## Faults that are there from the start

One bit of one fp32 accumulator value of the Triton kernel, at a random output, flipped on every run. "Sign" is bit 31 and "mantissa" is bit 22, the highest mantissa bit. One GPU, so no vote. A fault counts as found if the reference check reports it, or if its ratio is above the limit the warm-up then sets. The same faults were used for both versions, with seeds fixed before the run.

| Size | dtype | Flip | Faults | 0.3.5 | 0.3.6 | 0.3.5, random pattern only | 0.3.6, random pattern only |
|---|---|---|---|---|---|---|---|
| 2048 | bf16 | sign | 1400 | 92.7% | 99.7% | 92.2% | 99.5% |
| 2048 | bf16 | mantissa | 1400 | 66.6% | 99.2% | 60.8% | 99.0% |
| 2048 | fp16 | sign | 1400 | 93.5% | 93.9% | 98.8% | 99.2% |
| 2048 | fp16 | mantissa | 1400 | 82.4% | 85.1% | 95.8% | 99.0% |
| 2048 | fp32 | sign | 1400 | 99.3% | 99.3% | 98.8% | 98.8% |
| 2048 | fp32 | mantissa | 1400 | 96.4% | 96.4% | 97.2% | 97.2% |
| 4096 | bf16 | sign | 350 | 91.4% | 97.7% | 88.0% | 97.0% |
| 4096 | bf16 | mantissa | 350 | 50.3% | 90.0% | 45.0% | 90.0% |
| 4096 | fp16 | sign | 350 | 92.6% | 93.7% | 98.0% | 100.0% |
| 4096 | fp16 | mantissa | 350 | 80.0% | 82.0% | 94.0% | 96.0% |
| 4096 | fp32 | sign | 350 | 98.9% | 98.9% | 99.0% | 99.0% |
| 4096 | fp32 | mantissa | 350 | 92.6% | 92.6% | 91.0% | 91.0% |

What is still missed:

- Outputs close to zero, where the change is inside the rounding tolerance. At size 2048 every missed bf16 output was below 6% of the median output.
- The "small" pattern in fp16. Its outputs are about as large as the tolerance floor of 4 x the smallest normal fp16 number (0.00024), so 60% of the sign flips and none of the mantissa flips are found, before and after. The floor is the same as in 0.3.5.
- At size 4096, outputs that are small next to the others in their 64-column block.

## Healthy GPUs with the Triton backend

Every dtype and pattern at sizes 1024, 2048 and 4096, with no fault: nothing was reported wrong on an A4000. At sizes 1000, 1024, 1027 and 2048 the outputs and ratios are bit-identical to 0.3.5.

## The torch backend failed healthy GPUs

`--backend torch` reported healthy A4000s as wrong at many sizes. 0.3.5 does the same. It matters because this backend is picked on its own when Triton is missing, and `sdcwatch burnin` tests size 1024 by default. There were two causes.

**1. cuBLAS can round more than once inside one product.** At some shapes it adds up the K terms in two to four parts, and rounds to bf16 or fp16 after each part. At size 1024 the first part ends at k = 384, at size 1280 at k = 640, at size 511 there are four parts. We found the parts with inputs whose small terms only survive if they are added before a rounding. At size 1024 only 63% of the bf16 outputs then equal the exact value rounded once, against 99.9% at size 2048. This is normal behavior, not a fault, but we cannot see why cuBLAS picks these shapes. Every size with parts failed in bf16, and no size without parts failed for this reason. The check that failed is the CPU reference in the warm-up, which allows one rounding. The checksum, the repeat test and the GPU vote all passed. fp16 has parts as well. Its rounding is 8 times finer, so it only failed at a few sizes below 1024 (481, 511 and 777 of those we tried).

**2. In the `ones` pattern all outputs can round the same way.** Every output is the size of the matrix. bf16 cannot hold 1027 and stores 1024, in every output, so the error adds up over the row instead of averaging out. Here the checksum limit failed: the ratio was 11.8 and the largest limit is 8.

**The fix.** From PyTorch 2.8 on, `torch.mm(..., out_dtype=torch.float32)` multiplies bf16 or fp16 inputs and returns fp32. The backend uses that, rounds once, and takes the row sums before the rounding. A change in the stored, rounded output still counts. No tolerance or limit was made wider.

**It is still the bf16 multiply.** The inputs stay bf16. TFLOP/s of the bare multiply on an A4000, size 2048:

| PyTorch | bf16 | bf16 with fp32 output | the same inputs as TF32 | as fp32 |
|---|---|---|---|---|
| 2.15.0 | 73 | 67 | 31 | 10 |
| 2.8.0 | 71 | 64 | 34 | 10 |
| 2.1.0 | 71 | not available | 33 | 11 |

A product that ran as TF32 or fp32 could not reach 64. At size 2048, where cuBLAS rounds once, the rounded result is also bit-identical to the plain bf16 product.

**PyTorch 2.1 to 2.7** cannot do this. The backend does not convert the inputs there, because that would test another mode of the GPU. It keeps the plain bf16 multiply and first probes whether the GPU library rounds more than once at this size. If it does, bf16 is not tested at that size, and neither is fp16 below size 1024. The report lists what was not tested and why. If nothing is left, the command stops with exit code 2. Size 1024 in bf16 is one of these sizes, size 2048 and 4096 are not.

**CPU, Apple GPUs and older PyTorch** sum the rounded outputs, so `ones` is not tested at sizes that the dtype cannot hold exactly. It is listed as not tested. On an Apple GPU and a CPU, 56 sizes from 64 to 2047 gave no other false failure in bf16 or fp16.

**Clean sweep.** 223 sizes from 255 to 4096: every 16th up to 2048, every 64th above, and 78 sizes in between, many of them odd. The runs after the fix add 30 odd or uneven sizes above 2048. Every pattern in bf16, fp16 and fp32, on healthy A4000s, two runs each.

| | bf16 | fp16 | fp32 |
|---|---|---|---|
| 0.3.5, PyTorch 2.15.0: sizes with a false failure | 77 of 223 | 3 of 223 | not run |
| The reference of 0.3.6 with the old multiply | 77 | 5 | 0 |
| After, PyTorch 2.15.0 and 2.8.0 (253 sizes, nothing skipped) | 0 | 0 | 0 |
| After, PyTorch 2.1.0 (253 sizes, what is not skipped) | 0 | 0 | 0 |
| Not tested, PyTorch 2.1.0 (`ones` alone not counted) | 87 of 253 | 24 of 253 | 0 |

With PyTorch 2.15.0 the largest error in bf16 is now 0.50 of the tolerance. It was 29 times the tolerance. Above size 2048 the check compares 32 rows. In the sweep every row was compared as well, with the same result. `sdcwatch burnin --backend torch` with every dtype and pattern ran 7 cycles at sizes 1000, 1024, 1027, 1280, 2048 and 4096 on three A4000s (4.9 minutes, 550,000 runs) with no failure.

**Injected faults that the torch backend finds.** One flipped bit in one stored output, the same faults before and after, one A4000, all patterns. "Mantissa" is the highest mantissa bit. "Start" means the fault is there from the first run and is found by the CPU reference or by the limit. "Checksum" means the fault comes later and only the checksum counts. In a real check the repeat test also finds every later flip that changes an output.

| Size | dtype | Flip | Faults | Start, before | Start, after | Checksum, before | Checksum, after |
|---|---|---|---|---|---|---|---|
| 1024 | bf16 | sign | 1400 | (false failure) | 99.7% | 35.6% | 100.0% |
| 1024 | bf16 | mantissa | 1400 | (false failure) | 99.5% | 14.3% | 100.0% |
| 1024 | bf16 | any bit | 1400 | (false failure) | 88.9% | 27.1% | 99.6% |
| 1024 | fp16 | sign | 1400 | 93.8% | 93.8% | 90.3% | 99.9% |
| 1024 | fp16 | mantissa | 1400 | 85.4% | 85.4% | 47.1% | 99.9% |
| 1024 | fp16 | any bit | 1400 | 71.3% | 71.3% | 44.0% | 93.3% |
| 2048 | bf16 | sign | 700 | 100.0% | 100.0% | 35.9% | 100.0% |
| 2048 | bf16 | mantissa | 700 | 99.4% | 99.4% | 14.3% | 99.9% |
| 2048 | bf16 | any bit | 700 | 83.3% | 83.3% | 27.0% | 96.3% |
| 2048 | fp16 | sign | 700 | 94.7% | 94.7% | 91.9% | 100.0% |
| 2048 | fp16 | mantissa | 700 | 85.1% | 85.1% | 49.0% | 99.6% |
| 2048 | fp16 | any bit | 700 | 63.4% | 63.4% | 43.6% | 74.7% |
| 4096 | bf16 | sign | 140 | 97.9% | 97.9% | 20.0% | 100.0% |
| 4096 | bf16 | mantissa | 140 | 92.9% | 92.9% | 14.3% | 100.0% |
| 4096 | bf16 | any bit | 140 | 71.4% | 71.4% | 23.6% | 89.3% |
| 4096 | fp16 | sign | 140 | 94.3% | 94.3% | 82.9% | 100.0% |
| 4096 | fp16 | mantissa | 140 | 84.3% | 84.3% | 37.9% | 99.3% |
| 4096 | fp16 | any bit | 140 | 56.4% | 56.4% | 39.3% | 75.0% |

"Before" here is the CPU reference of 0.3.6 with the old multiply. At size 1024 in bf16 it reported 8 of the 9 clean inputs as wrong, so its rate says nothing about detection. fp32 did not change: 99.1%, 96.7% and 37.6% from the start and 99.9%, 100% and 58.7% with the checksum at size 1024. PyTorch before 2.8, CPUs and Apple GPUs keep the "before" checksum rates.

**Cost.** One checked multiply on an A4000 with PyTorch 2.15.0, without the repeat test. Memory is what the call needs on top of its inputs.

| dtype | Size | Time before | Time after | Memory before | Memory after |
|---|---|---|---|---|---|
| bf16 | 1024 | 0.52 ms | 0.66 ms (1.26x) | 22 MiB | 26 MiB |
| bf16 | 2048 | 0.70 ms | 1.12 ms (1.61x) | 64 MiB | 88 MiB |
| bf16 | 4096 | 3.59 ms | 5.21 ms (1.45x) | 232 MiB | 352 MiB |
| fp16 | 1024 | 0.52 ms | 0.66 ms (1.27x) | 22 MiB | 26 MiB |
| fp16 | 2048 | 0.72 ms | 1.13 ms (1.57x) | 64 MiB | 88 MiB |
| fp16 | 4096 | 3.77 ms | 5.59 ms (1.48x) | 232 MiB | 352 MiB |

So the torch backend does about a third fewer bf16 multiplies in the same time at size 2048. Most of the extra time is the second rounding and the sums, not the multiply. fp32 uses the same memory and took 1% to 3% longer, which is about the spread between runs.

ROCm goes through the same code as older PyTorch. It was not tested on AMD hardware.

## A software error is not a GPU fault

**The kernel did not compile on most PyTorch versions.** 0.3.5 was run on an A4000 with PyTorch 2.1.0, 2.8.0, 2.9.1, 2.10.0, 2.11.0, 2.12.1, 2.13.0, 2.14.1 and 2.15.0, each with its own Triton. The Triton kernel compiled only with 2.15.0 (Triton 3.9.0). With the others the default check reported a healthy GPU as FAILED.

- PyTorch 2.8.0 to 2.14.1 (Triton 3.4.0 to 3.8.0): the pass `TritonGPUOptimizeThreadLocality` moves a sum over a loop out of the loop. It stops on the assertion `loopResult.hasOneUse()`: the result of the loop may be used only once. The kernel used two of them in the ratio and again in the test that the sum is finite. That test was not needed. If a sum is not finite, the ratio is not finite either, and the ratio is tested too. Without it the kernel compiles on all of these versions. It is a change of three lines, two in the kernels of the check and one in the check of the stored output.
- PyTorch 2.1.0 (Triton 2.1.0): `tl.dot` has no `input_precision` and takes no accumulator. That would need a second version of the multiply, so it was not done.

The outputs and ratios with PyTorch 2.15.0 are bit-identical to 0.3.5 (sizes 1000, 1024, 1027 and 2048, every dtype and pattern). New tests check that sums and inputs that are not finite still give an infinite ratio.

**Before the check, a tiny run.** Every GPU runs the checked multiply once at size 64 (65 if 16 does not divide the size, because Triton compiles another kernel then), in every dtype, in a process of its own. A crash of the compiler or a hang cannot take the check down. `sdcwatch/preflight.py` sorts the error:

| What happens | Result | Exit code |
|---|---|---|
| The kernel does not compile, `--backend auto` | the torch backend is used, and a note says so at the start and in the report | that of the check |
| The kernel does not compile, `--backend triton` | stops, names the PyTorch and Triton versions | 2 |
| PyTorch cannot do the operation (fp16 on a CPU with 2.1.0) | that dtype is listed as not tested; if nothing is left, it stops | 0 or 2 |
| A CUDA error while the GPU runs: illegal memory access, uncorrectable ECC error and others | FAILED | 1 |
| The GPU gives no answer for 300 s (longer above size 4096) | FAILED | 1 |
| Out of memory, or another program holds the GPU | COULD NOT RUN | 2 |
| Any other error | COULD NOT FINISH, with the error | 2 |
| A worker process is killed from outside | COULD NOT FINISH | 2 |
| One GPU gives a compile error or an unknown error, others of the same model do not | FAILED for that GPU, no fallback | 1 |
| The kernel compiles nowhere, and one GPU has a CUDA error | FAILED for that GPU, the others are tested with the torch backend | 1 |
| A wrong result, and then any error | FAILED | 1 |
| A bug in sdcwatch itself | stops with the error | 2 |

A CUDA error before the kernel has ever run on a GPU counts as a fault only if a wrong setup cannot cause it. Otherwise it is unknown, for example "unknown error". Out of memory on one of several GPUs is not a fault of that GPU, although the others work.

After the fallback the check uses fp32, the default of the torch backend, and the note says so. fp32 does not use the tensor cores. `--dtype bf16` does.

**Test results.** With PyTorch 2.15.0 on A4000s: 330 tests passed and 2 were skipped, and 150 passed with three GPUs visible. A burn-in with every dtype and pattern on three GPUs passed (3 cycles, 370,000 runs). With each of 2.8.0 to 2.14.1, the test files that use the kernel gave 205 passed and 1 skipped, including the tests of the in-run monitor, which uses the same kernel. They ran just before the last fixes to the error handling. After those, the default check and a check of every dtype and pattern passed on every version. With 2.1.0, 66 of these tests fail, because they call the Triton kernel, or fp16 on the CPU, directly. The fused in-run monitor does not work there.

Tested for real on A4000s: the compile error (2.1.0), the fp16 error on the CPU (2.1.0), out of memory (a memory cap for the test process) and a GPU that gives no answer (one worker process was frozen while the other GPU went on). ECC errors and illegal memory accesses were not caused on purpose. Their tests use the error texts of the CUDA driver.

## Known limits

- The "small" pattern in fp16 is weak for faults that are there from the start (see above): 60% of the sign flips and none of the flips of the highest mantissa bit are found.
- At size 4096 the warm-up checks 32 rows, not every output.
- With PyTorch 2.1.0 the Triton kernel does not compile, and the check uses the torch backend. PyTorch 2.2 to 2.7 were not tested.
- A GPU that hangs while the main process sets up CUDA, before the tiny test run, still makes the command wait.
- The compiler can only crash the whole command if it crashes on the large input and not on the tiny one. This was not seen.
- An out-of-memory error during a burn-in ends it with exit code 2, unless `--keep-going` is set.
- The tiny test run adds about 5 s to the first check of a command (22.2 s against 17.0 s for a 5 s check on two A4000s).
