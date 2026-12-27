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

## Healthy GPUs

Every dtype and pattern at sizes 1024, 2048 and 4096, with no fault: nothing was reported wrong with the Triton backend on an A4000 or with the torch backend on an Apple GPU.

The torch backend on an A4000 passed at 2048 and 4096, but fails at some sizes in bf16. This is not new: 0.3.5 fails at the same sizes. With `--backend torch`, bf16 at sizes 1000, 1024, 1032 and 1280 is reported wrong on all three healthy GPUs we tried (every pattern except `ones`, the same cases in both versions), because cuBLAS has a larger error there than fp32 accumulation with one rounding (rms 0.0020 to 0.0024 against 0.0017). Sizes 256, 512, 768, 1536 and 2048 pass. The default Triton backend is not affected. Not fixed here.
