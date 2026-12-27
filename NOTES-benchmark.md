# Notes: sdcwatch and V-ABFT on the same faults

Both methods look at the same checksum difference. Only the limit differs, so `benchmarks/compare_vabft.py` lets every rule judge the same runs and the same faults. The rules are described at the top of that file.

"sdcwatch, checksum limit only" is the rule that the script prints as "sdcwatch, same input". It is only one part of `sdcwatch check`. The check also compares repeated runs of the same inputs bit for bit, so it can catch one-time faults that this limit misses. This benchmark does not measure that.

V-ABFT here is our own implementation of Algorithm 1 in [arXiv:2602.08043](https://arxiv.org/abs/2602.08043) by Yiheng Gao and co-authors. It is not their code. Nothing here measures the speed of either method.

## Setup

- Machine: a shared lab server, 2026-12-26, NVIDIA RTX A4000, driver 595.58.03. One GPU per run (GPUs 0, 1 and 3), all three runs at the same time.
- Software: Python 3.11, torch 2.15.0+cu132, Triton 3.9.0, sdcwatch 0.3.5.
- Commit: `b79e34ea1d860b9fb2295b24633ed5492cd97154`, with no local changes.
- Host settings: `OMP_NUM_THREADS=4`, lowest CPU priority, because the host was busy with other jobs.

The commands, with the time each one took:

```bash
python benchmarks/compare_vabft.py --sizes 1024 2048 4096 --out results/vabft_a4000              # 32.5 min
python benchmarks/compare_vabft.py --sizes 2048 --dtype fp16 --out results/vabft_a4000_fp16      # 6.5 min
python benchmarks/compare_vabft.py --sizes 2048 --dtype fp32 --out results/vabft_a4000_fp32      # 7.5 min
```

The fp32 case ran a second time at commit `0408dd922d8ddac2b68b6f1bda244e3f1f646ad3`, which adds the extra rule with the paper's `e_max`:

```bash
python benchmarks/compare_vabft.py --sizes 2048 --dtype fp32 --out results/vabft_a4000_fp32_paper   # 7 min
```

All other options are the defaults: 128 clean pairs and 2,000 faults per input type, with the faults spread over 16 pairs, and 100 pairs to calibrate `e_max`.

## Checks before the full run

- The 8 tests that came with the benchmark passed on the A4000, and so did the 30 new GPU tests in `tests/test_compare_vabft.py`. The whole test suite, which ran beside the full run and again after it, had 259 passed, 1 skipped.
- Clean runs of the same inputs give identical outputs and identical ratios.
- An injected fault changes one output, in the hit row, and one tile sum, in the tile that holds the hit column.
- The clean ratio in the script is not bit-identical to the one from `TritonBackend.checked_matmul`. The outputs are. It was 0.875x to 1.111x the kernel's over 108 clean pairs, in both directions. The likely cause is that the script adds the tile sums in another order than the kernel, and a clean ratio is only rounding noise. With a large fault the two agree to 1e-5. The test allows 25% on clean runs. We left the script as it was.
- No bug was found in the benchmark.

## What the results show

- bf16, positive inputs (N(1,1) and |N(0,1)|): V-ABFT with 256 columns wins at every size, by 17 to 39 points.
- bf16, heavy tail: the sdcwatch checksum limit wins at every size, by 9 to 17 points. It also wins on N(1e-6,1), by 5 to 7 points.
- bf16, U(-1,1) and truncated N(0,1): no real difference.
- fp16 at size 2048 has the same pattern as bf16.
- fp32 at size 2048: V-ABFT with 256 columns is ahead on five of the six input types, by 6 to 16 points. The heavy tail is a tie.
- Both methods catch fewer faults as the size grows.

### The frozen limit gives false alarms when the data changes

"sdcwatch, frozen" sets its limit on N(1e-6,1) inputs and keeps it. This is what can happen to the in-run monitor when its data changes after calibration. On N(1,1) and |N(0,1)| it raised a false alarm on 128 of 128 clean pairs, in every dtype and at every size. It also raised 2 of 128 on the heavy tail in bf16 at size 1024. The old 64x margin does not prevent this: it had 128 of 128 on the same inputs in bf16 and fp16, and 18 of 128 and 128 of 128 in fp32. A high share of faults caught means nothing in those rows, because the rule also flags healthy runs.

### V-ABFT false alarms in fp32: our e_max and the paper's

With our calibrated `e_max` of 2.23e-7, "V-ABFT, full row" raised false alarms in fp32 on U(-1,1) (107 of 128) and truncated N(0,1) (61 of 128). The paper's GPU value, 5.0e-9 * sqrt(N) + 1.2e-7, is 3.46e-7 at this size. We ran the fp32 case again with that value as an extra rule, "V-ABFT, paper e_max". It judges the same runs and faults, and every number of the first run came out the same.

| Inputs | Caught, our e_max | False alarms, our e_max | Caught, paper e_max | False alarms, paper e_max |
|---|---|---|---|---|
| N(1e-6,1) | 57.0% | 0 of 128 | 56.1% | 0 of 128 |
| N(1,1) | 55.4% | 0 of 128 | 54.6% | 0 of 128 |
| U(-1,1) | 61.4% | 107 of 128 | 59.2% | 0 of 128 |
| truncated N(0,1) | 62.1% | 61 of 128 | 60.0% | 0 of 128 |
| \|N(0,1)\| | 57.4% | 0 of 128 | 54.5% | 0 of 128 |
| heavy tail (t3) | 46.9% | 0 of 128 | 44.7% | 0 of 128 |

The paper's value had no false alarms and caught 1 to 3 points fewer faults. So the false alarms come from our calibration on positive inputs, which came out too low for these inputs, and not from the V-ABFT formula. The extra rule covers the full row only. V-ABFT with 256 columns had no false alarms with our own calibration.

### Why the GPU differs from the CPU emulation

Share of visible faults caught in bf16 at size 2048:

| Inputs | sdcwatch checksum limit, CPU | sdcwatch checksum limit, GPU | V-ABFT 256, CPU | V-ABFT 256, GPU |
|---|---|---|---|---|
| N(1e-6,1) | 96.4% | 87.4% | 96.4% | 82.0% |
| N(1,1) | 91.2% | 64.2% | 99.3% | 89.4% |
| U(-1,1) | 98.1% | 89.5% | 99.0% | 89.5% |
| truncated N(0,1) | 98.0% | 90.1% | 98.5% | 90.0% |
| \|N(0,1)\| | 95.1% | 61.6% | 99.6% | 94.0% |
| heavy tail (t3) | 96.4% | 79.2% | 92.9% | 66.4% |

Every number is lower on the GPU. The accumulator in the bf16 kernel is much noisier than the fp32 matmul that the emulation uses. For positive inputs it also drifts one way: on one N(1,1) pair and one |N(0,1)| pair, every one of the 2,048 row sums was below the exact value, by 3e-6 and 1.3e-5 of its size on average. The same values through the fp32 kernel, or through PyTorch in fp32, were off by at most 7e-8, with a drift of 1e-8 or less. Nobody has explained these low row sums yet. Tensor cores that cut off low bits instead of rounding them would fit, but that is only a guess.

A limit set from clean noise has to make room for that drift, so sdcwatch loses the most on positive inputs. V-ABFT calibrates on positive inputs and its limit grows with the mean, so it loses less there.

## Limits of this comparison

- "sdcwatch, checksum limit only" sets its limit to 8x the largest clean ratio of the pairs it then judges, so below the cap (next section) its zeros are true by design.
- Faults are single bit flips in one accumulator value. No real faulty GPU was used.
- The 95% intervals treat faults as independent, but 2,000 faults share 16 input pairs, so the true uncertainty is somewhat larger.
- "Caught" looks at the row that was hit. A false alarm counts any row of the output.
- One GPU model was tested.

## The cap of 8.0 in run_check

`run_check`, which `sdcwatch check` uses, never sets its own limit above 8.0 (`MAX_THRESHOLD`), and the benchmark copies that rule. `ABFTMonitor`, the in-run monitor, has no cap. On random positive inputs the cap often set the limit in this benchmark, so there the zeros are observed, not true by design. Largest clean ratio, from up to 32 of the same clean pairs:

| Run | N(1,1) | \|N(0,1)\| |
|---|---|---|
| bf16, 1024 | 0.30 | 1.05, capped |
| bf16, 2048 | 0.49 | 1.87, capped |
| bf16, 4096 | 0.88 | 3.17, capped |
| fp16, 2048 | 1.31, capped | 3.42, capped |
| fp32, 2048 | 0.023 | 0.026 |

The built-in check patterns have no random all-positive inputs, so the cap does not matter for `run_check` as it is today. It would matter only if such inputs were added at large sizes. In bf16 the largest clean ratio on |N(0,1)| grew by about 1.7x each time the size doubled, and it was still well below 8.0 at size 4096. Sizes above 4096 were not tested. The other input types stayed far below the cap.

## All results

### bf16, size 1024

Visible faults caught (95% interval), and clean pairs with a false alarm:

| Inputs | sdcwatch, checksum limit only | sdcwatch, frozen | sdcwatch, frozen 64x | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1042 visible) | 93.5% (92 to 95), 0/128 false | 93.5% (92 to 95), 0/128 false | 77.4% (75 to 80), 0/128 false | 82.3% (80 to 85), 0/128 false | 88.9% (87 to 91), 0/128 false |
| N(1,1) (966 visible) | 78.4% (76 to 81), 0/128 false | 100.0% (100 to 100), 128/128 false | 98.6% (98 to 99), 128/128 false | 86.6% (84 to 89), 0/128 false | 95.9% (94 to 97), 0/128 false |
| U(-1,1) (1000 visible) | 96.0% (95 to 97), 0/128 false | 95.8% (94 to 97), 0/128 false | 81.5% (79 to 84), 0/128 false | 92.8% (91 to 94), 0/128 false | 96.0% (95 to 97), 0/128 false |
| truncated N(0,1) (1013 visible) | 96.1% (95 to 97), 0/128 false | 95.2% (94 to 96), 0/128 false | 80.9% (78 to 83), 0/128 false | 91.8% (90 to 93), 0/128 false | 95.2% (94 to 96), 0/128 false |
| \|N(0,1)\| (979 visible) | 73.0% (70 to 76), 0/128 false | 100.0% (100 to 100), 128/128 false | 100.0% (100 to 100), 128/128 false | 90.9% (89 to 93), 0/128 false | 97.1% (96 to 98), 0/128 false |
| heavy tail (t3) (997 visible) | 85.3% (83 to 87), 0/128 false | 95.5% (94 to 97), 2/128 false | 79.4% (77 to 82), 0/128 false | 67.1% (64 to 70), 0/128 false | 75.8% (73 to 78), 0/128 false |

### bf16, size 2048

Visible faults caught (95% interval), and clean pairs with a false alarm:

| Inputs | sdcwatch, checksum limit only | sdcwatch, frozen | sdcwatch, frozen 64x | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1014 visible) | 87.4% (85 to 89), 0/128 false | 87.4% (85 to 89), 0/128 false | 69.3% (66 to 72), 0/128 false | 69.3% (66 to 72), 0/128 false | 82.0% (79 to 84), 0/128 false |
| N(1,1) (961 visible) | 64.2% (61 to 67), 0/128 false | 99.1% (98 to 100), 128/128 false | 97.3% (96 to 98), 128/128 false | 71.9% (69 to 75), 0/128 false | 89.4% (87 to 91), 0/128 false |
| U(-1,1) (1005 visible) | 89.5% (87 to 91), 0/128 false | 84.9% (83 to 87), 0/128 false | 65.6% (63 to 68), 0/128 false | 78.0% (75 to 80), 0/128 false | 89.5% (87 to 91), 0/128 false |
| truncated N(0,1) (1024 visible) | 90.1% (88 to 92), 0/128 false | 90.0% (88 to 92), 0/128 false | 71.8% (69 to 74), 0/128 false | 77.7% (75 to 80), 0/128 false | 90.0% (88 to 92), 0/128 false |
| \|N(0,1)\| (973 visible) | 61.6% (58 to 65), 0/128 false | 100.0% (100 to 100), 128/128 false | 99.7% (99 to 100), 128/128 false | 79.2% (77 to 82), 0/128 false | 94.0% (92 to 95), 0/128 false |
| heavy tail (t3) (1006 visible) | 79.2% (77 to 82), 0/128 false | 89.1% (87 to 91), 0/128 false | 70.6% (68 to 73), 0/128 false | 51.1% (48 to 54), 0/128 false | 66.4% (63 to 69), 0/128 false |

### bf16, size 4096

Visible faults caught (95% interval), and clean pairs with a false alarm:

| Inputs | sdcwatch, checksum limit only | sdcwatch, frozen | sdcwatch, frozen 64x | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1027 visible) | 77.4% (75 to 80), 0/128 false | 77.3% (75 to 80), 0/128 false | 59.5% (56 to 62), 0/128 false | 59.4% (56 to 62), 0/128 false | 70.8% (68 to 73), 0/128 false |
| N(1,1) (965 visible) | 48.5% (45 to 52), 0/128 false | 100.0% (100 to 100), 128/128 false | 100.0% (100 to 100), 128/128 false | 56.1% (53 to 59), 0/128 false | 83.0% (81 to 85), 0/128 false |
| U(-1,1) (1003 visible) | 81.0% (78 to 83), 0/128 false | 74.3% (71 to 77), 0/128 false | 52.1% (49 to 55), 0/128 false | 68.1% (65 to 71), 0/128 false | 81.3% (79 to 84), 0/128 false |
| truncated N(0,1) (1025 visible) | 80.4% (78 to 83), 0/128 false | 77.5% (75 to 80), 0/128 false | 52.7% (50 to 56), 0/128 false | 67.2% (64 to 70), 0/128 false | 80.4% (78 to 83), 0/128 false |
| \|N(0,1)\| (983 visible) | 50.2% (47 to 53), 0/128 false | 100.0% (100 to 100), 128/128 false | 100.0% (100 to 100), 128/128 false | 64.2% (61 to 67), 0/128 false | 88.8% (87 to 91), 0/128 false |
| heavy tail (t3) (1006 visible) | 71.0% (68 to 74), 0/128 false | 79.2% (77 to 82), 0/128 false | 61.1% (58 to 64), 0/128 false | 30.5% (28 to 33), 0/128 false | 54.1% (51 to 57), 0/128 false |

### Calibration values

| Run | e_max, full row | e_max, 256 columns | Frozen clean noise |
|---|---|---|---|
| bf16, 1024 | 6.52e-6 | 6.62e-6 | 0.00131 |
| bf16, 2048 | 1.64e-5 | 1.66e-5 | 0.00101 |
| bf16, 4096 | 4.04e-5 | 4.05e-5 | 0.000819 |
| fp16, 2048 | 3.12e-5 | 3.14e-5 | 0.00140 |
| fp32, 2048 | 2.23e-7 | 6.48e-7 | 0.000363 |

### fp16, size 2048

Visible faults caught (95% interval), and clean pairs with a false alarm:

| Inputs | sdcwatch, checksum limit only | sdcwatch, frozen | sdcwatch, frozen 64x | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1215 visible) | 73.2% (71 to 76), 0/128 false | 73.2% (71 to 76), 0/128 false | 57.2% (54 to 60), 0/128 false | 52.7% (50 to 55), 0/128 false | 63.5% (61 to 66), 0/128 false |
| N(1,1) (1168 visible) | 46.0% (43 to 49), 0/128 false | 100.0% (100 to 100), 128/128 false | 100.0% (100 to 100), 128/128 false | 55.7% (53 to 59), 0/128 false | 70.9% (68 to 73), 0/128 false |
| U(-1,1) (1177 visible) | 72.6% (70 to 75), 0/128 false | 72.4% (70 to 75), 0/128 false | 55.1% (52 to 58), 0/128 false | 61.6% (59 to 64), 0/128 false | 72.4% (70 to 75), 0/128 false |
| truncated N(0,1) (1208 visible) | 73.0% (70 to 75), 0/128 false | 71.5% (69 to 74), 0/128 false | 53.7% (51 to 57), 0/128 false | 62.5% (60 to 65), 0/128 false | 71.4% (69 to 74), 0/128 false |
| \|N(0,1)\| (1164 visible) | 53.4% (50 to 56), 0/128 false | 100.0% (100 to 100), 128/128 false | 98.8% (98 to 99), 128/128 false | 60.1% (57 to 63), 0/128 false | 76.8% (74 to 79), 0/128 false |
| heavy tail (t3) (1201 visible) | 65.2% (62 to 68), 0/128 false | 76.3% (74 to 79), 0/128 false | 58.9% (56 to 62), 0/128 false | 36.6% (34 to 39), 0/128 false | 51.1% (48 to 54), 0/128 false |

### fp32, size 2048

Visible faults caught (95% interval), and clean pairs with a false alarm:

| Inputs | sdcwatch, checksum limit only | sdcwatch, frozen | sdcwatch, frozen 64x | V-ABFT, full row | V-ABFT, 256 columns | V-ABFT, paper e_max |
|---|---|---|---|---|---|---|
| N(1e-6,1) (1933 visible) | 52.5% (50 to 55), 0/128 false | 52.4% (50 to 55), 0/128 false | 43.0% (41 to 45), 0/128 false | 57.0% (55 to 59), 0/128 false | 58.1% (56 to 60), 0/128 false | 56.1% (54 to 58), 0/128 false |
| N(1,1) (1941 visible) | 45.4% (43 to 48), 0/128 false | 74.4% (72 to 76), 128/128 false | 55.8% (54 to 58), 18/128 false | 55.4% (53 to 58), 0/128 false | 61.5% (59 to 64), 0/128 false | 54.6% (52 to 57), 0/128 false |
| U(-1,1) (1938 visible) | 50.3% (48 to 53), 0/128 false | 50.3% (48 to 53), 0/128 false | 40.4% (38 to 43), 0/128 false | 61.4% (59 to 63), 107/128 false | 61.1% (59 to 63), 0/128 false | 59.2% (57 to 61), 0/128 false |
| truncated N(0,1) (1917 visible) | 52.4% (50 to 55), 0/128 false | 51.0% (49 to 53), 0/128 false | 41.5% (39 to 44), 0/128 false | 62.1% (60 to 64), 61/128 false | 62.3% (60 to 64), 0/128 false | 60.0% (58 to 62), 0/128 false |
| \|N(0,1)\| (1932 visible) | 48.2% (46 to 50), 0/128 false | 75.3% (73 to 77), 128/128 false | 61.0% (59 to 63), 128/128 false | 57.4% (55 to 60), 0/128 false | 62.1% (60 to 64), 0/128 false | 54.5% (52 to 57), 0/128 false |
| heavy tail (t3) (1941 visible) | 49.8% (48 to 52), 0/128 false | 53.7% (52 to 56), 0/128 false | 43.1% (41 to 45), 0/128 false | 46.9% (45 to 49), 0/128 false | 50.2% (48 to 52), 0/128 false | 44.7% (42 to 47), 0/128 false |
