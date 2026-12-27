# Notes: a tighter checksum limit for sdcwatch

The first sections describe a prototype in the benchmark. The last ones describe the option that came out of it, `ABFTMonitor(..., limit="tight")`. It is off by default.

The idea of building a limit from separate drift and random terms comes from V-ABFT by Yiheng Gao and co-authors ([arXiv:2602.08043](https://arxiv.org/abs/2602.08043)). V-ABFT in this repository is our own implementation, not their code. We do not claim that anything here is new research.

All measurements ran on an NVIDIA RTX A4000 in a shared lab server, with torch 2.15.0 and Triton 3.9.0.

## Why bf16 row sums of positive inputs are too low

The tensor cores cut low bits off. They do not round to nearest.

In each step the hardware lines up 8 products with the accumulator, cuts every term toward zero after 26 bits, adds them, and cuts the sum toward zero to fp32. `benchmarks/probe_rounding.py` repeats this rule in exact arithmetic. It matches every accumulator of the GPU bit for bit, in bf16 and fp16, on all six input types, for K up to 2048. With rounding to nearest in the same model, the drift is gone.

A cut always moves a value toward zero. On positive inputs every step loses a little in the same direction, so the losses add up. On inputs that average to zero the losses have mixed signs and mostly cancel. fp32 uses the normal cores, which round to nearest, so it has no such drift.

The evidence is this exact match, on one GPU model and one kernel configuration. Other GPU models were not tested.

## How the clean error grows

From `benchmarks/measure_clean_error.py`, over all pairs of K and N from 1024, 2048 and 4096. The error is the checked value: row sum of the accumulator minus expected row sum.

| | Mean, positive inputs | Spread, positive inputs | Spread, zero-average inputs |
|---|---|---|---|
| bf16 | grows as K^2.4 N | K^1.7 to K^1.9, times N | K^1.5 to K^1.7, times N^0.5 |
| fp16 | grows as K^2.0 N | K^1.5 N | K^1.5 N^0.5 |
| fp32 | no steady drift | K N | K N^0.5 |

At K = N = 2048 the mean error on |N(0,1)| is -1.3e-5 of the row sum in bf16 and -2.5e-5 in fp16. On N(1,1) it is -4.0e-6 and -1.2e-5. The expected value x . c is not the cause: its own error is thousands of times smaller.

The drift and random terms grow more slowly with K than the error does. So the coefficients depend on K. In bf16 the drift coefficient a is 5.6e-6 at K = 1024, 1.4e-5 at 2048 and 3.4e-5 at 4096, and it is almost the same for every N. The coefficients must be set for each layer shape, or follow a rule in K that we have not fitted.

## The candidates

Each limit is `Ma * a * drift + Mb * b * random`. The coefficient a comes from positive pairs, |N(0,1)|. The coefficient b comes from pairs that average to zero, N(1e-6,1). There are 32 pairs of each. Ma and Mb are safety margins.

- A: the drift and random terms from the row and column means and true variances, with one coefficient for both.
- B: the same terms with two coefficients.
- C: drift term `|x . c|`, random term `sqrt(x^2 . c2)`, where c2 is the sum of w^2 in each column. Two coefficients.

C was not in the first plan. The measurements led to it:

- Each output loses a share of its own value, so the drift of the row follows the expected row sum, `|x . c|`. The kernel already computes that number.
- The random term of A and B multiplies the average variance of x by the average variance of w. When large values of x meet large columns of w, the real error is larger than that. This happens in language models. `x^2 . c2` keeps each value with its own column.

## What the development seeds showed

- A is too loose on inputs that average to zero. In bf16 with the full row it lost 4 points against the current limit on U(-1,1), even at a margin of 1.25.
- B catches many faults, but it is not safe when frozen. With 256 columns and margins 2 and 6 it flagged 1 of 1,000 clean heavy-tail pairs in bf16. On healthy layers of SmolLM2-360M it flagged 1 of 640 inputs in bf16 and 27 of 640 in fp32.
- C needs a random margin of only 0.6 on the same 1,000 heavy-tail pairs in bf16, where B needs 6.1. In fp32 it needs 1.1.
- Blocks of 256 columns catch 15 to 20 points more than the full row on positive inputs in bf16. That is too large a gap to choose the simpler full row.

### Real model

SmolLM2-360M, WikiText-2, `benchmarks/model_limits.py`. We designed C after we saw results on the first set of test text, so we checked it again on other text and other layers (3, 11, 19, 27). Coefficients come from random inputs of the same shape, and never from the model:

| | Current limit | V-ABFT, 256 columns | C, 256 columns |
|---|---|---|---|
| bf16, faults caught | 86.4% | 75.4% | 96.5% |
| fp16, faults caught | 72.6% | 56.1% | 83.0% |
| fp32, faults caught | 53.4% | 57.0% | 62.1% |
| False alarms, each dtype | 0 of 768 | 0 of 768 | 0 of 768 |

The current limit in this table is set on the same inputs that it checks. A frozen sdcwatch limit, set on random inputs, flagged 48 to 90 of the 768. With C the largest clean difference was 0.32 of the limit, in fp32. Setting the limit on calibration text for each layer caught 1 to 9 points more, also with no false alarm.

### Where the frozen limit still fails

`benchmarks/stress_limits.py` tries clean inputs that no limit was set on. Three kinds still give false alarms with C and 256 columns:

- Log-normal inputs with sigma 2, all positive with extreme values: up to 1.3 times the limit in bf16 and fp32.
- x and w both constant, in fp32: up to 45 times the limit. Every step rounds the same way, so the errors do not cancel.
- Constant rows in both x and w: up to 13 times the limit in bf16, 9 in fp16 and 290 in fp32.

Constant rows in x with normal weights are fine, at 0.23 of the limit or less.

The health check has built-in patterns with constant or structured inputs (`ones` and `alternating`). It should keep setting its limit on the same inputs that it then checks. We did not run the new limit on those patterns.

## The choice, written before the final test

**C with 256 columns, Ma = 2 and Mb = 4, frozen.** The script calls it "new C 256".

- C is the only form with no false alarm on the real model and on the extra heavy-tail pairs. It also needs no means or variances.
- Ma = 2: the drift hardly varies between pairs of one kind, but it differs between kinds of positive input. Ordinary log-normal inputs reached 0.57 of the limit.
- Mb = 4: fp32 needs the most room, about 1.1 on heavy tails and up to 2.8 on model layers.

The final test:

- Size 2048, the seeds that were already in the script, bf16, fp16 and fp32. 256 clean pairs for each of the six input types, so 1,536 per dtype. 2,000 faults for each input type, as before.
- The current limit is the rule "sdcwatch, same input".
- The test is passed only if all of this is true in every dtype: 0 false alarms, more faults caught than the current limit on N(1,1) and on |N(0,1)|, and no loss of more than 1 point on any other input type.
- The other new rules run beside it for information. They cannot replace the choice.
- Each dtype runs in two parts of three input types, which use the same seeds as one long run. For this, the seeds now follow the input type and not its position in `--dists`. A full run is unchanged, but an older run on a subset of types used other seeds.

## The final test: passed

Run once, at commit `cad44bdae2ba395c1f72a0eee025a241b5745281`, with no local changes. It took 11 minutes on three GPUs. Each cell has the visible faults caught and the clean pairs with a false alarm. The old rules caught exactly the same faults as in NOTES-benchmark.md.

```bash
# for each dtype, two parts: --dists "N(1e-6,1)" "N(1,1)" "U(-1,1)" and --dists "truncated N(0,1)" "|N(0,1)|" "heavy tail (t3)"
python benchmarks/compare_vabft.py --sizes 2048 --dtype bf16 --new-rules --final-test --pairs 256 --dists ... --out results/final/bf16_a
```

A was only compared on development seeds. It is not a rule in `compare_vabft.py` and was not in the final test.

### bf16, size 2048

| Inputs | Current limit | New limit (C, 256 columns) | V-ABFT, 256 columns | C, full row (information only) |
|---|---|---|---|---|
| N(1e-6,1) (1014 visible) | 87.4%, 0/256 | 94.8%, 0/256 | 82.0%, 0/256 | 91.0%, 0/256 |
| N(1,1) (961 visible) | 64.2%, 0/256 | 86.4%, 0/256 | 89.4%, 0/256 | 68.1%, 0/256 |
| U(-1,1) (1005 visible) | 89.5%, 0/256 | 94.1%, 0/256 | 89.5%, 0/256 | 90.8%, 0/256 |
| truncated N(0,1) (1024 visible) | 90.1%, 0/256 | 94.5%, 0/256 | 90.0%, 0/256 | 91.9%, 0/256 |
| \|N(0,1)\| (973 visible) | 61.6%, 0/256 | 92.1%, 0/256 | 94.0%, 0/256 | 72.1%, 0/256 |
| heavy tail (t3) (1006 visible) | 79.2%, 0/256 | 93.4%, 0/256 | 66.4%, 0/256 | 89.3%, 0/256 |

### fp16, size 2048

| Inputs | Current limit | New limit (C, 256 columns) | V-ABFT, 256 columns | C, full row (information only) |
|---|---|---|---|---|
| N(1e-6,1) (1215 visible) | 73.2%, 0/256 | 79.8%, 0/256 | 63.5%, 0/256 | 74.1%, 0/256 |
| N(1,1) (1168 visible) | 46.0%, 0/256 | 66.9%, 0/256 | 70.9%, 0/256 | 50.1%, 0/256 |
| U(-1,1) (1177 visible) | 72.6%, 0/256 | 81.7%, 0/256 | 72.4%, 0/256 | 76.3%, 0/256 |
| truncated N(0,1) (1208 visible) | 73.0%, 0/256 | 81.1%, 0/256 | 71.4%, 0/256 | 75.6%, 0/256 |
| \|N(0,1)\| (1164 visible) | 53.4%, 0/256 | 72.1%, 0/256 | 76.8%, 0/256 | 54.0%, 0/256 |
| heavy tail (t3) (1201 visible) | 65.2%, 0/256 | 80.1%, 0/256 | 51.1%, 0/256 | 72.7%, 0/256 |

### fp32, size 2048

| Inputs | Current limit | New limit (C, 256 columns) | V-ABFT, 256 columns | C, full row (information only) |
|---|---|---|---|---|
| N(1e-6,1) (1933 visible) | 52.5%, 0/256 | 59.1%, 0/256 | 58.1%, 0/256 | 56.4%, 0/256 |
| N(1,1) (1941 visible) | 45.4%, 0/256 | 58.4%, 0/256 | 61.5%, 0/256 | 54.6%, 0/256 |
| U(-1,1) (1938 visible) | 50.3%, 0/256 | 56.9%, 0/256 | 61.1%, 0/256 | 55.6%, 0/256 |
| truncated N(0,1) (1917 visible) | 52.4%, 0/256 | 57.1%, 0/256 | 62.3%, 0/256 | 56.8%, 0/256 |
| \|N(0,1)\| (1932 visible) | 48.2%, 0/256 | 59.7%, 0/256 | 62.1%, 0/256 | 54.2%, 0/256 |
| heavy tail (t3) (1941 visible) | 49.8%, 0/256 | 57.1%, 0/256 | 50.2%, 0/256 | 54.8%, 0/256 |

The new limit had 0 false alarms on 1,536 clean pairs in each dtype. It caught more faults than the current limit on every input type, by 4 to 31 points. The largest clean difference was 0.50 of the limit, on |N(0,1)| in all three dtypes.

Where the new limit is worse:

- V-ABFT with 256 columns still catches more on N(1,1) and |N(0,1)|, by 2 to 5 points. In fp32 it is also ahead on U(-1,1) and truncated N(0,1), by 4 to 5 points.
- The same-input forms of the new limit catch more than the frozen form on most inputs, but less on |N(0,1)|. There the drift margin of 3 is wider than the frozen margin of 2.

In this test B had no false alarm either. We rejected it because of the real model and the extra heavy-tail pairs, not because of this test.

## Extra work in the kernel

The full-row form of C needs no extra dot product. `x^2 . c2` takes the place of `|x| . cabs`, and the rest is there already.

The 256-column form needs both dot products once per block, so 8 times at N = 2048. We did not build it. As an estimate we timed today's check on a weight with 256 columns, and multiplied its extra time by the number of blocks:

| dtype | K | N | Check today | 256-column blocks, estimate |
|---|---|---|---|---|
| bf16 | 2048 | 2048 | 1.07x to 1.08x | 1.8x to 2.0x |
| bf16 | 1024 | 4096 | 1.08x to 1.12x | 4.1x to 4.8x |
| bf16 | 4096 | 4096 | 1.04x to 1.08x | 1.5x to 1.6x |
| fp16 | 2048 | 2048 | 1.05x to 1.06x | 1.6x to 2.0x |
| fp16 | 1024 | 4096 | 1.04x to 1.10x | 4.0x to 4.5x |
| fp16 | 4096 | 4096 | 1.03x to 1.14x | 1.4x to 1.5x |
| fp32 | 2048 | 2048 | 1.02x | 1.07x |
| fp32 | 1024 | 4096 | 1.03x | 1.07x |
| fp32 | 4096 | 4096 | 1.03x | 1.06x |

The ranges cover two tile sizes, 64 x 64 and 128 x 128. fp32 used 64 x 64 only. M equals K.

This is likely too high, because it counts some fixed costs of a launch once per block. A real kernel could do better, but 1.10x in bf16 looks hard to reach with 256 columns.

The full-row form also met all three conditions in the final test, but it was not the choice we wrote down before the test. Its smallest gain was 0.6 points, on |N(0,1)| in fp16, which is within the noise.

Work outside the forward kernel:

- `refresh()` would compute c2 next to c after each weight update. The 256-column form needs c and c2 for every block.
- In the backward check the roles change. For dL/dx, c2 comes from the rows of W and can be stored. For dL/dW, it comes from the activations and must be computed in every step, as the checksum vector is today.
- The coefficients need clean runs for each layer shape.

## Limits of these results

- One GPU model, one kernel configuration, and simulated single bit flips. No real faulty GPU was used.
- The final test covers size 2048 only. Sizes 1024 and 4096 and shapes with K different from N were checked with development seeds.
- The calibration inputs |N(0,1)| and N(1e-6,1) are also two of the six test types, with other seeds.
- Constant rows and extreme positive values can still give false alarms, as shown above.

# Phase 2: the full row

The first final test chose the 256-column form. It passed, but we estimated that it would be too slow in bf16. So sdcwatch will use the full-row form instead. We chose the full row after we had seen the first final test. That test therefore does not count as evidence for the full row, and this section confirms it on new seeds.

## The full-row limit, written before the test on new seeds

For y = x w^T with K inputs and N outputs, for each row of x:

```
E     = (row sum of the fp32 accumulator) - x . c      c  = sum of w over the outputs, one value per input
limit = 1.5 a |x . c| + 3 b sqrt(x^2 . c2)             c2 = sum of w^2 over the outputs, one value per input
alarm if |E| > limit, or if E is not finite
```

| dtype | a | b |
|---|---|---|
| bf16 | 2e-7 + 1.4e-5 (K / 2048)^1.3 | 6e-7 + 9.5e-6 (K / 2048)^1.1 |
| fp16 | 2e-7 + 1.27e-8 K | 8e-7 + 6.6e-9 K |
| fp32 | 2.4e-7 | 5e-7 + 6.8e-8 sqrt(K) |

a and b are fixed numbers for each K and dtype. Nothing is calibrated in this test. We fitted them to `benchmarks/fit_coefficients.py` with development seeds, for K from 32 to 8192. N had almost no effect.

The drift margin is 1.5. In the first final test the full row used 2. Development runs at size 4096 showed that 2 loses 3.1 points on |N(0,1)| in fp16, so we changed it before this test.

## The rules of the test

- New seeds, 300,000,000 and up (`--fresh-seeds`). No earlier run used them.
- bf16, fp16 and fp32 at sizes 1024, 2048 and 4096. 256 clean pairs and 2,000 faults for each of the six input types. That is 13,824 clean pairs in total.
- SmolLM2-360M in the same three dtypes, on layers 5, 13, 21 and 29, with test windows 100 to 147. No earlier run used these layers or this text.
- It is compared with the current limit ("sdcwatch, same input") and with V-ABFT, full row and 256 columns.
- We stop if there is any false alarm, or if the full row catches over 1 point less than the current limit on any input type, in any dtype and at any size.
- On N(1,1) and |N(0,1)| it should catch more than the current limit. If the 95% interval of the difference includes zero, we report "no clear change" and not a win. The interval is Newcombe's, which treats the two rates as independent.
- The test runs once. Each input type runs as its own process, with the same seeds as one long run.

## Result on the new seeds

The full row passed on 2026-12-26. All 57 parts ran once from commit cf8865c with no local changes, and all exited with code 0. The run took 6.5 minutes on three RTX A4000 GPUs in a shared lab server.

- There were no false alarms on 13,824 synthetic clean pairs. The largest clean error was 0.67 of the limit.
- No input type lost faults. The smallest change was +1.1 points.
- N(1,1) improved in every dtype and at every size.
- |N(0,1)| improved in bf16 and fp32 at every size, and in fp16 at 1024. In fp16 at 2048 and 4096 there was no clear change.
- V-ABFT with 256 columns still catches many more faults than the full row on N(1,1) and |N(0,1)|. It also catches more in fp32 on every input type except heavy tails.
- V-ABFT with the full row had false alarms in fp32 on U(-1,1) and truncated N(0,1), at sizes 2048 and 4096. V-ABFT here is our own implementation of the method by Yiheng Gao and co-authors (arXiv 2602.08043).

Each cell shows the visible faults caught, then the clean pairs with a false alarm.

### bf16, size 1024

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1049 visible) | 93.7%, 0/256 | 95.6%, 0/256 | +1.9 (-0.0 to +3.9), no clear change | 83.2%, 0/256 | 89.2%, 0/256 |
| N(1,1) (969 visible) | 79.3%, 0/256 | 87.5%, 0/256 | +8.3 (+5.0 to +11.5) | 87.5%, 0/256 | 97.3%, 0/256 |
| U(-1,1) (1035 visible) | 94.5%, 0/256 | 96.7%, 0/256 | +2.2 (+0.5 to +4.0) | 91.6%, 0/256 | 94.5%, 0/256 |
| truncated N(0,1) (1020 visible) | 94.6%, 0/256 | 96.0%, 0/256 | +1.4 (-0.5 to +3.2), no clear change | 91.2%, 0/256 | 94.0%, 0/256 |
| \|N(0,1)\| (945 visible) | 71.0%, 0/256 | 87.3%, 0/256 | +16.3 (+12.7 to +19.9) | 89.5%, 0/256 | 96.6%, 0/256 |
| heavy tail (t3) (1051 visible) | 90.7%, 0/256 | 95.5%, 0/256 | +4.9 (+2.7 to +7.1) | 69.4%, 0/256 | 79.0%, 0/256 |

### bf16, size 2048

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1047 visible) | 88.3%, 0/256 | 91.7%, 0/256 | +3.3 (+0.8 to +5.9) | 67.2%, 0/256 | 82.5%, 0/256 |
| N(1,1) (976 visible) | 62.8%, 0/256 | 70.8%, 0/256 | +8.0 (+3.8 to +12.1) | 71.0%, 0/256 | 89.8%, 0/256 |
| U(-1,1) (1032 visible) | 89.3%, 0/256 | 91.3%, 0/256 | +1.9 (-0.6 to +4.5), no clear change | 78.0%, 0/256 | 89.2%, 0/256 |
| truncated N(0,1) (1012 visible) | 88.4%, 0/256 | 91.5%, 0/256 | +3.1 (+0.4 to +5.7) | 76.1%, 0/256 | 88.3%, 0/256 |
| \|N(0,1)\| (937 visible) | 61.6%, 0/256 | 74.2%, 0/256 | +12.6 (+8.4 to +16.7) | 77.5%, 0/256 | 93.1%, 0/256 |
| heavy tail (t3) (1049 visible) | 78.0%, 0/256 | 92.8%, 0/256 | +14.8 (+11.8 to +17.7) | 51.3%, 0/256 | 68.7%, 0/256 |

### bf16, size 4096

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1037 visible) | 79.5%, 0/256 | 84.0%, 0/256 | +4.5 (+1.2 to +7.9) | 59.6%, 0/256 | 73.1%, 0/256 |
| N(1,1) (982 visible) | 46.9%, 0/256 | 52.7%, 0/256 | +5.8 (+1.4 to +10.2) | 55.0%, 0/256 | 83.4%, 0/256 |
| U(-1,1) (1027 visible) | 81.0%, 0/256 | 85.3%, 0/256 | +4.3 (+1.0 to +7.5) | 67.6%, 0/256 | 82.5%, 0/256 |
| truncated N(0,1) (1020 visible) | 79.3%, 0/256 | 83.8%, 0/256 | +4.5 (+1.1 to +7.9) | 64.9%, 0/256 | 79.5%, 0/256 |
| \|N(0,1)\| (949 visible) | 49.1%, 0/256 | 58.1%, 0/256 | +9.0 (+4.5 to +13.4) | 62.6%, 0/256 | 87.2%, 0/256 |
| heavy tail (t3) (1042 visible) | 69.7%, 0/256 | 84.1%, 0/256 | +14.4 (+10.8 to +17.9) | 32.5%, 0/256 | 57.1%, 0/256 |

### fp16, size 1024

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1219 visible) | 83.7%, 0/256 | 85.0%, 0/256 | +1.3 (-1.6 to +4.2), no clear change | 63.9%, 0/256 | 70.0%, 0/256 |
| N(1,1) (1158 visible) | 58.9%, 0/256 | 68.0%, 0/256 | +9.1 (+5.1 to +12.9) | 68.0%, 0/256 | 78.8%, 0/256 |
| U(-1,1) (1206 visible) | 79.3%, 0/256 | 82.3%, 0/256 | +3.0 (-0.2 to +6.1), no clear change | 70.6%, 0/256 | 74.9%, 0/256 |
| truncated N(0,1) (1210 visible) | 80.7%, 0/256 | 83.0%, 0/256 | +2.3 (-0.8 to +5.4), no clear change | 69.8%, 0/256 | 75.3%, 0/256 |
| \|N(0,1)\| (1162 visible) | 56.6%, 0/256 | 64.9%, 0/256 | +8.3 (+4.3 to +12.2) | 67.5%, 0/256 | 78.0%, 0/256 |
| heavy tail (t3) (1208 visible) | 80.0%, 0/256 | 85.0%, 0/256 | +5.0 (+1.9 to +8.0) | 53.0%, 0/256 | 61.8%, 0/256 |

### fp16, size 2048

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1228 visible) | 75.5%, 0/256 | 76.9%, 0/256 | +1.4 (-2.0 to +4.8), no clear change | 52.1%, 0/256 | 64.3%, 0/256 |
| N(1,1) (1164 visible) | 46.1%, 0/256 | 55.9%, 0/256 | +9.8 (+5.7 to +13.8) | 55.9%, 0/256 | 72.3%, 0/256 |
| U(-1,1) (1201 visible) | 72.4%, 0/256 | 75.9%, 0/256 | +3.5 (-0.0 to +7.0), no clear change | 62.5%, 0/256 | 71.9%, 0/256 |
| truncated N(0,1) (1215 visible) | 72.2%, 0/256 | 75.4%, 0/256 | +3.2 (-0.3 to +6.7), no clear change | 60.0%, 0/256 | 69.0%, 0/256 |
| \|N(0,1)\| (1137 visible) | 52.2%, 0/256 | 55.0%, 0/256 | +2.8 (-1.3 to +6.9), no clear change | 58.5%, 0/256 | 74.8%, 0/256 |
| heavy tail (t3) (1210 visible) | 71.2%, 0/256 | 78.5%, 0/256 | +7.4 (+3.9 to +10.8) | 38.8%, 0/256 | 53.6%, 0/256 |

### fp16, size 4096

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1240 visible) | 66.2%, 0/256 | 68.4%, 0/256 | +2.2 (-1.5 to +5.9), no clear change | 44.0%, 0/256 | 55.6%, 0/256 |
| N(1,1) (1157 visible) | 38.9%, 0/256 | 43.4%, 0/256 | +4.5 (+0.5 to +8.5) | 43.6%, 0/256 | 67.8%, 0/256 |
| U(-1,1) (1209 visible) | 63.9%, 0/256 | 68.9%, 0/256 | +5.0 (+1.2 to +8.7) | 51.7%, 0/256 | 64.2%, 0/256 |
| truncated N(0,1) (1224 visible) | 61.9%, 0/256 | 67.3%, 0/256 | +5.4 (+1.6 to +9.2) | 50.3%, 0/256 | 62.3%, 0/256 |
| \|N(0,1)\| (1145 visible) | 43.3%, 0/256 | 44.5%, 0/256 | +1.1 (-2.9 to +5.2), no clear change | 46.6%, 0/256 | 67.7%, 0/256 |
| heavy tail (t3) (1218 visible) | 60.4%, 0/256 | 69.7%, 0/256 | +9.3 (+5.5 to +13.0) | 24.5%, 0/256 | 45.5%, 0/256 |

### fp32, size 1024

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1924 visible) | 56.4%, 0/256 | 59.5%, 0/256 | +3.1 (-0.1 to +6.2), no clear change | 60.2%, 0/256 | 62.3%, 0/256 |
| N(1,1) (1934 visible) | 50.3%, 0/256 | 58.2%, 0/256 | +8.0 (+4.8 to +11.1) | 59.0%, 0/256 | 62.3%, 0/256 |
| U(-1,1) (1946 visible) | 55.9%, 0/256 | 59.0%, 0/256 | +3.2 (+0.1 to +6.3) | 63.3%, 0/256 | 64.0%, 0/256 |
| truncated N(0,1) (1944 visible) | 55.4%, 0/256 | 58.2%, 0/256 | +2.8 (-0.3 to +5.9), no clear change | 63.8%, 0/256 | 64.6%, 0/256 |
| \|N(0,1)\| (1939 visible) | 49.1%, 0/256 | 58.2%, 0/256 | +9.1 (+5.9 to +12.2) | 60.0%, 0/256 | 62.9%, 0/256 |
| heavy tail (t3) (1926 visible) | 54.5%, 0/256 | 59.8%, 0/256 | +5.2 (+2.1 to +8.4) | 53.4%, 0/256 | 54.8%, 0/256 |

### fp32, size 2048

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1926 visible) | 54.2%, 0/256 | 57.4%, 0/256 | +3.2 (+0.1 to +6.3) | 58.0%, 0/256 | 58.8%, 0/256 |
| N(1,1) (1930 visible) | 46.5%, 0/256 | 54.9%, 0/256 | +8.4 (+5.2 to +11.5) | 55.6%, 0/256 | 61.7%, 0/256 |
| U(-1,1) (1922 visible) | 51.6%, 0/256 | 56.2%, 0/256 | +4.6 (+1.5 to +7.8) | 62.6%, 224/256 | 62.6%, 0/256 |
| truncated N(0,1) (1935 visible) | 51.9%, 0/256 | 56.8%, 0/256 | +4.9 (+1.8 to +8.0) | 62.8%, 101/256 | 62.6%, 0/256 |
| \|N(0,1)\| (1933 visible) | 45.5%, 0/256 | 54.5%, 0/256 | +8.9 (+5.8 to +12.1) | 56.2%, 0/256 | 61.3%, 0/256 |
| heavy tail (t3) (1929 visible) | 51.6%, 0/256 | 56.5%, 0/256 | +4.9 (+1.7 to +8.0) | 50.4%, 0/256 | 52.7%, 0/256 |

### fp32, size 4096

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1920 visible) | 49.3%, 0/256 | 55.5%, 0/256 | +6.1 (+3.0 to +9.3) | 56.7%, 0/256 | 59.3%, 0/256 |
| N(1,1) (1929 visible) | 43.1%, 0/256 | 51.5%, 0/256 | +8.4 (+5.2 to +11.5) | 52.6%, 0/256 | 61.6%, 0/256 |
| U(-1,1) (1931 visible) | 49.5%, 0/256 | 52.8%, 0/256 | +3.3 (+0.2 to +6.5) | 61.5%, 256/256 | 61.9%, 0/256 |
| truncated N(0,1) (1945 visible) | 49.2%, 0/256 | 52.3%, 0/256 | +3.2 (+0.0 to +6.3) | 61.8%, 256/256 | 62.1%, 0/256 |
| \|N(0,1)\| (1931 visible) | 42.7%, 0/256 | 51.4%, 0/256 | +8.7 (+5.6 to +11.8) | 52.3%, 0/256 | 61.7%, 0/256 |
| heavy tail (t3) (1916 visible) | 48.4%, 0/256 | 55.3%, 0/256 | +6.8 (+3.7 to +10.0) | 46.7%, 0/256 | 51.7%, 0/256 |

### SmolLM2-360M, layers 5, 13, 21 and 29, test windows 100 to 147

| dtype | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns | Largest clean error / limit |
|---|---|---|---|---|---|---|
| bf16 (768 visible) | 86.2%, 0/768 | 95.6%, 0/768 | +9.4 (+6.5 to +12.3) | 65.6%, 0/768 | 76.8%, 0/768 | 0.28 |
| fp16 (930 visible) | 72.4%, 0/768 | 79.2%, 0/768 | +6.9 (+3.0 to +10.7) | 45.3%, 0/768 | 55.8%, 0/768 | 0.18 |
| fp32 (1458 visible) | 52.9%, 0/768 | 59.3%, 0/768 | +6.4 (+2.8 to +10.0) | 53.6%, 0/768 | 56.3%, 0/768 | 0.42 |

## Correction, 2026-12-26: the fp32 formula is wrong for narrow layers

The section above says that N had almost no effect. That is true for bf16 and fp16. It is not true for fp32. We found this on development seeds while the test was running, before we saw its results. The test could not show it, because its matrices are square and the SmolLM2 layers are nearly so.

This table shows the largest clean error in fp32 on |N(0,1)| inputs, divided by the drift part of the limit. A value over 1 is a false alarm, or very close to one.

| K | N = 1 | N = 16 | N = 64 | N = 128 | N = 256 | N = 512 |
|---|---|---|---|---|---|---|
| 64 | 1.31 | 0.64 | 0.60 | 0.59 | 0.63 | 0.62 |
| 1024 | 4.78 | 1.82 | 1.06 | 0.77 | 0.56 | 0.56 |
| 4096 | 9.96 | 2.61 | 2.05 | 1.57 | 1.04 | 0.76 |
| 16384 | 20.13 | 6.23 | 4.40 | 2.59 | 2.09 | 1.31 |
| 65536 | 41.70 | 15.89 | 12.96 | 9.71 | 7.55 | 6.50 |

The likely reason is that fp32 rounding errors average out over the outputs, so a layer with few outputs keeps more of them. We have not tested that explanation.

In bf16 and fp16 the same check stayed at or below 0.72 for every one of these shapes. It also stayed at or below 0.66 for all ten tile configurations that sdcwatch can pick.

So the fp32 formula must change before it is built, and the new fp32 formula needs its own test on seeds that no run has used. The fp32 results above belong to the old formula. TF32 has also not been confirmed: its coefficients differ from fp32 and were measured on development seeds only.

## fp32 and TF32: later work

This version keeps the old limit for fp32 and TF32. The fp32 formula fails on narrow layers, as shown above. A possible fix is to make a depend on N as well, for example a = 2.4e-7 + 6e-8 sqrt(K / N), with one more term for very large K. The square root fits the N = 1 column, but it is too small for K = 65536 with larger N. This formula is only a proposal. It has not been tested, and it needs its own test on new seeds.

## Where a and b come from in real use

They are fixed formulas in K and the dtype, and they ship with the code. Nothing measures them on the user's GPU. There are no extra runs, so there is nothing to cache, and a faulty GPU cannot change them.

The earlier sections describe coefficients that were measured for each shape with 32 clean pairs. That was the first design. The formulas replaced it before the test on new seeds.

The formulas have one weakness: they were fitted on one GPU model. Another model could round differently.

The per-layer calibration of `ABFTMonitor` does run on the user's GPU. A fault that is present from the start could raise the limit there, so that step needs a trusted reference.

## Problem, 2026-12-26: weights with a shared offset

We found this on development seeds while preparing a test of narrow and wide layers. The bf16 and fp16 formula gives false alarms when the weights that belong to one input share an offset, so that they do not average to zero over the outputs. The benchmark could not show this, because it draws x and w from the same distribution. SmolLM2 did not show it either. Its largest clean error was 0.35 of the limit in bf16 and 0.18 in fp16.

The likely reason is that such weights make the rounding errors of different outputs line up. The random term sqrt(x^2 . c2) assumes that they are independent. If x . c also happens to be small for a row, the limit is too tight.

The fix we propose changes only the stored vector, so the kernel does the same work:

```
limit = 1.5 a |x . c| + 3 b sqrt(x^2 . (c2 + 0.1 c^2))
```

Largest clean error divided by the limit, over six kinds of x and eight kinds of w with offsets from 0.1 to 8 standard deviations. A value over 1 is a false alarm.

| K | N | bf16, confirmed formula | bf16, proposed | fp16, confirmed formula | fp16, proposed |
|---|---|---|---|---|---|
| 8 | 4096 | 4.50 | 0.42 | 2.98 | 0.30 |
| 64 | 4096 | 5.12 | 0.36 | 4.14 | 0.47 |
| 1024 | 1024 | 2.07 | 0.51 | 2.50 | 0.62 |
| 1024 | 32768 | 10.84 | 0.51 | 12.24 | 0.62 |
| 4096 | 64 | 1.03 | 0.61 | 0.87 | 0.64 |
| 4096 | 4096 | 5.60 | 0.61 | 5.69 | 0.65 |
| 16384 | 1024 | 3.11 | 0.53 | 2.86 | 0.64 |

On the six benchmark input types at sizes 1024 and 4096, the proposed formula caught at most 0.6 points less than the confirmed one. These are development runs with 2,000 faults each.

The confirmed formula also failed for K = 4 and K = 8 on N(1,1) inputs, with scores up to 2.24. That matters for the backward check, where K can be the number of rows in the batch. The proposed formula was only tested at K = 8 in that range.

The proposed formula is not confirmed. The test on new seeds above belongs to the formula without the c^2 term. The seeds reserved for the narrow and wide layers, 400,000,000 and up, have not been used.

## Trying to break the proposed formula, 2026-12-26

We looked for clean inputs that give false alarms with c2 + 0.1 c^2. Everything here uses development seeds and `benchmarks/break_limit.py`. The search found real ones: the weight gradients of SmolLM2-360M go over the limit. So the formula was not taken to a final test, and the seeds from 400,000,000 up are still unused.

Largest clean error divided by the limit. A value over 1 is a false alarm. "0.03" and "0.3" show the same inputs with a different share of c^2.

| Kind of input | bf16: 0.03 | bf16: 0.1 | bf16: 0.3 | fp16: 0.03 | fp16: 0.1 | fp16: 0.3 |
|---|---|---|---|---|---|---|
| Offset in w only | 0.70 | 0.42 | 0.25 | 0.59 | 0.36 | 0.22 |
| Offset in x only | 0.17 | 0.17 | 0.16 | 0.15 | 0.15 | 0.13 |
| Offset in x and w | 5.77 | **5.75** | 5.70 | 5.94 | **5.92** | 5.87 |
| ReLU, in x or w | 0.63 | 0.37 | 0.32 | 0.58 | 0.37 | 0.37 |
| 99% zeros, or one-hot rows | 0.32 | 0.18 | 0.13 | 0.13 | 0.10 | 0.09 |
| A few columns 100x or 1000x larger | 0.92 | 0.52 | 0.34 | 0.83 | 0.47 | 0.28 |
| Rank 1 or 4, with and without an offset | 0.81 | 0.56 | 0.56 | 0.66 | 0.64 | 0.64 |
| K = 1 to 16 with N up to 32768, and N = 1 | 0.74 | 0.64 | 0.64 | 0.66 | 0.66 | 0.66 |
| SmolLM2, forward | 0.45 | 0.35 | 0.26 | 0.33 | 0.23 | 0.17 |
| SmolLM2, dL/dx | 0.55 | 0.55 | 0.54 | 0.55 | 0.55 | 0.54 |
| SmolLM2, dL/dW | 2.67 | **2.65** | 2.61 | 3.92 | **3.92** | 3.91 |
| Known: log-normal with sigma 2 in x and w | 1.40 | 1.34 | 1.25 | 0.76 | 0.73 | 0.69 |
| Known: constant rows in x and w | 2.30 | 2.30 | 2.30 | 3.29 | 3.29 | 3.29 |

A second run on SmolLM2 used more layers and two more windows of text. Its largest values were 0.37 forward, 0.44 for dL/dx and 2.39 for dL/dW in bf16, and 0.23, 0.37 and 2.61 in fp16. Over both runs, the forward check and dL/dx had no false alarms in 1,420 multiplies per dtype. dL/dW had 8 in bf16 and 14 in fp16.

### Why it fails

The failures share one pattern. Each output has weights with an offset of its own, and x has an offset too. Every output then has a large drift, but the outputs have different signs. They cancel in x . c, while the drifts do not cancel exactly. Neither term of the limit sees this.

dL/dW has this pattern by nature. There the activations take the place of w, and one feature can keep the same sign over all tokens. The gradient of the output head takes the place of x, and for most words it is a small positive probability at every token.

A larger share of c^2 does not help, as the table shows.

With random inputs, the size of the offset matters. In the forward direction, the largest offset of one output in SmolLM2 was 0.14 of the spread of its weights. At K up to 4096, the largest score with offsets up to 0.3 was 0.88, and scores over 1 started at 0.5. At K = 16384 they started at 0.2.

### Why 0.1

When the errors of all outputs line up, the limit must cover about N times the error of one output. The c^2 part gives 3 sqrt(share) times b in that case. A share of 0.1 gives 0.95 b, 0.03 gives 0.52 b and 0.3 gives 1.64 b. b is already the largest error seen for one output, so 0.1 is the smallest round value that covers it. For offsets in w alone, 0.03 left a largest score of 0.70, and 0.1 left 0.42. A share of 0.3 lowered it to 0.25, but it caught up to 1.4 points fewer faults than the confirmed formula, against 0.6 points for 0.1.

## Second confirmation, written before the test ran

The new limit will be an option that is off by default. It covers forward multiplies in bf16 and fp16 with K up to 4096. Everything else keeps the old limit. This test covers that scope and nothing more.

```
limit = 1.5 a |x . c| + 3 b sqrt(x^2 . (c2 + 0.1 c^2)) + eps32 sqrt(K + N) sum|bias|
```

a and b are the bf16 and fp16 formulas in the table above. Nothing is calibrated in this test.

**Part 1, shapes and offsets** (`benchmarks/check_shapes.py --final-test`, seeds 400,000,000 and up):

- K = 1024 and 4096 with N = 1, 8, 64 and 256. K = 64 with N = 4096. K = 1, 4 and 8 with N = 1, 64 and 4096.
- All six input types, 40 clean pairs each, with no bias, a normal bias and a constant bias. One row of x is zero in the runs with a bias.
- Offsets in w only, from 0.1 to 10 times the spread of the weights, with three kinds of x that average to zero.
- Offsets in both x and w. The offset in w is 0.03, 0.07 or 0.14 times the spread, with five kinds of x.
- The pairs take turns over the ten tile configurations. That gives 22,680 clean pairs per dtype.

**Limit of part 1:** 0.14 is the largest offset of one output that we found in the forward weights of SmolLM2-360M. With larger offsets in both x and w the limit is known to fail, as shown above. Two input types, N(1,1) and |N(0,1)|, do have a larger offset in w, but it is the same for every output, so the outputs do not cancel.

**Part 2, the first confirmation again** (`--fresh-seeds 2`, seeds 500,000,000 and up): sizes 1024, 2048 and 4096, six input types, 256 clean pairs and 2,000 faults each. SmolLM2-360M uses layers 6, 14, 22 and 30 and test windows 200 to 247. No earlier run used these layers or this text.

**Pass rules:** 0 false alarms in both parts, and no drop of more than 1 point against the current limit in part 2, for any input type, size or dtype, or for SmolLM2 as a whole. A gain whose 95% interval includes zero is reported as "no clear change". The test runs once. If it fails, the new limit stays in the benchmark and is not built.

## Second confirmation: passed

The test ran once, on 2026-12-26, with the formula and the rules above. All 40 parts finished.

**Part 1, shapes and offsets:** 0 false alarms in 22,680 clean pairs per dtype. The largest clean difference was 0.69 of the limit in bf16 and 0.70 in fp16.

**Part 2, faults:** 0 false alarms in 9,216 clean pairs. The largest clean difference was 0.66 of the limit. The smallest change against the current limit was +0.3 points, so nothing got worse. Of the 36 changes, 12 have an interval that includes zero.

"Full row" is the shipped form. The 256-column form passed the first test, but by estimate it was too slow, so it was not built. The full row was chosen after that test and then confirmed on new seeds. No table here shows 256-column results of our limit as results of the shipped option. The V-ABFT columns are our own implementation of the method in arXiv:2602.08043.

### bf16, size 1024

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1024 visible) | 94.7%, 0/256 | 97.0%, 0/256 | +2.2 (+0.5 to +4.0) | 84.2%, 0/256 | 90.1%, 0/256 |
| N(1,1) (986 visible) | 79.4%, 0/256 | 87.6%, 0/256 | +8.2 (+5.0 to +11.5) | 88.6%, 0/256 | 96.5%, 0/256 |
| U(-1,1) (1016 visible) | 95.0%, 0/256 | 96.2%, 0/256 | +1.2 (-0.6 to +3.0), no clear change | 91.9%, 0/256 | 95.0%, 0/256 |
| truncated N(0,1) (1020 visible) | 94.8%, 0/256 | 96.8%, 0/256 | +2.0 (+0.2 to +3.8) | 91.7%, 0/256 | 94.6%, 0/256 |
| \|N(0,1)\| (963 visible) | 71.9%, 0/256 | 87.1%, 0/256 | +15.3 (+11.7 to +18.8) | 89.1%, 0/256 | 96.2%, 0/256 |
| heavy tail (t3) (999 visible) | 89.7%, 0/256 | 95.9%, 0/256 | +6.2 (+4.0 to +8.5) | 68.5%, 0/256 | 79.0%, 0/256 |

### bf16, size 2048

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1013 visible) | 87.9%, 0/256 | 92.0%, 0/256 | +4.1 (+1.5 to +6.8) | 68.1%, 0/256 | 81.0%, 0/256 |
| N(1,1) (990 visible) | 62.8%, 0/256 | 69.7%, 0/256 | +6.9 (+2.7 to +11.0) | 70.1%, 0/256 | 90.1%, 0/256 |
| U(-1,1) (1016 visible) | 89.3%, 0/256 | 90.9%, 0/256 | +1.7 (-0.9 to +4.3), no clear change | 77.9%, 0/256 | 89.3%, 0/256 |
| truncated N(0,1) (1028 visible) | 87.5%, 0/256 | 90.3%, 0/256 | +2.8 (+0.1 to +5.6) | 76.5%, 0/256 | 87.5%, 0/256 |
| \|N(0,1)\| (952 visible) | 63.1%, 0/256 | 74.3%, 0/256 | +11.1 (+7.0 to +15.2) | 77.6%, 0/256 | 93.3%, 0/256 |
| heavy tail (t3) (1032 visible) | 79.7%, 0/256 | 89.0%, 0/256 | +9.2 (+6.1 to +12.3) | 48.0%, 0/256 | 63.6%, 0/256 |

### bf16, size 4096

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1031 visible) | 76.2%, 0/256 | 81.2%, 0/256 | +4.9 (+1.4 to +8.5) | 57.3%, 0/256 | 70.5%, 0/256 |
| N(1,1) (970 visible) | 47.0%, 0/256 | 53.8%, 0/256 | +6.8 (+2.4 to +11.2) | 56.2%, 0/256 | 85.5%, 0/256 |
| U(-1,1) (1020 visible) | 78.6%, 0/256 | 81.3%, 0/256 | +2.6 (-0.8 to +6.1), no clear change | 65.5%, 0/256 | 78.8%, 0/256 |
| truncated N(0,1) (1014 visible) | 78.8%, 0/256 | 81.9%, 0/256 | +3.1 (-0.4 to +6.5), no clear change | 67.4%, 0/256 | 78.9%, 0/256 |
| \|N(0,1)\| (951 visible) | 50.1%, 0/256 | 59.9%, 0/256 | +9.9 (+5.4 to +14.3) | 63.9%, 0/256 | 89.2%, 0/256 |
| heavy tail (t3) (1012 visible) | 67.0%, 0/256 | 80.0%, 0/256 | +13.0 (+9.2 to +16.8) | 33.3%, 0/256 | 55.3%, 0/256 |

### fp16, size 1024

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1214 visible) | 82.8%, 0/256 | 83.9%, 0/256 | +1.2 (-1.8 to +4.1), no clear change | 60.8%, 0/256 | 68.5%, 0/256 |
| N(1,1) (1173 visible) | 57.7%, 0/256 | 67.9%, 0/256 | +10.2 (+6.3 to +14.1) | 68.0%, 0/256 | 78.3%, 0/256 |
| U(-1,1) (1207 visible) | 79.5%, 0/256 | 82.4%, 0/256 | +2.9 (-0.2 to +6.0), no clear change | 68.6%, 0/256 | 74.5%, 0/256 |
| truncated N(0,1) (1192 visible) | 82.3%, 0/256 | 85.0%, 0/256 | +2.7 (-0.3 to +5.7), no clear change | 70.0%, 0/256 | 75.7%, 0/256 |
| \|N(0,1)\| (1164 visible) | 58.3%, 0/256 | 67.3%, 0/256 | +8.9 (+5.0 to +12.8) | 69.6%, 0/256 | 79.1%, 0/256 |
| heavy tail (t3) (1194 visible) | 76.5%, 0/256 | 82.3%, 0/256 | +5.8 (+2.5 to +9.0) | 50.6%, 0/256 | 58.6%, 0/256 |

### fp16, size 2048

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1207 visible) | 74.1%, 0/256 | 75.7%, 0/256 | +1.7 (-1.8 to +5.1), no clear change | 51.0%, 0/256 | 62.2%, 0/256 |
| N(1,1) (1160 visible) | 46.6%, 0/256 | 56.6%, 0/256 | +10.0 (+5.9 to +14.0) | 56.7%, 0/256 | 74.8%, 0/256 |
| U(-1,1) (1187 visible) | 71.4%, 0/256 | 76.1%, 0/256 | +4.6 (+1.1 to +8.2) | 62.0%, 0/256 | 71.3%, 0/256 |
| truncated N(0,1) (1211 visible) | 72.9%, 0/256 | 75.5%, 0/256 | +2.6 (-0.9 to +6.0), no clear change | 60.9%, 0/256 | 70.4%, 0/256 |
| \|N(0,1)\| (1149 visible) | 53.4%, 0/256 | 56.6%, 0/256 | +3.2 (-0.8 to +7.3), no clear change | 59.1%, 0/256 | 75.2%, 0/256 |
| heavy tail (t3) (1208 visible) | 68.3%, 0/256 | 73.9%, 0/256 | +5.6 (+2.0 to +9.2) | 35.5%, 0/256 | 49.3%, 0/256 |

### fp16, size 4096

| Inputs | Current limit | New limit, full row | Change (95% interval) | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|
| N(1e-6,1) (1209 visible) | 63.9%, 0/256 | 66.6%, 0/256 | +2.7 (-1.1 to +6.5), no clear change | 43.8%, 0/256 | 54.5%, 0/256 |
| N(1,1) (1155 visible) | 38.6%, 0/256 | 43.1%, 0/256 | +4.5 (+0.5 to +8.5) | 44.6%, 0/256 | 68.7%, 0/256 |
| U(-1,1) (1192 visible) | 61.5%, 0/256 | 66.6%, 0/256 | +5.1 (+1.3 to +8.9) | 51.3%, 0/256 | 61.7%, 0/256 |
| truncated N(0,1) (1199 visible) | 63.4%, 0/256 | 67.2%, 0/256 | +3.8 (+0.0 to +7.6) | 52.4%, 0/256 | 64.1%, 0/256 |
| \|N(0,1)\| (1149 visible) | 44.4%, 0/256 | 44.7%, 0/256 | +0.3 (-3.7 to +4.4), no clear change | 48.1%, 0/256 | 69.8%, 0/256 |
| heavy tail (t3) (1212 visible) | 56.2%, 0/256 | 64.5%, 0/256 | +8.3 (+4.4 to +12.2) | 24.2%, 0/256 | 42.3%, 0/256 |

### Where V-ABFT is better

- V-ABFT with 256 columns catches more faults on inputs with a positive mean, at every size and in both dtypes. In bf16 at size 4096 it catches 85.5% on N(1,1) against 53.8%, and 89.2% against 59.9% on |N(0,1)|. In fp16 on |N(0,1)| it is 69.8% against 44.7%.
- V-ABFT on the full row is also ahead on |N(0,1)| in every table, by 2 to 4 points, and it is level or slightly ahead on N(1,1).
- On the other four input types the new limit catches more than both.

### SmolLM2-360M, layers 6, 14, 22 and 30, test windows 200 to 247

| dtype | Visible faults | Current limit | New limit, full row | V-ABFT, full row | V-ABFT, 256 columns | Largest clean / limit |
|---|---|---|---|---|---|---|
| bf16 | 789 | 86.9% | 92.8% | 65.5% | 74.4% | 0.23 |
| fp16 | 930 | 74.9% | 79.4% | 47.0% | 56.7% | 0.15 |

No rule had a false alarm in 768 clean multiplies per dtype.

## A second language model

Pythia-410M has another architecture (GPT-NeoX). We ran the forward check on layers 0, 4, 8, 12, 16 and 23 with 32 windows of WikiText-2, in two parts per dtype. This was not part of the pass rules.

| dtype | Part | Visible faults | Current limit | New limit, full row | V-ABFT, full row | V-ABFT, 256 columns |
|---|---|---|---|---|---|---|
| bf16 | 1 | 596 | 82.4% | 88.3% | 71.0% | 81.4% |
| bf16 | 2 | 587 | 81.6% | 87.4% | 67.8% | 78.5% |
| fp16 | 1 | 707 | 73.3% | 75.0% | 52.8% | 62.5% |
| fp16 | 2 | 717 | 69.5% | 71.0% | 48.1% | 60.4% |

There were 0 false alarms in 768 clean multiplies per dtype. The largest clean difference was 0.59 of the limit in bf16 and 0.41 in fp16, much closer to the limit than in SmolLM2. Both came from the last layer, `mlp.dense_4h_to_h` in layer 23. The gain in fp16 is small.

## The option in the monitor

`ABFTMonitor(model, log, fused=True, limit="tight")` turns the new limit on. The default is `limit="standard"`, the calibrated limit from before.

- The tight limit is used for forward checks in bf16 and fp16 with up to 4096 inputs. Backward checks, the store re-read, wider layers, fp32 and TF32 keep the standard limit. `limit_report()` prints the limit of every check.
- On a GPU model other than the RTX A4000 the option prints a warning. `scripts/check_new_gpu.py` tests another GPU model. It took 54 seconds on the A4000, writes one JSON file and sends nothing.
- With the option off, a test compares this version with 0.3.5: outputs, gradients, ratios, thresholds and events are bit-identical for bf16, fp16 and fp32. The check of the calibration is the one intended change. It makes calibration slower, and `finish_calibration()` can now raise an error. If a layer's largest ratio came from a CUDA graph replay, that output cannot be checked. The layer still gets a limit, and a warning says that it was not verified.
- x^2 and c2 can overflow or underflow in fp32. The kernel keeps two scaled sums, and tests cover bf16 values from 1e-30 to 1e30 and fp16 values near its largest.

**Kernel against Python copy.** The benchmark tables use a Python copy of the formula. We ran part 2 again on the same pairs and faults, and also judged each case with the limit inside the kernel (`--real-kernel`). They agreed on 48,627 of 48,635 verdicts. The 8 others were faults within 1.3% of the limit, such as 1.0017 against 0.9889. The two add up fp32 numbers in a different order. No rate moved by more than 0.3 points, and the kernel had 0 false alarms in 9,216 clean pairs. This is not a third confirmation, because the seeds were not new.

## Calibration must not learn from a fault

A GPU that is already faulty during calibration would set a wide limit and hide its own fault. Yiheng Gao found this problem in the health check. The monitor had it too.

During calibration, the monitor now compares up to 32 rows of a layer's output with a float64 product on the CPU. It does this the first time, and again when the layer's clean ratio rises to more than 1.25 times the last checked one. It also compares the stored checksum, and rejects a ratio above 16 (more for the standard limit above K = 2048). The largest clean ratios we could make on purpose were 10.8 for the standard limit at K = 4096, where the bound is 22.6, and 8.6 for the tight limit. So the room is about a factor of two. If anything is wrong, `finish_calibration()` raises `CalibrationError`, names the layer and sets no limits.

Tests inject three faults that are present in every multiply of a layer: a flipped sign bit, a flipped high mantissa bit and a stuck output column. All are reported, for the standard and the tight limit, for backward checks and for the unfused monitor.

This check does not see everything. It looks at a sample of the rows, and it accepts errors as large as the rounding errors we measured. A small fault that is always there can still pass. The health check had the same gap: Yiheng Gao found a sign flip there whose row ranked about 274th of 2048, and 0.3.6 checks every row for that reason. The monitor still checks 32 rows, because its layers and batches can be much larger. A fault that starts during calibration can also raise a limit by up to 1.25 times without being seen.

**Time.** Calibration takes 8 steps with SmolLM2-360M (225 layers, 900 checks per step, forward and backward). The first version took 36 s in bf16, 52 s in fp16 and 45 s in fp32 with 2 CPU threads. The same steps take about 2.5 s without calibration. Now, with the standard limit, on a server with other jobs:

| CPU threads | bf16 | fp16 | fp32 |
|---|---|---|---|
| 2 | 8.8 to 9.4 s | 8.0 to 9.0 s | 15.1 to 16.3 s |
| 8 | 7.6 to 8.5 s | 7.3 to 7.5 s | 11.2 to 12.2 s |
| 20 | 8.6 to 13.0 s | 11.4 to 13.7 s | 13.8 to 19.3 s |

These are two runs each. The server has 20 cores and about 20 were in use, so 20 threads compete with other jobs, and that is slower. The first version took 17 to 18 s there in bf16 and fp16.

With the tight limit and 8 threads it took 8.1 s in bf16 and 8.6 s in fp16, and Pythia-410M took 4.8 s and 4.5 s. This happens once per calibration, also with the option off. Three things made it faster:

- The first pass is an fp32 product on the CPU with half of the tolerance. Its own rounding error is far below the other half. Only outputs that do not pass get the exact float64 check. In 1,680 cases, 994 of them wrong and some close to the tolerance, the verdicts were the same as before.
- The CPU works on the whole weight matrix in its own memory layout, with fewer copies.
- A layer is checked again only when its ratio rises by more than 1.25 times. This is the one thing that was given up. Without it, bf16 and fp16 take 10 to 13 s and fp32 14 to 20 s.

bf16 and fp16 are below 10 s with 2 and 8 threads, but not always with 20 on the busy server. fp32 is still above 10 s. What is left is mostly the copy of the weights and two products per check. Getting below 10 s would mean checking fewer layers, or not checking the backward multiplies during calibration.

**Whole-model runs.** After calibration on 8 windows, 16 other windows gave 0 false alarms in 14,400 checks per dtype with SmolLM2 (bf16, fp16 and fp32) and 0 in 6,208 per dtype with Pythia (bf16 and fp16). Forward checks used the tight limit in bf16 and fp16. Calibration widened it on one layer, to 1.01 (`benchmarks/monitor_model.py`).

### The calibration margin

A tight layer already has a limit, so calibration can only make it wider: `max(1, 1.5 x the largest clean ratio)`. We chose 1.5 on development seeds, with 4 pairs for calibration and 12 for the test, 144 test pairs per row. Each cell shows false alarms, then faults caught.

| Inputs | bf16, no calibration | bf16, 1.25 | bf16, 1.5 | bf16, 2 | bf16, 3 | fp16, no calibration | fp16, 1.25 | fp16, 1.5 | fp16, 2 | fp16, 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| log-normal, sigma 2, x and w | 74, 91.3% | 0, 75.6% | 0, 73.1% | 0, 66.9% | 0, 63.6% | 0, 66.2% | 0, 66.2% | 0, 65.5% | 0, 62.7% | 0, 60.6% |
| constant, x and w | 0, 76.4% | 0, 76.4% | 0, 76.4% | 0, 76.4% | 0, 74.8% | 0, 66.1% | 0, 66.1% | 0, 66.1% | 0, 65.4% | 0, 60.7% |
| constant rows, x and w | 60, 97.1% | 0, 94.7% | 0, 94.3% | 0, 94.3% | 0, 93.0% | 114, 96.2% | 0, 81.5% | 0, 79.1% | 0, 77.7% | 0, 73.5% |
| positive x, an offset per output in w | 36, 99.2% | 0, 99.2% | 0, 99.2% | 0, 99.2% | 0, 98.0% | 36, 92.3% | 0, 91.2% | 0, 91.2% | 0, 90.8% | 0, 87.0% |
| \|N(0,1)\| | 0, 81.2% | 0, 81.2% | 0, 81.2% | 0, 79.5% | 0, 76.6% | 0, 65.4% | 0, 65.4% | 0, 65.4% | 0, 62.2% | 0, 58.3% |
| N(0,1) | 0, 91.0% | 0, 91.0% | 0, 91.0% | 0, 91.0% | 0, 91.0% | 0, 80.4% | 0, 80.4% | 0, 80.4% | 0, 80.4% | 0, 80.4% |
| N(1,1) | 0, 78.6% | 0, 78.6% | 0, 78.6% | 0, 78.6% | 0, 78.6% | 0, 64.2% | 0, 64.2% | 0, 64.2% | 0, 64.2% | 0, 64.2% |
| heavy tail (t3) | 0, 95.1% | 0, 95.1% | 0, 95.1% | 0, 95.1% | 0, 95.1% | 0, 83.9% | 0, 83.9% | 0, 83.9% | 0, 83.9% | 0, 83.9% |

Without calibration the tight limit gives many false alarms on the hard inputs. Every margin removed them. 1.25 was enough here, and 1.5 leaves room for data that changes later. On ordinary inputs calibration changes nothing.

## Slowdown

TinyGPT in bf16 against plain PyTorch on one RTX A4000, three rounds, with the option off and on in turn. The cells show the lowest and highest result.

| | Option off | Option on | Option on, first version |
|---|---|---|---|
| Large, inference | 1.07x to 1.09x | 1.07x to 1.09x | 1.05x to 1.09x |
| Large, inference, with the store re-read | 1.08x to 1.11x | 1.07x to 1.11x | 1.08x to 1.10x |
| Large, training step, forward check | 1.06x to 1.07x | **1.09x to 1.10x** | 1.30x to 1.31x |
| Large, training step, forward and backward check | 1.14x to 1.16x | 1.18x to 1.19x | 1.40x to 1.41x |
| Medium, training step, forward check | 1.09x to 1.47x | 1.35x to 1.82x | 1.39x to 1.56x |
| Medium, training step, forward and backward check | 1.43x to 1.80x | 1.62x to 2.23x | 1.60x to 1.62x |

Our rule was at most 1.10x for the large model. The three runs gave 1.097x, 1.088x and 1.098x, just below it. An earlier comparison with 0.3.5 found no difference with the option off (large training step 1.07x in 0.3.5, 1.06x to 1.07x with the option off).

The first version was slow because `refresh()` summed the weights in float64 after every optimizer step. Now it sums in fp32. The results differ from float64 by at most 2.4e-7, far less than any margin, but the confirmation runs used float64. In bf16 the squares of weights above about 1e19 or below about 1e-15 can overflow or vanish in fp32. One flag per layer reports this, all flags are read with one sync, and only the inputs concerned are summed again in float64.

**The option is still expensive for training small models.** On the medium model it was slower than the option off in every round. These timings vary a lot between runs, also in 0.3.5. We did not optimize this further.

## Where the tight limit fails

- **Narrow layers in fp32.** The fp32 formula gave clean differences up to 2.05 times the limit at K = 4096, N = 64 and 41.7 times at K = 65536, N = 1. This is why fp32 and TF32 keep the old limit.
- **Weight offsets.** Without the 0.1 c^2 part, an offset in the weights gave up to 12.24 times the limit. The c^2 part fixed this for offsets in the weights alone.
- **dL/dW.** Real weight gradients of SmolLM2 gave up to 2.65 times the limit in bf16 and 3.92 times in fp16, with 8 and 14 false alarms in 1,420 multiplies. This is why backward checks keep the old limit.
- **Offsets in both x and w.** When x has an offset and every output has weights with an offset of its own, the clean difference reached 5.75 times the limit in bf16 and 5.92 in fp16. This can also happen in a forward multiply. We did not see it in two language models. Calibration covers it if the calibration data shows it. Otherwise the option gives false alarms.

- **Tiny fp16 values.** When nearly all weights of a layer are below about 3e-6, fp16 has only a few steps left for them, and clean multiplies go over the limit. With weights between 0 and 1e-6 at K = 64, N = 48, all 40 pairs were false alarms, up to 2.85 times the limit. At 1e-7, K = 8 and N = 1024 it was 39 times. So a fp16 layer whose weights have a root mean square below 5e-6 keeps the standard limit. We chose 5e-6 from a sweep of 9 shapes and then tested it on other seeds with 7 shapes and 20 kinds of inputs. At 4e-6, 1 of 1,120 clean pairs would have gone over the tight limit (1.02). From 5.05e-6 to 8e-6 none of 3,360 did, and the largest was 0.70. If only 5% of the weights are of normal size, the root mean square is large, the layer keeps the tight limit, and its clean ratios stayed below 0.2 in all but one narrow case (N = 1, weights at 1e-7, 3.4 times the limit, when the few normal weights were missing). `refresh()` tests this again after each update, and warns if a layer changes its limit. The same failure exists for tiny x, at smaller values, and is not handled. The confirmation did not cover such values.

## Before this can be the default

- Less slowdown when training small models.
- Runs on more GPU models. a and b come from one GPU model and one kernel configuration. So does the explanation of the drift: tensor cores cut low bits toward zero, so losses on positive inputs add up.
- Runs on more language models, and on models that are not language models.
- A fix for offsets in both x and w.

## Ideas for later

- Subtract the expected drift instead of making the limit wider. This may help the full row on positive inputs.
- Use 2 or 4 large column blocks, to find a middle point between cost and faults caught.
