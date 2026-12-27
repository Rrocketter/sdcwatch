# Notes: a tighter checksum limit for sdcwatch

This is a prototype in the benchmark only. The sdcwatch package has not changed.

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
