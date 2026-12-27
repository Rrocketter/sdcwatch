# Notes: a tighter checksum limit for sdcwatch

This is a prototype in the benchmark only. The sdcwatch package has not changed.

The idea of building a limit from separate drift and random terms comes from V-ABFT by Yiheng Gao and co-authors ([arXiv:2602.08043](https://arxiv.org/abs/2602.08043)). V-ABFT in this repository is our own implementation, not their code. We do not claim that anything here is new research.

All measurements ran on an NVIDIA RTX A4000 in a shared lab server, with torch 2.15.0 and Triton 3.9.0.

## Why bf16 row sums of positive inputs are too low

The tensor cores cut low bits off. They do not round to nearest.

In each step the hardware lines up 8 products with the accumulator, cuts every term toward zero after 26 bits, adds them, and cuts the sum toward zero to fp32. `benchmarks/probe_rounding.py` repeats this rule in exact arithmetic. It matches every accumulator of the GPU bit for bit, in bf16 and fp16, on all six input types, for K up to 2048. With rounding to nearest in the same model, the drift is gone.

A cut always moves a value toward zero. On positive inputs every step loses a little in the same direction, so the losses add up. On inputs that average to zero the losses have mixed signs and mostly cancel. fp32 uses the normal cores, which round to nearest, so it has no such drift.

This is proven for this GPU model and this kernel. Other GPU models were not tested.

## How the clean error grows

From `benchmarks/measure_clean_error.py`, over all pairs of K and N from 1024, 2048 and 4096. The error is the checked value: row sum of the accumulator minus expected row sum.

| | Mean, positive inputs | Spread, zero-average inputs |
|---|---|---|
| bf16 | grows as K^2.4 N | grows as K^1.6 N^0.5 |
| fp16 | grows as K^2.0 N | grows as K^1.5 N^0.5 |
| fp32 | no steady drift | grows as K N^0.5 |

At K = N = 2048 the mean error on |N(0,1)| is -1.3e-5 of the row sum in bf16 and -2.5e-5 in fp16. On N(1,1) it is -4.0e-6 and -1.2e-5. The expected value x . c is not the cause: its own error is thousands of times smaller.

The drift and random terms grow more slowly with K than the error does. So the coefficients depend on K, and they must be set for each layer shape.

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
- Each dtype runs in two parts of three input types, which use the same seeds as one long run.
