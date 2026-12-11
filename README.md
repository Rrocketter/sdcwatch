# sdcwatch

Find GPUs that compute wrong answers without raising an error.

Silent data corruption (SDC) happens when a chip returns a wrong number and nothing crashes. No ECC error, no XID, no NaN. The training run keeps going on bad math, or a model quietly gets worse. Meta has said publicly that it sees SDC in roughly one of every few hundred GPUs, and the Open Compute Project's 2025 SDC white paper (written by NVIDIA, Meta, Google, AMD, Intel, Arm and Microsoft) says there is still no standard benchmark for it. Large labs build their own tools. Most teams renting GPUs have nothing.

sdcwatch has two parts:

1. **`sdcwatch check`**, a health check you run for a few minutes on a node (daily, or before a big job). It runs checked matrix multiplies on every GPU and tells you which GPU, if any, is getting wrong answers.
2. **A PyTorch library** that checks every `nn.Linear` while your model trains or serves, with a fused Triton kernel that catches faults inside the matmul accumulator.

Status: alpha. The detection numbers below come from real runs on 3x RTX A4000. The `check` command is new in 0.1.0 and has so far been tested on CPU only. If you run it on real GPUs, please [share your results](#share-your-results).

## Quick start

```bash
pip install git+https://github.com/Rrocketter/sdcwatch
sdcwatch selftest --quick     # flips one bit on purpose and confirms it gets caught (15 s)
sdcwatch check                # 2 minute check on every visible GPU
```

Here is the self-test on a laptop CPU (`sdcwatch selftest --device cpu --size 256 --seconds 5`). One bit was flipped on purpose in one run out of 5,872, and both the checksum and the repeat test caught it:

```
sdcwatch 0.1.0 health check: backend torch, fp32, 256x256 matmuls, 5 s budget

Dev  Model                           Runs  TFLOP/s  Worst ratio  Result
0    CPU                             5872     0.04          204  FAIL
     - checksum mismatch on 1 of 5872 runs (worst 204x noise, limit 8x)
     - same inputs gave different outputs on 1 runs
```

On a multi-GPU node, a GPU whose output disagrees with the other GPUs of the same model also gets a line like `pattern 2: output differs from the other 3 GPUs of this model`.

The exit code is 0 when every GPU passes, 1 when any GPU fails, and 2 on errors, so you can wire it into a scheduler or a node health script. `--json report.json` writes the full report.

Useful flags: `--seconds 300`, `--quick` (15 s), `--gpus 0,1,2`, `--dtype fp32`, `--backend torch` (plain PyTorch, any device), `--device cpu` (try it on a laptop).

## What the check does

Every GPU runs the same fixed matrix multiplies over and over until time runs out. Three separate tests look at every result:

| Test | How it works | What it catches |
|---|---|---|
| Checksum (ABFT) | The row sums of the output must equal `x . c`, where `c` holds the column sums of the weights. The Triton kernel compares them on the fp32 accumulator, before rounding. | A wrong multiply or add anywhere in a row |
| Repeatability | The kernel config is fixed, so the same inputs must give the exact same bits every time | Faults that come and go between runs |
| Cross-GPU vote | GPUs of the same model run the same kernel on the same inputs, so they must agree bit for bit. With 3 or more, the odd one out is named. | A GPU that is wrong the same way every time, which the first two tests can miss |

### What it touches on your machine

It is built to be safe to run on someone else's cluster:

- It only allocates and reads its own GPU memory. A 2048 run uses well under 1 GB per GPU.
- It needs no root, no driver changes, no kernel modules, and writes no files unless you pass `--json`.
- It sends nothing over the network. Result sharing is off unless you turn it on (see [docs/TELEMETRY.md](docs/TELEMETRY.md)).
- The code is short. `sdcwatch/healthcheck.py` and `sdcwatch/backends/` are the whole check.

To run it on a schedule at low priority, see [deploy/](deploy/) for a Kubernetes CronJob and a systemd timer.

## In-run detection for PyTorch

```python
import torch
from sdcwatch import ABFTMonitor, EventLog

log = EventLog()
abft = ABFTMonitor(model, log, fused=True)   # fused=False works on any device

abft.start_calibration()
with torch.no_grad():
    for batch in clean_batches[:50]:
        model(batch)
abft.finish_calibration(margin=8.0)

out = model(x)
abft.flush()          # one device sync reads every layer's result
if log.events:
    print(log.events)  # which layer, which check, how far over the limit

# in training, after each optimizer step:
abft.flush()
abft.refresh(model)
```

For data-parallel training, `sdcwatch.distributed.ReplicaChecker` compares an exact digest of every GPU's weights after each step and names the GPU whose copy drifted.

| Detector | What it checks | When it runs |
|---|---|---|
| `ABFTMonitor(fused=True)` | Checksum on the fp32 accumulator inside a Triton matmul, one kernel launch per layer | Every forward pass |
| `ABFTMonitor` (unfused) | Same checksum on the stored output, from a forward hook | Every forward pass |
| `ReplicaChecker` | Exact weight digest compared across data-parallel ranks, majority vote | After each optimizer step |
| `WeightFingerprint` | Hash of all parameter bytes | Periodically |
| `CanaryCheck` | Fixed input must reproduce its recorded output | Periodically |
| `ActivationStats` | Layer output magnitude far outside its learned range | Every forward pass |

## Results so far

Fault injection on 3x RTX A4000, one random bit flip per trial inside the matmul accumulator (like a bad tensor core result), 400 faults per row and 100 clean runs. "Severe" means a NaN/Inf or a logit moved by more than 1% of its scale. "Minor" means a smaller but real change.

| Config | Checksum on stored output: severe / minor | Fused accumulator check: severe / minor | False alarms | Overhead vs plain PyTorch |
|---|---|---|---|---|
| bf16, 117M params | 21/28 (75%) / 6/149 (4%) | 28/28 (100%) / 142/149 (95%) | 0/100 | 1.18x |
| bf16, 938M params | 9/11 (82%) / 1/76 (1%) | 11/11 (100%) / 65/76 (86%) | 0/100 | 1.21x |
| TF32, 117M | 22/26 (85%) / 50/216 (23%) | 26/26 (100%) / 154/216 (71%) | 0/100 | 1.46x |
| fp32, 117M | 27/27 (100%) / 129/130 (99%) | 27/27 (100%) / 129/130 (99%) | 0/100 | 1.36x |

Naming the bad GPU in 3-rank data-parallel training (bf16, 200 trials): sign and exponent accumulator faults named correctly 100/100, weight faults 100/100, zero wrong GPUs blamed.

The overhead in that table is for checking every layer during a real run. A newer kernel (one launch per layer, compare done inside the matmul) passes all tests on CPU and is waiting on its GPU timing run. The health check does not have this cost, since it runs on its own.

Reproduce with `bash scripts/run_gpu_suite.sh`.

## Limits

- Faults are simulated as single bit flips. Real SDC is often data-dependent and repeats on specific chips. Real-fleet data is the main thing missing.
- Only matmuls are checked. Attention inside fused kernels (FlashAttention, SDPA), normalization, the backward pass and the optimizer step are not covered yet.
- The fused kernel targets NVIDIA GPUs. Triton also compiles for AMD GPUs, but that path is untested. Other chips use the slower `torch` backend.
- 4 data patterns per check is a small sample of the input space.

## Roadmap

Good GPU clouds run a full stack of reliability checks. sdcwatch starts with the piece that is least covered by existing open tools.

| Stage | When it runs | Status |
|---|---|---|
| Burn-in | When a node joins the fleet (hours to days) | Planned: long `check` runs plus stress patterns |
| Preflight | Before each job (seconds to minutes) | `sdcwatch check --quick` |
| Active check | Periodically, a few minutes, low priority | `sdcwatch check` (this release) |
| Passive monitoring | Always on, from logs and in-run checks | `ABFTMonitor`, `ReplicaChecker`. For XID and driver errors, use NVIDIA's NVSentinel or DCGM. |

Next:

1. Test the check on real fleets and measure false alarm rates over thousands of runs.
2. AMD backend (Triton on ROCm), then TPU and Trainium backends.
3. More data patterns and a stress mode for burn-in.
4. Coverage for attention and the backward pass.

## Share your results

Real data on how often GPUs fail silently is almost never published. If you run sdcwatch on real hardware, you can help:

```bash
sdcwatch check --share
```

This prints a short anonymous summary (GPU model, pass/fail counts, software versions, nothing that identifies you or your machine). Paste it into a [Share your results](https://github.com/Rrocketter/sdcwatch/issues/new?template=share-results.md) issue. Details in [docs/TELEMETRY.md](docs/TELEMETRY.md).

## Learn more

- [docs/DESIGN.md](docs/DESIGN.md): why the code works the way it does
- [CONTRIBUTING.md](CONTRIBUTING.md): how to run the tests and add a backend
- [Open Compute Project, SDC in AI (2025)](https://www.opencompute.org/): the industry white paper

## License

Apache 2.0. See [LICENSE](LICENSE).
