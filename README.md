# sdcwatch

[![tests](https://github.com/Rrocketter/sdcwatch/actions/workflows/ci.yml/badge.svg)](https://github.com/Rrocketter/sdcwatch/actions/workflows/ci.yml)
[![license: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/sdcwatch.svg)](https://pypi.org/project/sdcwatch/)
[![python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Find GPUs that give wrong answers without telling anyone.**

Sometimes a GPU does the math wrong and nothing crashes. No error message, no warning in the logs. A training run keeps going on bad numbers, or a model in production slowly gets worse, and nobody knows why. This is called **silent data corruption (SDC)**.

It is rare for any one chip, but common across a big cluster. Meta and Google have both written about it in their own fleets ([Meta, 2021](https://arxiv.org/abs/2102.11245), [Google, 2021](https://doi.org/10.1145/3458336.3465297)). Big labs build private tools to catch it. Most teams renting GPUs have nothing.

sdcwatch is a free, open source check you can run on your own GPUs in a few minutes.

```bash
pip install sdcwatch
sdcwatch selftest --quick   # breaks one result on purpose and shows that it gets caught
sdcwatch check              # 2 minute check of every GPU on this machine
```

No pip on the machine? See [Run it without pip](#run-it-without-pip).

**What is tested so far**

- 25.7 million checked multiplies in 5 h 43 min on a healthy RTX A4000, with no false alarms. This burn-in repeats a fixed set of inputs on one GPU.
- Clean checks on 2x A100 and 8x B200, run by another person. See [Which GPUs it has run on](#which-gpus-it-has-run-on).
- On an H100, a researcher measured that a lower limit raised detection of injected faults from 75% to 92%, in bf16 at size 2048.
- It works with PyTorch 2.8 to 2.16.

**What is not proven yet**

- It has not caught a real faulty GPU. Every fault so far was injected on purpose.
- It has not run on a large fleet or on an AMD GPU.
- On inputs with a positive mean, another method, V-ABFT, catches more faults. See [the comparison](#comparison-with-v-abft).

## How it works

### The idea in one example

Multiply a row of numbers by a matrix. Then add up the answer. There is a shortcut that gives the same total a second way, without redoing the multiply:

```
x = [1, 2]        W = [[3, 4],      answer y = x times W  = [11, 17]
                       [5, 6]]      total of y            = 28

shortcut: add up each column of W first:  c = [3+5, 4+6] = [8, 10]
          then x times c = 1*8 + 2*10                    = 28   ✓ matches
```

If the GPU makes a mistake and returns `[11, 19]`, the total becomes 30, the shortcut still says 28, and the mismatch gives it away. This trick is called **algorithm-based fault tolerance (ABFT)**. It is cheap, because the shortcut is far less work than the multiply itself.

sdcwatch does this check **inside** the GPU's matrix multiply, before the result is rounded down to a smaller number format. That detail is what lets it catch small errors, not only huge ones.

```mermaid
flowchart LR
    IN["Inputs x and W"] --> MUL["Matrix multiply<br/>(tensor cores)"]
    IN --> SC["Shortcut: x times c<br/>(c saved ahead of time)"]
    MUL --> TOT["Total of each row"]
    MUL --> OUT["Round and save the result"]
    TOT --> CMP{"Same total?"}
    SC --> CMP
    CMP -- "yes" --> OK["OK"]
    CMP -- "no" --> BAD["Flag this GPU"]
```

### What `sdcwatch check` does

Every GPU gets the exact same inputs and runs the same multiplies over and over until time runs out. Three tests watch every result:

```mermaid
flowchart LR
    T["Same test inputs<br/>for every GPU"] --> G0["GPU 0"]
    T --> G1["GPU 1"]
    T --> G2["GPU 2"]
    G0 --> C0["1. Checksum<br/>2. Same answer every time?"]
    G1 --> C1["1. Checksum<br/>2. Same answer every time?"]
    G2 --> C2["1. Checksum<br/>2. Same answer every time?"]
    C0 --> V{"3. Do the GPUs<br/>agree with each other?"}
    C1 --> V
    C2 --> V
    V --> R["Report: PASS or FAIL for each GPU"]
```

1. **Checksum.** The trick above, on every result. Each number format and input pattern gets its own limit.
2. **Same answer every time.** The same inputs must give the exact same bits on every run. If an answer changes, something is wrong.
3. **GPUs agree.** GPUs of the same model must give identical answers. If one disagrees with the others, it is named as the bad one. This catches a GPU that is wrong in the same way every time.

### Example output

A 2 minute check on three RTX A4000 GPUs. About 396,000 checked multiplies, all three GPUs agreed bit for bit, and nothing was flagged:

```
Dev  Model                           Runs  TFLOP/s  Worst ratio  Result
0    NVIDIA RTX A4000              131646    18.85      0.00087  PASS
1    NVIDIA RTX A4000              132394    18.96      0.00087  PASS
2    NVIDIA RTX A4000              132334    18.95      0.00087  PASS
```

"Worst ratio" is how far off the worst total was, in units of normal rounding noise. At the start, the check measures what a clean run looks like on your GPUs and sets the limit to 8 times that (never more than 8). On these GPUs the limit was about 0.007. Before it measures, it checks the outputs of that first run against a reference computed on the CPU (every output up to size 2048, the 32 most suspicious rows above that), so a GPU that is already wrong at the start fails instead of setting its own limit. A single flipped bit inside the multiply scores well above it.

With `nvidia-ml-py` installed, each GPU's line is followed by its temperature, clock speeds and power draw during the run, so a GPU that fails while running hot or throttled is easy to spot.

The last line of the report names what was tested, for example `All 3 GPUs passed.`

The exit code says what happened:

| Exit code | Meaning |
|---|---|
| `0` | Every GPU passed |
| `1` | At least one GPU failed: a wrong result, a CUDA error while it ran (such as an illegal memory access or an uncorrectable ECC error), no answer for 5 minutes, or an error that other GPUs of the same model do not give |
| `2` | No GPU failed, but at least one could not be tested: out of memory (`COULD NOT RUN`), an error that does not show its cause (`COULD NOT FINISH`), or a software problem. This is not a pass |

Before the check starts, every GPU runs the kernel once on a tiny input. If the Triton kernel does not compile with your PyTorch, that is a software problem and not a GPU fault: sdcwatch uses the plain PyTorch backend and says so at the top and in the report. With `--backend triton` it stops with `2` instead.

If PyTorch sees no GPU, it tests nothing, exits with `2`, and says why, for example a CUDA build of PyTorch on a machine with AMD GPUs. It never falls back to the CPU on its own. That makes it easy to plug into a scheduler or a node health script.

## Results so far

Each test flipped one random bit inside the matrix multiply, the way a faulty chip would, then checked whether it was caught. The chart shows **small** faults, the hard ones to see. Large faults were caught 100% of the time by the fused check in every setting.

![Share of small faults caught. Checksum on the stored output: 4%, 1%, 23%, 99%. sdcwatch's fused check: 95%, 86%, 71%, 99%.](docs/img/minor-fault-recall.svg)

The gray bars are the textbook way: check the answer after it is saved. In bf16 (the format most AI training uses) the saved answer is rounded so much that small faults hide in the rounding. Checking inside the multiply, before rounding, fixes that. Across all of these runs, a healthy GPU was never flagged (0 false alarms out of 100 clean runs per setting).

In 3-GPU training, sdcwatch also named the right faulty GPU in 100 of 100 trials for large faults, and never blamed a healthy one.

### Which GPUs it has run on

| GPUs | What was run | Result | Source |
|---|---|---|---|
| 3x RTX A4000 | Fault injection, overhead, health checks, burn-in | The numbers on this page | The chart above and [NOTES-v0.3.0.md](NOTES-v0.3.0.md) |
| 2x A100 80GB PCIe | 2 minute check (0.3.0) | Both passed, worst ratio 0.000855 | [Issue #1](https://github.com/Rrocketter/sdcwatch/issues/1) |
| 8x B200 | 2 minute check (0.3.0) | All 8 passed, worst ratio 0.000778 | [Issue #2](https://github.com/Rrocketter/sdcwatch/issues/2) |
| H100 | Injected faults, bf16 at size 2048, by Yiheng Gao | Lowering the limit from 64x to 8x the clean noise raised detection from 75% to 92%, with no false alarms on 512 clean input pairs | [CHANGELOG.md](CHANGELOG.md) |

No AMD GPU has been tested yet. The one attempt so far had a CUDA build of PyTorch, so it only tested the CPU ([issue #3](https://github.com/Rrocketter/sdcwatch/issues/3)).

## Is it safe to run on my cluster?

Yes. It was built so a cluster operator can try it without a security review.

| | |
|---|---|
| Root access | Not needed |
| Changes to the machine | None. No drivers, no kernel modules, no GPU resets |
| Files written | Only `~/.sdcwatch/` (a random ID and settings), plus the report if you pass `--json` |
| GPU memory | Well under 1 GB per GPU (about 1 GB with `--dtype all --patterns all`) |
| Code to review | `sdcwatch/healthcheck.py` and `sdcwatch/backends/`, a few hundred lines |

It also runs in a container. See [Run it without pip](#run-it-without-pip).

To run it every day at the lowest priority, so real jobs always come first, see [deploy/](deploy/) for a Kubernetes CronJob and a systemd timer.

## Run it without pip

Many production machines have no pip, and installing packages on them is not allowed. You don't need pip on the GPU machine to run sdcwatch. There are two ways.

### Option 1: copy the folder (machine already has PyTorch)

sdcwatch is plain Python with no compiled parts. If the GPU machine already has PyTorch, copy the code over and run it in place. Nothing gets installed, and nothing outside the folder is touched.

On any machine with internet access, get the code:

```bash
git clone https://github.com/Rrocketter/sdcwatch
# or download and unpack https://github.com/Rrocketter/sdcwatch/archive/refs/tags/v0.3.6.tar.gz
```

Copy that folder to the GPU machine (scp, rsync, a shared filesystem). Then, from inside it:

```bash
PYTHONPATH=. python3 -m sdcwatch selftest --quick
PYTHONPATH=. python3 -m sdcwatch check
```

What the GPU machine needs:

- Python 3.10 or newer
- PyTorch 2.1 or newer, built with CUDA for NVIDIA GPUs or with ROCm for AMD GPUs (it already brings NumPy with it in most setups). See [Tested PyTorch versions](#tested-pytorch-versions).
- Triton for the fast kernel. CUDA builds of PyTorch on Linux include it. Without Triton, sdcwatch falls back to plain PyTorch on its own, or you can pick that with `--backend torch`.
- Optional: `nvidia-ml-py` for temperature, clock and power readings. Without it the check still runs.

Every flag in [Options](#options) works the same way here.

### Tested PyTorch versions

`sdcwatch check` on an RTX A4000 in a shared lab server, with the Triton that comes with each PyTorch:

| PyTorch | Triton | Default check in 0.3.6 | Default check in 0.3.5 |
|---|---|---|---|
| 2.16.0 | 3.9.0 | works | not tested |
| 2.15.0 | 3.9.0 | works | works |
| 2.14.1 | 3.8.0 | works | does not compile |
| 2.13.0 | 3.7.1 | works | does not compile |
| 2.12.1 | 3.7.1 | works | does not compile |
| 2.11.0 | 3.6.0 | works | does not compile |
| 2.10.0 | 3.6.0 | works | does not compile |
| 2.9.1 | 3.5.1 | works | does not compile |
| 2.8.0 | 3.4.0 | works | does not compile |
| 2.2 to 2.7 | | not tested | not tested |
| 2.1.0 | 2.1.0 | does not compile, uses the torch backend | does not compile |

Where the kernel does not compile, 0.3.5 and older report a healthy GPU as `FAILED`. If you saw `PassManager::run failed` or `CompilationError` there, it was not your GPU. Update to 0.3.6.

### Option 2: a container

```bash
docker build -t sdcwatch .
docker run --rm --gpus all sdcwatch check
```

This needs the NVIDIA Container Toolkit on the host. The image is not published yet, so build it yourself, on any machine with internet, and move it over with `docker save` and `docker load` if the GPU machine is offline.

On HPC systems that use Apptainer (Singularity), turn the image into a `.sif` file and run it with `--nv`:

```bash
apptainer build sdcwatch.sif docker-daemon://sdcwatch:latest
apptainer run --nv sdcwatch.sif check
```

The Dockerfile installs PyTorch from PyPI, which is set up for x86-64. On ARM nodes, such as Grace systems like GB200, use Option 1 with the PyTorch that is already on the machine.

## How it compares

| Tool | What it watches | Catches a GPU that silently returns wrong math? |
|---|---|---|
| ECC memory | Bit flips in stored memory | No. The math units are not covered |
| Driver error monitoring (XID errors, NVSentinel) | Errors the GPU reports | No. A silent fault reports nothing |
| NVIDIA DCGM diagnostics | NVIDIA's own test suite, GPU taken out of service | Sometimes. Use it together with sdcwatch |
| **sdcwatch** | The math results themselves | **Yes. That is the whole point** |

These tools work well together. sdcwatch covers the gap the others leave.

## Comparison with V-ABFT

[V-ABFT](https://arxiv.org/abs/2602.08043) by Yiheng Gao and co-authors looks at the same checksum difference as sdcwatch, but computes its limit from the mean and spread of the inputs. We let both limits judge the same runs and the same injected faults on an RTX A4000. V-ABFT here is our own implementation of Algorithm 1 in the paper, not the authors' code, and we did not compare speed.

![Share of visible faults caught in bf16 at size 2048, sdcwatch and V-ABFT. The table below has the same numbers.](docs/img/vabft-comparison-bf16-2048.svg)

Visible faults caught in bf16 at size 2048, with 95% intervals. The last column is the number of clean input pairs that a frozen sdcwatch limit flagged by mistake.

| Inputs | sdcwatch, checksum limit only | V-ABFT, 256 columns | False alarms, sdcwatch frozen |
|---|---|---|---|
| N(1e-6,1) | 87.4% (85 to 89) | 82.0% (79 to 84) | 0 of 128 |
| N(1,1) | 64.2% (61 to 67) | 89.4% (87 to 91) | 128 of 128 |
| U(-1,1) | 89.5% (87 to 91) | 89.5% (87 to 91) | 0 of 128 |
| truncated N(0,1) | 90.1% (88 to 92) | 90.0% (88 to 92) | 0 of 128 |
| \|N(0,1)\| | 61.6% (58 to 65) | 94.0% (92 to 95) | 128 of 128 |
| heavy tail (t3) | 79.2% (77 to 82) | 66.4% (63 to 69) | 0 of 128 |

- **V-ABFT wins on inputs with a positive mean**, N(1,1) and |N(0,1)|, by 25 and 32 points. In fp32 it is also ahead on five of the six input types.
- sdcwatch wins on heavy-tailed inputs and on N(1e-6,1). The other two are a tie.
- "Checksum limit only" sets the limit on the inputs it then checks, so false alarms are not expected there, and it had none. V-ABFT with 256 columns had none either. The script prints this rule as "sdcwatch, same input".
- `sdcwatch check` also compares repeated runs bit for bit, so it can catch one-time faults that this limit misses. This benchmark does not measure that.
- "Frozen" sets the limit once on N(1e-6,1) and keeps it. This can happen to the in-run monitor when its data changes after calibration: it then flagged every clean pair of positive inputs.

To repeat it on an NVIDIA GPU (about 33 minutes on an A4000):

```bash
python benchmarks/compare_vabft.py --sizes 1024 2048 4096 --out results/vabft_a4000
```

[NOTES-benchmark.md](NOTES-benchmark.md) has the other sizes, fp16, fp32 and the limits of this test.

## Use it inside training

The same check can watch every layer of a PyTorch model while it trains or serves:

```python
from sdcwatch import ABFTMonitor, EventLog

log = EventLog()
monitor = ABFTMonitor(model, log, fused=True)   # fused=False works on any device

monitor.start_calibration()          # learn what "normal" looks like
for batch in clean_batches[:50]:
    model(batch)
monitor.finish_calibration()

model(x)
monitor.flush()
print(log.events)                    # which layer, how far off
```

In training, call `monitor.refresh(model)` after each optimizer step, because the weights change on purpose. With captured CUDA graphs, use `fused=True`, since the other checks run in Python and a replay skips them. Call `flush()` on the stream that replayed the graph, after the replay. Two more checks are opt-in:

```python
from sdcwatch import AttentionCheck

monitor = ABFTMonitor(model, log, fused=True, check_backward=True)   # also check both gradient matmuls
attn = AttentionCheck(log)   # recompute one (batch, head) slice of every attention call in fp32
...
attn.flush()
attn.remove()                # puts torch's attention function back
```

`AttentionCheck` is a sampled check: each call checks one slice, and the slice moves on with every call, so a GPU that is always wrong is found within one pass over the heads, and one that is wrong now and then is found over many steps. `every=4` checks one call in four. It works by wrapping `torch.nn.functional.scaled_dot_product_attention`, so it does not see code that imported that function by name before the check was attached, or the fused fast path of `nn.MultiheadAttention`. If `attn.checked` stays 0, it is not seeing your model's attention.

What it costs, measured on an RTX A4000 in bf16 against plain PyTorch:

| | TinyGPT medium | TinyGPT large |
|---|---|---|
| Inference, every Linear checked | 1.07x | 1.06x |
| Training step, forward check | 1.08x | 1.06x |
| Training step, forward and backward check | 1.44x | 1.16x |
| Inference, `AttentionCheck` | 1.09x | 1.04x |

The smaller model is more expensive to check because its layers are short enough that launch time matters. For data-parallel training, `sdcwatch.distributed.ReplicaChecker` compares every GPU's copy of the weights after each step and names the one that drifted.

## Burn-in a new node

Some faulty chips only fail when hot, or after hours of load. Before a new machine joins the cluster, run the check for hours:

```bash
sdcwatch burnin --hours 8 --jsonl burnin.jsonl
```

It runs back-to-back check cycles of every number format and input pattern, with the matrix size taking turns (1024, 2048, 4096) to vary memory and cache pressure. The limits are set on the first clean cycle at each size and then kept, so a GPU that drifts as it heats up cannot loosen them. Each cycle prints one line and appends one JSON line with its results and the GPU temperature and power. It stops at the first failure (`--keep-going` to carry on), and Ctrl-C prints a summary.

## Options

| Flag | What it does |
|---|---|
| `--seconds 300` | How long to run (default 120) |
| `--quick` | 15 second run |
| `--gpus 0,1,2` | Check only these GPUs |
| `--dtype fp32` | Number format: `bf16` (default on GPU), `fp16`, `fp32`, or `all` for every one in the same run |
| `--patterns all` | Input patterns: `random` (default), `ones`, `alternating`, `large`, `small`, `denormal`, a comma-separated list, or `all` |
| `--backend torch` | Plain PyTorch, works on any device but is less sensitive. For bf16, use PyTorch 2.8 or newer: older versions skip some sizes, such as 1024 |
| `--device cpu` | Test the CPU, for example to try it on a laptop. Without this flag, a machine with no visible GPU exits with `2` |
| `--json report.json` | Save the full report |
| `--share` | Send an anonymous summary of this run to the project, even in CI or after `sdcwatch telemetry off` |

To record GPU temperature, clocks and power, install `nvidia-ml-py` (`pip install "sdcwatch[nvml]"`).

## Limits

- No real faulty GPU has been caught yet. So far, faults are simulated by flipping single bits. Real faulty chips can be pickier, failing only on certain inputs. Data from real fleets is the biggest missing piece.
- Matrix multiplies are checked exactly. Attention is only sampled (see above), and the optimizer step is not checked.
- The fast kernel targets NVIDIA GPUs. AMD GPUs are supported through ROCm since 0.3.0, but that support has not run on AMD hardware yet: [scripts/run_v030_amd_check.sh](scripts/run_v030_amd_check.sh) is the first test, and results are welcome. Other chips use the slower `torch` backend.

## Roadmap

```mermaid
flowchart LR
    A["Burn-in<br/>when a node joins<br/><b>burnin</b>"] --> B["Preflight<br/>before each job<br/><b>check --quick</b>"]
    B --> C["Active check<br/>a few minutes, daily<br/><b>check</b>"]
    C --> D["In-run monitoring<br/>always on<br/><b>ABFTMonitor</b>"]
```

Next up:

1. Run on real fleets and measure false alarms over thousands of checks.
2. Test the AMD support on AMD GPUs, then add TPU and Trainium.
3. An exact check for attention, and a check of the optimizer step.

## Share your results

Real numbers on how often GPUs fail silently are almost never published. You can help:

```bash
sdcwatch check --share
```

This sends a short anonymous summary (GPU model, pass or fail, software versions, nothing that identifies you or your machine) to the project's results server. A normal `sdcwatch check` also sends it, except in CI and in version 0.3.4. To turn that off, run `sdcwatch telemetry off` or set `SDCWATCH_TELEMETRY=0`. Exactly what is included is listed in [docs/TELEMETRY.md](docs/TELEMETRY.md).

## Learn more

- [docs/DESIGN.md](docs/DESIGN.md): the design decisions and their tradeoffs
- [CONTRIBUTING.md](CONTRIBUTING.md): run the tests, or add support for new hardware
- [CHANGELOG.md](CHANGELOG.md): what changed in each version
- [Silent Data Corruptions at Scale](https://arxiv.org/abs/2102.11245) (Meta, 2021)
- [Detecting silent data corruptions in the wild](https://arxiv.org/abs/2203.08989) (Meta, 2022)
- [Cores that don't count](https://doi.org/10.1145/3458336.3465297) (Google, HotOS 2021)
- Huang and Abraham, "Algorithm-Based Fault Tolerance for Matrix Operations" (IEEE Transactions on Computers, 1984), the original ABFT paper

## Citing sdcwatch

If you use sdcwatch in research, please cite it. GitHub shows a ready citation under "Cite this repository" on the right side of the repo page, from [CITATION.cff](CITATION.cff).

## License

Apache 2.0. See [LICENSE](LICENSE).
