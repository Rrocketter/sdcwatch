"""Multi-GPU benchmark: find and name the bad GPU during data-parallel training.

Launch with one process per GPU:
    torchrun --nproc_per_node 4 benchmarks/ddp_replica_check.py --device cuda --dtype bf16 --fused
CPU test (gloo backend):
    torchrun --nproc_per_node 4 benchmarks/ddp_replica_check.py --device cpu --size tiny --trials 20
CPU test of the fused kernel (Triton interpreter, slow):
    TRITON_INTERPRET=1 torchrun --nproc_per_node 3 benchmarks/ddp_replica_check.py --device cpu --size tiny --trials 10 --fused

Each trial trains a few steps, then injects one fault on one randomly chosen rank:
- weight: flip a bit in that rank's copy of a weight after the optimizer step
  (a memory fault). Replica digests should name the rank.
- compute: flip a bit during that rank's forward pass. Without --fused the bit
  flips in a layer's stored output. With --fused it flips in the fp32
  accumulator inside the Triton matmul, like a bad tensor core result.
  Its gradients are averaged into every replica by all-reduce, so replicas stay
  identical; only a local check on that rank (ABFT) can name it.
"""
from __future__ import annotations

import argparse
import datetime
import os
import random
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sdcwatch import ABFTMonitor, EventLog, FaultInjector, flip_bit, output_sizes, random_fault  # noqa: E402
from sdcwatch.distributed import ReplicaChecker  # noqa: E402
from sdcwatch.models import TinyGPT  # noqa: E402

SIZES = {"tiny": (64, 2, 2, 200, 16, 2), "small": (256, 4, 4, 1000, 64, 4), "medium": (1024, 8, 16, 8000, 256, 4)}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--clean-steps", type=int, default=50)
    ap.add_argument("--min-bit", type=int, default=None,
                    help="only flip bits >= this (e.g. 23 for fp32 sign+exponent, 7 for bf16)")
    ap.add_argument("--fused", action="store_true", help="fused Triton accumulator check and in-kernel faults")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    use_cuda = args.device.startswith("cuda")
    dist.init_process_group("nccl" if use_cuda else "gloo", timeout=datetime.timedelta(minutes=10))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world < 3:
        raise SystemExit("need at least 3 ranks: naming the bad GPU uses a majority vote")
    dev = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}") if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(dev)
    dtype = DTYPES[args.dtype]

    torch.manual_seed(args.seed)  # identical init on every rank
    d, layers, heads, vocab, ctx, batch = SIZES[args.size]
    net = TinyGPT(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx).to(dev, dtype)
    log = EventLog()
    # attach before DDP wraps the model; the fused monitor swaps each nn.Linear forward
    abft = ABFTMonitor(net, log, fused=args.fused, name="fused" if args.fused else "abft")
    model = DDP(net, device_ids=[dev.index] if use_cuda else None)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    data_gen = torch.Generator(device="cpu").manual_seed(1000 + rank)  # different data per rank
    shared = random.Random(args.seed)  # identical decisions on every rank
    replicas = ReplicaChecker(net, log)
    compute_kind = "accumulator" if args.fused else "activation"

    def batch_xy():
        t = torch.randint(0, vocab, (batch, ctx + 1), generator=data_gen).to(dev)
        return t[:, :-1], t[:, 1:]

    def step():
        x, y = batch_xy()
        loss = F.cross_entropy(model(x).float().reshape(-1, vocab), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        abft.flush()  # one sync per step reads all checksum results
        abft.refresh(net)  # weights changed legitimately

    def any_flag(local: bool) -> torch.Tensor:
        t = torch.tensor([1 if local else 0], device=dev)
        g = [torch.zeros_like(t) for _ in range(world)]
        dist.all_gather(g, t)
        return torch.cat(g)

    # warm up and calibrate ABFT on clean training steps
    abft.start_calibration()
    for _ in range(args.warmup_steps):
        step()
    abft.finish_calibration()

    # false alarms on clean steps
    clean_abft = clean_replica = 0
    for _ in range(args.clean_steps):
        log.clear()
        step()
        flags = any_flag(bool(log.events))
        clean_abft += int(flags.sum().item() > 0)
        clean_replica += int(bool(replicas.check()))

    x0, _ = batch_xy()
    sizes = output_sizes(net, x0)
    results = {k: {"n": 0, "detected": 0, "named": 0, "wrong": 0} for k in ("weight", compute_kind)}
    for t in range(args.trials):
        kind = "weight" if t % 2 == 0 else compute_kind
        victim = shared.randrange(world)
        bit = None
        nb = 32 if (dtype == torch.float32 or kind == "accumulator") else 16
        if args.min_bit is not None:
            mb = args.min_bit
            if kind == "accumulator" and dtype != torch.float32:
                mb = 23 + (mb - 7)  # same exponent position in fp32 terms (bf16 bit 7 = fp32 bit 23)
            bit = shared.randrange(mb, nb)
        fault = random_fault(net, kind, shared, sizes, bit=bit)
        log.clear()
        named = set()
        if kind == "weight":
            if rank == victim:
                mod = dict(net.named_modules())[fault.module_name]
                flip_bit(mod.weight.data, fault.flat_index, fault.bit)
            bad = replicas.check()
            named = set(bad)
            if bad:
                good = next(r for r in range(world) if r not in bad)
                replicas.repair_from(good)
                abft.refresh(net)
        else:
            snapshot = {k: v.detach().clone() for k, v in net.state_dict().items()}
            if rank == victim:
                with FaultInjector(net, fault):
                    step()
            else:
                step()
            flags = any_flag(bool(log.events))
            named = {r for r in range(world) if flags[r].item()}
            # The corrupted gradient was averaged into every replica, so every copy of the
            # model is now wrong. Roll back to the pre-step weights (in practice: the last
            # checkpoint) so one trial cannot poison the next.
            net.load_state_dict(snapshot)
            abft.refresh(net)
        r = results[kind]
        r["n"] += 1
        r["detected"] += int(bool(named))
        r["named"] += int(named == {victim})
        r["wrong"] += int(bool(named - {victim}))
        dist.barrier()

    if rank == 0:
        hw = torch.cuda.get_device_name(dev) if use_cuda else "CPU (gloo)"
        bits = (f", bits >= {args.min_bit} only (accumulator faults: the matching fp32 sign and exponent bits)"
                if args.min_bit is not None else ", bits uniform")
        lines = ["# sdcwatch multi-GPU benchmark: naming the bad GPU", "",
                 f"{world} ranks on {hw}, torch {torch.__version__}. Model TinyGPT {args.size}, {args.dtype}. "
                 f"Data-parallel training with SGD. {args.trials} trials alternating fault types{bits}. "
                 f"Compute check: {'fused fp32-accumulator ABFT' if args.fused else 'unfused ABFT'}.", "",
                 "| Fault type | Trials | Detected | Correct GPU named alone | Wrong GPU flagged |", "|---|---|---|---|---|"]
        for k, v in results.items():
            n = max(v["n"], 1)
            lines.append(f"| {k} | {v['n']} | {v['detected']} ({100*v['detected']/n:.0f}%) | "
                         f"{v['named']} ({100*v['named']/n:.0f}%) | {v['wrong']} |")
        lines += ["", f"False alarms on {args.clean_steps} clean training steps: ABFT {clean_abft}, replica digest {clean_replica}.", "",
                  "Weight faults are found by comparing an exact digest of each GPU's weights after the step. "
                  "Compute faults are found by the local ABFT checksum on the GPU where they happened. "
                  "Not every random bit flip is detectable or harmful (low mantissa bits often change nothing), "
                  "so use --min-bit to test only high-impact bits.", ""]
        tag = "_fused" if args.fused else ""
        out = args.out or f"results/ddp_{args.device.split(':')[0]}_{args.dtype}_{args.size}_{world}ranks{tag}.md"
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as fh:
            fh.write("\n".join(lines))
        print("\n".join(lines))
        print(f"Saved to {out}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
