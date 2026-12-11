"""Cross-replica checks for data-parallel training: find and name the bad GPU.

In data-parallel training every rank holds an identical copy of the weights after
each optimizer step. If one GPU corrupts its copy (a memory fault, or a bad
compute result in its optimizer step), its copy drifts from the others. Comparing
a cheap exact digest of the weights across ranks finds the odd one out.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from .detectors import Event, EventLog

_INT = {torch.float32: torch.int32, torch.float16: torch.int16, torch.bfloat16: torch.int16,
        torch.float64: torch.int64}


@torch.no_grad()
def param_digest(model: nn.Module) -> torch.Tensor:
    """Exact digest of all parameter bits, computed on the parameters' device.

    Returns an int64 tensor of 2 values: the plain sum and a position-weighted sum
    of the raw integer bit patterns. Integer addition wraps modulo 2**64, which is
    associative, so the result is identical on every rank regardless of reduction
    order. Any single bit flip changes the plain sum.
    """
    dev = next(model.parameters()).device
    s1 = torch.zeros((), dtype=torch.int64, device=dev)
    s2 = torch.zeros((), dtype=torch.int64, device=dev)
    for p in model.parameters():
        iv = p.detach().contiguous().view(-1).view(_INT[p.dtype]).to(torch.int64)
        w = torch.arange(iv.numel(), device=dev, dtype=torch.int64) % 65521 + 1
        s1 += iv.sum()
        s2 += (iv * w).sum()
    return torch.stack([s1, s2])


class ReplicaChecker:
    """Compare weight digests across all ranks and name the ranks that disagree."""

    def __init__(self, model: nn.Module, log: Optional[EventLog] = None, group=None) -> None:
        self.model = model
        self.log = log
        self.group = group

    def check(self) -> List[int]:
        d = param_digest(self.model)
        world = dist.get_world_size(self.group)
        gathered = [torch.empty_like(d) for _ in range(world)]
        dist.all_gather(gathered, d, group=self.group)
        keys = [tuple(int(v) for v in g.tolist()) for g in gathered]
        counts = {}
        for k in keys:
            counts[k] = counts.get(k, 0) + 1
        majority, n = max(counts.items(), key=lambda kv: kv[1])
        if n == world:
            return []
        if n <= world // 2:
            # no clear majority: report every rank so a human looks
            bad = list(range(world))
        else:
            bad = [r for r, k in enumerate(keys) if k != majority]
        if self.log is not None:
            for r in bad:
                self.log.add(Event("replica", f"rank{r}", "weights differ from the majority of replicas"))
        return bad

    @torch.no_grad()
    def repair_from(self, src: int) -> None:
        """Overwrite every rank's weights with rank src's copy."""
        for p in self.model.parameters():
            dist.broadcast(p.data, src=src, group=self.group)
