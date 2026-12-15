"""Fault injection: flip bits in tensors to simulate silent data corruption.

Three fault models:
- "activation": a bit flips in a layer's stored output after the matmul, during
  one forward pass. Models a fault on the store path or in memory.
- "accumulator": a bit flips in the fp32 matmul accumulator inside the fused
  Triton kernel, before rounding. Models a bad ALU/tensor core result. Needs
  ABFTMonitor(fused=True) on the model.
- "weight": a bit flips in a stored weight and stays flipped. Models an HBM/SRAM upset.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

_INT_VIEW = {
    torch.float32: (torch.int32, 32),
    torch.float16: (torch.int16, 16),
    torch.bfloat16: (torch.int16, 16),
}


def n_bits(dtype: torch.dtype) -> int:
    if dtype not in _INT_VIEW:
        raise TypeError(f"unsupported dtype for bit flips: {dtype}")
    return _INT_VIEW[dtype][1]


@torch.no_grad()
def flip_bit(t: torch.Tensor, flat_index: int, bit: int) -> None:
    """Flip one bit of one element of t, in place."""
    int_dtype, width = _INT_VIEW[t.dtype]
    if not 0 <= bit < width:
        raise ValueError(f"bit {bit} out of range for {t.dtype}")
    mask = 1 << bit
    if bit == width - 1:  # sign bit does not fit in a positive signed int
        mask = -(1 << bit)
    flat = t.view(-1).view(int_dtype)
    flat[flat_index] ^= mask


@dataclass
class Fault:
    # "activation", "accumulator" or "weight"; with ABFTMonitor(check_backward=True)
    # also "grad_input" or "grad_weight": an accumulator flip in the dL/dx or dL/dW
    # matmul of the next backward pass (flat_index into that gradient)
    kind: str
    module_name: str
    flat_index: int
    bit: int
    kfrac: float = 1.0  # accumulator faults: fraction of the K loop done before the flip
    original: float = 0.0
    corrupted: float = 0.0
    fired: bool = False


@dataclass
class FaultInjector:
    """Inject one fault into a model. Use as a context manager.

    Activation faults fire on the next forward pass of the target module and are
    removed on exit. Weight faults are applied on enter and reverted on exit.
    """

    model: nn.Module
    fault: Fault
    _handle: Optional[object] = field(default=None, init=False)

    def __enter__(self) -> "FaultInjector":
        module = dict(self.model.named_modules())[self.fault.module_name]
        if self.fault.kind == "weight":
            w = module.weight.data
            self.fault.original = w.view(-1)[self.fault.flat_index].item()
            flip_bit(w, self.fault.flat_index, self.fault.bit)
            self.fault.corrupted = w.view(-1)[self.fault.flat_index].item()
            self.fault.fired = True
        elif self.fault.kind == "activation":
            def hook(_mod, _inp, out):
                if self.fault.fired:
                    return out
                self.fault.original = out.view(-1)[self.fault.flat_index].item()
                flip_bit(out, self.fault.flat_index, self.fault.bit)
                self.fault.corrupted = out.view(-1)[self.fault.flat_index].item()
                self.fault.fired = True
                return out
            # prepend so detectors registered earlier still see the corrupted value
            self._handle = module.register_forward_hook(hook, prepend=True)
        elif self.fault.kind == "accumulator":
            if "forward" not in module.__dict__:
                raise RuntimeError("accumulator faults need ABFTMonitor(model, log, fused=True)")
            module._sdc_acc_fault = self.fault  # read by the fused forward, fires once
        elif self.fault.kind in ("grad_input", "grad_weight"):
            if "forward" not in module.__dict__:
                raise RuntimeError("gradient faults need ABFTMonitor(model, log, fused=True, check_backward=True)")
            module.__dict__["_sdc_bwd_fault"] = self.fault  # read by the checked backward, fires once
        else:
            raise ValueError(self.fault.kind)
        return self

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
        if self.fault.kind == "accumulator":
            module = dict(self.model.named_modules())[self.fault.module_name]
            module.__dict__.pop("_sdc_acc_fault", None)
        if self.fault.kind in ("grad_input", "grad_weight"):
            module = dict(self.model.named_modules())[self.fault.module_name]
            module.__dict__.pop("_sdc_bwd_fault", None)
        if self.fault.kind == "weight":
            module = dict(self.model.named_modules())[self.fault.module_name]
            flip_bit(module.weight.data, self.fault.flat_index, self.fault.bit)


def random_fault(
    model: nn.Module,
    kind: str,
    rng: random.Random,
    example_out_numel: Optional[dict] = None,
    bit: Optional[int] = None,
) -> Fault:
    """Pick a random Linear layer, element and bit.

    example_out_numel maps module name -> output numel, needed for activation faults.
    """
    linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    name, mod = rng.choice(linears)
    if kind == "weight":
        numel = mod.weight.numel()
        dtype = mod.weight.dtype
    else:
        if example_out_numel is None:
            raise ValueError("example_out_numel required for activation and accumulator faults")
        numel = example_out_numel[name]
        dtype = torch.float32 if kind == "accumulator" else mod.weight.dtype
    b = bit if bit is not None else rng.randrange(n_bits(dtype))
    f = Fault(kind=kind, module_name=name, flat_index=rng.randrange(numel), bit=b)
    if kind == "accumulator":
        f.kfrac = rng.random()
    return f


def output_sizes(model: nn.Module, *inputs) -> dict:
    """Run one forward pass and record each Linear layer's output numel."""
    sizes, handles = {}, []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(
                lambda _m, _i, o, name=name: sizes.__setitem__(name, o.numel())))
    with torch.no_grad():
        model(*inputs)
    for h in handles:
        h.remove()
    return sizes
