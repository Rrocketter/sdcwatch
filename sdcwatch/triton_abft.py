"""Fused Triton matmul for nn.Linear with an ABFT checksum on the fp32 accumulator.

y = x W^T + b is computed tile by tile with an fp32 accumulator. Before the
accumulator is rounded to the output dtype (bf16, fp16, or fp32), the kernel
writes the row sum of each output tile. After the MMA loop, every tile also
computes its share (a slice of K) of the expected row sum x . c with fp32
CUDA-core math, where c is the column sum of W stored at attach time. The last
tile of each row block to finish (atomic counter) adds up all the parts and
compares them, so the whole check is one kernel launch. Because both sides are
computed from the same inputs in fp32, the clean mismatch is fp32 rounding noise
only, not bf16 output rounding. That noise floor is about 10,000x lower than the
bf16 row-sum check of the unfused path.

The kernel can also:
- write the fp32 row sum of the rounded, stored output tile, so a later re-read
  can catch faults on the store path or in memory after the store;
- flip one chosen bit of one chosen accumulator element after a chosen K step,
  which models a wrong ALU or tensor core result (in-kernel fault injection);
- round fp32 inputs to TF32 explicitly (round to nearest, ties away), so the
  checksum sees exactly the values the tensor cores multiply.

Develop on CPU with TRITON_INTERPRET=1. Run for real on NVIDIA GPUs.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

# Pin Triton's floating point fusion (FMA) so results stay the same across Triton
# versions: 3.10 changes the default. The cross-GPU vote and the repeat test need
# identical bits, and the checksum noise was measured with fusion on.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"


def is_rocm() -> bool:
    """True on a ROCm (AMD) build of PyTorch. ROCm GPUs show up as torch "cuda" devices."""
    return bool(getattr(torch.version, "hip", None))


def available(device: torch.device) -> bool:
    """True if the fused kernel can run on tensors on this device."""
    if not HAVE_TRITON:
        return False
    if INTERPRET:
        return device.type == "cpu"
    return device.type == "cuda"


@dataclass(frozen=True)
class KernelConfig:
    block_m: int
    block_n: int
    block_k: int
    group_m: int = 8
    num_warps: int = 4
    num_stages: int = 3


# Candidate tile shapes for Ampere/Hopper. The tuner times each once per shape.
GPU_CONFIGS = [
    KernelConfig(128, 128, 32, 8, 4, 4),
    KernelConfig(128, 128, 64, 8, 8, 3),
    KernelConfig(128, 256, 32, 8, 8, 3),
    KernelConfig(256, 128, 32, 8, 8, 3),
    KernelConfig(128, 64, 32, 8, 4, 4),
    KernelConfig(64, 128, 32, 8, 4, 4),
    KernelConfig(64, 64, 32, 8, 4, 4),
    KernelConfig(64, 64, 64, 8, 4, 3),
    KernelConfig(32, 64, 32, 8, 2, 5),
    KernelConfig(64, 32, 32, 8, 2, 5),
]
FP32_GPU_CONFIGS = [  # fp32 IEEE/TF32 tiles use more registers and shared memory
    KernelConfig(64, 64, 32, 8, 4, 3),
    KernelConfig(128, 64, 32, 8, 4, 3),
    KernelConfig(64, 128, 32, 8, 4, 3),
    KernelConfig(128, 128, 16, 8, 8, 3),
    KernelConfig(32, 64, 32, 8, 2, 4),
    KernelConfig(64, 32, 32, 8, 2, 4),
]
# AMD (ROCm, experimental, not yet run on AMD hardware): a wavefront is 64 lanes on Instinct (32 on Radeon),
# and Triton's AMD backend defaults to num_stages 2.
ROCM_GPU_CONFIGS = [
    KernelConfig(128, 128, 32, 8, 4, 2),
    KernelConfig(128, 128, 64, 8, 8, 2),
    KernelConfig(256, 128, 32, 8, 8, 2),
    KernelConfig(128, 64, 32, 8, 4, 2),
    KernelConfig(64, 128, 32, 8, 4, 2),
    KernelConfig(64, 64, 32, 8, 4, 2),
    KernelConfig(64, 64, 64, 8, 4, 2),
]
ROCM_FP32_GPU_CONFIGS = [
    KernelConfig(64, 64, 32, 8, 4, 2),
    KernelConfig(128, 64, 32, 8, 4, 2),
    KernelConfig(64, 128, 32, 8, 4, 2),
    KernelConfig(32, 64, 32, 8, 2, 2),
]
INTERPRET_CONFIG = KernelConfig(64, 64, 64, 1, 1, 1)  # big tiles = fewer slow interpreter programs

_tuned = {}

# The tight limit, ABFTMonitor(limit="tight"). For each row of x, with K inputs and N outputs:
#   1.5 a |x . c| + 3 b sqrt(x^2 . (c2 + 0.1 c^2)) + eps32 sqrt(K + N) sum|bias|
# c and c2 are the column sums of w and w^2. a and b are fixed formulas in K, fitted on one GPU model.
# NOTES-better-limits.md says how it was chosen and tested, and where it is known to fail.
# A term that grows with |x . c| is also what V-ABFT uses (Yiheng Gao et al., arXiv 2602.08043).
TIGHT_MARGINS = (1.5, 3.0)
TIGHT_SHARE = 0.1
TIGHT_MAX_K = 4096
# fp16 has only a few steps left for weights below about 3e-6, and clean multiplies then go over the
# tight limit. A layer whose weights have a smaller root mean square than this keeps the standard limit.
TIGHT_MIN_RMS = 5e-6
TIGHT_GPUS = ("NVIDIA RTX A4000",)  # the GPU models it was tested on


def tight_coefficients(dtype: torch.dtype, k: int) -> Optional[Tuple[float, float]]:
    """(1.5 a, 3 b) for the tight limit, or None where it was not tested."""
    if dtype not in (torch.bfloat16, torch.float16) or k > TIGHT_MAX_K:
        return None
    if dtype == torch.bfloat16:
        a, b = 2e-7 + 1.4e-5 * (k / 2048) ** 1.3, 6e-7 + 9.5e-6 * (k / 2048) ** 1.1
    else:
        a, b = 2e-7 + 1.27e-8 * k, 8e-7 + 6.6e-9 * k
    return TIGHT_MARGINS[0] * a, TIGHT_MARGINS[1] * b


if HAVE_TRITON:

    @triton.jit
    def _round_tf32(v):
        # fp32 -> TF32 (10 mantissa bits), round to nearest, ties away from zero
        bits = v.to(tl.int32, bitcast=True)
        bits = (bits + 0x1000) & -8192  # -8192 == ~0x1FFF
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _round_bf16(v):
        # fp32 -> bf16 precision kept in fp32, round to nearest even (as a cast does).
        # Used only under TRITON_INTERPRET=1, whose numpy backend has no bf16 type.
        bits = v.to(tl.int32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _finite(v):
        return (v == v) & (tl.abs(v) < float("inf"))

    @triton.jit
    def _norm(small, big):
        # Euclidean norm from sums of (2^40 t)^2 and (2^-66 t)^2. The first overflows for large t
        # and the second loses small t, so between them they cover every fp32 value that matters.
        return tl.where(_finite(small), tl.sqrt(small) * 9.094947017729282e-13, tl.sqrt(big) * 7.378697629483821e19)

    # slot only picks the res entry. Without do_not_specialize, Triton would compile
    # separate kernels for slot 1 and for multiples of 16, and the health check's
    # batched reads use slots 0 to 31, so those compiles would land in the timed loop.
    @triton.jit(do_not_specialize=["slot"])
    def _abft_linear_kernel(
        x_ptr, w_ptr, b_ptr, y_ptr, c_ptr, cabs_ptr,
        part_ptr, outpart_ptr, exp_ptr, bound_ptr,
        cnt_ptr, res_ptr, bsum_ptr, babs_ptr, acc_c, slot, drift_c, random_c,
        M, N, K,
        stride_xm, stride_xk, stride_wn, stride_wk, stride_ym, stride_yn,
        inj_m, inj_n, inj_bit, inj_k,
        HAS_BIAS: tl.constexpr, CHECK: tl.constexpr, STORE_SUM: tl.constexpr, FINALIZE: tl.constexpr,
        INJECT: tl.constexpr, ROUND_TF32: tl.constexpr, INPUT_PRECISION: tl.constexpr,
        EMULATE_BF16: tl.constexpr, TIGHT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        # grouped launch order for better L2 reuse
        num_in_group = GROUP_M * num_pid_n
        group_id = pid // num_in_group
        first_m = group_id * GROUP_M
        group_size = tl.minimum(num_pid_m - first_m, GROUP_M)
        pid_m = first_m + ((pid % num_in_group) % group_size)
        pid_n = (pid % num_in_group) // group_size

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        m_ok = rm < M
        n_ok = rn < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        n_k = tl.cdiv(K, BLOCK_K)
        for kt in range(0, n_k):
            kk = kt * BLOCK_K + rk
            k_ok = kk < K
            a = tl.load(x_ptr + rm[:, None] * stride_xm + kk[None, :] * stride_xk,
                        mask=m_ok[:, None] & k_ok[None, :], other=0.0)
            b = tl.load(w_ptr + kk[:, None] * stride_wk + rn[None, :] * stride_wn,
                        mask=k_ok[:, None] & n_ok[None, :], other=0.0)
            if ROUND_TF32:
                a = _round_tf32(a)
                b = _round_tf32(b)
            acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)
            if INJECT:
                if kt == inj_k:
                    hit = (rm[:, None] == inj_m) & (rn[None, :] == inj_n)
                    ai = acc.to(tl.int32, bitcast=True)
                    flipped = (ai ^ (1 << inj_bit)).to(tl.float32, bitcast=True)
                    acc = tl.where(hit, flipped, acc)

        if HAS_BIAS:
            bias = tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)
            acc += bias[None, :]
        if CHECK:
            # Expected row sum x . c on CUDA cores in fp32, independent of the MMA.
            # It runs after the MMA loop, and each column tile takes an equal slice
            # of K, so no tile carries much extra work.
            expv = tl.zeros((BLOCK_M,), dtype=tl.float32)
            bnd = tl.zeros((BLOCK_M,), dtype=tl.float32)
            big = tl.zeros((BLOCK_M,), dtype=tl.float32)
            per = tl.cdiv(n_k, num_pid_n)
            k_lo = pid_n * per
            k_hi = tl.minimum(k_lo + per, n_k)
            for kt in range(k_lo, k_hi):
                kk = kt * BLOCK_K + rk
                k_ok = kk < K
                af = tl.load(x_ptr + rm[:, None] * stride_xm + kk[None, :] * stride_xk,
                             mask=m_ok[:, None] & k_ok[None, :], other=0.0).to(tl.float32)
                if ROUND_TF32:
                    af = _round_tf32(af)
                cv = tl.load(c_ptr + kk, mask=k_ok, other=0.0)
                ca = tl.load(cabs_ptr + kk, mask=k_ok, other=0.0)
                expv += tl.sum(af * cv[None, :], axis=1)
                if TIGHT:  # ca is the vector from tight_norms
                    t = af * ca[None, :]
                    ts = t * 1099511627776.0
                    tb = t * 1.3552527156068805e-20
                    bnd += tl.sum(ts * ts, axis=1)
                    big += tl.sum(tb * tb, axis=1)
                else:
                    bnd += tl.sum(tl.abs(af) * ca[None, :], axis=1)
            if TIGHT:
                bnd = _norm(bnd, big)
            # masked columns hold exact zeros, so they do not change the sum
            pofs = rm * num_pid_n + pid_n
            tl.store(part_ptr + pofs, tl.sum(acc, axis=1), mask=m_ok)
            tl.store(exp_ptr + pofs, expv, mask=m_ok)
            tl.store(bound_ptr + pofs, bnd, mask=m_ok)
        if EMULATE_BF16:
            yv = _round_bf16(acc)
        else:
            yv = acc.to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :] * stride_yn, yv,
                 mask=m_ok[:, None] & n_ok[None, :])
        if STORE_SUM:
            ys = tl.where(n_ok[None, :], yv.to(tl.float32), 0.0)
            tl.store(outpart_ptr + rm * num_pid_n + pid_n, tl.sum(ys, axis=1), mask=m_ok)
        if FINALIZE:
            # In-kernel compare: the last column tile to finish a row block sums the
            # partial row sums of every tile in that block and folds the worst ratio
            # into res[slot]. No second kernel launch per layer.
            tl.debug_barrier()  # all of this tile's partial sums are written
            done = tl.atomic_add(cnt_ptr + pid_m, 1)  # acq_rel
            if done == num_pid_n - 1:
                got = tl.zeros((BLOCK_M,), dtype=tl.float32)
                e = tl.zeros((BLOCK_M,), dtype=tl.float32)
                bd = tl.zeros((BLOCK_M,), dtype=tl.float32)
                bg = tl.zeros((BLOCK_M,), dtype=tl.float32)
                rc = tl.arange(0, 32)
                for j in range(0, num_pid_n, 32):
                    cc = j + rc
                    msk = m_ok[:, None] & (cc < num_pid_n)[None, :]
                    ofs = rm[:, None] * num_pid_n + cc[None, :]
                    # .cg: read from L2, never a stale L1 line from an earlier layer
                    got += tl.sum(tl.load(part_ptr + ofs, mask=msk, other=0.0, cache_modifier=".cg"), axis=1)
                    e += tl.sum(tl.load(exp_ptr + ofs, mask=msk, other=0.0, cache_modifier=".cg"), axis=1)
                    if TIGHT:
                        t = tl.load(bound_ptr + ofs, mask=msk, other=0.0, cache_modifier=".cg")
                        ts = t * 1099511627776.0
                        tb = t * 1.3552527156068805e-20
                        bd += tl.sum(ts * ts, axis=1)
                        bg += tl.sum(tb * tb, axis=1)
                    else:
                        bd += tl.sum(tl.load(bound_ptr + ofs, mask=msk, other=0.0, cache_modifier=".cg"), axis=1)
                bsum = tl.load(bsum_ptr)
                babs = tl.load(babs_ptr)
                if TIGHT:
                    r = tl.abs(got - (e + bsum)) / (drift_c * tl.abs(e) + random_c * _norm(bd, bg) + acc_c * babs + 1e-30)
                else:
                    r = tl.abs(got - (e + bsum)) / (acc_c * (bd + babs) + 1e-30)
                r = tl.where(_finite(got) & _finite(e) & _finite(r), r, float("inf"))
                r = tl.where(m_ok, r, 0.0)
                tl.atomic_max(res_ptr + slot, tl.max(r, axis=0))
                tl.atomic_xchg(cnt_ptr + pid_m, 0)  # leave the counter ready for the next layer

    @triton.jit
    def _abft_finalize_kernel(
        part_ptr, exp_ptr, bound_ptr, bsum_ptr, babs_ptr, y_ptr, outpart_ptr, res_ptr,
        M, NPN, N, stride_ym, stride_yn, acc_c, store_c, drift_c, random_c, slot_acc, slot_store,
        STORE: tl.constexpr, TIGHT: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        # One launch per layer: compares the accumulator row sums with x . c (and,
        # with STORE, the stored output's row sums with what the kernel wrote), and
        # keeps the worst ratio per check in res[slot] with atomic_max.
        pid = tl.program_id(0)
        rr = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        r_ok = rr < M
        rc = tl.arange(0, BLOCK_C)
        got = tl.zeros((BLOCK_R,), dtype=tl.float32)
        ref = tl.zeros((BLOCK_R,), dtype=tl.float32)
        e = tl.zeros((BLOCK_R,), dtype=tl.float32)
        bd = tl.zeros((BLOCK_R,), dtype=tl.float32)
        bg = tl.zeros((BLOCK_R,), dtype=tl.float32)
        for j in range(0, NPN, BLOCK_C):
            cc = j + rc
            msk = r_ok[:, None] & (cc < NPN)[None, :]
            ofs = rr[:, None] * NPN + cc[None, :]
            got += tl.sum(tl.load(part_ptr + ofs, mask=msk, other=0.0), axis=1)
            e += tl.sum(tl.load(exp_ptr + ofs, mask=msk, other=0.0), axis=1)  # x . c partials per column tile
            if TIGHT:
                t = tl.load(bound_ptr + ofs, mask=msk, other=0.0)
                ts = t * 1099511627776.0
                tb = t * 1.3552527156068805e-20
                bd += tl.sum(ts * ts, axis=1)
                bg += tl.sum(tb * tb, axis=1)
            else:
                bd += tl.sum(tl.load(bound_ptr + ofs, mask=msk, other=0.0), axis=1)
            if STORE:
                ref += tl.sum(tl.load(outpart_ptr + ofs, mask=msk, other=0.0), axis=1)
        bsum = tl.load(bsum_ptr)
        babs = tl.load(babs_ptr)
        if TIGHT:
            r = tl.abs(got - (e + bsum)) / (drift_c * tl.abs(e) + random_c * _norm(bd, bg) + acc_c * babs + 1e-30)
        else:
            r = tl.abs(got - (e + bsum)) / (acc_c * (bd + babs) + 1e-30)
        r = tl.where(_finite(got) & _finite(e) & _finite(r), r, float("inf"))
        r = tl.where(r_ok, r, 0.0)
        tl.atomic_max(res_ptr + slot_acc, tl.max(r, axis=0))
        if STORE:
            mem = tl.zeros((BLOCK_R,), dtype=tl.float32)
            mab = tl.zeros((BLOCK_R,), dtype=tl.float32)
            for j in range(0, N, BLOCK_C):
                cc = j + rc
                msk = r_ok[:, None] & (cc < N)[None, :]
                yv = tl.load(y_ptr + rr[:, None] * stride_ym + cc[None, :] * stride_yn,
                             mask=msk, other=0.0).to(tl.float32)
                mem += tl.sum(yv, axis=1)
                mab += tl.sum(tl.abs(yv), axis=1)
            r2 = tl.abs(mem - ref) / (store_c * mab + 1e-30)
            r2 = tl.where(_finite(mem) & _finite(r2), r2, float("inf"))
            r2 = tl.where(r_ok, r2, 0.0)
            tl.atomic_max(res_ptr + slot_store, tl.max(r2, axis=0))


def finalize(part, exp, bound, bsum, babs, K: int, N: int, y2d=None, outpart=None,
             res=None, slot_acc: int = 0, slot_store: int = 1,
             tight: Optional[Tuple[float, float]] = None) -> torch.Tensor:
    """Fold one layer's checksum data into res (fp32 vector) with atomic_max.

    res[slot_acc]   = max(res[slot_acc], worst row of acc_ratio(...))
    res[slot_store] = max(res[slot_store], worst row of store_ratio(...)), if outpart is given
    Same math as acc_ratio and store_ratio, in one kernel launch. Ratios are in fp32
    noise units, or in units of the tight limit if tight is given; non-finite sums
    give inf. Returns res.
    """
    M, npn = part.shape
    store = outpart is not None
    if store:
        if INTERPRET and y2d.dtype in (torch.bfloat16, torch.float16):
            y2d = y2d.float()  # interpreter: no bf16 loads; the copy is made now, so it still sees the stored values
    else:
        y2d, outpart = part, part  # unused dummies
    if res is None:
        res = torch.zeros(max(slot_acc, slot_store) + 1, device=part.device, dtype=torch.float32)
    eps = torch.finfo(torch.float32).eps
    bsum = torch.as_tensor(bsum, device=part.device, dtype=torch.float32).reshape(1)
    babs = torch.as_tensor(babs, device=part.device, dtype=torch.float32).reshape(1)
    block_r = 64 if INTERPRET else 32
    _abft_finalize_kernel[(-(-M // block_r),)](
        part, exp, bound, bsum, babs, y2d, outpart, res,
        M, npn, N, y2d.stride(0), y2d.stride(1),
        eps * math.sqrt(K + N), eps * math.sqrt(N), *(tight or (0.0, 0.0)), slot_acc, slot_store,
        STORE=store, TIGHT=tight is not None, BLOCK_R=block_r, BLOCK_C=128 if INTERPRET else 256, num_warps=4,
    )
    return res


@dataclass
class AccFault:
    """One bit flip in the fp32 accumulator of one output element.

    row, col index the 2D output [M, N] (all leading dims flattened into M).
    kfrac in [0, 1] picks the K step after which the bit flips (1.0 = after the
    last step, just before the bias add and rounding).
    """
    row: int
    col: int
    bit: int
    kfrac: float = 1.0


_workspace = {}


def _get_workspace(device, n_f32: int, n_cnt: int):
    """Scratch for in-kernel finalize, shared by every layer on one stream of a device.

    Each kernel consumes its partial sums before it ends and leaves the counters
    at zero, and kernels on one stream run in order, so one buffer serves all
    layers. Kernels on two streams can overlap, so each stream has its own: with
    a shared buffer they compared each other's sums and left the counters above
    zero, which turned the check off without a word. It only grows.

    A layer in a CUDA graph capture gets a buffer of its own, from the graph's
    memory like its output. The graph keeps the address, so a shared buffer could
    not be replaced later, and a replay could overlap with layers that use it.
    """
    key = device
    if device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        if stream.cuda_stream:
            if torch.cuda.is_current_stream_capturing():
                return (torch.empty(n_f32, device=device, dtype=torch.float32),
                        torch.zeros(n_cnt, device=device, dtype=torch.int32))  # zeroed by every replay
            key = (device, stream.cuda_stream)
    ws = _workspace.get(key)
    if ws is None or ws[0].numel() < n_f32 or ws[1].numel() < n_cnt:
        old_f = ws[0].numel() if ws is not None else 0
        old_c = ws[1].numel() if ws is not None else 0
        ws = (torch.empty(max(n_f32, old_f), device=device, dtype=torch.float32),
              torch.zeros(max(n_cnt, old_c), device=device, dtype=torch.int32))
        _workspace[key] = ws
    return ws


# Compiled kernels by specialization key, for launching without Triton's per-call
# dispatch (see _launch_kernel). SDCWATCH_FAST_LAUNCH=0 turns this off.
_compiled = {}
FAST_LAUNCH = os.environ.get("SDCWATCH_FAST_LAUNCH", "1") != "0"


def _launch_kernel(grid: int, ptrs: tuple, scalars: tuple, ints: tuple, consts: tuple, cfg: KernelConfig) -> None:
    """Launch _abft_linear_kernel with its arguments in signature order.

    Triton's JITFunction call binds the arguments, works out their specialization
    and looks up the compiled kernel on every call. That is most of the host time
    of a launch (about 100 us of 240 on a 2.2 GHz Xeon), and the monitor pays it
    for every Linear layer. Here the first call for a specialization goes through
    Triton as usual, which returns the compiled kernel; later calls with the same
    key launch that kernel directly with CompiledKernel[grid](*args). The key
    holds everything Triton specializes on: each pointer's dtype and 16-byte
    alignment, and for each int whether it is 1, divisible by 16, and fits in 32
    bits (slot is never specialized), plus the constexprs and the config. The
    same compiled kernel runs either way, so the bits do not change.
    """
    args = ptrs + scalars + ints + consts
    if FAST_LAUNCH and not INTERPRET and not is_rocm():  # direct launch is only tried on NVIDIA
        # per int: 1, divisible by 16, or other, and whether it needs 64 bits
        key = (ptrs[0].device.index, consts, cfg.num_warps, cfg.num_stages,
               tuple([p.dtype for p in ptrs]), tuple([p.data_ptr() & 15 == 0 for p in ptrs]),
               scalars[1] < 2 ** 31,
               tuple([1 if v == 1 else (16 if v & 15 == 0 else 0) + (v >= 2 ** 31 or v < -2 ** 31) * 2
                      for v in ints]))
        kernel = _compiled.get(key)
        if kernel is not None:
            kernel[(grid, 1, 1)](*args)
            return
        kernel = _abft_linear_kernel[(grid,)](*args, num_warps=cfg.num_warps, num_stages=cfg.num_stages)
        if hasattr(kernel, "function") and hasattr(kernel, "__getitem__"):
            _compiled[key] = kernel
        return
    _abft_linear_kernel[(grid,)](*args, num_warps=cfg.num_warps, num_stages=cfg.num_stages)


def _launch(x, w, b, c, cabs, cfg: KernelConfig, check: bool, store_sum: bool,
            fault: Optional[AccFault], input_precision: str, round_tf32: bool,
            res: Optional[torch.Tensor] = None, slot: int = 0, bsum=None, babs=None,
            tight: Optional[Tuple[float, float]] = None):
    M, K = x.shape
    N = w.shape[0]
    emulate = INTERPRET and x.dtype == torch.bfloat16
    out_dtype = x.dtype
    if emulate:  # bf16 values are exact in fp32; the kernel rounds the output like a bf16 cast
        x, w = x.float(), w.float()
        b = b.float() if b is not None else None
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    # -(-a // b) is ceil(a / b); triton.cdiv costs about 10 us per call on the host
    npn = -(-N // cfg.block_n)
    npm = -(-M // cfg.block_m)
    f32 = dict(device=x.device, dtype=torch.float32)
    finalize_in_kernel = check and res is not None
    cnt = y  # dummy
    if finalize_in_kernel:
        ws, cnt = _get_workspace(x.device, 3 * M * npn, npm)
        part, exp, bound = ws[:M * npn], ws[M * npn:2 * M * npn], ws[2 * M * npn:3 * M * npn]
        if bsum is None:
            bsum = babs = torch.zeros(1, **f32)
    elif check:
        part = torch.empty((M, npn), **f32)
        exp = torch.empty((M, npn), **f32)
        bound = torch.empty((M, npn), **f32)
    else:
        part = exp = bound = y  # unused dummies
    if not finalize_in_kernel:
        res, bsum, babs = y, y, y  # unused dummies
    outpart = torch.empty((M, npn), **f32) if store_sum else y
    n_k = -(-K // cfg.block_k)
    if fault is not None:
        if not (0 <= fault.row < M and 0 <= fault.col < N and 0 <= fault.bit < 32):
            raise ValueError(f"fault {fault} out of range for output {M}x{N}")
        inj = (fault.row, fault.col, fault.bit, min(int(fault.kfrac * n_k), n_k - 1))
    else:
        inj = (0, 0, 0, 0)
    eps = 1.1920928955078125e-07  # fp32 machine epsilon
    _launch_kernel(
        npm * npn,
        (x, w, b if b is not None else w, y, c if c is not None else w, cabs if cabs is not None else w,
         part, outpart, exp, bound, cnt, res, bsum, babs),
        (eps * math.sqrt(K + N), slot, *(tight or (0.0, 0.0))),
        (M, N, K, x.stride(0), x.stride(1), w.stride(0), w.stride(1), y.stride(0), y.stride(1), *inj),
        (b is not None, check, store_sum, finalize_in_kernel, fault is not None, round_tf32, input_precision,
         emulate, tight is not None, cfg.block_m, cfg.block_n, cfg.block_k, cfg.group_m),
        cfg)
    if emulate:
        y = y.to(out_dtype)
    if finalize_in_kernel or not check:
        return y, None, None, None, (outpart if store_sum else None)
    return y, part, exp, bound, (outpart if store_sum else None)


def _pick_config(x, w, b, c, cabs, check, store_sum, input_precision, round_tf32,
                 tight=None) -> KernelConfig:
    if INTERPRET:
        return INTERPRET_CONFIG
    M, K = x.shape
    N = w.shape[0]
    key = (M, N, K, x.dtype, check, store_sum, input_precision, round_tf32, x.device.index) + (("tight",) if tight else ())
    cfg = _tuned.get(key)
    if cfg is not None:
        return cfg
    from triton.testing import do_bench
    if is_rocm():
        cands = ROCM_FP32_GPU_CONFIGS if x.dtype == torch.float32 else ROCM_GPU_CONFIGS
    else:
        cands = FP32_GPU_CONFIGS if x.dtype == torch.float32 else GPU_CONFIGS
    best, best_t, errors = None, float("inf"), []
    for cfg in cands:
        try:
            t = do_bench(lambda: _launch(x, w, b, c, cabs, cfg, check, store_sum, None,
                                         input_precision, round_tf32, tight=tight), warmup=5, rep=20)
        except Exception as e:  # config does not fit this GPU (shared memory, registers)
            errors.append((cfg, e))
            continue
        if t < best_t:
            best, best_t = cfg, t
    if best is None:
        # every config failed: most likely a real compile error, so show it
        cfg, e = errors[-1]
        raise RuntimeError(f"no Triton config could run on this GPU for {key}; last error with {cfg}: "
                           f"{type(e).__name__}: {e}") from e
    _tuned[key] = best
    return best


def abft_linear(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None,
                c: Optional[torch.Tensor] = None, cabs: Optional[torch.Tensor] = None,
                check: bool = True, store_sum: bool = False, fault: Optional[AccFault] = None,
                tf32: bool = False, config: Optional[KernelConfig] = None,
                res: Optional[torch.Tensor] = None, slot: int = 0,
                bsum: Optional[torch.Tensor] = None, babs: Optional[torch.Tensor] = None,
                tight: Optional[Tuple[float, float]] = None):
    """y = x @ w.T + b for 2D x [M, K] and w [N, K], plus checksum data.

    c, cabs: fp32 column sums of w and |w| (length K), required when check=True.
    tf32: for fp32 inputs, multiply in TF32 on tensor cores (inputs rounded in
    the kernel so the checksum stays exact). Otherwise fp32 uses IEEE math.

    res (fp32 vector on the device), slot, bsum, babs (1-element fp32 tensors:
    sum and sum of |.| of the bias): with check=True, the kernel itself compares
    the checksums and does res[slot] = max(res[slot], worst row ratio), same math
    as acc_ratio. One launch, no partial sums returned.

    tight: the pair from tight_coefficients(x.dtype, K), to use the tight limit. cabs is
    then the vector from tight_norms(w), and a ratio of 1 is the limit itself.

    Returns (y, part, exp, bound, outpart). Without res:
      part    [M, n_col_tiles] fp32 row sums of the accumulator (incl. bias)
      exp     [M, n_col_tiles] fp32 partial x . c (bias not included); sum over dim 1
      bound   [M, n_col_tiles] fp32 partial |x| . cabs, for the tolerance
              (with tight: the norm of x * cabs over the tile's share of K)
      outpart [M, n_col_tiles] fp32 row sums of the rounded output (store_sum)
    With res, part/exp/bound are None.
    """
    if x.dim() != 2 or w.dim() != 2 or x.shape[1] != w.shape[1]:
        raise ValueError(f"bad shapes x {tuple(x.shape)} w {tuple(w.shape)}")
    if check and (c is None or cabs is None):
        raise ValueError("check=True needs c and cabs")
    if x.dtype != w.dtype:
        raise TypeError(f"x {x.dtype} and w {w.dtype} must match")
    is32 = x.dtype == torch.float32
    rocm = is_rocm()
    round_tf32 = bool(tf32 and is32 and not rocm)
    # fp32: IEEE FMA math, or TF32 tensor cores on pre-rounded inputs. bf16/fp16:
    # Triton's default (the setting only affects fp32 operands). ROCm: always
    # IEEE, because most AMD GPUs have no TF32 and Triton refuses "tf32" there.
    input_precision = "ieee" if (rocm or (is32 and not round_tf32)) else "tf32"
    if config is None:
        config = _pick_config(x, w, b, c, cabs, check, store_sum, input_precision, round_tf32, tight)
    return _launch(x, w, b, c, cabs, config, check, store_sum, fault, input_precision, round_tf32,
                   res, slot, bsum, babs, tight)


def round_tf32_torch(t: torch.Tensor) -> torch.Tensor:
    """Same TF32 rounding as the kernel, in PyTorch (for checksums and tests)."""
    bits = t.float().contiguous().view(torch.int32)
    return ((bits + 0x1000) & -8192).view(torch.float32)


@torch.no_grad()
def column_sums(w: torch.Tensor, tf32: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """fp32 column sums of w and |w| (sum over output features), as the kernel needs."""
    tf32 = tf32 and not is_rocm()  # abft_linear never uses TF32 on ROCm either
    if w.device.type != "cpu" and not (tf32 and w.dtype == torch.float32):
        # Sum in fp32 without fp32 and |w| copies of w: about 4x faster, which
        # matters because the monitor redoes this for every weight after each
        # optimizer step, and for every activation in the checked backward pass.
        # For a contiguous w the result is bit-identical to summing w.float().
        return (w.sum(0, dtype=torch.float32).contiguous(),
                torch.linalg.vector_norm(w, 1, dim=0, dtype=torch.float32).contiguous())
    wf = round_tf32_torch(w) if (tf32 and w.dtype == torch.float32) else w.float()
    wd = wf.double() if wf.device.type == "cpu" else wf
    return wd.sum(0).float().contiguous(), wd.abs().sum(0).float().contiguous()


@torch.no_grad()
def tight_sums(w: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(norms, flag): sqrt(c2 + 0.1 c^2) for each input, summed in fp32, and whether that is good enough.

    c holds the fp32 column sums of w. flag is a 0-d bool tensor on the device, so many layers can be
    read with one sync. In bf16 it is True if squares may have overflowed or vanished: then use
    tight_norms(w). In fp16 that cannot happen, and it is True if the weights are too small for the
    tight limit (see TIGHT_MIN_RMS).
    """
    if w.device.type == "cpu":
        n2 = torch.linalg.vector_norm(w, 2, dim=0, dtype=torch.float64).float()
    else:
        n2 = torch.linalg.vector_norm(w, 2, dim=0, dtype=torch.float32)
    norms = torch.hypot(n2, c * math.sqrt(TIGHT_SHARE)).contiguous()
    if w.dtype == torch.float16:
        return norms, n2.square().mean() < w.shape[0] * TIGHT_MIN_RMS ** 2
    return norms, _unsafe(n2, norms).any()


def _unsafe(n2: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """Inputs whose sum of squares may have overflowed fp32, or lost terms below its smallest normal number."""
    return ~torch.isfinite(norms) | (n2 < 1e-15)


@torch.no_grad()
def tight_norms(w: torch.Tensor) -> torch.Tensor:
    """sqrt(c2 + 0.1 c^2) for each input, in fp32: what the kernel needs for the tight limit.

    Summed in fp32, which is much faster on a GPU and differs by about 2e-7. The inputs where squares of very large or very
    small weights could overflow or vanish are summed again in float64.
    """
    c = column_sums(w)[0]
    norms, flag = tight_sums(w, c)
    if w.dtype == torch.float16 or not flag:
        return norms
    n2 = torch.linalg.vector_norm(w, 2, dim=0, dtype=torch.float32)
    i = _unsafe(n2, norms).nonzero()[:, 0]
    part = w[:, i]
    exact = torch.linalg.vector_norm(part, 2, dim=0, dtype=torch.float64) ** 2
    norms[i] = (exact + TIGHT_SHARE * part.sum(0, dtype=torch.float64) ** 2).sqrt().float()
    return norms


def acc_ratio(part, exp, bound, bsum: float, babs: float, K: int, N: int,
              tight: Optional[Tuple[float, float]] = None) -> torch.Tensor:
    """Per-row |accumulator row sum - expected| in units of the fp32 noise scale, or of the tight limit."""
    got = part.sum(1)
    if tight is not None:
        e = exp.sum(1)
        norm = bound.double().norm(dim=1)
        scale = tight[0] * e.abs() + tight[1] * norm + torch.finfo(torch.float32).eps * math.sqrt(K + N) * babs + 1e-30
        r = ((got - (e + bsum)).abs() / scale).float()
        return torch.where(torch.isfinite(got) & torch.isfinite(e) & torch.isfinite(r), r, torch.full_like(r, float("inf")))
    if exp.dim() == 2:  # per-column-tile partials
        exp, bound = exp.sum(1), bound.sum(1)
    diff = (got - (exp + bsum)).abs()
    scale = torch.finfo(torch.float32).eps * math.sqrt(K + N) * (bound + babs) + 1e-30
    r = diff / scale
    return torch.where(torch.isfinite(got) & torch.isfinite(exp), r, torch.full_like(r, float("inf")))


def store_ratio(y2d: torch.Tensor, outpart: torch.Tensor) -> torch.Tensor:
    """Per-row |row sum of y as stored now - row sum the kernel wrote| in fp32 noise units."""
    yf = y2d.float()
    mem = yf.sum(1)
    ref = outpart.sum(1)
    scale = torch.finfo(torch.float32).eps * math.sqrt(y2d.shape[1]) * yf.abs().sum(1) + 1e-30
    r = (mem - ref).abs() / scale
    return torch.where(torch.isfinite(mem), r, torch.full_like(r, float("inf")))
