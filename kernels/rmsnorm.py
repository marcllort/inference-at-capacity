"""One program per token row, FP32 reductions and a single FP16 output cast."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms(x, w, y, cols: tl.constexpr, block: tl.constexpr, epsilon: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, block)
    valid = column < cols
    at = row * cols + column
    a = tl.load(x + at, valid, other=0.0).to(tl.float32)
    b = tl.load(w + column, valid, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, axis=0) / cols + epsilon)
    tl.store(y + at, (a * inv) * b, valid)


def fused(x, weight, eps):
    if (
        x.ndim != 2
        or not (1 <= x.shape[0] <= 65536 and 1 <= x.shape[1] <= 8192)
        or weight.shape != (x.shape[1],)
        or not x.is_cuda
        or weight.device != x.device
        or x.dtype != torch.float16
        or weight.dtype != x.dtype
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or eps <= 0
    ):
        raise ValueError("expected contiguous CUDA FP16 matrices and positive epsilon")
    y = torch.empty_like(x)
    n = x.shape[1]
    _rms[(x.shape[0],)](x, weight, y, n, triton.next_power_of_2(n), eps, num_warps=4)
    return y


def eager(x, weight, eps):
    a = x.float()
    return (
        a * torch.rsqrt((a * a).mean(dim=1, keepdim=True) + eps) * weight.float()
    ).half()


def native(x, weight, eps):
    return torch.nn.functional.rms_norm(x, (x.shape[1],), weight, eps)
