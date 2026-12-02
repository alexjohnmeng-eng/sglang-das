"""Opt-in gfx936 grouped wo_a INT8 GEMM and BF16 epilogue.

Preserves the existing per-token quantizer and (float(acc)*xs)*ws ordering.
Uses at most M_TILE quantized rows and writes directly into the final output.
Only measured CP8 prefill shapes are eligible; callers retain the fallback.
"""
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _woa(Q, W, XS, WS, Y, M, PITCH: tl.constexpr,
         G: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    group = tl.program_id(1)
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = pid // (8 * nn) * 8
    gm = tl.minimum(nm - first, 8)
    pm = first + pid % (8 * nn) % gm
    pn = pid % (8 * nn) // gm
    rm, rn, rk = pm * BM + tl.arange(0, BM), pn * BN + tl.arange(0, BN), tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.int32)
    for kk in range(tl.cdiv(K, BK)):
        ki = kk * BK + rk
        a = tl.load(Q + (rm[:, None] * G + group) * PITCH + ki[None, :],
                    (rm[:, None] < M) & (ki[None, :] < K), 0)
        b = tl.load(W + (group * N + rn[None, :]) * K + ki[:, None],
                    (rn[None, :] < N) & (ki[:, None] < K), 0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    xs = tl.load(XS + rm * G + group, rm < M, 0)
    ws = tl.load(WS + group * N + rn, rn < N, 0)
    out = (acc.to(tl.float32) * xs[:, None]) * ws[None, :]
    tl.store(Y + (rm[:, None] * G + group) * N + rn[None, :],
             out.to(Y.dtype.element_ty), (rm[:, None] < M) & (rn[None, :] < N))


@lru_cache(maxsize=16)
def _gfx936(device):
    props = torch.cuda.get_device_properties(device)
    return (getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"
            and props.multi_processor_count == 80)


def can_use_woa_int8(x, weight, weight_scale, groups, rank, output_dtype=None):
    return (
        x.is_cuda and x.ndim == 3 and x.dtype is torch.bfloat16
        and 256 <= x.shape[0] <= 4096 and x.shape[1:] == (8, 4096)
        and groups == 8 and rank == 1024 and x.is_contiguous()
        and output_dtype in (None, torch.bfloat16) and x.data_ptr() % 16 == 0
        and weight.device == x.device and weight.dtype is torch.int8
        and weight.shape == (8192, 4096) and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and weight_scale.device == x.device and weight_scale.dtype is torch.float32
        and weight_scale.shape == (8192, 1) and weight_scale.is_contiguous()
        and not any(t.requires_grad for t in (x, weight, weight_scale))
        and _gfx936(x.device)
    )


def woa_int8(x, weight, weight_scale):
    """Keep the service quantizer, M_TILE2048 budget and BF16 rounding."""
    if not can_use_woa_int8(x, weight, weight_scale, 8, 1024):
        raise ValueError("unsupported experimental wo_a tensors")
    from sglang.kernels.ops.quantization import int8_kernel as quant
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            raise NotImplementedError("wo_a experiment requires eager prefill")
        m, g, k = x.shape
        n, pitch = 1024, 4160
        output = torch.empty((m, g, n), device=x.device, dtype=x.dtype)
        for start in range(0, m, 2048):
            rows = min(2048, m - start)
            q = torch.empty((rows, g, pitch), device=x.device, dtype=torch.int8)
            xs = torch.empty((rows, g, 1), device=x.device, dtype=torch.float32)
            quant._per_token_quant_int8[(rows * g,)](
                x[start:start + rows], q, xs, None, stride_x=k, stride_xq=pitch,
                N=k, CAL_SUM=False, BLOCK=4096, IS_HIP=quant._is_hip,
                num_warps=8, num_stages=1)
            if rows > 256:
                _woa[(triton.cdiv(rows, 128) * 4, g)](
                    q, weight, xs, weight_scale, output[start:start + rows],
                    rows, pitch, g, n, k, 128, 256, 128,
                    num_warps=8, num_stages=1, enable_fp_fusion=False)
            else:
                _woa[(triton.cdiv(rows, 128) * 8, g)](
                    q, weight, xs, weight_scale, output[start:start + rows],
                    rows, pitch, g, n, k, 128, 128, 128,
                    num_warps=4, num_stages=2, enable_fp_fusion=False)
            del q, xs
        return output
