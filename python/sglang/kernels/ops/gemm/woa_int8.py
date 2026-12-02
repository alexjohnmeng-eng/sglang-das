"""Opt-in gfx936 grouped wo_a INT8 GEMM and BF16 epilogue.

Preserves the existing per-token quantizer and (float(acc)*xs)*ws ordering.
Uses at most M_TILE quantized rows and writes directly into the final output.
Only measured CP8 prefill shapes are eligible; callers retain the fallback.
"""
import os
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


_W4A8_WOA_ROPE_FN = None
_W4A8_WOA_ROPE_TRIED = False


def _get_woa_rope_quant_fn():
    global _W4A8_WOA_ROPE_FN, _W4A8_WOA_ROPE_TRIED
    if not _W4A8_WOA_ROPE_TRIED:
        _W4A8_WOA_ROPE_TRIED = True
        try:
            from megamoe.dcu_megamoe_opt import w4a8_ext
            _W4A8_WOA_ROPE_FN = getattr(w4a8_ext, "woa_rope_quant_int8_d4096", None)
        except Exception:
            _W4A8_WOA_ROPE_FN = None
    return _W4A8_WOA_ROPE_FN


def can_use_woa_rope_int8(
    o, weight, weight_scale, freqs_cis, positions, groups, rank, rope_dim, output_dtype=None
):
    if (
        os.environ.get("SGLANG_DSV41_WOA_INT8_FUSED", "0") != "1"
        or os.environ.get("SGLANG_DSV41_WOA_ROPE_INT8_FUSED", "1") != "1"
        or os.environ.get("SGLANG_DSV41_INT8_M_TILE", "0") != "2048"
        or _get_woa_rope_quant_fn() is None
    ):
        return False
    return (
        o.is_cuda and o.ndim == 3 and o.dtype is torch.bfloat16
        and 256 <= o.shape[0] <= 4096 and o.shape[1:] == (128, 256)
        and groups == 8 and rank == 1024 and rope_dim == 64
        and o.is_contiguous() and o.data_ptr() % 16 == 0
        and output_dtype in (None, torch.bfloat16)
        and freqs_cis is not None and freqs_cis.is_cuda
        and freqs_cis.dtype is torch.complex64 and freqs_cis.ndim == 2
        and freqs_cis.shape[1] == 32 and freqs_cis.is_contiguous()
        and positions is not None and positions.is_cuda
        and positions.ndim == 1 and positions.shape[0] == o.shape[0]
        and positions.dtype in (torch.int32, torch.int64) and positions.is_contiguous()
        and weight.device == o.device and weight.dtype is torch.int8
        and weight.shape == (8192, 4096) and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and weight_scale.device == o.device and weight_scale.dtype is torch.float32
        and weight_scale.shape == (8192, 1) and weight_scale.is_contiguous()
        and not any(t.requires_grad for t in (o, weight, weight_scale))
        and not torch.cuda.is_current_stream_capturing()
        and _gfx936(o.device)
    )


def woa_rope_int8(o, weight, weight_scale, freqs_cis, positions):
    rope_quant_fn = _get_woa_rope_quant_fn()
    if rope_quant_fn is None:
        raise RuntimeError("w4a8_ext.woa_rope_quant_int8_d4096 is unavailable")
    with torch.cuda.device(o.device):
        x = o.view(o.shape[0], 8, 4096)
        freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
        m, g, k = x.shape
        n, pitch = 1024, 4160
        output = torch.empty((m, g, n), device=x.device, dtype=x.dtype)
        for start in range(0, m, 2048):
            rows = min(2048, m - start)
            q = torch.empty((rows, g, pitch), device=x.device, dtype=torch.int8)
            xs = torch.empty((rows, g, 1), device=x.device, dtype=torch.float32)
            rope_quant_fn(
                x[start:start + rows],
                freqs_real,
                positions[start:start + rows],
                q,
                xs,
            )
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
