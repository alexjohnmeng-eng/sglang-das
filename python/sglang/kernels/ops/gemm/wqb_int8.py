"""Experimental gfx936 WQB INT8 GEMM with fused channel scales and BF16 store.

Keep the caller's existing LightOp activation quantization. The epilogue uses
float32(int32_dot) * (activation_scale * weight_scale), then one BF16 round.
Only measured CP8 prefill shapes are eligible; all other shapes retain LightOp.
"""
from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=16)
def _gfx936(device):
    props = torch.cuda.get_device_properties(device)
    return (getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"
            and props.multi_processor_count == 80)


def can_use_wqb_int8(a, b, scale_a, scale_b, out_dtype, bias=None):
    return (
        bias is None and out_dtype is torch.bfloat16
        and a.is_cuda and a.ndim == 2 and a.dtype is torch.int8
        and 256 <= a.shape[0] <= 4096 and a.shape[1] == 1280
        and a.is_contiguous() and a.data_ptr() % 16 == 0
        and b.ndim == 2 and b.shape == (1280, 32768)
        and b.dtype is torch.int8 and b.device == a.device
        and b.stride() == (1, 1280) and b.data_ptr() % 16 == 0
        and scale_a.device == a.device and scale_b.device == a.device
        and scale_a.dtype is torch.float32 and scale_b.dtype is torch.float32
        and scale_a.numel() == a.shape[0] and scale_b.numel() == 32768
        and scale_a.is_contiguous() and scale_b.is_contiguous()
        and not any(t.requires_grad for t in (a, b, scale_a, scale_b))
        and _gfx936(a.device)
    )


@triton.jit
def _scaled_wqb(Q, W, SA, SB, Y, M,
                N: tl.constexpr = 32768, K: tl.constexpr = 1280,
                BM: tl.constexpr = 128, BN: tl.constexpr = 128,
                BK: tl.constexpr = 128, GROUP: tl.constexpr = 8):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = N // BN
    per_group = GROUP * num_n
    group_id = pid // per_group
    first_m = group_id * GROUP
    group_m = tl.minimum(num_m - first_m, GROUP)
    pm = first_m + pid % per_group % group_m
    pn = pid % per_group // group_m
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rm_safe = tl.where(rm < M, rm, 0)
    q_ptrs = Q + rm_safe[:, None] * K + rk[None, :]
    w_ptrs = W + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), tl.int32)
    for _ in range(K // BK):
        a = tl.load(q_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        q_ptrs += BK
        w_ptrs += BK
    sa = tl.load(SA + rm_safe)
    sb = tl.load(SB + rn)
    out = acc.to(tl.float32) * (sa[:, None] * sb[None, :])
    tl.store(Y + rm[:, None] * N + rn[None, :], out.to(tl.bfloat16),
             mask=(rm[:, None] < M))


def wqb_int8(a, b, scale_a, scale_b):
    """Return BF16 [M,32768], preserving the original INT8 operands and scales."""
    if not can_use_wqb_int8(a, b, scale_a, scale_b, torch.bfloat16):
        raise ValueError("unsupported experimental WQB tensors")
    with torch.cuda.device(a.device):
        if torch.cuda.is_current_stream_capturing():
            raise NotImplementedError("WQB experiment requires eager prefill")
        out = torch.empty((a.shape[0], 32768), device=a.device, dtype=torch.bfloat16)
        m = a.shape[0]
        if m >= 1536:
            _scaled_wqb[(triton.cdiv(m, 128) * 128,)](
                a, b, scale_a, scale_b, out, m,
                BN=256, num_warps=4, num_stages=1,
                matrix_instr_nonkdim=16, kpack=2, enable_fp_fusion=False,
            )
        else:
            _scaled_wqb[(triton.cdiv(m, 128) * 256,)](
                a, b, scale_a, scale_b, out, m,
                num_warps=4, num_stages=2,
                matrix_instr_nonkdim=16, kpack=2, enable_fp_fusion=False,
            )
    return out
