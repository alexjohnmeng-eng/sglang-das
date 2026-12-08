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
    if is_woa_marlin_packed(weight):
        raise RuntimeError("wo_a weight was packed in-place for Marlin ASM; Triton fallback is invalid")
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
        and ((1 if os.environ.get('SGLANG_DSV41_WOA_MARLIN_ASM', '0') == '1' else 256) <= o.shape[0] <= 4096) and o.shape[1:] == (64, 512)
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



_WOA_MARLIN_M_INDICES = {}
_W4A8_WOA_GM_FNS = None


def _get_woa_gm_fns():
    global _W4A8_WOA_GM_FNS
    if _W4A8_WOA_GM_FNS is None:
        try:
            from megamoe.dcu_megamoe_opt import w4a8_ext
            fn_q = getattr(w4a8_ext, "woa_rope_quant_int8_d4096_gm", None)
            fn_t = getattr(w4a8_ext, "transpose_gm_to_mg_d1024", None)
            fn_tq = getattr(w4a8_ext, "transpose_gm_to_mg_quant_int8_d8192", None)
            _W4A8_WOA_GM_FNS = (fn_q, fn_t, fn_tq) if (fn_q is not None and fn_t is not None) else (None, None, None)
        except Exception:
            _W4A8_WOA_GM_FNS = (None, None, None)
    return _W4A8_WOA_GM_FNS


def _woa_weight_version(weight):
    try:
        return weight._version
    except RuntimeError:
        return -1


def is_woa_marlin_packed(weight):
    return bool(
        getattr(weight, "_woa_marlin_packed", False)
        and getattr(weight, "_woa_marlin_version", None) == _woa_weight_version(weight)
    )


def _get_woa_marlin_weight(weight):
    ver = _woa_weight_version(weight)
    if (
        not getattr(weight, "_woa_marlin_packed", False)
        or getattr(weight, "_woa_marlin_version", None) != ver
    ):
        with torch.no_grad():
            packed = (
                weight.view(8, 64, 16, 256, 16)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
                .view(8192, 4096)
            )
            weight.copy_(packed)
            del packed
            weight._woa_marlin_packed = True
            weight._woa_marlin_version = _woa_weight_version(weight)
    return weight.view(8, 64, 65536)


def _get_woa_m_indices(device, m_pad):
    key = (device.index, m_pad)
    t = _WOA_MARLIN_M_INDICES.get(key)
    if t is None:
        t = torch.arange(8, dtype=torch.int32, device=device).repeat_interleave(m_pad)
        _WOA_MARLIN_M_INDICES[key] = t
    return t


def woa_marlin_asm(x, weight, weight_scale, *, prequant_out: bool = False, output_dtype=None):
    """In-place Marlin-packed grouped W8A8 ASM for wo_a [M, 8, 4096] -> [M, 8, 1024]."""
    from lightop import gemmopt
    from sglang.kernels.ops.quantization import int8_kernel as quant
    out_dt = output_dtype or x.dtype
    with torch.cuda.device(x.device):
        m = x.shape[0]
        if m == 0:
            if prequant_out:
                from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
                return Int8PerTokenInput(
                    x=torch.empty((0, 8192), device=x.device, dtype=out_dt),
                    q=torch.empty((0, 8192), device=x.device, dtype=torch.int8),
                    scale=torch.empty((0, 1), device=x.device, dtype=torch.float32),
                )
            return torch.empty((0, 8, 1024), device=x.device, dtype=out_dt)
        if m > 4096:
            if prequant_out:
                from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
                q_out = torch.empty((m, 8192), device=x.device, dtype=torch.int8)
                s_out = torch.empty((m, 1), device=x.device, dtype=torch.float32)
                for start in range(0, m, 4096):
                    end = min(start + 4096, m)
                    part = woa_marlin_asm(
                        x[start:end], weight, weight_scale,
                        prequant_out=True, output_dtype=out_dt,
                    )
                    q_out[start:end].copy_(part.q)
                    s_out[start:end].copy_(part.scale)
                    del part
                return Int8PerTokenInput(
                    x=torch.zeros((1,), device=x.device, dtype=out_dt).expand(m, 8192),
                    q=q_out,
                    scale=s_out,
                )
            out_mg = torch.empty((m, 8, 1024), device=x.device, dtype=out_dt)
            for start in range(0, m, 4096):
                end = min(start + 4096, m)
                out_mg[start:end].copy_(
                    woa_marlin_asm(
                        x[start:end], weight, weight_scale,
                        prequant_out=False, output_dtype=out_dt,
                    )
                )
            return out_mg
        m_pad = ((m + 255) // 256) * 256
        x_bf16 = x if x.dtype is torch.bfloat16 else x.to(torch.bfloat16)
        x_gm = x_bf16.transpose(0, 1).contiguous()
        if m_pad > m:
            q_gm = torch.zeros((8, m_pad, 4096), device=x.device, dtype=torch.int8)
            xs_gm = torch.zeros((8, m_pad), device=x.device, dtype=torch.float32)
            q_view = q_gm[:, :m, :]
            xs_view = xs_gm[:, :m]
            # Quantize contiguous [8, m, 4096] into strided q_gm[:, :m, :]
            q_tmp = torch.empty((8, m, 4096), device=x.device, dtype=torch.int8)
            xs_tmp = torch.empty((8, m), device=x.device, dtype=torch.float32)
            quant._per_token_quant_int8[(8 * m,)](
                x_gm, q_tmp, xs_tmp, None, stride_x=4096, stride_xq=4096,
                N=4096, CAL_SUM=False, BLOCK=4096, IS_HIP=quant._is_hip,
                num_warps=8, num_stages=1)
            q_view.copy_(q_tmp)
            xs_view.copy_(xs_tmp)
        else:
            q_gm = torch.empty((8, m_pad, 4096), device=x.device, dtype=torch.int8)
            xs_gm = torch.empty((8, m_pad), device=x.device, dtype=torch.float32)
            quant._per_token_quant_int8[(8 * m,)](
                x_gm, q_gm, xs_gm, None, stride_x=4096, stride_xq=4096,
                N=4096, CAL_SUM=False, BLOCK=4096, IS_HIP=quant._is_hip,
                num_warps=8, num_stages=1)
        w_m = _get_woa_marlin_weight(weight)
        sw = weight_scale.view(8, 1024)
        out_gm = torch.empty((8, m_pad, 1024), device=x.device, dtype=torch.bfloat16)
        m_ind = _get_woa_m_indices(x.device, m_pad)
        gemmopt.m_grouped_w8a8_gemm_nt_contig_asm(
            (q_gm.view(8 * m_pad, 4096), xs_gm.view(8 * m_pad)),
            (w_m, sw),
            out_gm.view(8 * m_pad, 1024),
            m_ind,
            {"MODE": 1000},
        )
        _, fn_t, fn_tq = _get_woa_gm_fns()
        if prequant_out:
            from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
            q_out = torch.empty((m, 8192), device=x.device, dtype=torch.int8)
            s_out = torch.empty((m, 1), device=x.device, dtype=torch.float32)
            if fn_tq is not None:
                fn_tq(out_gm, q_out, s_out)
            else:
                out_mg_flat = out_gm[:, :m, :].transpose(0, 1).contiguous().view(m, 8192)
                quant._per_token_quant_int8[(m,)](
                    out_mg_flat, q_out, s_out, None, stride_x=8192, stride_xq=8192,
                    N=8192, CAL_SUM=False, BLOCK=8192, IS_HIP=quant._is_hip,
                    num_warps=8, num_stages=1)
            return Int8PerTokenInput(
                x=torch.zeros((1,), device=x.device, dtype=out_dt).expand(m, 8192),
                q=q_out,
                scale=s_out,
            )
        out_mg = torch.empty((m, 8, 1024), device=x.device, dtype=torch.bfloat16)
        if fn_t is not None:
            fn_t(out_gm, out_mg)
        else:
            out_mg.copy_(out_gm[:, :m, :].transpose(0, 1))
        return out_mg if out_dt is torch.bfloat16 else out_mg.to(out_dt)

def can_use_woa_marlin_prequant(
    m, dtype, weight, weight_scale, freqs_cis, positions, groups, rank, rope_dim, output_dtype=None
):
    if (
        os.environ.get("SGLANG_DSV41_WOA_INT8_FUSED", "0") != "1"
        or os.environ.get("SGLANG_DSV41_WOA_ROPE_INT8_FUSED", "1") != "1"
        or os.environ.get("SGLANG_DSV41_WOA_MARLIN_ASM", "0") != "1"
        or os.environ.get("SGLANG_DSV41_INT8_M_TILE", "0") != "2048"
    ):
        return False
    _, fn_t, _ = _get_woa_gm_fns()
    if fn_t is None:
        return False
    return (
        dtype is torch.bfloat16
        and 1 <= m <= 4096
        and groups == 8 and rank == 1024 and rope_dim == 64
        and output_dtype in (None, torch.bfloat16)
        and freqs_cis is not None and freqs_cis.is_cuda
        and freqs_cis.dtype is torch.complex64 and freqs_cis.ndim == 2
        and freqs_cis.shape[1] == 32 and freqs_cis.is_contiguous()
        and positions is not None and positions.is_cuda
        and positions.ndim == 1 and positions.shape[0] == m
        and positions.dtype in (torch.int32, torch.int64) and positions.is_contiguous()
        and weight.is_cuda and weight.dtype is torch.int8
        and weight.shape == (8192, 4096) and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and weight_scale.device == weight.device and weight_scale.dtype is torch.float32
        and weight_scale.shape == (8192, 1) and weight_scale.is_contiguous()
        and not any(t.requires_grad for t in (weight, weight_scale))
        and not torch.cuda.is_current_stream_capturing()
        and _gfx936(weight.device)
    )


def woa_marlin_asm_prequant(
    q_gm, xs_gm, m, dtype, weight, weight_scale, *, prequant_out: bool = False
):
    """Run Marlin-packed grouped W8A8 ASM directly on pre-quantized [8, m_pad, 4096] inputs."""
    from lightop import gemmopt
    _, fn_t, fn_tq = _get_woa_gm_fns()
    if fn_t is None:
        raise RuntimeError("w4a8_ext.transpose_gm_to_mg_d1024 is unavailable")
    with torch.cuda.device(q_gm.device):
        if m == 0:
            if prequant_out:
                from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
                return Int8PerTokenInput(
                    x=torch.empty((0, 8192), device=q_gm.device, dtype=dtype),
                    q=torch.empty((0, 8192), device=q_gm.device, dtype=torch.int8),
                    scale=torch.empty((0, 1), device=q_gm.device, dtype=torch.float32),
                )
            return torch.empty((0, 8, 1024), device=q_gm.device, dtype=dtype)
        m_pad = q_gm.shape[1]
        w_m = _get_woa_marlin_weight(weight)
        sw = weight_scale.view(8, 1024)
        out_gm = torch.empty((8, m_pad, 1024), device=q_gm.device, dtype=dtype)
        m_ind = _get_woa_m_indices(q_gm.device, m_pad)
        gemmopt.m_grouped_w8a8_gemm_nt_contig_asm(
            (q_gm.view(8 * m_pad, 4096), xs_gm.view(8 * m_pad)),
            (w_m, sw),
            out_gm.view(8 * m_pad, 1024),
            m_ind,
            {"MODE": 1000},
        )
        if prequant_out:
            from sglang.kernels.ops.quantization import int8_kernel as quant
            from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
            q_out = torch.empty((m, 8192), device=q_gm.device, dtype=torch.int8)
            s_out = torch.empty((m, 1), device=q_gm.device, dtype=torch.float32)
            if fn_tq is not None:
                fn_tq(out_gm, q_out, s_out)
            else:
                out_mg_flat = out_gm[:, :m, :].transpose(0, 1).contiguous().view(m, 8192)
                quant._per_token_quant_int8[(m,)](
                    out_mg_flat, q_out, s_out, None, stride_x=8192, stride_xq=8192,
                    N=8192, CAL_SUM=False, BLOCK=8192, IS_HIP=quant._is_hip,
                    num_warps=8, num_stages=1)
            return Int8PerTokenInput(
                x=torch.zeros((1,), device=q_gm.device, dtype=dtype).expand(m, 8192),
                q=q_out,
                scale=s_out,
            )
        out_mg = torch.empty((m, 8, 1024), device=q_gm.device, dtype=dtype)
        fn_t(out_gm, out_mg)
        return out_mg


def woa_rope_int8(o, weight, weight_scale, freqs_cis, positions, *, prequant_out: bool = False):
    if os.environ.get("SGLANG_DSV41_WOA_MARLIN_ASM", "0") == "1":
        fn_q, fn_t, fn_tq = _get_woa_gm_fns()
        if fn_q is not None and fn_t is not None:
            from lightop import gemmopt
            with torch.cuda.device(o.device):
                x = o.view(o.shape[0], 8, 4096)
                m = x.shape[0]
                if m == 0:
                    if prequant_out:
                        from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
                        return Int8PerTokenInput(
                            x=torch.empty((0, 8192), device=o.device, dtype=o.dtype),
                            q=torch.empty((0, 8192), device=o.device, dtype=torch.int8),
                            scale=torch.empty((0, 1), device=o.device, dtype=torch.float32),
                        )
                    return torch.empty((0, 8, 1024), device=o.device, dtype=o.dtype)
                m_pad = ((m + 255) // 256) * 256
                freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
                q_gm = torch.empty((8, m_pad, 4096), device=o.device, dtype=torch.int8)
                xs_gm = torch.empty((8, m_pad), device=o.device, dtype=torch.float32)
                fn_q(x, freqs_real, positions, q_gm, xs_gm)
                w_m = _get_woa_marlin_weight(weight)
                sw = weight_scale.view(8, 1024)
                out_gm = torch.empty((8, m_pad, 1024), device=o.device, dtype=o.dtype)
                m_ind = _get_woa_m_indices(o.device, m_pad)
                gemmopt.m_grouped_w8a8_gemm_nt_contig_asm(
                    (q_gm.view(8 * m_pad, 4096), xs_gm.view(8 * m_pad)),
                    (w_m, sw),
                    out_gm.view(8 * m_pad, 1024),
                    m_ind,
                    {"MODE": 1000},
                )
                if prequant_out:
                    from sglang.kernels.ops.quantization import int8_kernel as quant
                    from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput
                    q_out = torch.empty((m, 8192), device=o.device, dtype=torch.int8)
                    s_out = torch.empty((m, 1), device=o.device, dtype=torch.float32)
                    if fn_tq is not None:
                        fn_tq(out_gm, q_out, s_out)
                    else:
                        out_mg_flat = out_gm[:, :m, :].transpose(0, 1).contiguous().view(m, 8192)
                        quant._per_token_quant_int8[(m,)](
                            out_mg_flat, q_out, s_out, None, stride_x=8192, stride_xq=8192,
                            N=8192, CAL_SUM=False, BLOCK=8192, IS_HIP=quant._is_hip,
                            num_warps=8, num_stages=1)
                    return Int8PerTokenInput(
                        x=torch.zeros((1,), device=o.device, dtype=o.dtype).expand(m, 8192),
                        q=q_out,
                        scale=s_out,
                    )
                out_mg = torch.empty((m, 8, 1024), device=o.device, dtype=o.dtype)
                fn_t(out_gm, out_mg)
                return out_mg
    if is_woa_marlin_packed(weight):
        raise RuntimeError("wo_a weight was packed in-place for Marlin ASM; Triton fallback is invalid")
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
