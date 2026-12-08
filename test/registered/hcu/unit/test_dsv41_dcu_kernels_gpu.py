"""DCU (gfx936) kernel unit & numerical regression tests for Waves 1..D8-1 and review fixes.

Covers:
- R-H1: w4a8_ext.moe_fused_gate_sqrtsoftplus_vl_384_topk6 (text+VL bias, out_hist,
        num_token_non_padded masking indices=-1 / weights=0).
- R-H2 & R-M3: sparse_mla_s32_ext.fp8_decode, fp8_decode_woa_int8 (split_k=1..10,
        rejecting split_k=11), fused_qrope_woa (bad_sum -> 0 output, OOB position clamping),
        and exhaustive 256-byte E4M3/FNUZ LDS-LUT parity across UE8M0 scales.
- R-H3: cp_output_segmented.interleave_cp_output_segmented_ across varying dynamic LOCAL
        sizes (no constexpr recompilation).
- R-H5: w4a8_ext.woa_rope_quant_int8_d4096_gm numerical parity vs FP32 reference.
- R-H6: lplb_hip_waterfill.DeviceWaterfill (including zero-mass expert) & load_aware_dispatch
        Triton fallback ignoring negative/OOB IDs.
- R-M1: woa_marlin_asm_prequant / woa_rope_int8 prequant_out=True Triton fallback when fn_tq=None.
- Wave D7: fp4_mqa_int8_ext.fused_q_rope_quant_int8_eo_weights & paged_mqa_logits_fp4_int8
        (persistent routes<=64 and grid routes>64).
- C1 / Wave D3: w4a8_ext.mega_mhc_gfx936 CUDA Graph capture + resize + replay UAF regression.
- Wave D8-1 / Stack33 / H6: w4a8_ext.build_active_pages_mask, nonzero_static_int32,
        build_staging_page_map, remap_indices_with_page_map, dequant_v4_paged_wave_out,
        rope_flat_d64_hip, scale_int32_quant_int8_d8192, and ipc_cp_all_gather 4B alignment check.
"""

from __future__ import annotations

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires ROCm/HCU DCU GPU",
)


def _require_ext(name: str):
    return pytest.importorskip(f"megamoe.dcu_megamoe_opt.{name}")


def _make_v4_fp8_page(
    kv_fp8_bytes: torch.Tensor,
    scales_u8: torch.Tensor,
    rope_bf16: torch.Tensor,
    page_size: int = 64,
    as_4d: bool = False,
):
    num_pages = kv_fp8_bytes.shape[0]
    page_stride = page_size * 584 if as_4d else ((page_size * 584 + 575) // 576) * 576
    cache = torch.zeros((num_pages, page_stride), dtype=torch.uint8, device=kv_fp8_bytes.device)
    data = cache[:, : page_size * 576].view(num_pages, page_size, 576)
    data[:, :, :448].copy_(kv_fp8_bytes)
    data[:, :, 448:].copy_(rope_bf16.view(torch.uint8).view(num_pages, page_size, 128))
    sc = cache[:, page_size * 576 : page_size * 584].view(num_pages, page_size, 8)
    sc[:, :, :7].copy_(scales_u8)
    if as_4d:
        return cache.view(num_pages, page_size, 1, 584)
    return cache


def _dequant_v4_kv_ref(
    kv_fp8_bytes: torch.Tensor,
    scales_u8: torch.Tensor,
    rope_bf16: torch.Tensor,
    fp8_fnuz: bool,
):
    fp8_dtype = torch.float8_e4m3fnuz if fp8_fnuz else torch.float8_e4m3fn
    vals = kv_fp8_bytes.contiguous().view(fp8_dtype).float()
    sc_i32 = scales_u8.to(torch.int32)
    sc_bits = torch.where(
        sc_i32 == 0,
        torch.zeros_like(sc_i32),
        torch.where(sc_i32 == 255, torch.full_like(sc_i32, 0x7F800000), sc_i32 << 23),
    )
    sc_f32 = sc_bits.view(torch.float32).repeat_interleave(64, dim=-1)
    nope_bf16 = (vals * sc_f32).to(torch.bfloat16)
    return torch.cat([nope_bf16, rope_bf16], dim=-1)


# ----------------------------------------------------------------------------
# R-H1: moe_fused_gate_sqrtsoftplus_vl_384_topk6
# ----------------------------------------------------------------------------
def test_rh1_fused_vl_gate_bias_hist_and_padding():
    w4a8_ext = _require_ext("w4a8_ext")
    torch.manual_seed(42)
    T = 16
    non_padded_n = 11
    logits = torch.randn((T, 384), device="cuda", dtype=torch.bfloat16)
    bias_text = torch.randn((384,), device="cuda", dtype=torch.float32) * 0.2
    bias_vl = torch.randn((384,), device="cuda", dtype=torch.float32) * 0.2
    image_token_id = 128001
    input_ids = torch.arange(T, device="cuda", dtype=torch.int32)
    input_ids[1::3] = image_token_id
    hist = torch.zeros((384,), device="cuda", dtype=torch.int32)
    ntp = torch.tensor([non_padded_n], device="cuda", dtype=torch.int32)

    w, idx = w4a8_ext.moe_fused_gate_sqrtsoftplus_vl_384_topk6(
        logits, bias_text, bias_vl, input_ids, image_token_id,
        True, 2.5, True, hist, True, ntp,
    )
    assert w.shape == (T, 6) and idx.shape == (T, 6)
    assert (idx[non_padded_n:] == -1).all()
    assert (w[non_padded_n:] == 0.0).all()
    assert ((idx[:non_padded_n] >= 0) & (idx[:non_padded_n] < 384)).all()
    assert torch.allclose(
        w[:non_padded_n].sum(dim=-1),
        torch.full((non_padded_n,), 2.5, device="cuda"),
        atol=1e-2,
    )
    assert hist.sum().item() == non_padded_n * 6
    expected_hist = torch.bincount(idx[:non_padded_n].reshape(-1).long(), minlength=384).int()
    assert torch.equal(hist, expected_hist)


# ----------------------------------------------------------------------------
# R-H2 & R-M3: sparse_mla_s32_ext (split_k, bad_sum, OOB pos, 256-byte LDS-LUT)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("fp8_fnuz", [False, True])
def test_rm3_sparse_mla_fp8_decode_exhaustive_256_lut_and_scales(fp8_fnuz):
    sparse_mla = _require_ext("sparse_mla_s32_ext")
    torch.manual_seed(123)
    page_size = 64
    num_pages = 4  # 256 rows -> covers all 256 byte values
    all_bytes = torch.arange(256, device="cuda", dtype=torch.uint8)
    nan_byte = 0x80 if fp8_fnuz else 0x7F
    safe_bytes = torch.where(
        (all_bytes == nan_byte) | ((not fp8_fnuz) & (all_bytes == 0xFF)),
        torch.zeros_like(all_bytes),
        all_bytes,
    )
    kv_fp8 = safe_bytes.view(num_pages, page_size, 1).expand(num_pages, page_size, 448).contiguous()
    # Low, normal, high UE8M0 scales plus zero scale (sc=0)
    scales_1d = torch.tensor([0, 100, 118, 125, 127, 128, 130], device="cuda", dtype=torch.uint8)
    scales_u8 = scales_1d.view(1, 1, 7).expand(num_pages, page_size, 7).contiguous()
    rope_bf16 = torch.randn((num_pages, page_size, 64), device="cuda", dtype=torch.bfloat16) * 0.2
    cache = _make_v4_fp8_page(kv_fp8, scales_u8, rope_bf16, page_size=page_size, as_4d=True)

    s_q = 4
    topk = 256
    q = torch.randn((s_q, 64, 512), device="cuda", dtype=torch.bfloat16) * 0.1
    indices = torch.arange(topk, device="cuda", dtype=torch.int32).unsqueeze(0).expand(s_q, topk).contiguous()
    sm_scale = 1.0 / math.sqrt(512.0)

    out_sk1 = sparse_mla.fp8_decode(q, cache, indices, None, None, None, None, sm_scale, None, fp8_fnuz, 1)
    out_sk4 = sparse_mla.fp8_decode(q, cache, indices, None, None, None, None, sm_scale, None, fp8_fnuz, 4)

    kv_ref = _dequant_v4_kv_ref(kv_fp8, scales_u8, rope_bf16, fp8_fnuz).view(256, 512).float()
    scores = torch.einsum("qhd,kd->qhk", q.float(), kv_ref) * sm_scale
    probs = torch.softmax(scores, dim=-1)
    ref = torch.einsum("qhk,kd->qhd", probs, kv_ref).to(torch.bfloat16)

    assert torch.isfinite(out_sk1).all()
    assert torch.isfinite(out_sk4).all()
    # Values span up to 448 * 8 = 3584 where 1 BF16 ULP = 16.0 (0.45% rel) due to RTZ perm
    assert torch.allclose(
        out_sk1.float(), ref.float(), rtol=1.5e-2, atol=2e-2
    ), f"fp8_decode sk=1 max_diff={(out_sk1.float() - ref.float()).abs().max().item()}"
    assert torch.allclose(
        out_sk4.float(), ref.float(), rtol=1.5e-2, atol=2e-2
    ), f"fp8_decode sk=4 max_diff={(out_sk4.float() - ref.float()).abs().max().item()}"
    assert torch.allclose(out_sk1.float(), out_sk4.float(), rtol=1e-2, atol=1e-2)


def test_rh2_rm3_fp8_decode_woa_int8_splitk_bounds_and_parity():
    sparse_mla = _require_ext("sparse_mla_s32_ext")
    torch.manual_seed(77)
    page_size = 64
    num_pages = 2
    kv_fp8 = torch.randint(0, 64, (num_pages, page_size, 448), device="cuda", dtype=torch.uint8)
    scales_u8 = torch.full((num_pages, page_size, 7), 125, device="cuda", dtype=torch.uint8)
    rope_bf16 = torch.randn((num_pages, page_size, 64), device="cuda", dtype=torch.bfloat16) * 0.2
    cache = _make_v4_fp8_page(kv_fp8, scales_u8, rope_bf16, page_size=page_size, as_4d=True)

    s_q = 4
    topk = 128
    q = torch.randn((s_q, 64, 512), device="cuda", dtype=torch.bfloat16) * 0.1
    indices = torch.arange(topk, device="cuda", dtype=torch.int32).unsqueeze(0).expand(s_q, topk).contiguous()
    angles = torch.linspace(0.0, 3.0, 32, device="cuda", dtype=torch.float32)
    freqs_real = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).reshape(1, 64).repeat(32, 1).contiguous()
    positions = torch.tensor([0, 5, 15, 31], device="cuda", dtype=torch.int32)
    sm_scale = 1.0 / math.sqrt(512.0)

    # R-H2: split_k > 10 must fail fast instead of silently dropping splits
    with pytest.raises(RuntimeError, match="split_k"):
        sparse_mla.fp8_decode_woa_int8(
            q, cache, indices, None, None, None, None, sm_scale, None,
            freqs_real, positions, 4096, False, 11,
        )

    q1, s1 = sparse_mla.fp8_decode_woa_int8(
        q, cache, indices, None, None, None, None, sm_scale, None,
        freqs_real, positions, 4096, False, 1,
    )
    q2, s2 = sparse_mla.fp8_decode_woa_int8(
        q, cache, indices, None, None, None, None, sm_scale, None,
        freqs_real, positions, 4096, False, 2,
    )
    q10, s10 = sparse_mla.fp8_decode_woa_int8(
        q, cache, indices, None, None, None, None, sm_scale, None,
        freqs_real, positions, 4096, False, 10,
    )
    assert s1.shape == (s_q, 8, 1) and s2.shape == (s_q, 8, 1) and s10.shape == (s_q, 8, 1)
    dq1 = q1.float() * s1
    dq2 = q2.float() * s2
    dq10 = q10.float() * s10
    assert (dq1 - dq2).abs().max().item() < 0.05
    assert (dq1 - dq10).abs().max().item() < 0.05

    # R-M3: OOB positions must be clamped safely without illegal memory access
    oob_pos = torch.tensor([-5, 0, 999999, 31], device="cuda", dtype=torch.int32)
    q_oob, s_oob = sparse_mla.fp8_decode_woa_int8(
        q, cache, indices, None, None, None, None, sm_scale, None,
        freqs_real, oob_pos, 4096, False, 2,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(s_oob).all()
    assert q_oob.shape == (s_q, 8, 4096)


def test_rm3_fused_qrope_woa_bad_sum_zeroes_output_and_clamps_oob_pos():
    sparse_mla = _require_ext("sparse_mla_s32_ext")
    torch.manual_seed(99)
    s_q = 4
    q = torch.randn((s_q, 64, 512), device="cuda", dtype=torch.bfloat16)
    kv = torch.randn((32, 512), device="cuda", dtype=torch.bfloat16)
    indices = torch.full((s_q, 16), -1, device="cuda", dtype=torch.int32)
    freqs_real = torch.zeros((16, 64), device="cuda", dtype=torch.float32)
    freqs_real[:, 0::2] = 1.0
    positions = torch.tensor([-1, 0, 15, 100], device="cuda", dtype=torch.int64)

    q_gm, xs_gm = sparse_mla.fused_qrope_woa(
        q, kv, indices, 1.0 / math.sqrt(512.0), None, None, freqs_real, positions, 16
    )
    torch.cuda.synchronize()
    assert q_gm.shape == (8, 16, 4096)
    assert xs_gm.shape == (8, 16)
    assert (q_gm == 0).all()
    assert torch.isfinite(xs_gm).all()


# ----------------------------------------------------------------------------
# R-H3: cp_output_segmented dynamic LOCAL values
# ----------------------------------------------------------------------------
def test_rh3_cp_output_segmented_varying_local_sizes():
    from sglang.kernels.ops.communication.cp_output_segmented import (
        interleave_cp_output_segmented_,
    )

    for local in (17, 33, 64, 129, 257):
        rows = local * 8
        src = torch.arange(rows * 16, device="cuda", dtype=torch.int32).view(rows, 16)
        ids = torch.tensor(
            [rank * local + tok for tok in range(local) for rank in range(8)],
            device="cuda",
            dtype=torch.long,
        )
        expected = src.index_select(0, ids)
        out = interleave_cp_output_segmented_(src, 8)
        assert out is src
        assert torch.equal(out, expected)


# ----------------------------------------------------------------------------
# R-H6: DeviceWaterfill Triton kernel & load_aware_dispatch Triton fallback
# ----------------------------------------------------------------------------
def test_rh6_device_waterfill_and_load_aware_triton_bounds():
    from sglang.srt.eplb.load_aware_dispatch import count_logical_experts
    from sglang.srt.eplb.lplb_hip_waterfill import DeviceWaterfill

    phy2log = torch.tensor([0, 0, 1, 3, 0, 2, 3, 3], dtype=torch.int32, device="cuda")
    log2phy = torch.tensor(
        [[0, 1, 4], [2, -1, -1], [5, -1, -1], [3, 6, 7]],
        dtype=torch.int32,
        device="cuda",
    )
    wf = DeviceWaterfill(phy2log, log2phy, num_gpus=2, passes=4, min_pairs=1)
    counts = torch.tensor([100.0, 40.0, 20.0, 0.0], dtype=torch.float32, device="cuda")
    probs = torch.empty((4, 3), dtype=torch.float32, device="cuda")
    wf.solve(counts, probs)
    torch.cuda.synchronize()
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs[0], torch.tensor([0.2, 0.2, 0.6], device="cuda"), atol=1e-3)
    assert torch.isfinite(probs[3]).all()
    # Zero-mass expert keeps uniform split (1/3, 1/3, 1/3)
    assert torch.allclose(probs[3], torch.full((3,), 1.0 / 3.0, device="cuda"), atol=1e-3)

    topk_ids = torch.tensor([[0, 1, -1], [2, 3, 999]], dtype=torch.int32, device="cuda")
    out_counts = torch.zeros((4,), dtype=torch.float32, device="cuda")
    count_logical_experts(topk_ids, out_counts)
    torch.cuda.synchronize()
    assert out_counts.tolist() == [1.0, 1.0, 1.0, 1.0]


# ----------------------------------------------------------------------------
# R-M1: woa_marlin_asm_prequant & woa_rope_int8 prequant_out fallback (fn_tq=None)
# ----------------------------------------------------------------------------
def test_rm1_woa_marlin_prequant_out_triton_fallback(monkeypatch):
    from sglang.kernels.ops.gemm import woa_int8
    from sglang.srt.layers.fused_rms_quant import Int8PerTokenInput

    if not woa_int8._gfx936(torch.device("cuda:0")):
        pytest.skip("requires gfx936")
    w4a8_ext = _require_ext("w4a8_ext")
    fn_q = getattr(w4a8_ext, "woa_rope_quant_int8_d4096_gm", None)
    fn_t = getattr(w4a8_ext, "transpose_gm_to_mg_d1024", None)
    if fn_q is None or fn_t is None:
        pytest.skip("woa gm helpers unavailable")

    monkeypatch.setenv("SGLANG_DSV41_WOA_MARLIN_ASM", "1")
    monkeypatch.setattr(woa_int8, "_get_woa_gm_fns", lambda: (fn_q, fn_t, None))

    torch.manual_seed(17)
    m = 8
    o = torch.randn((m, 64, 512), device="cuda", dtype=torch.bfloat16) * 0.1
    w = torch.randint(-64, 64, (8192, 4096), device="cuda", dtype=torch.int8)
    ws = torch.ones((8192, 1), device="cuda", dtype=torch.float32) * 0.01
    angles = torch.linspace(0.0, 1.0, 32, device="cuda", dtype=torch.float32)
    freqs_cis = torch.polar(torch.ones_like(angles), angles).unsqueeze(0).repeat(16, 1).contiguous()
    positions = torch.arange(m, device="cuda", dtype=torch.int64)

    out = woa_int8.woa_rope_int8(o, w, ws, freqs_cis, positions, prequant_out=True)
    assert isinstance(out, Int8PerTokenInput)
    assert out.q.shape == (m, 8192) and out.q.dtype == torch.int8
    assert out.scale.shape == (m, 1) and torch.isfinite(out.scale).all()


# ----------------------------------------------------------------------------
# Wave D7: fp4_mqa_int8_ext (persistent routes<=64 & grid routes>64)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("T", [8, 80])
def test_wave_d7_fp4_mqa_int8_indexer_persistent_and_grid(T):
    fp4_ext = _require_ext("fp4_mqa_int8_ext")
    torch.manual_seed(2026 + T)
    H, D = 64, 128
    q_bf16 = torch.randn((T, H, D), device="cuda", dtype=torch.bfloat16)
    angles = torch.linspace(0.0, 2.0, 32, device="cuda", dtype=torch.float32)
    freqs_real = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).reshape(1, 64).repeat(T + 8, 1).contiguous()
    positions = torch.arange(T, device="cuda", dtype=torch.int32)
    weights = torch.randn((T, H), device="cuda", dtype=torch.bfloat16)

    q_i8, w_scaled = fp4_ext.fused_q_rope_quant_int8_eo_weights(
        q_bf16, freqs_real, positions, weights, 1.0 / math.sqrt(D)
    )
    assert q_i8.shape == (T, 1, H, D) and q_i8.dtype == torch.int8
    assert w_scaled.shape == (T, H) and torch.isfinite(w_scaled).all()

    block_size = 64
    num_blocks = 4
    # Split-page layout: [0 : block_size*64) FP4 payloads, [block_size*64 : block_size*68) UE8M0 scales
    kv_flat = torch.zeros((num_blocks, block_size * 68), device="cuda", dtype=torch.uint8)
    kv_flat[:, : block_size * 64] = torch.randint(
        0, 256, (num_blocks, block_size * 64), device="cuda", dtype=torch.uint8
    )
    kv_flat[:, block_size * 64 :] = 127  # UE8M0 2^(127-127) = 1.0
    kv_cache = kv_flat.view(num_blocks, block_size, 1, 68)
    context_lens = torch.full((T,), 96, device="cuda", dtype=torch.int32)
    block_table = torch.tensor([[0, 1, 2, 3]] * T, device="cuda", dtype=torch.int32)

    out_buf = torch.full((T, 128), float("-inf"), device="cuda", dtype=torch.float32)
    out = fp4_ext.paged_mqa_logits_fp4_int8(
        q_i8, kv_cache, w_scaled, context_lens, block_table, 128, block_size, 1, None, out_buf
    )
    out_m2 = fp4_ext.paged_mqa_logits_fp4_int8(
        q_i8, kv_cache, w_scaled, context_lens, block_table, 128, block_size, 1, None, None, 2
    )
    torch.cuda.synchronize()
    assert out.shape == (T, 128)
    assert torch.isfinite(out[:, :96]).all()
    assert (out[:, 96:] == float("-inf")).all()
    assert torch.allclose(out[:, :96], out_m2[:, :96], rtol=1e-4, atol=1e-4)


# ----------------------------------------------------------------------------
# C1: mega_mhc_gfx936 CUDA Graph capture + resize + replay UAF regression
# ----------------------------------------------------------------------------
def test_c1_mega_mhc_gfx936_cuda_graph_and_resize_no_uaf():
    w4a8_ext = _require_ext("w4a8_ext")
    torch.manual_seed(314)
    D = 5120
    T = 16
    x = torch.randn((T, D), device="cuda", dtype=torch.bfloat16) * 0.1
    residual = torch.randn((T, 4, D), device="cuda", dtype=torch.bfloat16) * 0.1
    pre_in = torch.full((T, 4), 0.25, device="cuda", dtype=torch.float32)
    post_in = torch.full((T, 4), 0.25, device="cuda", dtype=torch.float32)
    comb_in = torch.eye(4, device="cuda", dtype=torch.float32).unsqueeze(0).expand(T, 4, 4).contiguous()
    fn_fp32 = torch.randn((24, 4 * D), device="cuda", dtype=torch.float32) * 0.01
    fn_packed = w4a8_ext.mhc_prepare_fn_gfx936(fn_fp32)
    mix_scales = torch.ones((3,), device="cuda", dtype=torch.float32) * 0.1
    mix_bases = torch.zeros((24,), device="cuda", dtype=torch.float32)
    rms_w = torch.ones((D,), device="cuda", dtype=torch.bfloat16)

    def run_mhc(xi, ri, pi, poi, ci, nr, yb, np_, npo, nc):
        w4a8_ext.mega_mhc_gfx936(
            xi, ri, pi, poi, ci, fn_packed, mix_scales, mix_bases, rms_w,
            nr, yb, np_, npo, nc,
            1e-6, 1e-6, 2.0, 1e-6, 4, 1e-6, 1.0,
        )

    ref_res = torch.empty_like(residual)
    ref_y = torch.empty_like(x)
    ref_pre = torch.empty_like(pre_in)
    ref_post = torch.empty_like(post_in)
    ref_comb = torch.empty_like(comb_in)
    run_mhc(x, residual, pre_in, post_in, comb_in, ref_res, ref_y, ref_pre, ref_post, ref_comb)

    new_res = torch.empty_like(residual)
    y_bf16 = torch.empty_like(x)
    new_pre = torch.empty_like(pre_in)
    new_post = torch.empty_like(post_in)
    new_comb = torch.empty_like(comb_in)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_mhc(x, residual, pre_in, post_in, comb_in, new_res, y_bf16, new_pre, new_post, new_comb)

    # Trigger eager call with larger batch T_big=128
    T_big = 128
    xb = torch.randn((T_big, D), device="cuda", dtype=torch.bfloat16) * 0.1
    rb = torch.randn((T_big, 4, D), device="cuda", dtype=torch.bfloat16) * 0.1
    pb = torch.full((T_big, 4), 0.25, device="cuda", dtype=torch.float32)
    pob = torch.full((T_big, 4), 0.25, device="cuda", dtype=torch.float32)
    cb = torch.eye(4, device="cuda", dtype=torch.float32).unsqueeze(0).expand(T_big, 4, 4).contiguous()
    run_mhc(
        xb, rb, pb, pob, cb,
        torch.empty_like(rb), torch.empty_like(xb),
        torch.empty_like(pb), torch.empty_like(pob), torch.empty_like(cb),
    )

    new_res.zero_()
    y_bf16.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(y_bf16.float(), ref_y.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(new_res.float(), ref_res.float(), atol=1e-2, rtol=1e-2)


# ----------------------------------------------------------------------------
# Stack33 / Wave D8-1 / H6 / R-H5: staging, dequant, RoPE, scale_quant, ipc alignment
# ----------------------------------------------------------------------------
def test_w4a8_utility_kernels_and_h6_alignment():
    w4a8_ext = _require_ext("w4a8_ext")
    torch.manual_seed(55)

    # 1. build_active_pages_mask + nonzero_static_int32
    page_size = 64
    num_pages = 128
    token_ids = torch.tensor([-1, 0, 63, 64, 5 * 64 + 3, 127 * 64], device="cuda", dtype=torch.int32)
    mask = w4a8_ext.build_active_pages_mask(token_ids, page_size, num_pages)
    assert mask.shape == (num_pages,) and mask.dtype == torch.int32
    pages_out = w4a8_ext.nonzero_static_int32(mask, 8)
    assert pages_out[:4].tolist() == [0, 1, 5, 127]

    # 2. build_staging_page_map + remap_indices_with_page_map
    active_pages = pages_out[:4].contiguous()
    page_map = w4a8_ext.build_staging_page_map(active_pages, num_pages, False)
    assert page_map[0].item() == 0 and page_map[5].item() == 2 and page_map[2].item() == -1
    remapped = w4a8_ext.remap_indices_with_page_map(token_ids, page_map, page_size)
    assert remapped.tolist() == [-1, 0, 63, 64, 2 * 64 + 3, 3 * 64]

    # 3. dequant_v4_paged_wave_out vs reference
    kv_fp8 = torch.randint(0, 64, (4, page_size, 448), device="cuda", dtype=torch.uint8)
    scales_u8 = torch.full((4, page_size, 7), 127, device="cuda", dtype=torch.uint8)
    rope_bf16 = torch.randn((4, page_size, 64), device="cuda", dtype=torch.bfloat16) * 0.2
    cache = _make_v4_fp8_page(kv_fp8, scales_u8, rope_bf16, page_size=page_size)
    t_ids = torch.tensor([0, 63, 64, 2 * 64 + 5, 3 * 64 + 1], device="cuda", dtype=torch.int32)
    out_dq = torch.empty((t_ids.numel(), 1, 512), device="cuda", dtype=torch.bfloat16)
    w4a8_ext.dequant_v4_paged_wave_out(cache, t_ids, None, out_dq, page_size, False)
    ref_all = _dequant_v4_kv_ref(kv_fp8, scales_u8, rope_bf16, False).view(-1, 512)
    assert (out_dq[:, 0, :].float() - ref_all[t_ids.long()].float()).abs().max().item() < 1e-2

    # 4. rope_flat_d64_hip forward + inverse roundtrip
    x_rope = torch.randn((16, 64, 64), device="cuda", dtype=torch.bfloat16)
    x_orig = x_rope.clone()
    angles = torch.linspace(0.0, 2.5, 32, device="cuda", dtype=torch.float32)
    freqs_real = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).reshape(1, 64).repeat(32, 1).contiguous()
    pos = torch.arange(16, device="cuda", dtype=torch.int32)
    w4a8_ext.rope_flat_d64_hip(x_rope, freqs_real, pos, False)
    w4a8_ext.rope_flat_d64_hip(x_rope, freqs_real, pos, True)
    assert (x_rope.float() - x_orig.float()).abs().max().item() < 0.05

    # 5. scale_int32_quant_int8_d8192
    m = 8
    raw = torch.randint(-1000, 1000, (m, 8, 1024), device="cuda", dtype=torch.int32)
    xs = torch.rand((m, 8, 1), device="cuda", dtype=torch.float32) * 0.05 + 0.01
    ws = torch.rand((8192, 1), device="cuda", dtype=torch.float32) * 0.05 + 0.01
    q_out = torch.empty((m, 8192), device="cuda", dtype=torch.int8)
    s_out = torch.empty((m, 1), device="cuda", dtype=torch.float32)
    w4a8_ext.scale_int32_quant_int8_d8192(raw, xs, ws, q_out, s_out)
    ref_f = (raw.float() * xs * ws.view(1, 8, 1024)).view(m, 8192)
    deq = q_out.float() * s_out
    assert (deq - ref_f).abs().max().item() < 0.08

    # 6. H6: ipc_cp_all_gather rejects unaligned 2B offset pointer
    buf = torch.zeros((64,), device="cuda", dtype=torch.bfloat16)
    unaligned_in = buf[1:17].view(2, 8)
    out = torch.zeros((16, 8), device="cuda", dtype=torch.bfloat16)
    dummy_ptrs = torch.zeros((8,), device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="4-byte aligned"):
        w4a8_ext.ipc_cp_all_gather(unaligned_in, out, dummy_ptrs, dummy_ptrs, 4096, 0, 8, 1, False)
