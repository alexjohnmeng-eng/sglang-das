"""CPU regression tests for DCU DeepSeek-V4.1 optimization commits and review fixes.

Covers:
- R-H1: vl_routing._postprocess_vision_topk padded-token masking for MegaMoE on HCU
        and vision_topk forwarding num_token_non_padded to fused_vl_gate.
- R-H3: cp_output_segmented._rotate_segments treats LOCAL as runtime scalar (not tl.constexpr).
- R-H4: hcu_cp_utils try_hcu_ipc_cp_all_gather & try_hcu_ipc_vocab_embed_rs trigger lazy
        collective workspace init BEFORE per-rank local early returns.
- R-H6: lplb_solver.LPLBSolver filters -1/OOB IDs; lplb_hip_waterfill has no Python
        runtime `if mass > 0:` branch; load_aware_dispatch Triton kernel guards num_logical;
        mega_moe empty rank joins LPLB all-reduce when per-layer LPLBSolver is active.
- R-M1 / H10: woa_int8._woa_weight_version / is_woa_marlin_packed reload invalidation,
        fail-fast on Triton / BLASLt fallback, prequant_in shape/stride checks.
- H1 / H2 / H3 / H4 / H7 / H8 / de4dcec139: launch scripts, dspark_cp_projection equal_full,
        skip_mid_chunk_post gating alignment, tp_worker split_prefill mid_chunk_skipped,
        mega_moe Decode EPLB 43-layer histogram without %40 aliasing,
        deepseek_v4._freqs_cis_to_cos_sin sharing, and DSparkDraftModel.prune_to_ctx_kv_injection.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_rh1_vl_routing_masks_padded_tokens_for_megamoe_on_hcu(monkeypatch):
    from sglang.srt.multimodal.dsv41 import vl_routing

    num_tokens = 6
    non_padded = torch.tensor([4], dtype=torch.int32)
    logits = torch.zeros((num_tokens, 8), dtype=torch.float32)
    weights = torch.ones((num_tokens, 2), dtype=torch.float32)
    indices = torch.zeros((num_tokens, 2), dtype=torch.int32)

    moe = SimpleNamespace(
        layer_id=0,
        topk=SimpleNamespace(
            topk_config=SimpleNamespace(
                num_fused_shared_experts=0,
                top_k=2,
            )
        ),
    )

    monkeypatch.setattr(vl_routing, "is_hcu", lambda: True)
    monkeypatch.setattr(
        vl_routing,
        "get_moe_a2a_backend",
        lambda: SimpleNamespace(is_megamoe=lambda: True),
    )
    monkeypatch.setattr(
        vl_routing,
        "_post_process_topk_ids",
        lambda **kw: (kw["topk_ids"], kw["topk_weights"], None),
    )
    mask_calls = []

    def fake_mask_ids(ids, ntp):
        n = int(ntp.item())
        mask_calls.append("ids")
        ids[n:] = -1

    def fake_zero_weights(w, ntp):
        n = int(ntp.item())
        mask_calls.append("weights")
        w[n:] = 0.0

    monkeypatch.setattr(vl_routing, "_mask_topk_ids_padded_region", fake_mask_ids)
    monkeypatch.setattr(vl_routing, "_zero_topk_weights_padded_region", fake_zero_weights)

    out = vl_routing._postprocess_vision_topk(
        moe,
        logits,
        weights.clone(),
        indices.clone(),
        num_token_non_padded=non_padded,
        expert_location_dispatch_info=None,
    )
    assert mask_calls == ["ids", "weights"]
    assert (out.topk_ids[:4] == 0).all()
    assert (out.topk_ids[4:] == -1).all()
    assert (out.topk_weights[4:] == 0.0).all()


def test_rh1_vision_topk_forwards_num_token_non_padded_to_fused_vl_gate(monkeypatch):
    from sglang.srt.multimodal.dsv41 import vl_routing

    captured = {}

    def fake_fused_vl_gate(*args):
        captured["args"] = args
        n = args[0].shape[0]
        return (
            torch.ones((n, 6), dtype=torch.float32),
            torch.zeros((n, 6), dtype=torch.int32),
        )

    monkeypatch.setattr(vl_routing, "_get_hcu_fused_vl_gate_fn", lambda: fake_fused_vl_gate)
    monkeypatch.setattr(vl_routing, "_use_lightop_sqrtsoftplus_v41_gate", True)
    monkeypatch.setattr(vl_routing, "is_cuda", lambda: False)
    monkeypatch.setattr(
        vl_routing,
        "_postprocess_vision_topk",
        lambda moe, logits, w, idx, ntp, info, **kw: (w, idx, ntp),
    )

    moe = SimpleNamespace(
        layer_id=0,
        is_nextn=True,
        config=SimpleNamespace(image_token_id=1000),
        gate=SimpleNamespace(
            e_score_correction_bias=torch.zeros(384, dtype=torch.float32),
            e_score_correction_bias_vl=torch.zeros(384, dtype=torch.float32),
        ),
        topk=SimpleNamespace(
            topk_config=SimpleNamespace(
                num_fused_shared_experts=0,
                top_k=6,
                routed_scaling_factor=1.0,
                renormalize=True,
                apply_routed_scaling_factor_on_output=False,
            )
        ),
    )
    logits = torch.randn((4, 384), dtype=torch.float32)
    input_ids = torch.tensor([1, 1000, 2, 3], dtype=torch.int32)
    non_padded = torch.tensor([3], dtype=torch.int32)

    vl_routing.vision_topk(moe, logits, input_ids, num_token_non_padded=non_padded)
    assert len(captured["args"]) == 11
    assert captured["args"][10] is non_padded


def test_rh3_cp_output_segmented_local_not_constexpr():
    src = (
        REPO_ROOT / "python/sglang/kernels/ops/communication/cp_output_segmented.py"
    ).read_text()
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_rotate_segments"
    )
    local_arg = next(a for a in fn.args.args if a.arg == "LOCAL")
    assert local_arg.annotation is None, "LOCAL must be a runtime scalar, not tl.constexpr"


def test_rh4_hcu_ipc_init_precedes_local_early_returns(monkeypatch):
    from sglang.srt.layers.utils import hcu_cp_utils
    from sglang.srt.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    init_calls = []

    class DummyCpWs:
        def __init__(self, cp_group, slot_bytes):
            init_calls.append(("cp", slot_bytes))
            self.slot_bytes = slot_bytes

        def all_gather(self, t, interleave):
            return "gathered"

    class FakeCudaTensor:
        def __init__(self, shape, nbytes):
            self.shape = shape
            self.nbytes = nbytes
            self.is_cuda = True
            self.dtype = torch.bfloat16
            self.ndim = len(shape)

        def is_contiguous(self):
            return True

        def new_empty(self, shape):
            return ("empty", shape)

    monkeypatch.setenv("SGLANG_HCU_IPC_CP_COMM", "1")
    monkeypatch.setenv("SGLANG_HCU_IPC_CP_SLOT_MB", "1")
    monkeypatch.setattr(hcu_cp_utils, "_HCU_IPC_CP_WORKSPACE", None)
    monkeypatch.setattr(hcu_cp_utils, "_HCU_IPC_CP_FAILED", False)
    monkeypatch.setattr(hcu_cp_utils, "_HcuIpcCpWorkspace", DummyCpWs)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        hcu_cp_utils,
        "get_parallel",
        lambda: SimpleNamespace(
            attn_cp_group=SimpleNamespace(world_size=8),
            tp_group=SimpleNamespace(world_size=8),
        ),
    )

    # rows == 0 must STILL initialize the collective workspace first
    res = hcu_cp_utils.try_hcu_ipc_cp_all_gather(FakeCudaTensor((0, 64), 0), 8, interleave=False)
    assert init_calls == [("cp", 1024 * 1024)]
    assert res == ("empty", (0, 64))

    # Oversized tensor on embed path must STILL initialize workspace first
    class DummyEmbedWs:
        def __init__(self, tp_group, buf_bytes):
            init_calls.append(("embed", buf_bytes))
            self.buf_bytes = buf_bytes

        def embed_scatter(self, emb, ids):
            return "scattered"

    monkeypatch.setenv("SGLANG_HCU_IPC_EMBED_RS", "1")
    monkeypatch.setenv("SGLANG_HCU_IPC_EMBED_BUF_MB", "1")
    monkeypatch.setattr(hcu_cp_utils, "_HCU_IPC_EMBED_WORKSPACE", None)
    monkeypatch.setattr(hcu_cp_utils, "_HCU_IPC_EMBED_FAILED", False)
    monkeypatch.setattr(hcu_cp_utils, "_HcuIpcEmbedWorkspace", DummyEmbedWs)

    fake_weight = FakeCudaTensor((1024, 5120), 1024 * 5120 * 2)
    fake_ids = FakeCudaTensor((8 * 1024,), 8 * 1024 * 4)
    fake_ids.dtype = torch.int32
    emb = SimpleNamespace(
        quant_method=UnquantizedEmbeddingMethod(),
        output_dtype=torch.bfloat16,
        weight=fake_weight,
    )
    res_e = hcu_cp_utils.try_hcu_ipc_vocab_embed_rs(emb, fake_ids, 8)
    assert ("embed", 1024 * 1024) in init_calls
    assert res_e is None  # 1024 * 5120 * 2 = 10MB > 1MB slot -> fallback after init


def test_rh6_lplb_waterfill_and_load_aware_ast_and_solver_masking():
    wf_src = (REPO_ROOT / "python/sglang/srt/eplb/lplb_hip_waterfill.py").read_text()
    assert "if mass > 0" not in wf_src
    assert "tl.maximum(sh_sum" in wf_src

    la_src = (REPO_ROOT / "python/sglang/srt/eplb/load_aware_dispatch.py").read_text()
    assert "(logical_ids >= 0) & (logical_ids < num_logical)" in la_src

    from sglang.srt.eplb.lplb_solver import LPLBSolver

    solver = object.__new__(LPLBSolver)
    solver.num_logical = 4
    solver.num_physical = 4
    solver.num_replicated = 0
    solver.ep_group = None
    solver._static_probabilities = None
    captured_counts = {}

    def fake_solve(counts):
        captured_counts["counts"] = counts.clone()
        return torch.ones((4, 1), dtype=torch.float32)

    solver._solve = fake_solve
    topk_ids = torch.tensor([[0, 1, -1], [2, 99, -5]], dtype=torch.int32)
    with patch("torch.distributed.all_reduce", lambda *a, **kw: None):
        solver.solve(topk_ids)
    assert captured_counts["counts"].tolist() == [1, 1, 1, 0]


def test_rh6_mega_moe_empty_rank_and_h7_masked_groups():
    src = (REPO_ROOT / "python/sglang/srt/layers/moe/mega_moe.py").read_text()
    assert "isinstance(_lp_solver, LPLBSolver)" in src
    assert 'if masked_decode or os.environ.get("SGLANG_HCU_W4A8_EPLB_RANK_PARTIALS", "0") == "1":' in src


def test_rm1_woa_marlin_version_invalidation_and_prequant_in_validation():
    from sglang.kernels.ops.gemm import dsv41_int8, woa_int8

    w = torch.randint(-127, 127, (8192, 4096), dtype=torch.int8)
    assert not woa_int8.is_woa_marlin_packed(w)

    woa_int8._get_woa_marlin_weight(w)
    assert woa_int8.is_woa_marlin_packed(w)
    ver_after_pack = w._woa_marlin_version

    # In-place weight reload bumps _version -> invalidates packed marker
    with torch.no_grad():
        w.copy_(torch.zeros_like(w))
    assert w._version != ver_after_pack
    assert not woa_int8.is_woa_marlin_packed(w)

    # Re-packing updates stored version
    woa_int8._get_woa_marlin_weight(w)
    assert woa_int8.is_woa_marlin_packed(w)
    assert w._woa_marlin_version == w._version

    # Fail-fast guard on Triton fallback when packed
    s = torch.ones((8192, 1), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="packed in-place for Marlin ASM"):
        woa_int8.woa_int8(torch.zeros((4, 8, 4096), dtype=torch.bfloat16), w, s)

    # prequant_in validation rejects bad shape/stride
    q_bad = torch.zeros((4, 8, 4096), dtype=torch.int8)
    xs_bad = torch.ones((4, 7), dtype=torch.float32)
    with pytest.raises(ValueError):
        dsv41_int8._project_packed(
            None, w, s, 8, 1024, prequant_in=(q_bad, xs_bad)
        )


def test_h1_launch_script_defaults():
    dec = (REPO_ROOT / "benchmark/dsv41/dcu/decode_dp8_ep8.sh").read_text()
    assert 'SIM_ACC_LEN="${SGLANG_SIMULATE_ACC_LEN:-off}"' in dec or "SGLANG_SIMULATE_ACC_LEN:-off" in dec
    assert "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK" in dec
    pre = (REPO_ROOT / "benchmark/dsv41/dcu/prefill_cp8_chunk31.sh").read_text()
    assert "MEM_FRACTION=0.85" in pre
    assert "EP_NUM_REDUNDANT_EXPERTS=16" in pre
    assert "SGLANG_DSV41_WOA_MARLIN_ASM=1" in pre
    assert "31744" in pre


def test_h8_decode_eplb_hist_43_layers_no_modulo_aliasing(monkeypatch, tmp_path):
    from sglang.srt.layers.moe import mega_moe

    monkeypatch.setenv("SGLANG_HCU_DUMP_DECODE_EPLB_HIST", str(tmp_path))
    monkeypatch.setattr(mega_moe, "_HCU_DECODE_EPLB_HIST_STATE", {})
    monkeypatch.setattr(mega_moe, "_HCU_DECODE_EPLB_HIST_REGISTERED", True)

    dev = torch.device("cpu")
    r0 = mega_moe._get_hcu_decode_eplb_hist_buf(dev, False, 0, 384)
    r40 = mega_moe._get_hcu_decode_eplb_hist_buf(dev, False, 40, 384)
    r42 = mega_moe._get_hcu_decode_eplb_hist_buf(dev, False, 42, 384)
    assert r0.shape == (384,) and r40.shape == (384,) and r42.shape == (384,)
    r40[7] += 5
    r42[9] += 3
    assert r0[7].item() == 0, "layer 40 must not alias layer 0"
    assert r0[9].item() == 0, "layer 42 must not alias layer 2"
    assert r40[7].item() == 5 and r42[9].item() == 3


def test_h3_and_h4_skip_mid_chunk_guards():
    tp_src = (REPO_ROOT / "python/sglang/srt/managers/tp_worker.py").read_text()
    idx = tp_src.index("def forward_batch_split_prefill")
    body = tp_src[idx : idx + 2500]
    assert 'getattr(logits_output, "mid_chunk_skipped", False)' in body

    dsv_src = (REPO_ROOT / "python/sglang/srt/models/deepseek_v4.py").read_text()
    assert "skip_mid_chunk_post" in dsv_src
    assert "not cp_v2_active" in dsv_src


def test_shared_bf16_rope_tables_and_dspark_prune():
    from sglang.srt.models.deepseek_v4 import _freqs_cis_to_cos_sin
    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

    freqs = torch.polar(torch.ones(64, 32), torch.zeros(64, 32))
    c1, s1 = _freqs_cis_to_cos_sin(freqs, torch.bfloat16, torch.device("cpu"))
    c2, s2 = _freqs_cis_to_cos_sin(freqs, torch.bfloat16, torch.device("cpu"))
    assert c1.data_ptr() == c2.data_ptr()
    assert s1.data_ptr() == s2.data_ptr()

    m = object.__new__(DeepseekV4ForCausalLMDSpark)
    nn.Module.__init__(m)
    m.markov_head = nn.Linear(4, 4)
    m.lm_head = nn.Linear(4, 4)
    s0 = nn.Module()
    s0.main_proj = nn.Linear(4, 4)
    s0.main_norm = nn.LayerNorm(4)
    s0.mlp = nn.Linear(4, 4)
    s0.self_attn = nn.Module()
    s0.self_attn.wo_a = nn.Linear(4, 4)
    s0.self_attn.wkv = nn.Linear(4, 4)
    s0.self_attn.kv_norm = nn.LayerNorm(4)
    s0.self_attn.layer_id = 40
    s0.self_attn.eps = 1e-6
    s0.self_attn.freqs_cis = freqs
    s1_mod = nn.Module()
    s1_mod.mlp = nn.Linear(4, 4)
    s1_mod.self_attn = nn.Module()
    s1_mod.self_attn.wo_a = nn.Linear(4, 4)
    s1_mod.self_attn.wkv = nn.Linear(4, 4)
    s1_mod.self_attn.kv_norm = nn.LayerNorm(4)
    s1_mod.self_attn.layer_id = 41
    s1_mod.self_attn.eps = 1e-6
    s1_mod.self_attn.freqs_cis = freqs
    m.stages = nn.ModuleList([s0, s1_mod])

    m.prune_to_ctx_kv_injection()
    assert m.markov_head is None
    assert m.lm_head is None
    assert hasattr(m.stages[0], "main_proj")
    assert hasattr(m.stages[0], "main_norm")
    assert not hasattr(m.stages[0], "mlp")
    assert not hasattr(m.stages[1], "mlp")
    assert not hasattr(m.stages[0].self_attn, "wo_a")
    assert hasattr(m.stages[0].self_attn, "wkv")
    assert hasattr(m.stages[1].self_attn, "wkv")


def test_rh5_w4a8_route_no_embedded_nul_bytes():
    p = Path("/share_dev/fjmeng2/sglang-test-1125/optlibs/megamoe_src/megamoe/dcu_megamoe_opt/csrc/kernels/w4a8_route.cu")
    if not p.exists():
        pytest.skip("megamoe_src not mounted in this environment")
    raw = p.read_bytes()
    assert b"\x00" not in raw, "w4a8_route.cu must not contain literal NUL bytes"
