import pytest
import torch

from sglang.kernels.ops.gemm.woa_int8 import can_use_woa_int8, woa_int8


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None,
                    reason="requires idle gfx936")
@pytest.mark.parametrize("rows", [2048, 3072, 3840])
def test_woa_uses_original_quantizer_and_bf16_scale_order(rows, monkeypatch):
    if not getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx936"):
        pytest.skip("gfx936 required")
    from sglang.kernels.ops.gemm import dsv41_int8

    monkeypatch.setenv("SGLANG_DSV41_INT8_SERVICE_OPT", "1")
    monkeypatch.setenv("SGLANG_DSV41_INT8_M_TILE", "2048")
    monkeypatch.setenv("SGLANG_DSV41_WOA_INT8_FUSED", "0")
    torch.manual_seed(112801 + rows)
    x = torch.randn((rows, 8, 4096), device="cuda", dtype=torch.bfloat16)
    x[::17].zero_()
    w = torch.randint(-128, 128, (8192, 4096), device="cuda", dtype=torch.int8)
    ws = torch.rand((8192, 1), device="cuda") * .02 + .001
    ws[::3].neg_()
    assert can_use_woa_int8(x, w, ws, 8, 1024)
    expected = dsv41_int8.project(x, w, ws, 8, 1024)
    result = woa_int8(x, w, ws)
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
    assert not can_use_woa_int8(x[:1024], w, ws, 8, 1024)
    assert not can_use_woa_int8(x, w, ws, 4, 1024)
    assert not can_use_woa_int8(x, w, ws, 8, 1024, torch.float16)
