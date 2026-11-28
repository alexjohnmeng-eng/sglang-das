import pytest
import torch

from sglang.kernels.ops.gemm.wqb_int8 import can_use_wqb_int8, wqb_int8


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None,
                    reason="requires idle gfx936")
@pytest.mark.parametrize("rows", [2048, 3072, 3840])
def test_wqb_keeps_lightop_quantization_and_bf16_bits(rows):
    if not getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx936"):
        pytest.skip("gfx936 required")
    from lightop.gemm_ops import gemm_w8a8_smooth
    from lightop.quant import per_token_quant_int8

    torch.manual_seed(112801 + rows)
    x = torch.randn((rows, 1280), device="cuda", dtype=torch.bfloat16)
    q, sa = per_token_quant_int8(x)
    q[::17].zero_()
    w = torch.randint(-128, 128, (32768, 1280), device="cuda", dtype=torch.int8)
    sb = torch.rand((32768, 1), device="cuda") * .02 + .001
    assert can_use_wqb_int8(q, w.t(), sa, sb, torch.bfloat16)
    status, expected = gemm_w8a8_smooth(q, w.t(), sa, sb, None, torch.bfloat16)
    assert status
    result = wqb_int8(q, w.t(), sa, sb)
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
    assert not can_use_wqb_int8(q[:1024], w.t(), sa[:1024], sb, torch.bfloat16)
    assert not can_use_wqb_int8(q, w.t(), sa, sb, torch.float16)
    assert not can_use_wqb_int8(q, w.t(), sa, sb, torch.bfloat16, bias=sb)
