"""gfx936 fused SWA page remap + V4 dequant prototype.

This removes the intermediate remapped int32 ID tensor in CP LayerSplit.
Only dynamic, sorted selected_pages and V4 are supported; callers must retain
fallback for V4.1, static padding and graph capture.
"""
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz


@triton.jit
def _fused_kernel(out_ptr, fp8_ptr, bf16_ptr, u8_ptr, ids_ptr, pages_ptr,
                   n_pages, max_pages, out_stride,
                   BYTES_PER_PAGE: tl.constexpr, PAGE_SIZE: tl.constexpr,
                   NOPE_ROPE_BYTES: tl.constexpr, S_OFFSET_BYTES: tl.constexpr,
                   DIM_NOPE: tl.constexpr, DIM_ROPE: tl.constexpr,
                   TILE: tl.constexpr, NTILES: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    loc = tl.load(ids_ptr + t).to(tl.int64)
    valid = (loc >= 0) & (loc < max_pages * PAGE_SIZE)
    page = loc // PAGE_SIZE
    off = loc - page * PAGE_SIZE
    lo = tl.zeros((), tl.int32)
    hi = n_pages
    for _ in tl.static_range(16):
        mid = (lo + hi) // 2
        p = tl.load(pages_ptr + mid.to(tl.int64), mask=mid < n_pages,
                    other=2147483647).to(tl.int64)
        right = p < page
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    mapped = lo.to(tl.int64)
    p = tl.load(pages_ptr + mapped, mask=mapped < n_pages, other=-1).to(tl.int64)
    valid = valid & (mapped < n_pages) & (p == page)
    safe_mapped = tl.minimum(mapped, tl.maximum(n_pages - 1, 0))
    page_base = safe_mapped * BYTES_PER_PAGE
    data_base = page_base + off * NOPE_ROPE_BYTES
    scale_base = page_base + S_OFFSET_BYTES + off * 8
    out_base = t * out_stride
    x = tl.arange(0, TILE).to(tl.int64)
    for tile in tl.static_range(NTILES):
        v = tl.load(fp8_ptr + data_base + tile * TILE + x,
                    mask=valid).to(tl.float32)
        s = tl.load(u8_ptr + scale_base + tile, mask=valid, other=0).to(tl.int32)
        v = tl.where(valid, v * tl.exp2((s - 127).to(tl.float32)), 0.0)
        tl.store(out_ptr + out_base + tile * TILE + x, v.to(tl.bfloat16),
                 mask=valid)
    r = tl.arange(0, DIM_ROPE).to(tl.int64)
    rv = tl.load(bf16_ptr + (data_base + DIM_NOPE) // 2 + r,
                 mask=valid, other=0)
    tl.store(out_ptr + out_base + DIM_NOPE + r, rv, mask=valid)


def fused_swa_remap_dequant(cache, token_ids, selected_pages, page_size, max_pages,
                            out=None):
    """Directly map pool IDs through selected pages and dequantize V4 KV."""
    if cache.device.type != "cuda":
        raise ValueError("HIP/CUDA tensor required")
    if token_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("token_ids must be int32/int64")
    if selected_pages.dtype not in (torch.int32, torch.int64):
        raise TypeError("selected_pages must be int32/int64")
    n = token_ids.numel()
    if out is None:
        out = torch.empty((n, 1, 512), device=cache.device, dtype=torch.bfloat16)
    if out.shape != (n, 1, 512) or out.dtype != torch.bfloat16:
        raise ValueError("out must be [N,1,512] bf16")
    if n == 0:
        return out
    out.zero_()
    if selected_pages.numel() > 65535:
        raise ValueError("selected_pages exceeds 16-step search bound")
    if selected_pages.numel() == 0:
        out.zero_()
        return out
    u8 = cache.view(torch.uint8)
    bpp = u8.shape[-1]
    if bpp < page_size * 584:
        raise ValueError("cache page too small for V4")
    fp8 = u8.view(torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn)
    bf16 = u8.view(torch.bfloat16)
    _fused_kernel[(n,)](out, fp8, bf16, u8, token_ids, selected_pages,
        selected_pages.numel(), max_pages, out.stride(0),
        BYTES_PER_PAGE=bpp, PAGE_SIZE=page_size, NOPE_ROPE_BYTES=576,
        S_OFFSET_BYTES=page_size * 576, DIM_NOPE=448, DIM_ROPE=64,
        TILE=64, NTILES=7)
    return out
