"""gfx936 fused SWA page remap + V4 dequant prototype.

This removes the intermediate remapped int32 ID tensor in CP LayerSplit.
Only dynamic, sorted selected_pages and V4 are supported; callers must retain
fallback for V4.1, static padding and graph capture. selected_pages must be
sorted, unique and nonnegative, as produced by the LayerSplit page planner.
"""
import torch
import triton
import triton.language as tl
FUSED_MAX_ROWS = 16384
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz


@triton.jit
def _fused_kernel(out_ptr, fp8_ptr, bf16_ptr, u8_ptr, ids_ptr, pages_ptr,
                  n_tokens, n_pages: tl.constexpr, max_pages, out_stride,
                  BYTES_PER_PAGE: tl.constexpr, PAGE_SIZE: tl.constexpr,
                  NOPE_ROPE_BYTES: tl.constexpr, S_OFFSET_BYTES: tl.constexpr,
                  DIM_NOPE: tl.constexpr, DIM_ROPE: tl.constexpr,
                  BLOCK_ROWS: tl.constexpr, SEARCH_STEPS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    loc = tl.load(ids_ptr + rows, mask=rows < n_tokens, other=-1).to(tl.int64)
    valid = (rows < n_tokens) & (loc >= 0) & (loc < max_pages * PAGE_SIZE)
    safe_loc = tl.where(valid, loc, 0)
    page = safe_loc // PAGE_SIZE
    off = safe_loc % PAGE_SIZE
    lo = tl.full((BLOCK_ROWS,), 0, tl.int32)
    hi = tl.full((BLOCK_ROWS,), n_pages, tl.int32)
    for _ in tl.static_range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        active = lo < hi
        p = tl.load(pages_ptr + mid.to(tl.int64),
                    mask=active & (mid < n_pages), other=2147483647).to(tl.int64)
        right = p < page
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    mapped = lo.to(tl.int64)
    p = tl.load(pages_ptr + mapped, mask=mapped < n_pages, other=-1).to(tl.int64)
    valid &= (mapped < n_pages) & (p == page)
    data_base = tl.where(valid, mapped * BYTES_PER_PAGE + off * NOPE_ROPE_BYTES, 0)
    scale_base = tl.where(valid, mapped * BYTES_PER_PAGE + S_OFFSET_BYTES + off * 8, 0)
    x = tl.arange(0, 512)
    v = tl.load(u8_ptr + data_base[:, None] + x[None, :],
                mask=valid[:, None] & (x[None, :] < DIM_NOPE), other=0)
    v = v.to(fp8_ptr.dtype.element_ty, bitcast=True).to(tl.float32)
    s = tl.load(u8_ptr + scale_base[:, None] + x[None, :] // 64,
                mask=valid[:, None] & (x[None, :] < DIM_NOPE), other=127).to(tl.int32)
    v = v * tl.exp2((s - 127).to(tl.float32))
    tl.store(out_ptr + rows[:, None] * out_stride + x[None, :], v.to(tl.bfloat16),
             mask=(rows[:, None] < n_tokens) & (x[None, :] < DIM_NOPE))
    r = tl.arange(0, 64)
    rv = tl.load(bf16_ptr + (data_base[:, None] + DIM_NOPE) // 2 + r[None, :],
                 mask=valid[:, None], other=0)
    tl.store(out_ptr + rows[:, None] * out_stride + DIM_NOPE + r[None, :], rv,
             mask=rows[:, None] < n_tokens)


def fused_swa_remap_dequant(cache, token_ids, selected_pages, page_size, max_pages,
                            out=None):
    """Map pool IDs through sorted unique nonnegative pages and dequantize V4 KV."""
    if cache.device.type != "cuda":
        raise ValueError("HIP/CUDA tensor required")
    if token_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("token_ids must be int32/int64")
    if selected_pages.dtype not in (torch.int32, torch.int64):
        raise TypeError("selected_pages must be int32/int64")
    if page_size not in (64,) or max_pages <= 0:
        raise ValueError("only V4 page_size=64 is validated")
    if token_ids.ndim != 1 or selected_pages.ndim != 1:
        raise ValueError("IDs and selected_pages must be flat")
    tensors = (cache, token_ids, selected_pages)
    if any(t.device != cache.device or not t.is_contiguous() for t in tensors):
        raise ValueError("cache, IDs and pages must be contiguous on one device")
    if torch.cuda.is_current_stream_capturing():
        raise ValueError("fused SWA remap is eager-only")
    n = token_ids.numel()
    if out is None:
        out = torch.empty((n, 1, 512), device=cache.device, dtype=torch.bfloat16)
    if (out.shape != (n, 1, 512) or out.dtype != torch.bfloat16
            or out.device != cache.device or not out.is_contiguous()):
        raise ValueError("out must be [N,1,512] bf16")
    if n == 0:
        return out
    if n > FUSED_MAX_ROWS:
        raise ValueError("fused SWA remap is capped at 16384 rows per chunk")
    if selected_pages.numel() > 65535:
        raise ValueError("selected_pages exceeds 16-step search bound")
    if selected_pages.numel() == 0:
        out.zero_()
        return out
    u8 = cache.view(torch.uint8)
    if u8.ndim != 2 or u8.shape[0] < selected_pages.numel():
        raise ValueError("cache must contain all compact staging pages")
    bpp = u8.stride(0)
    if bpp < page_size * 584 or bpp % 2:
        raise ValueError("cache page too small for V4")
    fp8 = u8.view(torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn)
    bf16 = u8.view(torch.bfloat16)
    _fused_kernel[(triton.cdiv(n, 8),)](out, fp8, bf16, u8, token_ids, selected_pages,
        n, selected_pages.numel(), max_pages, out.stride(0),
        BYTES_PER_PAGE=bpp, PAGE_SIZE=page_size, NOPE_ROPE_BYTES=576,
        S_OFFSET_BYTES=page_size * 576, DIM_NOPE=448, DIM_ROPE=64,
        BLOCK_ROWS=8, SEARCH_STEPS=selected_pages.numel().bit_length(), num_warps=4)
    return out
