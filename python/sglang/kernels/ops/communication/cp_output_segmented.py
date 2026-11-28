"""Bounded-scratch, bit-preserving CP output permutation for gfx936.

Break long row-permutation cycles into independent short segments. A first
kernel saves the old successor row at every segment boundary. A second kernel
rotates each segment, reading the saved row for its last write. Scratch is
roughly one segment-length fraction of the full output; no full-size copy.
"""
from collections import OrderedDict
from functools import lru_cache
from threading import Lock

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=64)
def segment_plan(rows: int, cp: int, segment_length: int = 32):
    if (isinstance(segment_length, bool) or not isinstance(segment_length, int)
            or rows < 0 or cp < 1 or rows % cp or segment_length < 1):
        raise ValueError("rows must be divisible by CP; positive segment length")
    local = rows // cp
    visited = bytearray(rows)
    plan = []
    for start in range(rows):
        if visited[start]:
            continue
        cycle = []
        current = start
        while not visited[current]:
            visited[current] = 1
            cycle.append(current)
            current = current % cp * local + current // cp
        if len(cycle) <= 1:
            continue
        for offset in range(0, len(cycle), segment_length):
            length = min(segment_length, len(cycle) - offset)
            plan.append((cycle[offset], length, cycle[(offset + length) % len(cycle)]))
    return tuple(plan)


_plans = OrderedDict()
_plan_lock = Lock()


def _device_plan(rows, cp, segment_length, device):
    key = (device.index, rows, cp, segment_length)
    stream = torch.cuda.current_stream(device)
    with _plan_lock:
        cached = _plans.get(key)
        if cached is None:
            host = segment_plan(rows, cp, segment_length)
            if not host:
                return None
            value = torch.tensor(host, device=device, dtype=torch.int32)
            event = torch.cuda.Event()
            event.record(stream)
            cached = (value, event)
            _plans[key] = cached
            if len(_plans) > 32:
                _plans.popitem(last=False)
        _plans.move_to_end(key)
    value, event = cached
    stream.wait_event(event)
    value.record_stream(stream)
    return value


@triton.jit
def _save_boundaries(Src, Plan, Saved, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    segment = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    successor = tl.load(Plan + segment * 3 + 2).to(tl.int64)
    old = tl.load(Src + successor * WORDS + columns, columns < WORDS, 0)
    tl.store(Saved + segment * WORDS + columns, old, columns < WORDS)


@triton.jit
def _rotate_segments(Src, Plan, Saved, WORDS: tl.constexpr,
                     LOCAL: tl.constexpr, CP: tl.constexpr, BLOCK: tl.constexpr):
    segment = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    current = tl.load(Plan + segment * 3).to(tl.int64)
    length = tl.load(Plan + segment * 3 + 1)
    for _ in range(length - 1):
        successor = (current % CP) * LOCAL + current // CP
        old = tl.load(Src + successor * WORDS + columns, columns < WORDS, 0)
        tl.store(Src + current * WORDS + columns, old, columns < WORDS)
        current = successor
    old = tl.load(Saved + segment * WORDS + columns, columns < WORDS, 0)
    tl.store(Src + current * WORDS + columns, old, columns < WORDS)


def _interleave_on_device_(gathered, cp_size: int, *, segment_length=32):
    """Mutate the completed, exclusively owned gather and return its identity.

    Eager inference only. Current-stream dependencies must make communication
    complete. Per-call scratch has no global reuse and is safe across streams.
    All operations use integer views to preserve floating-point payload bits.
    """
    if (not gathered.is_cuda or gathered.ndim < 1 or not gathered.is_contiguous()
            or gathered.requires_grad or isinstance(cp_size, bool)
            or not isinstance(cp_size, int) or cp_size < 1
            or gathered.shape[0] % cp_size):
        raise ValueError("contiguous inference GPU tensor and divisible CP required")
    if (gathered.shape[0] >= 32768 or isinstance(segment_length, bool)
            or not isinstance(segment_length, int) or not (1 <= segment_length <= 128)):
        raise ValueError("experimental rows <32768, segment_length in [1,128]")
    if torch.cuda.is_current_stream_capturing():
        raise NotImplementedError("segmented permutation is eager-only")
    if gathered.numel() == 0 or cp_size == 1:
        return gathered
    gathered.record_stream(torch.cuda.current_stream(gathered.device))
    row_bytes = gathered.numel() * gathered.element_size() // gathered.shape[0]
    if row_bytes % 4 or gathered.data_ptr() % 4:
        raise ValueError("segmented word path requires four-byte aligned rows")
    plan = _device_plan(gathered.shape[0], cp_size, segment_length, gathered.device)
    if plan is None:
        return gathered
    words = row_bytes // 4
    src = gathered.view(torch.uint8).reshape(-1).view(torch.int32)
    saved = torch.empty((plan.shape[0], words), device=gathered.device, dtype=torch.int32)
    block = min(1024, triton.next_power_of_2(words))
    grid = (plan.shape[0], triton.cdiv(words, block))
    _save_boundaries[grid](src, plan, saved, words, block, num_warps=4)
    _rotate_segments[grid](src, plan, saved, words, gathered.shape[0] // cp_size,
                           cp_size, block, num_warps=4)
    return gathered


def interleave_cp_output_segmented_(gathered, cp_size: int, *, segment_length=32):
    """Run the two phases on the tensor's device and caller's current stream."""
    if not gathered.is_cuda:
        raise ValueError("GPU tensor required")
    with torch.cuda.device(gathered.device):
        return _interleave_on_device_(gathered, cp_size, segment_length=segment_length)
