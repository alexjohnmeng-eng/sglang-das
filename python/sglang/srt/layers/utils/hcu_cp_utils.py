"""Legacy prefill CP helpers retained for HIP, NPU, and MUSA callers."""

import logging
from dataclasses import dataclass
from itertools import accumulate
from typing import List

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.layers.dp_attention import (
    _tbo_event,
    attn_cp_all_gather_into_tensor,
    attn_cp_overlap_all_gather_into_tensor,
    is_allocation_symmetric,
)
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.runtime_context import (
    get_parallel,
    uses_mla_backend,
)


@dataclass
class ContextParallelMetadata:
    # Layout lists have length bs * cp_segment_num (= bs * 2 * cp_size).
    split_list: List[int] = None
    zigzag_index: List[int] = None
    cp_reverse_index: List[int] = None
    reverse_split_len: List[int] = None

    # Per-rank-aggregate lists have length cp_size.
    # max_rank_len is a list of cp_size copies of max(per_rank_actual_token),
    # kept as a list for torch.split() bucket sizes.
    per_rank_actual_token: List[int] = None
    max_rank_len: List[int] = None
    # Cached real-row bound for legacy interleave MoE dispatch (not CP-v2).
    moe_local_token_count: torch.Tensor = None

    # Per-sequence FlashAttention tensors (shape [bs] or [bs+1]).
    kv_len_prev_tensor: torch.Tensor = None  # [bs] int32 CUDA
    kv_len_next_tensor: torch.Tensor = None  # [bs] int32 CUDA
    actual_seq_q_prev_tensor: torch.Tensor = None  # [bs] int32 CUDA
    actual_seq_q_next_tensor: torch.Tensor = None  # [bs] int32 CUDA
    cu_seqlens_q_prev_tensor: torch.Tensor = None  # [bs+1] int32 CUDA
    cu_seqlens_q_next_tensor: torch.Tensor = None  # [bs+1] int32 CUDA

    # Scalars derived from the per-sequence lists above.
    total_q_prev_tokens: int = 0
    total_q_next_tokens: int = 0
    max_seqlen_q_prev: int = 0
    max_seqlen_q_next: int = 0

    # Per-seq CPU lists (useful for NSA indexer and diagnostics).
    kv_len_prev_list: List[int] = None
    kv_len_next_list: List[int] = None
    actual_seq_q_prev_list: List[int] = None
    actual_seq_q_next_list: List[int] = None

    # Aggregate sum of extend_seq_lens across the batch.
    total_seq_lens: int = 0
    bs: int = 1


def is_prefill_context_parallel_enabled():
    return get_parallel().enable_prefill_context_parallel


def is_mla_prefill_cp_enabled() -> bool:
    return get_parallel().enable_prefill_context_parallel and uses_mla_backend()


def mla_use_prefill_cp(forward_batch, mla_enable_prefill_cp=None):
    if mla_enable_prefill_cp is None:
        mla_enable_prefill_cp = is_mla_prefill_cp_enabled()
    return (
        forward_batch.attn_cp_metadata is not None
        and mla_enable_prefill_cp
        and forward_batch.forward_mode.is_context_parallel_extend()
    )


def can_cp_split(seq_len: int, cp_size: int, forward_batch):
    # Base conditions: CP must be enabled, size > 1, and this must be a
    # CP-extend (prefill) step. The seq_len // (cp_size * 2) check ensures
    # the load-balancing split into 2 * cp_size blocks is non-degenerate.
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    cur_cp_seq_len = seq_len // (cp_size * 2)
    if not (
        cur_cp_seq_len != 0
        and cp_size > 1
        # prepare_context_parallel_metadata hard-codes bs_per_cp_group = 1;
        # guard explicitly to avoid silent mis-partitioning under continuous batching.
        and forward_batch.forward_mode.is_context_parallel_extend()
        # is_context_parallel_extend() returns True for MIXED (prefill+decode
        # in one step), but the zigzag split only makes sense on pure extend.
        and forward_batch.forward_mode != ForwardMode.MIXED
        and is_prefill_context_parallel_enabled()
    ):
        return False

    # Per-sequence guards for bs > 1. Every sequence must be long enough for
    # the 2*cp_size-way split. A sub-threshold request reaching this point
    # means the scheduler failed to filter it out and a silent non-CP
    # fallback would have masked the bug -- raise instead. Per-sequence
    # radix-cache prefix is supported: prefix is baked into kv_len_prev/next
    # via prefix_offsets[s] inside prepare_context_parallel_metadata.
    extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if extend_lens is None:
        return True

    cp_min = cp_size * 2
    for L in extend_lens:
        if L < cp_min:
            # A sub-threshold request cannot be zigzag-split into 2*cp_size
            # blocks; fall back to a normal (non-CP) prefill for this batch
            # instead of failing. Happens e.g. when a radix-cache prefix hit
            # leaves only a few unique extend tokens.
            return False

    return True


def cp_split_and_rebuild_data(forward_batch, input_: torch.Tensor):
    from sglang.srt.layers.attention.dsa.utils import (
        dsa_cp_round_robin_split_data,
        is_dsa_prefill_cp_round_robin_split,
    )

    if is_dsa_prefill_cp_round_robin_split():
        cp_size = get_parallel().attn_cp_size
        assert input_.shape[0] % cp_size == 0, (
            f"Expect input shape 0 can divided by cp size, but got input shape {input_.shape}, cp size {cp_size}"
        )
        return dsa_cp_round_robin_split_data(input_)

    input_list = list(
        torch.split(input_, forward_batch.attn_cp_metadata.split_list, dim=0)
    )
    result = torch.cat(
        [input_list[i] for i in forward_batch.attn_cp_metadata.zigzag_index], dim=0
    ).view(-1, input_.shape[-1])
    return result


def cp_split_and_rebuild_position(forward_batch, positions: torch.Tensor):
    from sglang.srt.layers.attention.dsa.utils import (
        dsa_cp_round_robin_split_data,
        is_dsa_prefill_cp_round_robin_split,
    )

    if is_dsa_prefill_cp_round_robin_split():
        cp_size = get_parallel().attn_cp_size
        assert positions.shape[0] % cp_size == 0, (
            f"Expect positions shape 0 can divided by cp size, but got positions shape {positions.shape}, "
            f"cp size {cp_size}"
        )
        return dsa_cp_round_robin_split_data(positions)

    position_id_list = list(
        torch.split(positions, forward_batch.attn_cp_metadata.split_list, dim=-1)
    )
    positions = torch.cat(
        [position_id_list[i] for i in forward_batch.attn_cp_metadata.zigzag_index],
        dim=-1,
    )
    return positions


def cp_round_robin_input_ids(input_ids):
    """
    input input_ids:
    rank0~7: 0,1,2,3,4,5,...

    output input_ids:
    a2a none:
    rank0~7: 0,8,16,...,1,9,17,...,2,10,18,...

    not a2a none:
    rank0: 0,8,16,...
    rank1: 1,9,17,...
    rank2: 2,10,18,...
    ...
    """
    cp_size = get_parallel().attn_cp_size
    cp_rank = get_parallel().attn_cp_rank
    if get_moe_a2a_backend().is_none():
        input_ids = input_ids.reshape(-1, cp_size).T.flatten()
    else:
        input_ids = input_ids[cp_rank::cp_size].contiguous()
    return input_ids


def cp_all_gather_reorganized_into_tensor(input_tensor, cp_size, forward_batch, stream):
    """
    Allgather communication for context_parallel(kv_cache, index_k, hidden_states).
    This implementation mainly consists of three parts:
    Step 1, padding the input shape to unify the shape for allgather communication (the shape must be the same).
    Step 2, synchronized allgather communication.
    Step 3, removing the padding and reassembling the data according to the actual tokens.
    """
    max_len = forward_batch.attn_cp_metadata.max_rank_len[0]
    pad_size = max_len - input_tensor.shape[0]
    if pad_size > 0:
        input_tensor = F.pad(
            input_tensor, (0, 0, 0, pad_size), mode="constant", value=0
        )
    group = get_parallel().attn_cp_group
    with use_symmetric_memory(group, disabled=not is_allocation_symmetric()):
        input_tensor_full = torch.empty(
            max_len * cp_size,
            input_tensor.shape[1],
            device=input_tensor.device,
            dtype=input_tensor.dtype,
        )

    group.all_gather_into_tensor(input_tensor_full, input_tensor)

    outputs_list_max = list(
        torch.split(
            input_tensor_full, forward_batch.attn_cp_metadata.max_rank_len, dim=0
        )
    )
    outputs = torch.cat(
        [
            outputs_list_max[index][:per_rank_len]
            for index, per_rank_len in enumerate(
                forward_batch.attn_cp_metadata.per_rank_actual_token
            )
        ],
        dim=0,
    )

    return outputs


def cp_all_gather_reorganized_into_tensor_kv_cache(
    input_tensor, cp_size, forward_batch, stream
):
    """
    Allgather communication for context_parallel KV cache.
    Handles multi-dimensional tensors (e.g., [seq_len, num_heads, head_dim]).
    """
    max_len = forward_batch.attn_cp_metadata.max_rank_len[0]
    pad_size = max_len - input_tensor.shape[0]
    if pad_size > 0:
        # Pad the first dimension (seq_len). F.pad expects padding in reverse dimension order.
        # For n dimensional tensor, we need 2*n values: (last_dim_left, last_dim_right, ..., first_dim_left, first_dim_right)
        # To pad only the first dimension: [0, 0] * (ndim - 1) + [0, pad_size]
        padding = [0, 0] * (input_tensor.ndim - 1) + [0, pad_size]
        input_tensor = F.pad(input_tensor, padding, mode="constant", value=0)

    # Create output tensor with proper shape for all dimensions
    group = get_parallel().attn_cp_group
    with use_symmetric_memory(group, disabled=not is_allocation_symmetric()):
        input_tensor_full = torch.empty(
            max_len * cp_size,
            *input_tensor.shape[1:],
            device=input_tensor.device,
            dtype=input_tensor.dtype,
        )

    group.all_gather_into_tensor(input_tensor_full, input_tensor)

    outputs_list_max = list(
        torch.split(
            input_tensor_full, forward_batch.attn_cp_metadata.max_rank_len, dim=0
        )
    )
    outputs = torch.cat(
        [
            outputs_list_max[index][:per_rank_len]
            for index, per_rank_len in enumerate(
                forward_batch.attn_cp_metadata.per_rank_actual_token
            )
        ],
        dim=0,
    )

    return outputs


def cp_all_gather_rerange_launch(input_tensor, cp_size, comm_stream, event_key):
    """Start a round-robin CP all-gather on `comm_stream`; do NOT wait for it.

    Pair with cp_all_gather_rerange_finish(). Splitting launch from wait is the
    only way an attention-side CP gather can overlap anything: the collectives
    inside op_attn are consumed a few statements later, so issuing and waiting
    at the same point just moves the queue (measured in perf_sweep_report §4.6).

    The handle keeps both buffers alive until finish(); without that reference
    the allocator can hand the input block back to the compute stream before the
    comm-stream kernel has read it.
    """
    from sglang.srt.distributed.parallel_state import get_attn_cp_overlap_group

    group = get_attn_cp_overlap_group()
    assert group is not get_parallel().attn_cp_group, (
        "the comm-stream path needs the duplicate attn_cp_overlap communicator; "
        "driving one communicator from two streams deadlocks RCCL"
    )

    input_tensor = input_tensor.contiguous()
    with use_symmetric_memory(group, disabled=not is_allocation_symmetric()):
        output_tensor = input_tensor.new_empty(
            (input_tensor.shape[0] * cp_size, *input_tensor.shape[1:]),
        )
    comm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(comm_stream):
        attn_cp_overlap_all_gather_into_tensor(output_tensor, input_tensor)
        event = _tbo_event(event_key)
        event.record(comm_stream)
    return (output_tensor, input_tensor, event, cp_size)


def _use_inplace_cp_output(tensor):
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_hcu

    return (
        envs.SGLANG_DSV4_CP_OUTPUT_INPLACE.get()
        and is_hcu()
        and not (tensor.is_cuda and torch.cuda.is_current_stream_capturing())
    )


def _interleave_cp_output(output_tensor, cp_size):
    """Reorder an exclusively owned, completed gather without a second buffer.

    The optional LightOp kernel rotates disjoint row cycles in place. The
    communication must finish before mutation; no consumer may retain the
    original rank-major layout. Only the ordinary equal-share interleave path
    uses this helper. Bounded-replay gather_index retains its compact selection.
    """
    if _use_inplace_cp_output(output_tensor):
        import os
        rows = output_tensor.shape[0]
        # Power-of-two rows already use LightOp's efficient short-cycle kernel.
        # The measured non-power-of-two CP8 shapes can otherwise contain cycles
        # thousands of rows long. Bound scratch to one saved row per short segment.
        if (
            os.getenv("SGLANG_DSV41_CP_OUTPUT_SEGMENTED", "0") == "1"
            and cp_size == 8
            and rows in (24576, 30720)
            and output_tensor.dtype == torch.bfloat16
            and output_tensor.is_contiguous()
            and output_tensor.numel() // rows in (512, 5120, 15360)
            and not output_tensor.requires_grad
            and output_tensor.data_ptr() % 4 == 0
            and torch.cuda.get_device_properties(output_tensor.device).gcnArchName.split(":")[0] == "gfx936"
        ):
            from sglang.kernels.ops.communication.cp_output_segmented import (
                interleave_cp_output_segmented_,
            )
            return interleave_cp_output_segmented_(output_tensor, cp_size)
        # Non-power-of-two tail chunks (e.g. 11962, 8022 rows) miss LightOp's
        # short_cycles path and fall into serial general_cycles (2.75-7.0 ms/call).
        # Out-of-place transpose+reshape is ~0.05 ms and bit-exact.
        if (
            rows > 0
            and (rows & (rows - 1)) != 0
            and rows <= 16384
            and os.getenv("SGLANG_DSV41_CP_OUTPUT_OUTOFPLACE_NONPOT", "1") == "1"
        ):
            out_shape = output_tensor.shape
            return (
                output_tensor.view(cp_size, -1, *out_shape[1:])
                .transpose(0, 1)
                .reshape(out_shape)
            )
        from lightop.attention.cp_output import interleave_cp_output_

        return interleave_cp_output_(output_tensor, cp_size)
    out_shape = output_tensor.shape
    return (
        output_tensor.view(cp_size, -1, *out_shape[1:])
        .transpose(0, 1)
        .reshape(out_shape)
    )


def cp_all_gather_rerange_finish(handle):
    """Wait for a launched gather on the current stream, then rerange."""
    output_tensor, _keepalive, event, cp_size = handle
    torch.cuda.current_stream().wait_event(event)
    return _interleave_cp_output(output_tensor, cp_size)



_HCU_IPC_CP_WORKSPACE = None
_HCU_IPC_CP_FAILED = False


def _init_hip_ipc_buffers_collective(group, data_bytes: int, sig_bytes: int, w4a8_ext):
    """Allocate and exchange HIP-IPC data + signal buffers with collective failure rollback."""
    import torch.distributed as dist
    from megamoe import _C

    world_size = group.world_size
    rank = group.rank_in_group
    cpu_group = group.cpu_group

    buf_tensor = None
    buf_ptr = 0
    buf_handle = None
    peer_ptrs = None
    sig_ptr = 0
    sig_handle = None
    sig_ptrs = None

    def _cleanup():
        nonlocal buf_tensor
        if sig_ptrs is not None:
            remote = [p for i, p in enumerate(sig_ptrs) if i != rank and p]
            if remote:
                try:
                    _C.close_hip_ipc_handles(remote)
                except Exception:
                    pass
        if peer_ptrs is not None:
            remote = [p for i, p in enumerate(peer_ptrs) if i != rank and p]
            if remote:
                try:
                    _C.close_hip_ipc_handles(remote)
                except Exception:
                    pass
        try:
            dist.barrier(group=cpu_group)
        except Exception:
            pass
        buf_tensor = None
        if sig_ptr:
            try:
                _C.free_hip_ipc_signal_buffer(sig_ptr)
            except Exception:
                pass
        if buf_ptr:
            try:
                _C.free_hip_ipc_buffer(buf_ptr)
            except Exception:
                pass

    # Step 1: allocate local data buffer
    err = None
    try:
        buf_tensor, buf_ptr, buf_handle = _C.allocate_hip_ipc_buffer(data_bytes)
    except Exception as exc:
        err = f"rank {rank} allocate_hip_ipc_buffer: {exc}"
    gathered = [None] * world_size
    dist.all_gather_object(gathered, (buf_handle, err), group=cpu_group)
    errs = [e for _, e in gathered if e is not None]
    if errs:
        _cleanup()
        raise RuntimeError("; ".join(errs))
    handles = [h for h, _ in gathered]

    # Step 2: open peer data handles
    err = None
    try:
        peer_ptrs = _C.open_hip_ipc_handles(handles, rank)
        peer_ptrs[rank] = buf_ptr
    except Exception as exc:
        err = f"rank {rank} open_hip_ipc_handles(data): {exc}"
    open_errs = [None] * world_size
    dist.all_gather_object(open_errs, err, group=cpu_group)
    errs = [e for e in open_errs if e is not None]
    if errs:
        _cleanup()
        raise RuntimeError("; ".join(errs))

    # Step 3: allocate and zero local signal buffer
    err = None
    try:
        sig_ptr, sig_handle = _C.allocate_hip_ipc_signal_buffer(sig_bytes)
        w4a8_ext.ipc_zero_ptr(sig_ptr, sig_bytes)
    except Exception as exc:
        err = f"rank {rank} allocate_hip_ipc_signal_buffer: {exc}"
    gathered_sig = [None] * world_size
    dist.all_gather_object(gathered_sig, (sig_handle, err), group=cpu_group)
    errs = [e for _, e in gathered_sig if e is not None]
    if errs:
        _cleanup()
        raise RuntimeError("; ".join(errs))
    sig_handles = [h for h, _ in gathered_sig]

    # Step 4: open peer signal handles
    err = None
    try:
        sig_ptrs = _C.open_hip_ipc_handles(sig_handles, rank)
        sig_ptrs[rank] = sig_ptr
    except Exception as exc:
        err = f"rank {rank} open_hip_ipc_handles(sig): {exc}"
    sig_open_errs = [None] * world_size
    dist.all_gather_object(sig_open_errs, err, group=cpu_group)
    errs = [e for e in sig_open_errs if e is not None]
    if errs:
        _cleanup()
        raise RuntimeError("; ".join(errs))

    torch.cuda.synchronize()
    dist.barrier(group=cpu_group)
    return buf_tensor, peer_ptrs, sig_ptrs, sig_ptr


class _HcuIpcCpWorkspace:
    """Static ping-pong HIP-IPC workspace for single-node 8-rank CP AllGather+Interleave."""

    def __init__(self, cp_group, slot_bytes: int):
        from megamoe.dcu_megamoe_opt import w4a8_ext

        self._ext = w4a8_ext
        self.cp_group = cp_group
        self.cp_size = cp_group.world_size
        self.cp_rank = cp_group.rank_in_group
        self.slot_bytes = slot_bytes
        self.seq_id = 0

        self.buf_tensor, peer_ptrs, sig_ptrs, sig_ptr = _init_hip_ipc_buffers_collective(
            cp_group, 2 * slot_bytes, 256, w4a8_ext
        )
        dev = self.buf_tensor.device
        self._peer_ptrs_raw = peer_ptrs
        self._sig_ptrs_raw = sig_ptrs
        self._sig_ptr_local = sig_ptr
        self.peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        self.sig_ptrs = torch.tensor(sig_ptrs, dtype=torch.int64, device=dev)

    def all_gather(self, input_tensor: torch.Tensor, *, interleave: bool) -> torch.Tensor:
        out = input_tensor.new_empty(
            (input_tensor.shape[0] * self.cp_size, *input_tensor.shape[1:])
        )
        if input_tensor.shape[0] == 0:
            return out
        self.seq_id += 1
        in_arg = (
            input_tensor
            if (
                (input_tensor.data_ptr() & 3) == 0
                and (
                    input_tensor.is_contiguous()
                    or (
                        input_tensor.ndim == 2
                        and input_tensor.stride(1) == 1
                        and input_tensor.stride(0) >= input_tensor.shape[1]
                        and ((input_tensor.stride(0) * input_tensor.element_size()) & 3) == 0
                    )
                )
            )
            else input_tensor.clone(memory_format=torch.contiguous_format)
        )
        self._ext.ipc_cp_all_gather(
            in_arg,
            out,
            self.peer_ptrs,
            self.sig_ptrs,
            self.slot_bytes,
            self.cp_rank,
            self.cp_size,
            self.seq_id,
            interleave,
        )
        return out


def try_hcu_ipc_cp_all_gather(
    input_tensor: torch.Tensor, cp_size: int, *, interleave: bool
):
    global _HCU_IPC_CP_WORKSPACE, _HCU_IPC_CP_FAILED
    import os

    if (
        _HCU_IPC_CP_FAILED
        or cp_size != 8
        or os.getenv("SGLANG_HCU_IPC_CP_COMM", "0") != "1"
        or not input_tensor.is_cuda
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    rows = input_tensor.shape[0]
    if rows == 0:
        return input_tensor.new_empty((0, *input_tensor.shape[1:]))
    nbytes = input_tensor.nbytes
    row_bytes = nbytes // rows
    slot_bytes = int(os.getenv("SGLANG_HCU_IPC_CP_SLOT_MB", "24")) * 1024 * 1024
    if nbytes > slot_bytes or (row_bytes % 4 != 0):
        return None
    if _HCU_IPC_CP_WORKSPACE is None:
        try:
            cp_group = get_parallel().attn_cp_group
            if cp_group.world_size != 8:
                _HCU_IPC_CP_FAILED = True
                return None
            _HCU_IPC_CP_WORKSPACE = _HcuIpcCpWorkspace(cp_group, slot_bytes)
        except Exception as exc:
            logger.warning("HCU IPC CP workspace init failed, falling back to NCCL: %s", exc)
            _HCU_IPC_CP_FAILED = True
            return None
    if nbytes > _HCU_IPC_CP_WORKSPACE.slot_bytes:
        return None
    return _HCU_IPC_CP_WORKSPACE.all_gather(input_tensor, interleave=interleave)



_HCU_IPC_EMBED_WORKSPACE = None
_HCU_IPC_EMBED_FAILED = False


class _HcuIpcEmbedWorkspace:
    """Static HIP-IPC workspace for direct 8-rank VocabParallelEmbedding ReduceScatter."""

    def __init__(self, tp_group, buf_bytes: int):
        from megamoe.dcu_megamoe_opt import w4a8_ext

        self._ext = w4a8_ext
        self.tp_size = tp_group.world_size
        self.tp_rank = tp_group.rank_in_group
        self.buf_bytes = buf_bytes
        self.seq_id = 0

        self.buf_tensor, peer_ptrs, sig_ptrs, sig_ptr = _init_hip_ipc_buffers_collective(
            tp_group, buf_bytes, 256, w4a8_ext
        )
        dev = self.buf_tensor.device
        self._peer_ptrs_raw = peer_ptrs
        self._sig_ptrs_raw = sig_ptrs
        self._sig_ptr_local = sig_ptr
        self.peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=dev)
        self.sig_ptrs = torch.tensor(sig_ptrs, dtype=torch.int64, device=dev)

    def embed_scatter(self, embed_tokens, input_ids: torch.Tensor) -> torch.Tensor:
        n_local = input_ids.shape[0] // self.tp_size
        weight = embed_tokens.weight
        out = torch.empty(
            (n_local, weight.shape[1]),
            dtype=weight.dtype,
            device=weight.device,
        )
        if n_local == 0:
            return out
        si = embed_tokens.shard_indices
        self.seq_id += 1
        self._ext.ipc_vocab_embed_scatter_bf16(
            input_ids.contiguous(),
            weight,
            out,
            self.peer_ptrs,
            self.sig_ptrs,
            self.buf_bytes,
            si.org_vocab_start_index,
            si.org_vocab_end_index,
            si.num_org_vocab_padding,
            si.added_vocab_start_index,
            si.added_vocab_end_index,
            self.tp_rank,
            self.tp_size,
            self.seq_id,
        )
        return out


def try_hcu_ipc_vocab_embed_rs(embed_tokens, input_ids: torch.Tensor, cp_size: int):
    global _HCU_IPC_EMBED_WORKSPACE, _HCU_IPC_EMBED_FAILED
    import os
    from sglang.srt.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    if (
        _HCU_IPC_EMBED_FAILED
        or cp_size != 8
        or os.getenv("SGLANG_HCU_IPC_EMBED_RS", "0") != "1"
        or not input_ids.is_cuda
        or input_ids.dtype not in (torch.int32, torch.int64)
        or torch.cuda.is_current_stream_capturing()
        or not isinstance(getattr(embed_tokens, "quant_method", None), UnquantizedEmbeddingMethod)
        or getattr(embed_tokens, "output_dtype", None) not in (None, torch.bfloat16)
    ):
        return None
    weight = getattr(embed_tokens, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or (weight.shape[1] % 8 != 0)
    ):
        return None
    n_local = input_ids.shape[0] // cp_size
    out_bytes = n_local * weight.shape[1] * 2
    buf_bytes = int(os.getenv("SGLANG_HCU_IPC_EMBED_BUF_MB", "24")) * 1024 * 1024
    if out_bytes > buf_bytes:
        return None
    if _HCU_IPC_EMBED_WORKSPACE is None:
        try:
            tp_group = get_parallel().tp_group
            if tp_group.world_size != 8:
                _HCU_IPC_EMBED_FAILED = True
                return None
            _HCU_IPC_EMBED_WORKSPACE = _HcuIpcEmbedWorkspace(tp_group, buf_bytes)
        except Exception as exc:
            logger.warning("HCU IPC embed workspace init failed, falling back to NCCL: %s", exc)
            _HCU_IPC_EMBED_FAILED = True
            return None
    if out_bytes > _HCU_IPC_EMBED_WORKSPACE.buf_bytes:
        return None
    return _HCU_IPC_EMBED_WORKSPACE.embed_scatter(embed_tokens, input_ids)


def cp_all_gather_rerange_output(
    input_tensor, cp_size, forward_batch, stream, *, chunk_large_output=False
):
    """
    # for in-seq-split
    |   +-----------before allgather------------+|
    |   | dp_atten_tp0: block0, block7 |
    |   | dp_atten_tp1: block1, block6 |
    |   | dp_atten_tp2: block2, block5 |
    |   | dp_atten_tp3: block3, block4 |
    |
    |   +----------before rerange---------------+|
    | block0 | block7 | block1 | block6 | block2 | block5 | block3 | block4 |
    |
    |   +--------------result-------------------+
    | block0 | block1 | block2 | block3 | block4 | block5 | block6 | block7 |
    |   +-------------------------+

    # for round-robin-split
    |   +-----------before allgather------------+|
    | dp_atten_tp0: token0, token4, token8, token12, token16, ... |
    | dp_atten_tp1: token1, token5, token9, token13, token17, ... |
    | dp_atten_tp2: token2, token6, token10, token14, token18, ... |
    | dp_atten_tp3: token3, token7, token11, token15, token19, ... |
    |
    |   +--------------result-------------------+
    | token0, token1, token2, token3, token4, token5, token6, token7, ...
    |   +-------------------------+
    """
    from sglang.srt.layers.attention.dsa.utils import (
        is_dsa_prefill_cp_round_robin_split,
    )

    if is_dsa_prefill_cp_round_robin_split():
        gather_index = getattr(forward_batch.attn_cp_metadata, "gather_index", None)
        if (
            chunk_large_output
            and input_tensor.ndim == 2
            and gather_index is None
            and not _use_inplace_cp_output(input_tensor)
        ):
            from sglang.srt.layers.cp.interleave import (
                _gather_interleaved_tensor_chunked,
                _HCU_GATHER_CHUNK_THRESHOLD_BYTES,
            )

            rows = input_tensor.shape[0]
            if input_tensor.numel() * cp_size * input_tensor.element_size() >= (
                _HCU_GATHER_CHUNK_THRESHOLD_BYTES
            ):
                # Legacy shards already include CP padding; preserve every row.
                return _gather_interleaved_tensor_chunked(
                    input_tensor, cp_size, rows, rows, rows * cp_size
                )
        ipc_out = try_hcu_ipc_cp_all_gather(
            input_tensor, cp_size, interleave=(gather_index is None)
        )
        if ipc_out is not None:
            if gather_index is not None:
                return ipc_out[gather_index]
            return ipc_out
        with use_symmetric_memory(
            get_parallel().attn_cp_group, disabled=not is_allocation_symmetric()
        ):
            output_tensor = input_tensor.new_empty(
                (input_tensor.shape[0] * cp_size, *input_tensor.shape[1:]),
            )
        attn_cp_all_gather_into_tensor(
            output_tensor,
            input_tensor,
        )
        if gather_index is not None:
            # Decoder SWA bounded replay tail (interleave layout): ranks hold uneven,
            # padded shares, so map the rank-major rows straight to global tail order.
            return output_tensor[gather_index]
        return _interleave_cp_output(output_tensor, cp_size)

    # TODO: Do we need to remove the padding here?
    bs_seq_len, hidden_size = input_tensor.shape
    output_tensor = cp_all_gather_reorganized_into_tensor(
        input_tensor,
        cp_size,
        forward_batch,
        stream,
    )
    outputs_list = list(
        torch.split(
            output_tensor, forward_batch.attn_cp_metadata.reverse_split_len, dim=0
        )
    )
    output_tensor = torch.cat(
        [outputs_list[i] for i in forward_batch.attn_cp_metadata.cp_reverse_index],
        dim=0,
    )
    output_tensor = output_tensor.view(-1, hidden_size)
    return output_tensor


def cp_all_gather_rerange_kv_cache(input_tensor, cp_size, forward_batch, stream):
    """
    Allgather and reorganize KV cache from all ranks in context parallel group.

    # for in-seq-split
    |   +-----------before allgather------------+|
    |   | dp_atten_tp0: block0, block7 |
    |   | dp_atten_tp1: block1, block6 |
    |   | dp_atten_tp2: block2, block5 |
    |   | dp_atten_tp3: block3, block4 |
    |
    |   +----------before rerange---------------+|
    | block0 | block7 | block1 | block6 | block2 | block5 | block3 | block4 |
    |
    |   +--------------result-------------------+
    | block0 | block1 | block2 | block3 | block4 | block5 | block6 | block7 |
    |   +-------------------------+
    """
    output_tensor = cp_all_gather_reorganized_into_tensor_kv_cache(
        input_tensor,
        cp_size,
        forward_batch,
        stream,
    )
    outputs_list = list(
        torch.split(
            output_tensor, forward_batch.attn_cp_metadata.reverse_split_len, dim=0
        )
    )
    output_tensor = torch.cat(
        [outputs_list[i] for i in forward_batch.attn_cp_metadata.cp_reverse_index],
        dim=0,
    )
    # No need to reshape - output_tensor already has the correct shape [seq_len, ...]
    return output_tensor


def cp_allgather_and_save_kv_cache(forward_batch, layer, k, v, cp_size, swa_loc=None):
    """
    Allgather KV cache from all CP ranks and write the full result
    into each rank's local memory pool.

    swa_loc is the pre-translated full->SWA write target for hybrid SWA pools.
    """
    cache_loc = (
        forward_batch.out_cache_loc
        if not layer.is_cross_attention
        else forward_batch.encoder_out_cache_loc
    )

    k = k.contiguous()
    v = v.contiguous()

    key_cache_full = cp_all_gather_rerange_kv_cache(
        k, cp_size, forward_batch, torch.cuda.current_stream()
    )
    value_cache_full = cp_all_gather_rerange_kv_cache(
        v, cp_size, forward_batch, torch.cuda.current_stream()
    )

    get_token_to_kv_pool().set_kv_buffer(
        layer,
        KVWriteLoc(cache_loc, swa_loc),
        key_cache_full,
        value_cache_full,
        layer.k_scale,
        layer.v_scale,
    )


def prepare_context_parallel_metadata(
    kv_len,
    cp_rank,
    cp_size,
    seqs_len,
    extend_seqs_len=None,
    device="cuda",
):
    from sglang.srt.layers.attention.dsa.utils import (
        is_dsa_prefill_cp_round_robin_split,
    )

    if is_dsa_prefill_cp_round_robin_split():
        return ContextParallelMetadata()

    """prepare_input_dp_with_cp_dsa-zigzag index
    Example (DP_ATTENT_TP == CP_SIZE == 4, single sequence):
        block0 | block1 | block2 | block3 | block4 | block5 | block6 | block7
        rank 0: block0, block7
        rank 1: block1, block6
        rank 2: block2, block5
        rank 3: block3, block4
    For bs > 1, each sequence is split into cp_segment_num = 2 * cp_size
    blocks independently; per-rank layout becomes:
        [s0.block_r, s1.block_r, ..., s_{bs-1}.block_r,
         s0.block_{2*cp_size-1-r}, ..., s_{bs-1}.block_{2*cp_size-1-r}]
    i.e. all prev blocks first, then all next blocks -- so torch.split at
    total_q_prev_tokens cleanly separates them.
    """
    assert extend_seqs_len is not None
    extend_seqs_len = [int(x) for x in extend_seqs_len]

    # Update the extend_seqs_len to the padded length.
    pad_len = int(kv_len) - sum(extend_seqs_len)
    if pad_len > 0:
        extend_seqs_len[-1] += pad_len
        if seqs_len is not None and len(seqs_len) == len(extend_seqs_len):
            seqs_len = list(seqs_len)
            seqs_len[-1] += pad_len

    bs = len(extend_seqs_len)
    cp_segment_num = cp_size * 2

    # Prefix offset (radix cache hit length) per sequence. For non-NSA
    # (FlashAttention) the prefix is baked into kv_len_prev/next via
    # prefix_offsets[s] below, so cache_seqlens correctly covers the cached
    # prefix. NSA leaves bare cumulatives so its indexer can re-add the
    # offset itself.
    if seqs_len is not None and len(seqs_len) == bs:
        prefix_offsets = [
            max(int(seqs_len[s]) - extend_seqs_len[s], 0) for s in range(bs)
        ]
    else:
        prefix_offsets = [0] * bs

    # Per-sequence block sizes: first (L % cp_segment_num) blocks get +1.
    per_seq_block_sizes: List[List[int]] = []
    split_list: List[int] = []
    for s in range(bs):
        L = extend_seqs_len[s]
        base = L // cp_segment_num
        rem = L % cp_segment_num
        blk = [base + 1 if i < rem else base for i in range(cp_segment_num)]
        per_seq_block_sizes.append(blk)
        split_list.extend(blk)

    # Per-rank aggregate: this rank owns block r and block (2*cp_size-1-r)
    # of every sequence.
    per_rank_actual_token = [0] * cp_size
    for r in range(cp_size):
        total = 0
        for s in range(bs):
            total += (
                per_seq_block_sizes[s][r]
                + per_seq_block_sizes[s][cp_segment_num - 1 - r]
            )
        per_rank_actual_token[r] = total
    max_single_rank = max(per_rank_actual_token) if per_rank_actual_token else 0
    # Kept as cp_size copies so downstream torch.split(x, max_rank_len) still
    # works directly. All entries intentionally identical.
    max_rank_len = [max_single_rank] * cp_size

    # Zigzag index selecting which of split_list's bs * cp_segment_num pieces
    # this rank owns, in the order [all_prevs, all_nexts].
    zigzag_index = list(
        range(cp_rank, cp_rank + bs * cp_segment_num, cp_segment_num)
    ) + list(
        range(
            cp_segment_num - cp_rank - 1,
            bs * cp_segment_num,
            cp_segment_num,
        )
    )

    # Reverse index: given the post-allgather concatenation
    #   [rank0_prevs_all_seqs, rank0_nexts_all_seqs,
    #    rank1_prevs_all_seqs, rank1_nexts_all_seqs, ...]
    # produce a permutation that restores [s0_b0..s0_bN, s1_b0..s1_bN, ...].
    cp_reverse_index: List[int] = []
    for batch_id in range(bs):
        cp_reverse_index.extend(
            list(range(batch_id, cp_segment_num * bs, 2 * bs))
            + list(
                range(
                    (cp_segment_num - 1) * bs + batch_id,
                    0,
                    -2 * bs,
                )
            )
        )

    # Split sizes matching the post-allgather concatenation order above.
    reverse_split_len: List[int] = []
    for r in range(cp_size):
        for s in range(bs):
            reverse_split_len.append(per_seq_block_sizes[s][r])
        for s in range(bs):
            reverse_split_len.append(per_seq_block_sizes[s][cp_segment_num - 1 - r])

    # Per-sequence cumulatives used for FA cache_seqlens.
    #   kv_len_prev[s] = sum of seq s's blocks [0..cp_rank] (inclusive).
    #   kv_len_next[s] = sum of seq s's blocks [0..cp_segment_num-cp_rank-1] (inclusive).
    from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp

    nsa_mode = is_dsa_enable_prefill_cp()
    kv_len_prev_list: List[int] = []
    kv_len_next_list: List[int] = []
    actual_seq_q_prev_list: List[int] = []
    actual_seq_q_next_list: List[int] = []
    for s in range(bs):
        blk = per_seq_block_sizes[s]
        cum_prev = sum(blk[: cp_rank + 1])
        cum_next = sum(blk[: cp_segment_num - cp_rank])
        # NSA indexer re-adds prefix offset itself; leave bare cumulative.
        # For non-NSA (FlashAttention), bake prefix into cache_seqlens.
        if nsa_mode:
            kv_len_prev_list.append(cum_prev)
            kv_len_next_list.append(cum_next)
        else:
            kv_len_prev_list.append(prefix_offsets[s] + cum_prev)
            kv_len_next_list.append(prefix_offsets[s] + cum_next)
        actual_seq_q_prev_list.append(blk[cp_rank])
        actual_seq_q_next_list.append(blk[cp_segment_num - cp_rank - 1])

    # FlashAttention CUDA tensors (device parameterized for unit tests).
    kv_len_prev_tensor = torch.tensor(
        kv_len_prev_list, device=device, dtype=torch.int32
    )
    kv_len_next_tensor = torch.tensor(
        kv_len_next_list, device=device, dtype=torch.int32
    )
    actual_seq_q_prev_tensor = torch.tensor(
        actual_seq_q_prev_list, device=device, dtype=torch.int32
    )
    actual_seq_q_next_tensor = torch.tensor(
        actual_seq_q_next_list, device=device, dtype=torch.int32
    )
    cu_prev = [0] + list(accumulate(actual_seq_q_prev_list))
    cu_next = [0] + list(accumulate(actual_seq_q_next_list))
    cu_seqlens_q_prev_tensor = torch.tensor(cu_prev, device=device, dtype=torch.int32)
    cu_seqlens_q_next_tensor = torch.tensor(cu_next, device=device, dtype=torch.int32)

    total_q_prev_tokens = cu_prev[-1]
    total_q_next_tokens = cu_next[-1]
    max_seqlen_q_prev = max(actual_seq_q_prev_list) if actual_seq_q_prev_list else 0
    max_seqlen_q_next = max(actual_seq_q_next_list) if actual_seq_q_next_list else 0
    total_seq_lens = sum(extend_seqs_len)

    # Cheap invariants: metadata must be a valid permutation spec.
    # - split_list has bs * cp_segment_num pieces (all blocks, all seqs).
    # - zigzag_index has 2 * bs entries (this rank's prev + next per seq).
    # - cp_reverse_index has bs * cp_segment_num entries (reorders the
    #   full allgathered stream back to per-seq-original order).
    assert len(split_list) == bs * cp_segment_num
    assert sum(split_list) == total_seq_lens
    assert len(zigzag_index) == 2 * bs
    assert len(cp_reverse_index) == bs * cp_segment_num
    assert sorted(cp_reverse_index) == list(range(bs * cp_segment_num))
    assert sum(per_rank_actual_token) == total_seq_lens

    return ContextParallelMetadata(
        split_list=split_list,
        zigzag_index=zigzag_index,
        cp_reverse_index=cp_reverse_index,
        reverse_split_len=reverse_split_len,
        per_rank_actual_token=per_rank_actual_token,
        max_rank_len=max_rank_len,
        kv_len_prev_tensor=kv_len_prev_tensor,
        kv_len_next_tensor=kv_len_next_tensor,
        actual_seq_q_prev_tensor=actual_seq_q_prev_tensor,
        actual_seq_q_next_tensor=actual_seq_q_next_tensor,
        cu_seqlens_q_prev_tensor=cu_seqlens_q_prev_tensor,
        cu_seqlens_q_next_tensor=cu_seqlens_q_next_tensor,
        total_q_prev_tokens=total_q_prev_tokens,
        total_q_next_tokens=total_q_next_tokens,
        max_seqlen_q_prev=max_seqlen_q_prev,
        max_seqlen_q_next=max_seqlen_q_next,
        kv_len_prev_list=kv_len_prev_list,
        kv_len_next_list=kv_len_next_list,
        actual_seq_q_prev_list=actual_seq_q_prev_list,
        actual_seq_q_next_list=actual_seq_q_next_list,
        total_seq_lens=total_seq_lens,
        bs=bs,
    )
