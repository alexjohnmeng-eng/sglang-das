import pytest
import torch

from sglang.kernels.ops.communication.cp_output_segmented import (
    interleave_cp_output_segmented_,
    segment_plan,
)


def test_segment_plan_partitions_permutation():
    for rows, cp in ((0, 8), (8, 8), (24, 3), (16384, 8), (24576, 8), (30720, 8)):
        local = rows // cp
        original = list(range(rows))
        expected = [original[rank * local + token]
                    for token in range(local) for rank in range(cp)]
        for size in (1, 7, 32, 64):
            plan = segment_plan(rows, cp, size)
            result = original[:]
            saved = [original[boundary] for _, _, boundary in plan]
            for index in reversed(range(len(plan))):
                current, length, _ = plan[index]
                for _ in range(length - 1):
                    successor = current % cp * local + current // cp
                    result[current] = result[successor]
                    current = successor
                result[current] = saved[index]
            assert result == expected


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None,
                    reason="requires idle HCU")
@pytest.mark.parametrize("rows", [24576, 30720])
@pytest.mark.parametrize("width", [512, 5120, 15360])
def test_segmented_raw_bits_and_identity(rows, width):
    torch.manual_seed(112801 + width)
    src = torch.empty((rows, width), device="cuda", dtype=torch.bfloat16)
    src.view(torch.uint8).random_(0, 256)
    ids = torch.tensor([rank * (rows // 8) + token
                        for token in range(rows // 8) for rank in range(8)],
                       device="cuda", dtype=torch.long)
    expected = src.index_select(0, ids)
    pointer = src.data_ptr()
    actual = interleave_cp_output_segmented_(src, 8)
    assert actual is src and actual.data_ptr() == pointer
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None,
                    reason="requires idle HCU")
def test_cached_plan_on_independent_streams():
    rows, width = 24576, 512
    sources = [torch.randint(-30000, 30000, (rows, width), device="cuda",
                             dtype=torch.int16) for _ in range(2)]
    expected = [x.view(8, rows // 8, width).transpose(0, 1).contiguous().view_as(x)
                for x in sources]
    streams = [torch.cuda.Stream() for _ in sources]
    for source, stream in zip(sources, streams):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            interleave_cp_output_segmented_(source, 8)
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    assert all(torch.equal(x, ref) for x, ref in zip(sources, expected))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None,
                    reason="requires idle HCU")
def test_plan_eviction_keeps_pending_stream_work_alive():
    sources, references, streams = [], [], []
    for index in range(35):
        rows = 96
        src = torch.randint(-30000, 30000, (rows, 512), device="cuda",
                            dtype=torch.int16)
        references.append(src.view(8, rows // 8, 512).transpose(0, 1)
                          .contiguous().view_as(src))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            interleave_cp_output_segmented_(src, 8, segment_length=index + 1)
        sources.append(src)
        streams.append(stream)
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    assert all(torch.equal(src, ref) for src, ref in zip(sources, references))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None,
                    reason="requires idle HCU")
def test_capture_rejected_before_plan_or_mutation():
    src = torch.zeros((24576, 512), device="cuda", dtype=torch.bfloat16)
    # Rejection itself enqueues no work and leaves capture usable.
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        with pytest.raises(NotImplementedError, match="eager-only"):
            interleave_cp_output_segmented_(src, 8)
    assert torch.count_nonzero(src).item() == 0
