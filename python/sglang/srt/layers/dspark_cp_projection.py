"""Per-forward raw DSpark context contract; no model/module or CUDA imports."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RawDSparkContext:
    tensor: Any


@dataclass(frozen=True)
class CPProjectionFacts:
    enabled: bool
    hip: bool
    gfx936: bool
    prefill: bool
    pure_extend: bool
    full_capture: bool
    pp_size: int
    cp_size: int
    cp_v2: bool
    tbo: bool
    capturing: bool
    round_robin: bool
    tail: bool
    gather_index: bool
    local_rows: int
    feature_width: int
    features: int
    expected_features: int
    hidden: int
    bf16: bool
    return_logprob: bool
    internal_capture: bool
    capture_ids_match: bool
    equal_full: bool = True


def can_project_cp_context(f):
    return bool(
        f.enabled and f.hip and f.gfx936 and f.prefill and f.pure_extend
        and f.full_capture and f.pp_size == 1 and f.cp_size == 8
        and not (f.cp_v2 or f.tbo or f.capturing or f.tail or f.gather_index)
        and f.round_robin and 256 <= f.local_rows <= 4096
        and f.equal_full
        and f.features == f.expected_features == 3 and f.hidden == 5120
        and f.feature_width == f.features * f.hidden and f.bf16
        and not f.return_logprob
        # Eager/static wrappers may omit the per-batch marker; the model-level
        # capture plan and exact capture IDs still prove the aux path is active.
        and f.capture_ids_match
    )


def install_raw_projector(*, target_model, draft_model, enabled,
                          is_pd_prefill, is_dsv4, pp_size):
    if not (enabled and is_pd_prefill and is_dsv4 and pp_size == 1):
        return False
    body = getattr(target_model, 'model', None)
    callback = getattr(draft_model, 'project_target_hidden_raw', None)
    features = getattr(draft_model, 'num_target_features', 0)
    supported = getattr(draft_model, 'supports_cp_raw_projection', lambda: False)
    capture_ids = getattr(body, 'dspark_layers_to_capture', None)
    if (body is None or not callable(callback) or features != 3
            or not supported() or capture_ids is None or len(capture_ids) != features):
        return False
    # A bound Python method borrows the existing draft weights. Do not register
    # its nn.Module as a target submodule or create another Parameter copy.
    body._dspark_cp_raw_projector = callback
    body._dspark_cp_raw_feature_count = features
    body._dspark_cp_raw_capture_ids = tuple(capture_ids)
    return True


def project_and_gather(local, projector, gather, *, hidden, cp_size):
    if not local.is_cuda or local.requires_grad or not local.is_contiguous():
        raise RuntimeError('CP DSpark projection requires contiguous inference GPU input')
    raw = projector(local)
    if (tuple(raw.shape) != (local.shape[0], hidden)
            or raw.dtype != local.dtype or raw.device != local.device
            or not raw.is_cuda or raw.requires_grad or not raw.is_contiguous()):
        raise RuntimeError('CP DSpark main_proj must preserve BF16/device and local rows')
    result = gather(raw)
    if (tuple(result.shape) != (local.shape[0] * cp_size, hidden)
            or result.dtype != raw.dtype or result.device != raw.device
            or not result.is_cuda or result.requires_grad):
        raise RuntimeError('CP DSpark gather returned an invalid raw context')
    return RawDSparkContext(result)
