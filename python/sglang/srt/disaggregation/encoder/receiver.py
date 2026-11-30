import asyncio
import hashlib
import hmac
import itertools
import logging
import os
import random
import socket
import threading
import time
import uuid
import weakref
from abc import ABC, abstractmethod
from array import array
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import IntEnum
from http import HTTPStatus
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Set, Tuple

import aiohttp
import numpy as np
import torch
import uvicorn
import zmq
import zmq.asyncio
from aiohttp import ClientSession, ClientTimeout
from fastapi import FastAPI, Request
from fastapi.responses import ORJSONResponse, Response
from transformers import PretrainedConfig

from sglang.srt.disaggregation.encoder.glm_rdma import defer_rdma_release
from sglang.srt.disaggregation.encoder.glm_routing import (
    build_glm_encode_requests,
    encoder_part_routes,
)
from sglang.srt.distributed.parallel_state import (
    GroupCoordinator,
    get_mooncake_transfer_engine,
)
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    EncoderDispatchErrorReq,
    GenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.managers.schedule_batch import Modality, Req
from sglang.srt.multimodal.cache import media_preprocess_kwargs
from sglang.srt.multimodal.embedding_chunks import EmbeddingChunks
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.observability.trace import fastapi_telemetry_disabled_kwargs
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_mm,
    get_model,
    get_parallel,
    get_serving,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import ImageData, VideoData
from sglang.srt.utils.common import safe_pickle_loads
from sglang.srt.utils.hf_transformers_utils import (
    get_processor,
    resolve_image_processor_backend,
)
from sglang.srt.utils.network import (
    NetworkAddress,
    get_local_ip_auto,
    get_zmq_socket_on_host,
)

logger = logging.getLogger(__name__)

# One-shot diagnostic: log the first bytes every rank sees in the shared
# arena, so a broken mapping shows up immediately instead of as bad text.
_shared_arena_head_logged = False

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


class _ReceiveRegistrationRunner:
    """Run encoder receive-URL registration off the scheduler thread."""

    def __init__(self, name: str):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True, name=name)
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def submit(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)


# Models whose pool slots are owned by item leases and released once consumed;
# their embedding path must call release_consumed_pool_slots.
_POOL_SLOT_LEASE_MODEL_TYPES = frozenset({"deepseek_v41"})


def _arena_ctl_group_id(
    encoder_bootstrap_port, attn_dp_rank: int, pp_rank: int
) -> str:
    """Unique arena control-plane id for one (instance, DP subgroup, PP stage).

    Every rank of the same arena group must derive the same id: they share
    the bootstrap port, the attention-DP rank of their attn_tp_group and the
    pipeline stage. Two groups sharing an id would fight over the same
    ZMQ ipc endpoint and silently steal each other's acks.
    """
    return f"bs{encoder_bootstrap_port}_dp{attn_dp_rank}_pp{pp_rank}"


def _mark_keep_device_embedding(mm_inputs) -> None:
    """Tell general_mm_embed_routine not to copy embeddings back to CPU."""
    if mm_inputs is None:
        return
    for item in mm_inputs.mm_items:
        item.keep_device_embedding = True


def _mark_shared_host_embeddings(mm_inputs) -> None:
    """Flag items whose embedding is a view of the shared host arena.

    Only these may be row-filtered by the CP strategy: the arena holds one
    copy for the whole TP group, so each rank stages just its own rows. A
    per-rank GPU pool and an ordinary CPU fallback both give every rank the
    full embedding and must keep the historical behaviour.
    """
    if mm_inputs is None:
        return
    for item in mm_inputs.mm_items:
        item.is_shared_host_embedding = True


# --------------------------------------------------------------------------- #
# Dynamic encoder registry                                                     #
# --------------------------------------------------------------------------- #


def parse_allowed_prefixes(raw: Optional[str]) -> List[str]:
    """Parse the comma-separated allowlist env value into URL prefixes."""
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _url_origin(url: str) -> Optional[Tuple[str, str, int]]:
    """(scheme, host, port) for origin comparison; ``None`` if unparsable."""
    from urllib.parse import urlsplit

    try:
        parts = urlsplit((url or "").strip())
        if not parts.scheme or not parts.hostname:
            return None
        port = parts.port or (443 if parts.scheme.lower() == "https" else 80)
        return (parts.scheme.lower(), parts.hostname.lower(), port)
    except ValueError:
        return None


def url_allowed_by_prefixes(url: str, prefixes: List[str]) -> bool:
    """Origin-boundary allowlist check.

    String ``startswith`` would let ``http://10.0.0.1.attacker.example`` pass
    a ``http://10.0.0.`` prefix.  Prefixes are therefore interpreted as full
    origins (``scheme://host[:port]``) and compared on parsed (scheme, host,
    port) tuples.
    """
    if not prefixes:
        return True
    origin = _url_origin(url)
    if origin is None:
        return False
    for prefix in prefixes:
        if _url_origin(prefix) == origin:
            return True
    return False


def probe_paths(url: str, primary: str) -> List[str]:
    """Ordered probe URLs: *primary* first, then ``/health`` as fallback.

    ``primary`` may be given with or without a leading slash.  When it already
    resolves to ``/health`` the list collapses to a single entry.
    """
    base = url.rstrip("/")
    path = (primary or "/health").strip() or "/health"
    if not path.startswith("/"):
        path = "/" + path
    primary_url = f"{base}{path}"
    fallback_url = f"{base}/health"
    if primary_url == fallback_url:
        return [primary_url]
    return [primary_url, fallback_url]


async def probe_with_fallback(
    session,
    url: str,
    primary: str,
    on_fallback: Optional[Callable[[str], None]] = None,
) -> bool:
    """Probe *url*, retrying ``/health`` once when *primary* answers 404.

    A custom health path (e.g. ``/live``) may be configured globally while a
    few encoders still run an older build that only exposes ``/health``.  The
    fallback keeps those encoders discoverable; ``on_fallback`` is invoked on
    each fallback so the server can decide whether to log it.
    """
    paths = probe_paths(url, primary)
    for index, probe_url in enumerate(paths):
        try:
            # Never follow redirects: the URL allowlist constrains the
            # configured origin, not wherever a redirect points.
            async with session.get(probe_url, allow_redirects=False) as response:
                status = response.status
        except Exception:
            return False
        if status == 200:
            return True
        if status == 404 and index + 1 < len(paths):
            if on_fallback is not None:
                on_fallback(url)
            continue
        return False
    return False


def is_authorized(authorization: Optional[str], token: str) -> bool:
    """Validate an ``Authorization`` header against the shared bearer token.

    An empty *token* disables auth (legacy behaviour).
    """
    if not token:
        return True
    if not authorization:
        return False
    return hmac.compare_digest(authorization, f"Bearer {token}")


@dataclass(frozen=True)
class RegisterResult:
    """Outcome of one registration attempt (``reason`` is route-facing)."""

    accepted: bool
    reason: str = ""


def _bind_listen_socket(host: str, port: int) -> socket.socket:
    """Bind (but do not listen on) the bootstrap listener synchronously.

    Binding in the constructor turns a port conflict into a startup error
    instead of a silently dead background thread.  The socket is handed to
    uvicorn through ``Server.run(sockets=[sock])`` so it does not re-bind;
    ``host="::"`` therefore really listens on IPv6 instead of silently
    falling back to loopback during a reachability probe.
    """
    bind_host = host or "0.0.0.0"
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    sock = socket.socket(family=family, type=socket.SOCK_STREAM)
    try:
        if os.name == "nt":
            # On Windows SO_REUSEADDR lets a second socket bind the same
            # addr:port, which would silently defeat the "port conflict must
            # fail startup" guarantee.  Use SO_EXCLUSIVEADDRUSE instead.
            exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
            if exclusive is not None:
                sock.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            try:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            except OSError:
                pass
        sock.bind((bind_host, port))
        sock.set_inheritable(True)
    except OSError:
        sock.close()
        raise
    return sock


class _ReadyUvicornServer(uvicorn.Server):
    """``uvicorn.Server`` that signals a threading.Event after startup."""

    def __init__(self, config, ready_event: threading.Event):
        super().__init__(config)
        self._ready_event = ready_event

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        self._ready_event.set()


class EncoderRegistry:
    """Thread-safe encoder URL registry with instance-generation tombstones.

    State
    -----
    urls:
        Ordered list of active encoder URLs.  The list may be shared by
        reference with a co-located receiver, so it is mutated in place rather
        than replaced.
    instances:
        ``url -> last accepted instance_id`` (``None`` when the encoder used
        the legacy payload without an instance id).
    tombstones:
        ``url -> instance_id`` captured by :meth:`unregister`.  A heartbeat
        from that exact generation is rejected so a retired encoder cannot
        resurrect itself; any other (or missing/empty) id is a new generation
        and clears the tombstone.
    epochs:
        ``url -> highest instance epoch ever accepted``.  Encoders stamp every
        registration with a monotonic start time; the prefill keeps only the
        high-water mark, so a replaced generation is rejected forever even
        after the bounded retired-id set forgets it.  The map is FIFO-bounded
        (4096 URLs) so IP churn cannot grow it without bound.
    retired:
        ``url -> [instance_id, ...]`` generations that were superseded by a
        newer instance at the same URL (rolling replacement) or by a new
        generation after an unregister.  A late heartbeat/DELETE from one of
        them must not flip the URL back to the old instance.  This is a fast
        id-replay guard; epoch ordering is the permanent guarantee.
    evicted:
        ``url -> eviction timestamp`` for health-check eviction.  Evicted URLs
        are absent from ``urls`` but still probed and may revive.
    fail_counts:
        Consecutive probe failures for active URLs.
    """

    def __init__(
        self,
        urls: Optional[List[str]] = None,
        allowed_url_prefixes: Optional[List[str]] = None,
        max_urls: int = 0,
    ):
        self._urls: List[str] = urls if urls is not None else []
        self._instances: Dict[str, Optional[str]] = {}
        self._tombstones: Dict[str, str] = {}
        self._tombstone_order: List[str] = []
        # Bound the tombstone bookkeeping: fleet rollouts mint new IPs, and an
        # unbounded dict would grow for the life of the prefill process.
        self._max_tombstones = 1024
        self._retired: Dict[str, List[str]] = {}
        self._retired_order: List[Tuple[str, str]] = []
        self._max_retired_per_url = 8
        self._max_retired = 4096
        self._epochs: Dict[str, int] = {}
        self._epoch_order: List[str] = []
        self._max_epochs = 4096
        # Monotonic registration sequence: a health probe snapshots it and a
        # result is applied only if no registration/unregistration happened in
        # between.  This also covers None -> instance-id transitions that an
        # instance-id snapshot cannot detect.
        self._reg_seq = 0
        self._evicted: Dict[str, float] = {}
        self._fail_counts: Dict[str, int] = {}
        self._allowed_prefixes = list(allowed_url_prefixes or [])
        self._max_urls = int(max_urls or 0)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Registration                                                       #
    # ------------------------------------------------------------------ #
    def register(
        self,
        url: str,
        instance_id: Optional[str] = None,
        epoch: Optional[int] = None,
    ) -> RegisterResult:
        """Register *url* for *instance_id* (``None`` = legacy payload)."""
        with self._lock:
            return self._register_locked(url, instance_id, epoch)

    @staticmethod
    def _normalize_epoch(epoch: Optional[int]) -> Optional[int]:
        if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch > 0:
            return epoch
        return None

    def _check_epoch_locked(
        self, url: str, instance_id: Optional[str], epoch: Optional[int]
    ) -> Optional[RegisterResult]:
        """Reject a registration older than the URL's high-water epoch."""
        current = self._epochs.get(url)
        if epoch is None or current is None:
            return None
        known = self._instances.get(url)
        if epoch < current:
            return RegisterResult(False, "stale instance epoch")
        if (
            epoch == current
            and instance_id
            and known is not None
            and instance_id != known
        ):
            # Same start instant but a different id: deterministic tie-break.
            if instance_id < known:
                return RegisterResult(False, "stale instance epoch")
        return None

    def _record_epoch_locked(self, url: str, epoch: Optional[int]) -> None:
        if epoch is None:
            return
        if url in self._epoch_order:
            self._epoch_order.remove(url)
        self._epoch_order.append(url)
        self._epochs[url] = epoch
        while len(self._epoch_order) > self._max_epochs:
            oldest = self._epoch_order.pop(0)
            self._epochs.pop(oldest, None)

    def _bump_reg_seq_locked(self) -> None:
        self._reg_seq += 1

    def _register_locked(
        self,
        url: str,
        instance_id: Optional[str],
        epoch: Optional[int] = None,
    ) -> RegisterResult:
        if not url_allowed_by_prefixes(url, self._allowed_prefixes):
            logger.warning(
                "Rejected encoder registration for %s: not in "
                "SGLANG_ENCODER_BOOTSTRAP_ALLOWED_URL_PREFIXES",
                url,
            )
            return RegisterResult(False, "url not allowed by prefix allowlist")

        epoch = self._normalize_epoch(epoch)
        stale = self._check_epoch_locked(url, instance_id, epoch)
        if stale is not None:
            logger.warning(
                "Rejected heartbeat from stale epoch for encoder %s "
                "(instance %r epoch %r)",
                url,
                instance_id,
                epoch,
            )
            return stale

        if instance_id and instance_id in self._retired.get(url, ()):
            # This generation was replaced by a newer instance at the same URL
            # (or superseded the tombstone).  A delayed heartbeat from it must
            # not flip the registry back to the old encoder.
            logger.warning(
                "Rejected heartbeat from retired encoder %s (instance %s)",
                url,
                instance_id,
            )
            return RegisterResult(False, "retired instance generation")

        tombstone = self._tombstones.get(url)
        if tombstone is not None:
            # Only a non-empty id equal to the retired one is a stale
            # heartbeat.  None/empty means "no generation", which the
            # contract treats as a new generation.
            if instance_id and instance_id == tombstone:
                logger.warning(
                    "Rejected stale heartbeat from retired encoder %s "
                    "(instance %s)",
                    url,
                    instance_id,
                )
                return RegisterResult(False, "stale instance generation")
            # The new generation supersedes the tombstone, but the retired id
            # stays retired: a later delayed heartbeat from it is still stale.
            self._retire_locked(url, tombstone)
            self._tombstones.pop(url, None)
            if url in self._tombstone_order:
                self._tombstone_order.remove(url)

        if url in self._urls:
            known_instance = self._instances.get(url)
            if not instance_id or instance_id == known_instance:
                # Idempotent repeat: accepted (it *is* registered) but leave
                # health state alone.  A heartbeat must not mask a genuinely
                # unhealthy encoder.
                logger.debug("Encoder URL already registered: %s", url)
                return RegisterResult(True, "already registered")
            # Same URL, new generation (rolling replacement): the previous
            # instance is retired so its late heartbeats cannot come back.
            self._retire_locked(url, known_instance)
            self._instances[url] = instance_id
            self._record_epoch_locked(url, epoch)
            self._bump_reg_seq_locked()
            self._evicted.pop(url, None)
            self._fail_counts.pop(url, None)
            logger.info(
                "Registered encoder URL %s (replaced instance %r with %s)",
                url,
                known_instance,
                instance_id,
            )
            return RegisterResult(True, "")

        if url in self._evicted:
            known_instance = self._instances.get(url)
            if not instance_id or instance_id == known_instance:
                # Same generation as the evicted encoder: a heartbeat must
                # never override health eviction.  Revival is driven by a
                # successful probe, or by a new instance generation below.
                logger.debug(
                    "Ignoring heartbeat from health-evicted encoder %s "
                    "(instance %r)",
                    url,
                    instance_id,
                )
                return RegisterResult(False, "evicted; waiting for health probe")

        # Check the cap BEFORE mutating any per-URL state: otherwise a
        # rejected revival would leave the URL neither routed nor probed.
        if self._max_urls > 0 and len(self._urls) >= self._max_urls:
            logger.warning(
                "Rejected encoder registration for %s: already at "
                "SGLANG_ENCODER_BOOTSTRAP_MAX_URLS=%d",
                url,
                self._max_urls,
            )
            return RegisterResult(
                False, f"max encoder URLs reached ({self._max_urls})"
            )

        if url in self._evicted:
            self._retire_locked(url, self._instances.get(url))
            self._evicted.pop(url, None)

        # New URL, or an evicted one reviving: clear stale health state.
        self._evicted.pop(url, None)
        self._fail_counts.pop(url, None)
        self._urls.append(url)
        self._instances[url] = instance_id
        self._record_epoch_locked(url, epoch)
        self._bump_reg_seq_locked()
        logger.info(
            "Registered encoder URL: %s (instance %r, epoch %r)",
            url,
            instance_id,
            epoch,
        )
        return RegisterResult(True, "")

    def unregister(
        self,
        url: str,
        instance_id: Optional[str] = None,
        retire: bool = True,
        epoch: Optional[int] = None,
    ) -> bool:
        """Remove *url*; tombstone its generation when *retire* is true.

        ``instance_id`` makes the DELETE generation-aware: a late DELETE from
        an old instance must not remove the newer instance that replaced it at
        the same URL.  When the id is omitted (legacy payload) the current
        instance is removed.

        ``retire=False`` is used when an encoder merely stops advertising a
        prefill (targets-file removal): the URL is dropped from the routing
        list but no tombstone is recorded, so the same instance may register
        again later.

        With ``retire=True`` the current generation is tombstoned so a
        still-running retired encoder cannot revive via heartbeat.  Unknown
        instance ids are recorded as the empty string, which the contract
        treats as "no generation" on the next register.
        """
        with self._lock:
            known_instance = self._instances.get(url)
            epoch = self._normalize_epoch(epoch)
            known_epoch = self._epochs.get(url)
            if (
                epoch is not None
                and known_epoch is not None
                and epoch != known_epoch
            ):
                # A DELETE from a different generation than the one currently
                # registered here (usually a delayed DELETE from a superseded
                # encoder): never let it remove the successor.
                logger.warning(
                    "Ignoring stale unregister for encoder %s (epoch %r; "
                    "current epoch %r)",
                    url,
                    epoch,
                    known_epoch,
                )
                return False
            if not instance_id and epoch is None and known_instance:
                # Legacy DELETE (pre-instance_id client).  It cannot identify
                # the generation it wants to remove, so applying it would let
                # an old encoder delete its successor.  Modern clients always
                # send instance_id and/or epoch.
                logger.warning(
                    "Ignoring legacy unregister for encoder %s: the URL is "
                    "registered with instance %s; send instance_id/epoch",
                    url,
                    known_instance,
                )
                return False
            if (
                instance_id
                and known_instance
                and instance_id != known_instance
            ):
                # A stale DELETE from a superseded instance.  Leave the
                # current registration (and its tombstones) untouched.
                logger.warning(
                    "Ignoring stale unregister for encoder %s (instance %s; "
                    "current instance %s)",
                    url,
                    instance_id,
                    known_instance,
                )
                return False

            known = (
                url in self._urls
                or url in self._evicted
                or url in self._instances
            )
            removed = url in self._urls or url in self._evicted
            if known:
                self._bump_reg_seq_locked()
                instance = self._instances.pop(url, None)
                if retire:
                    self._tombstones[url] = instance or ""
                    if url in self._tombstone_order:
                        self._tombstone_order.remove(url)
                    self._tombstone_order.append(url)
                    self._prune_tombstones_locked()
                else:
                    # The generation is only "unbound", not retired: allow an
                    # immediate re-register by the same instance.
                    self._retire_forget_locked(url, instance)
            if url in self._urls:
                self._urls.remove(url)
            self._evicted.pop(url, None)
            self._fail_counts.pop(url, None)
            if removed:
                logger.info(
                    "Unregistered encoder URL: %s (instance %r, retire=%s)",
                    url,
                    instance_id or self._tombstones.get(url, ""),
                    retire,
                )
            return removed

    def _retire_locked(self, url: str, instance_id: Optional[str]) -> None:
        """Remember *instance_id* as superseded at *url* (bounded)."""
        if not instance_id:
            return
        retired = self._retired.setdefault(url, [])
        if instance_id in retired:
            return
        retired.append(instance_id)
        self._retired_order.append((url, instance_id))
        while len(retired) > self._max_retired_per_url:
            oldest = retired.pop(0)
            try:
                self._retired_order.remove((url, oldest))
            except ValueError:
                pass
        while len(self._retired_order) > self._max_retired:
            retired_url, retired_id = self._retired_order.pop(0)
            ids = self._retired.get(retired_url)
            if ids and retired_id in ids:
                ids.remove(retired_id)
                if not ids:
                    self._retired.pop(retired_url, None)

    def _retire_forget_locked(
        self, url: str, instance_id: Optional[str]
    ) -> None:
        """Allow *instance_id* to register again after a non-retiring removal."""
        if not instance_id:
            return
        ids = self._retired.get(url)
        if ids and instance_id in ids:
            ids.remove(instance_id)
            if not ids:
                self._retired.pop(url, None)
        try:
            self._retired_order.remove((url, instance_id))
        except ValueError:
            pass

    def _prune_tombstones_locked(self) -> None:
        """Cap the tombstone bookkeeping (oldest generation evicted first)."""
        while (
            len(self._tombstones) > self._max_tombstones
            and self._tombstone_order
        ):
            oldest = self._tombstone_order.pop(0)
            self._tombstones.pop(oldest, None)

    # ------------------------------------------------------------------ #
    # Read-only snapshots                                                #
    # ------------------------------------------------------------------ #
    def list_urls(self) -> List[str]:
        with self._lock:
            return list(self._urls)

    def instance_id(self, url: str) -> Optional[str]:
        with self._lock:
            return self._instances.get(url)

    def tombstone(self, url: str) -> Optional[str]:
        with self._lock:
            return self._tombstones.get(url)

    def fail_count(self, url: str) -> int:
        with self._lock:
            return self._fail_counts.get(url, 0)

    def is_evicted(self, url: str) -> bool:
        with self._lock:
            return url in self._evicted

    # ------------------------------------------------------------------ #
    # Health-check state (kept here so one lock guards all mutations)    #
    # ------------------------------------------------------------------ #
    def prepare_health_round(
        self, now: float, evicted_ttl: float
    ) -> Tuple[List[str], List[Tuple[str, int]]]:
        """Expire stale evictions; return ``(expired, [(url, reg_seq), ...])``.

        The registration sequence is snapshotted under the lock: a probe
        result is applied only if no registration/unregistration happened
        while it was in flight, so a cold probe of a replaced encoder can
        neither evict nor revive its successor.  This also covers a legacy
        registration (no id) being replaced by a new instance mid-probe.
        """
        with self._lock:
            expired: List[str] = []
            if evicted_ttl > 0:
                expired = [
                    url
                    for url, ts in self._evicted.items()
                    if now - ts >= evicted_ttl
                ]
                for url in expired:
                    self._evicted.pop(url, None)
                    self._fail_counts.pop(url, None)
                    # Drop the whole generation: a later same-generation
                    # heartbeat re-registers as a fresh discovery, and the
                    # per-URL maps stay bounded under fleet churn.
                    self._instances.pop(url, None)
                    self._epochs.pop(url, None)
                    if url in self._epoch_order:
                        self._epoch_order.remove(url)
                if expired:
                    self._bump_reg_seq_locked()
            seen: Set[str] = set()
            seq = self._reg_seq
            candidates: List[Tuple[str, int]] = []
            for url in itertools.chain(self._urls, self._evicted):
                if url in seen:
                    continue
                seen.add(url)
                candidates.append((url, seq))
            return expired, candidates

    def apply_health_results(
        self,
        results: List[Tuple[object, object]],
        now: float,
        fail_threshold: int,
    ) -> Tuple[List[str], List[str]]:
        """Fold probe results back in; return ``(evicted, revived)``.

        Each result is ``((url, reg_seq), ok)``.  A bare ``url`` string is
        accepted for legacy callers and applies by URL.  Results from a round
        during which any registration changed are dropped.
        """
        evicted: List[str] = []
        revived: List[str] = []
        with self._lock:
            for item, ok in results:
                if isinstance(item, str):
                    url: str = item
                    snapshot: Optional[int] = None
                else:
                    url, snapshot = item
                if snapshot is not None and snapshot != self._reg_seq:
                    logger.debug(
                        "Dropping stale health result for encoder %s "
                        "(registration changed during the probe)",
                        url,
                    )
                    continue
                if ok is True:
                    self._fail_counts.pop(url, None)
                    if url in self._evicted:
                        if (
                            self._max_urls > 0
                            and len(self._urls) >= self._max_urls
                        ):
                            # Reviving would exceed the cap: stay evicted
                            # (still probed) until a slot frees up.
                            logger.warning(
                                "Encoder %s is healthy again but cannot "
                                "revive: SGLANG_ENCODER_BOOTSTRAP_MAX_URLS=%d",
                                url,
                                self._max_urls,
                            )
                            continue
                        self._evicted.pop(url, None)
                        if url not in self._urls:
                            self._urls.append(url)
                        revived.append(url)
                    continue
                if url in self._evicted:
                    continue
                count = self._fail_counts.get(url, 0) + 1
                self._fail_counts[url] = count
                if count >= fail_threshold:
                    if url in self._urls:
                        self._urls.remove(url)
                    self._evicted[url] = now
                    self._fail_counts.pop(url, None)
                    evicted.append(url)
            return evicted, revived


class EncoderBootstrapServer:
    """Lightweight bootstrap server for dynamic encoder discovery.

    Built on FastAPI + uvicorn to match the style of
    :mod:`sglang.srt.entrypoints.http_server`.  Runs in a daemon thread so
    the language-only tokenizer manager's main loop is unblocked.

    The set of registered URLs is exposed as the ``urls`` list passed in at
    construction time.  Callers that want to observe registrations without
    going through HTTP -- typically a co-located :class:`MMReceiver` -- share
    that list by reference: register/unregister mutate it in place under the
    registry's lock, and the receiver simply reads ``self.encode_urls`` (the
    same list).  When ``urls`` is ``None`` the server allocates its own list,
    accessible through :meth:`list_urls`.

    Registration carries an optional ``instance_id`` so a heartbeat from a
    retired encoder generation is rejected (see :class:`EncoderRegistry`).
    ``DELETE /unregister_encoder_url`` is generation-aware (a stale id is
    ignored) and accepts ``retire=false`` to unbind a URL without tombstoning
    its generation.  Register/unregister/list require
    ``Authorization: Bearer <token>`` when ``SGLANG_ENCODER_BOOTSTRAP_TOKEN``
    is set; ``/health`` never does.  The listening socket is bound in the
    constructor, so a port conflict fails startup; ``wait_bound`` only waits
    for uvicorn's startup to complete.

    Health-check tuning is controlled by env vars
    ``SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL`` (seconds; 0 disables),
    ``SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT`` (seconds), and
    ``SGLANG_ENCODER_BOOTSTRAP_EVICTED_TTL`` (seconds; 0 keeps probing
    forever). Explicit constructor args take precedence over the env vars.
    """

    def __init__(
        self,
        host: str,
        port: int,
        urls: Optional[List[str]] = None,
        health_check_interval: Optional[float] = None,
        health_check_timeout: Optional[float] = None,
        evicted_ttl: Optional[float] = None,
        token: Optional[str] = None,
        allowed_url_prefixes: Optional[List[str]] = None,
        max_urls: Optional[int] = None,
    ):

        self.host = host
        self.port = port
        self._urls: List[str] = urls if urls is not None else []
        self._registry = EncoderRegistry(
            urls=self._urls,
            allowed_url_prefixes=(
                allowed_url_prefixes
                if allowed_url_prefixes is not None
                else parse_allowed_prefixes(
                    envs.SGLANG_ENCODER_BOOTSTRAP_ALLOWED_URL_PREFIXES.get()
                )
            ),
            max_urls=(
                max_urls
                if max_urls is not None
                else envs.SGLANG_ENCODER_BOOTSTRAP_MAX_URLS.get()
            ),
        )
        self._auth_token = (
            token
            if token is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_TOKEN.get()
        )
        self._server: Optional[uvicorn.Server] = None  # set in _run_server
        self._bind_error: Optional[BaseException] = None
        self._probe_fallback_warned: Set[str] = set()
        self._health_check_interval = (
            health_check_interval
            if health_check_interval is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.get()
        )
        self._health_check_timeout = (
            health_check_timeout
            if health_check_timeout is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT.get()
        )
        self._evicted_ttl = (
            evicted_ttl
            if evicted_ttl is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_EVICTED_TTL.get()
        )
        # Evict only after this many consecutive probe failures (a busy
        # encoder can miss a single short-timeout probe under load), and keep
        # probing evicted URLs so they re-register automatically once healthy.
        self._health_fail_threshold = 3

        # Bind synchronously: a taken port must fail startup, not leave a dead
        # background thread behind.  uvicorn then serves on this socket.
        self._sock = _bind_listen_socket(self.host, self.port)
        self._ready = threading.Event()

        @asynccontextmanager
        async def lifespan(fast_api_app: FastAPI):
            task: Optional[asyncio.Task] = None
            if self._health_check_interval > 0:
                task = asyncio.create_task(self._health_check_loop())
            try:
                yield
            finally:
                if task is not None:
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass

        self.app = FastAPI(
            lifespan=lifespan, openapi_url=None, **fastapi_telemetry_disabled_kwargs()
        )

        def _authorized(request: Request) -> bool:
            return is_authorized(
                request.headers.get("authorization"), self._auth_token
            )

        @self.app.get("/health")
        async def _health() -> Response:
            return Response("OK")

        @self.app.post("/register_encoder_url")
        async def _register(data: dict, request: Request):
            if not _authorized(request):
                return ORJSONResponse({"error": "Unauthorized"}, status_code=401)
            url = data.get("url") if isinstance(data, dict) else None
            if not isinstance(url, str) or not url:
                return ORJSONResponse(
                    {"error": "Missing or empty 'url' field"}, status_code=400
                )
            instance_id = data.get("instance_id")
            if not isinstance(instance_id, str):
                instance_id = None
            epoch = data.get("epoch")
            if not isinstance(epoch, int) or isinstance(epoch, bool):
                epoch = None
            result = self._registry.register(url, instance_id, epoch)
            # 200 on purpose even when rejected: encoders retry on non-2xx,
            # and a policy rejection is not a transient failure.  The reason
            # is always reported so operators can see why an encoder was
            # ignored (allowlist, cap, retired generation, already present).
            return ORJSONResponse(
                {"accepted": result.accepted, "reason": result.reason}
            )

        @self.app.delete("/unregister_encoder_url")
        async def _unregister(data: dict, request: Request):
            if not _authorized(request):
                return ORJSONResponse({"error": "Unauthorized"}, status_code=401)
            url = data.get("url") if isinstance(data, dict) else None
            if not isinstance(url, str) or not url:
                return ORJSONResponse(
                    {"error": "Missing or empty 'url' field"}, status_code=400
                )
            instance_id = data.get("instance_id")
            if not isinstance(instance_id, str):
                instance_id = None
            retire = data.get("retire", True)
            if not isinstance(retire, bool):
                retire = True
            epoch = data.get("epoch")
            if not isinstance(epoch, int) or isinstance(epoch, bool):
                epoch = None
            removed = self.unregister(
                url, instance_id, retire=retire, epoch=epoch
            )
            return ORJSONResponse({"accepted": True, "removed": removed})

        @self.app.get("/list_encoder_urls")
        async def _list(request: Request):
            if not _authorized(request):
                return ORJSONResponse({"error": "Unauthorized"}, status_code=401)
            return {"encoder_urls": self.list_urls()}

        self.thread = threading.Thread(
            target=self._run_server, daemon=True, name="EncoderBootstrap"
        )
        self.thread.start()

    # ------------------------------------------------------------------ #
    # In-process API (thread-safe; safe to call from any thread)         #
    # ------------------------------------------------------------------ #
    def register(
        self,
        url: str,
        instance_id: Optional[str] = None,
        epoch: Optional[int] = None,
    ) -> bool:
        """Register *url*; True only when a new URL/generation was accepted."""
        return self._registry.register(url, instance_id, epoch).accepted

    def unregister(
        self,
        url: str,
        instance_id: Optional[str] = None,
        retire: bool = True,
        epoch: Optional[int] = None,
    ) -> bool:
        """Remove *url* (generation-aware; see :meth:`EncoderRegistry.unregister`)."""
        return self._registry.unregister(
            url, instance_id, retire=retire, epoch=epoch
        )

    def list_urls(self) -> List[str]:
        """Return a snapshot of all registered encoder URLs."""
        return self._registry.list_urls()

    # ------------------------------------------------------------------ #
    # Health check                                                       #
    # ------------------------------------------------------------------ #
    def _warn_probe_fallback(self, url: str) -> None:
        """Log the /health fallback once per encoder URL."""
        if url in self._probe_fallback_warned:
            return
        self._probe_fallback_warned.add(url)
        logger.warning(
            "Encoder %s returned 404 on %s; falling back to /health",
            url,
            envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_PATH.get(),
        )

    async def _probe(self, session, url: str) -> bool:
        return await probe_with_fallback(
            session,
            url,
            envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_PATH.get(),
            self._warn_probe_fallback,
        )

    async def _health_check_loop(self):
        """Probe registered (and previously evicted) encoders periodically.

        A URL is evicted only after ``_health_fail_threshold`` consecutive
        probe failures -- a busy encoder may miss a single short-timeout probe
        under load. Evicted URLs keep being probed and re-register
        automatically once they respond again. After ``_evicted_ttl`` seconds
        without a successful probe (when > 0), they are dropped from the
        registry entirely so a dead encoder does not get probed forever.
        TTL expiry is *not* a retirement: a later heartbeat from the same
        generation re-registers the URL (re-discovery), and a probe no longer
        applies to it.
        """

        timeout = ClientTimeout(total=self._health_check_timeout)
        while True:
            try:
                await asyncio.sleep(self._health_check_interval)
                now = time.time()
                expired, candidates = self._registry.prepare_health_round(
                    now, self._evicted_ttl
                )
                if expired:
                    logger.warning(
                        f"Health check permanently dropped {len(expired)} "
                        f"encoder(s) after {self._evicted_ttl}s unhealthy: "
                        f"{expired}"
                    )
                if not candidates:
                    continue
                async with ClientSession(timeout=timeout) as session:
                    results = await asyncio.gather(
                        *(
                            self._probe(session, url)
                            for url, _ in candidates
                        ),
                        return_exceptions=True,
                    )
                evicted, revived = self._registry.apply_health_results(
                    list(zip(candidates, results)),
                    now,
                    self._health_fail_threshold,
                )
                if revived:
                    logger.info(
                        f"Health check revived {len(revived)} encoder(s): {revived}"
                    )
                if evicted:
                    logger.warning(
                        f"Health check evicted {len(evicted)} encoder(s) after "
                        f"{self._health_fail_threshold} consecutive failures "
                        f"(will re-add when healthy): {evicted}"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Health check loop error: {e}", exc_info=True)

    # ------------------------------------------------------------------ #
    # Lifecycle                                                          #
    # ------------------------------------------------------------------ #
    def _run_server(self):

        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
            loop="auto",
        )
        self._server = _ReadyUvicornServer(config, self._ready)
        logger.info(
            f"EncoderBootstrapServer starting on {self.host}:{self.port} "
            f"(health_check every {self._health_check_interval}s, "
            f"timeout {self._health_check_timeout}s)"
        )
        try:
            self._server.run(sockets=[self._sock])
        except (Exception, SystemExit) as e:
            # uvicorn reports startup failures through SystemExit after
            # logging, so catch both and surface it instead of leaving the
            # thread silently dead.
            self._bind_error = e
            logger.error(
                "EncoderBootstrapServer failed to start on %s:%s: %s",
                self.host,
                self.port,
                e,
                exc_info=True,
            )
        finally:
            # Wake wait_bound() whether startup succeeded or failed.
            self._ready.set()

    @property
    def bind_error(self) -> Optional[BaseException]:
        return self._bind_error

    def wait_bound(self, timeout: float = 5.0) -> None:
        """Block until the uvicorn startup (including lifespan) completed.

        The listening socket is already bound in the constructor, so this only
        waits for the server loop to become ready.  Raises if startup failed or
        did not finish in time, so a prefill never runs with a silently dead
        encoder registry.
        """
        if not self._ready.wait(timeout):
            raise RuntimeError(
                f"EncoderBootstrapServer did not start on {self.host}:{self.port} "
                f"within {timeout:.1f}s"
            )
        if self._bind_error is not None:
            raise RuntimeError(
                f"EncoderBootstrapServer failed to start on "
                f"{self.host}:{self.port}: {self._bind_error}"
            )

    def close(self):
        if self._server is not None:
            # uvicorn polls should_exit on its own event loop; thread-safe.
            self._server.should_exit = True
            logger.info("Stopping EncoderBootstrapServer...")
        if self.thread.is_alive():
            self.thread.join(timeout=5)
            logger.info("EncoderBootstrapServer thread stopped")
        try:
            self._sock.close()
        except OSError:
            pass


def _grpc_target(url: str) -> str:
    if url.startswith("grpc://"):
        return url[len("grpc://") :]
    if url.startswith("grpcs://"):
        raise ValueError("grpcs:// is not supported; use grpc://")
    return url


def _normalize_embedding_ports(embedding_port):
    if embedding_port is None:
        return []
    if isinstance(embedding_port, list):
        return embedding_port
    return [embedding_port]


async def _grpc_scheduler_receive_url(target, req_id, receive_url, receive_count):
    import grpc
    from smg_grpc_proto import sglang_encoder_pb2, sglang_encoder_pb2_grpc

    timeout_secs = envs.SGLANG_ENCODER_GRPC_TIMEOUT_SECS.get()
    channel = grpc.aio.insecure_channel(target)
    stub = sglang_encoder_pb2_grpc.SglangEncoderStub(channel)
    try:
        await stub.SchedulerReceiveUrl(
            sglang_encoder_pb2.SchedulerReceiveUrlRequest(
                req_id=req_id,
                receive_url=receive_url,
                receive_count=receive_count,
            ),
            timeout=timeout_secs,
        )
    finally:
        await channel.close()


def _grpc_encode_request(target, encode_request):
    import grpc
    from smg_grpc_proto import sglang_encoder_pb2, sglang_encoder_pb2_grpc

    timeout_secs = envs.SGLANG_ENCODER_GRPC_TIMEOUT_SECS.get()
    channel = grpc.insecure_channel(target)
    stub = sglang_encoder_pb2_grpc.SglangEncoderStub(channel)
    try:
        response = stub.Encode(
            sglang_encoder_pb2.EncodeRequest(
                mm_items=encode_request["mm_items"],
                req_id=encode_request["req_id"],
                num_parts=encode_request["num_parts"],
                part_idx=encode_request["part_idx"],
                prefill_host=encode_request["prefill_host"],
                embedding_port=_normalize_embedding_ports(
                    encode_request["embedding_port"]
                ),
            ),
            timeout=timeout_secs,
        )
        return response
    finally:
        channel.close()


async def _gather_blocking_grpc_calls(calls):
    """Wait for synchronous gRPC threads to stop before propagating cancellation."""
    future = asyncio.gather(*calls, return_exceptions=True)
    try:
        results = await asyncio.shield(future)
    except asyncio.CancelledError:
        results = await asyncio.shield(future)
        for result in results:
            if isinstance(result, Exception):
                logger.error("gRPC call failed while draining cancellation: %s", result)
        raise

    for result in results:
        if isinstance(result, Exception):
            raise result
    return results


class EmbeddingData:
    def __init__(
        self,
        req_id,
        num_parts,
        part_idx,
        grid_dim,
        modality,
        embedding=None,
        embedding_shape=None,
        error_msg=None,
        error_code=None,
        **kwargs,
    ):
        self.req_id = req_id
        self.num_parts = num_parts
        self.part_idx = part_idx
        self.grid_dim = grid_dim
        self.modality = modality
        self.embedding = embedding
        self.send_time = None
        self.dtype = embedding.dtype if embedding is not None else None
        if embedding_shape is not None:
            self.shape = embedding_shape
        else:
            self.shape = list(embedding.shape) if embedding is not None else None
        # Encoder-side mooncake MR for `embedding`. Underscored so
        # copy_without_embedding drops this process-local address.
        self._mr_ptr: Optional[int] = None
        self.error_msg = error_msg
        # Coerce to plain int: this object crosses process boundaries via
        # safe_pickle_loads, whose allowlist blocks http.HTTPStatus.
        self.error_code = int(error_code) if error_code is not None else None
        # Store additional metadata (e.g., video_timestamps for qwen3_vl)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def get_grid(self):
        """Get the grid dimension of the embedding, used for image/video/audio."""
        return self.grid_dim

    def get_embedding(self):
        return self.embedding

    def __repr__(self):
        return f"EmbeddingData(req_id={self.req_id}, num_parts={self.num_parts}, part_idx={self.part_idx}) error_msg={self.error_msg}"

    def copy_without_embedding(self):
        new_data = EmbeddingData(
            req_id=self.req_id,
            num_parts=self.num_parts,
            part_idx=self.part_idx,
            grid_dim=self.grid_dim,
            modality=self.modality,
            embedding=None,
            embedding_shape=self.shape,
            error_msg=self.error_msg,
            error_code=self.error_code,
        )
        for key, value in self.__dict__.items():
            if key.startswith("_") or key == "embedding":
                continue
            setattr(new_data, key, value)
        return new_data


# Modality -> (list attr name, whether to flatten grid for that list)
_MODALITY_GRID_ATTRS = {
    Modality.IMAGE: ("img_grid_thw", False),
    Modality.VIDEO: ("video_grid_thw", False),
    Modality.AUDIO: ("audio_feature_lens", True),
}
# Per-part video metadata for EPD. Tensor attrs cat on dim=0 across parts;
# others chain as lists. video_meta_attrs_for(model_type) resolves the active
# set per instance so non-MiMo runs skip the MiMo audio fields entirely.
_GENERAL_VIDEO_META_ATTRS = (
    "video_timestamps",
    "second_per_grid_ts",
)
_GENERAL_IMAGE_META_ATTRS = ("original_image_sizes",)
# MiMo-VL audio-in-video fields; appended only when model_type is MiMo.
_MIMO_VIDEO_AUDIO_META_ATTRS = (
    "video_audio_feature_lens",
    "video_audio_segment_lens_flat",
    "video_audio_per_video_num_units",
    "video_audio_embedding",
)
_VIDEO_META_TENSOR_ATTRS = ("video_audio_feature_lens", "video_audio_embedding")


def video_meta_attrs_for(model_type: Optional[str]) -> tuple:
    """Video-meta attrs for model_type. MiMo appends its audio-in-video fields."""
    attrs = _GENERAL_VIDEO_META_ATTRS
    if model_type and "mimo" in model_type.lower():
        attrs = attrs + _MIMO_VIDEO_AUDIO_META_ATTRS
    return attrs


def _cat_grid(dims, flatten_items=False):
    """Concatenate non-None grid entries; supports tensor/ndarray/list inputs."""

    def _to_tensor(g):
        if isinstance(g, torch.Tensor):
            return g.cpu() if g.is_cuda else g
        if isinstance(g, np.ndarray):
            return torch.from_numpy(g)
        return torch.as_tensor(g)

    valid = []
    for g in dims:
        if g is None:
            continue
        t = _to_tensor(g)
        if flatten_items:
            t = t.flatten()
        elif t.ndim == 0:
            # Keep cat semantics stable for scalar-like metadata.
            t = t.unsqueeze(0)
        valid.append(t)

    return torch.cat(valid, dim=0) if valid else None


def combine_ordered_item_hashes(item_hashes: List[int]) -> Optional[int]:
    """Combine multiple item hashes without relying on Python's process hash."""
    if not item_hashes:
        return None
    if len(item_hashes) == 1:
        return item_hashes[0]

    hasher = hashlib.sha256(b"sglang-epd-item-hashes-v1\0")
    for item_hash in item_hashes:
        encoded = str(item_hash).encode("ascii")
        hasher.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
        hasher.update(encoded)
    return int.from_bytes(hasher.digest()[:8], byteorder="big", signed=False)


class MultiModalEmbeddingData(EmbeddingData):
    def __init__(
        self,
        part_idx,
        num_parts,
        req_id,
        grid_dim,
        modality,
        embedding,
        embedding_shape,
        model_type: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            req_id,
            num_parts,
            part_idx,
            grid_dim,
            modality,
            embedding,
            embedding_shape,
            **kwargs,
        )
        self.video_meta_attrs = video_meta_attrs_for(model_type)
        self.item_hashes_by_part = [None] * num_parts
        self.item_hashes_by_part[part_idx] = kwargs.get("item_hashes")
        self.img_grid_thw = [None] * num_parts
        self.video_grid_thw = [None] * num_parts
        self.audio_feature_lens = [None] * num_parts
        for attr in _GENERAL_IMAGE_META_ATTRS:
            setattr(self, attr, [None] * num_parts)
        self.modality_list = [
            modality if part_idx == i else None for i in range(num_parts)
        ]
        self.ready_list = [i == part_idx for i in range(num_parts)]
        self.embedding_list = [
            embedding if i == part_idx else None for i in range(num_parts)
        ]
        self.embedding_shape_list = [
            embedding_shape if i == part_idx else None for i in range(num_parts)
        ]
        for attr in self.video_meta_attrs:
            setattr(self, attr, [None] * num_parts)

        self._set_part_grid(part_idx, modality, self.get_grid())
        if modality == Modality.VIDEO:
            self._set_video_meta_for_part(part_idx, kwargs)
        if modality == Modality.IMAGE:
            self._set_image_meta_for_part(part_idx, kwargs)

    def _set_image_meta_for_part(self, part_idx, source):
        for attr_name in _GENERAL_IMAGE_META_ATTRS:
            val = (
                source.get(attr_name)
                if isinstance(source, dict)
                else getattr(source, attr_name, None)
            )
            if val is not None:
                getattr(self, attr_name)[part_idx] = val

    def _set_part_grid(self, part_idx, modality, grid):
        """Set the grid for one part according to modality (IMAGE/VIDEO/AUDIO)."""
        spec = _MODALITY_GRID_ATTRS.get(modality)
        if spec is None:
            raise ValueError(f"Invalid modality: {modality}")
        attr_name, flatten = spec
        value = grid.flatten() if flatten else grid
        getattr(self, attr_name)[part_idx] = value

    def _set_video_meta_for_part(self, part_idx, source):
        """Copy video_timestamps and second_per_grid_ts from source (dict or object)."""
        for attr_name in self.video_meta_attrs:
            val = (
                source.get(attr_name)
                if isinstance(source, dict)
                else getattr(source, attr_name, None)
            )
            if val is not None:
                getattr(self, attr_name)[part_idx] = val

    @classmethod
    def from_embedding_data(
        cls,
        embedding_data: EmbeddingData,
        model_type: Optional[str] = None,
    ):
        """Create MultiModalEmbeddingData from an EmbeddingData instance."""
        _validate_embedding_part(embedding_data)
        # Only forward known optional attrs (e.g. video metadata) so they land on the instance
        extra = {}
        if getattr(embedding_data, "item_hashes", None) is not None:
            extra["item_hashes"] = embedding_data.item_hashes
        for attr in video_meta_attrs_for(model_type):
            val = getattr(embedding_data, attr, None)
            if val is not None:
                extra[attr] = val
        for attr in _GENERAL_IMAGE_META_ATTRS:
            val = getattr(embedding_data, attr, None)
            if val is not None:
                extra[attr] = val
        mm_data = cls(
            part_idx=embedding_data.part_idx,
            num_parts=embedding_data.num_parts,
            req_id=embedding_data.req_id,
            grid_dim=embedding_data.grid_dim,
            modality=embedding_data.modality,
            embedding=embedding_data.embedding,
            embedding_shape=embedding_data.shape,
            model_type=model_type,
            **extra,
        )
        mm_data.send_time = embedding_data.send_time
        return mm_data

    def __repr__(self):
        return f"MultiModalEmbeddingData(req_id={self.req_id}, num_parts={self.num_parts}, part_idx={self.part_idx}, modality={self.modality})"

    def get_embedding(self, is_concat=False):
        if is_concat:
            groups = defaultdict(list)
            for i, e in enumerate(self.embedding_list):
                if e is not None:
                    groups[self.modality_list[i]].append(e)
            return {mod: torch.cat(tensors, dim=0) for mod, tensors in groups.items()}
        return self.embedding_list

    @property
    def ready(self):
        return sum(self.ready_list) == self.num_parts

    def get_mm_extra_meta(self):
        """Build kwargs for mm_processor.get_mm_data() from grid and optional video meta."""
        kwargs = {
            "img_grid_thw": _cat_grid(self.img_grid_thw),
            "video_grid_thw": _cat_grid(self.video_grid_thw),
            "audio_feature_lens": _cat_grid(
                self.audio_feature_lens, flatten_items=True
            ),
        }
        for attr in self.video_meta_attrs:
            lst = getattr(self, attr, None)
            if not lst:
                continue
            valid = [a for a in lst if a is not None]
            if not valid:
                continue
            if attr in _VIDEO_META_TENSOR_ATTRS:
                kwargs[attr] = torch.cat(valid, dim=0)
            else:
                kwargs[attr] = list(itertools.chain(*valid))
        for attr in _GENERAL_IMAGE_META_ATTRS:
            valid = [value for value in getattr(self, attr) if value is not None]
            if valid:
                kwargs[attr] = list(itertools.chain(*valid))
        return kwargs

    def get_item_hashes_by_modality(self) -> Dict[Modality, List[int]]:
        """Return ordered hashes for modalities whose non-empty parts are complete."""
        hashes_by_modality = defaultdict(list)
        invalid_modalities = set()

        for part_idx, modality in enumerate(self.modality_list):
            if modality is None:
                continue

            shape = self.embedding_shape_list[part_idx]
            is_empty_part = bool(shape is not None and len(shape) > 0 and shape[0] == 0)
            part_hashes = self.item_hashes_by_part[part_idx]
            if part_hashes is None:
                if not is_empty_part:
                    invalid_modalities.add(modality)
                continue
            if not isinstance(part_hashes, (list, tuple)) or any(
                not isinstance(item_hash, int) or isinstance(item_hash, bool)
                for item_hash in part_hashes
            ):
                invalid_modalities.add(modality)
                continue
            hashes_by_modality[modality].extend(part_hashes)

        return {
            modality: hashes
            for modality, hashes in hashes_by_modality.items()
            if modality not in invalid_modalities and hashes
        }

    def inject_item_hashes(self, processor_output) -> None:
        """Attach encoder hashes to rebuilt items, falling back per modality."""
        hashes_by_modality = self.get_item_hashes_by_modality()
        items_by_modality = defaultdict(list)
        for item in processor_output.mm_items:
            items_by_modality[item.modality].append(item)

        for modality, item_hashes in hashes_by_modality.items():
            items = items_by_modality.get(modality, [])
            if len(items) == len(item_hashes):
                assignments = list(zip(items, item_hashes))
            elif len(items) == 1 and len(item_hashes) > 1:
                assignments = [(items[0], combine_ordered_item_hashes(item_hashes))]
            else:
                logger.warning(
                    "Ignoring encoder item hashes for %s: received %d hashes "
                    "but rebuilt %d items",
                    modality.name,
                    len(item_hashes),
                    len(items),
                )
                continue

            for item, item_hash in assignments:
                item.set_hash(item_hash)

    def add(self, embedding_data: EmbeddingData):
        _validate_embedding_part(embedding_data, current=self)
        pid = embedding_data.part_idx
        self.ready_list[pid] = True
        self.item_hashes_by_part[pid] = getattr(embedding_data, "item_hashes", None)
        self.modality_list[pid] = embedding_data.modality
        self.embedding_list[pid] = embedding_data.get_embedding()
        self.embedding_shape_list[pid] = embedding_data.shape
        self._set_part_grid(pid, embedding_data.modality, embedding_data.get_grid())
        if embedding_data.modality == Modality.VIDEO:
            self._set_video_meta_for_part(pid, embedding_data)
        if embedding_data.modality == Modality.IMAGE:
            self._set_image_meta_for_part(pid, embedding_data)


def _validate_embedding_part(
    embedding_data: EmbeddingData,
    current: Optional[MultiModalEmbeddingData] = None,
) -> None:
    """Reject malformed part metadata before indexing aggregation buffers."""
    if not isinstance(embedding_data, EmbeddingData):
        raise ValueError(f"expected EmbeddingData, got {type(embedding_data).__name__}")
    if (
        not isinstance(embedding_data.num_parts, int)
        or isinstance(embedding_data.num_parts, bool)
        or embedding_data.num_parts <= 0
    ):
        raise ValueError("num_parts must be a positive integer")
    if (
        not isinstance(embedding_data.part_idx, int)
        or isinstance(embedding_data.part_idx, bool)
        or embedding_data.part_idx < 0
        or embedding_data.part_idx >= embedding_data.num_parts
    ):
        raise ValueError(
            f"part_idx must be in [0, {embedding_data.num_parts}), "
            f"got {embedding_data.part_idx}"
        )
    if current is None:
        return
    if current.req_id != embedding_data.req_id:
        raise ValueError(
            f"embedding req_id mismatch: expected {current.req_id}, "
            f"got {embedding_data.req_id}"
        )
    if current.num_parts != embedding_data.num_parts:
        raise ValueError(
            f"num_parts changed from {current.num_parts} to {embedding_data.num_parts}"
        )
    if current.ready_list[embedding_data.part_idx]:
        raise DuplicateEmbeddingPartError(
            f"duplicate embedding part {embedding_data.part_idx}"
        )


class DuplicateEmbeddingPartError(ValueError):
    """The same part arrived twice for one request.

    A retried ``/send`` whose first response was lost delivers a second
    completion ack for a part the receiver already assembled. That is a
    transport duplicate, not a malformed request: ignoring it keeps the
    request alive, while failing it would turn a lost HTTP response into a
    user-visible error.
    """


def _send_may_have_written(resp) -> bool:
    """True when a failed ``/send`` cannot prove the RDMA write never started.

    A timeout or a dropped connection obviously proves nothing. Neither does
    a 5xx: the DP dispatcher turns a worker timeout into an HTTP 504 error
    envelope after the request was dispatched, so the worker may already be
    writing into the slot. Only an explicit 4xx (validation refused the
    request) is a safe failure.
    """
    if isinstance(resp, (asyncio.TimeoutError, aiohttp.ClientError)):
        return True
    status = getattr(resp, "status", None)
    return isinstance(status, int) and status >= 500


def _aggregate_embedding_part(current, recv_obj, model_type):
    """Fold one received part into the aggregate (the first part creates it)."""
    if current is None:
        return MultiModalEmbeddingData.from_embedding_data(
            recv_obj, model_type=model_type
        )
    try:
        current.add(recv_obj)
    except DuplicateEmbeddingPartError:
        logger.warning(
            "Ignoring duplicate embedding part %s for req_id=%s (retried /send)",
            recv_obj.part_idx,
            current.req_id,
        )
    return current


class WaitingMMRequestStatus(IntEnum):
    FAIL = -1
    PENDING = 0
    SUCCESS = 1
    TIMEOUT = -2


def _select_mm_processor_prompt(recv_req, mm_processor):
    """Mirror tokenizer-side prompt selection for scheduler-side EPD rebuilds."""
    if mm_processor.prefer_tokenized_input and recv_req.input_ids is not None:
        return list(recv_req.input_ids)
    return recv_req.input_text or recv_req.input_ids


def create_part_req_id(original_req_id: str, part_idx: int) -> str:
    """Create a unique part request ID by appending part index suffix."""
    return f"{original_req_id}_local_part_{part_idx}"


def extract_original_req_id(part_req_id: str) -> str:
    """Extract the original request ID from a part request ID."""
    if "_local_part_" in part_req_id:
        return part_req_id.rsplit("_local_part_", 1)[0]
    return part_req_id


def _resolve_embedding_part_request_id(
    embedding_data: object, expected_req_id: Optional[str] = None
) -> Optional[str]:
    """Validate and normalize an embedding part ID for safe routing."""
    expected = (
        f" for expected rid={expected_req_id}" if expected_req_id is not None else ""
    )
    if not isinstance(embedding_data, EmbeddingData):
        logger.warning("Dropping non-embedding data%s", expected)
        return None
    if not isinstance(embedding_data.req_id, str):
        logger.warning("Dropping embedding data with a non-string req_id%s", expected)
        return None
    original_req_id = extract_original_req_id(embedding_data.req_id)
    if expected_req_id is not None and original_req_id != expected_req_id:
        logger.warning(
            "Dropping stale embedding data: expected rid=%s, got rid=%s "
            "(likely from ZMQ port reuse)",
            expected_req_id,
            embedding_data.req_id,
        )
        return None
    embedding_data.req_id = original_req_id
    return original_req_id


def _embedding_part_matches_request(
    embedding_data: object, expected_req_id: str
) -> bool:
    """Normalize a matching part ID; reject stale data from a reused socket."""
    return (
        _resolve_embedding_part_request_id(embedding_data, expected_req_id) is not None
    )


def _encoder_media_item(mm_item: dict):
    """Keep per-media options aligned while preserving the legacy URL shape."""
    item = {
        key: value
        for key, value in mm_item.items()
        if key != "modality" and value is not None
    }
    return item["url"] if set(item) == {"url"} else item


def calculate_modality_num_parts(modalities, num_items_assigned):
    """
    Calculate total number of parts and number of parts per modality.

    Args:
        modalities: List of modalities in order
        num_items_assigned: Dictionary mapping modality to list of assignment counts per encoder

    Returns:
        Tuple of (total_num_parts, modality_num_parts_dict)
        - total_num_parts: Total number of parts across all modalities
        - modality_num_parts: Dictionary mapping modality to number of parts for that modality
    """
    total_num_parts = 0
    modality_num_parts = {}
    for modality in modalities:
        num_items_assigned_modality = num_items_assigned.get(modality)
        num_parts = sum(1 for x in num_items_assigned_modality if x != 0)
        modality_num_parts[modality] = num_parts
        total_num_parts += num_parts
    return total_num_parts, modality_num_parts


class WaitingMMRequestBase(ABC):
    """One in-flight multimodal request on a scheduler rank, waiting for
    encoder embeddings. Owns the shared machinery: the ZMQ receive loop,
    failure handling (_fail_and_release), pool-slot lifetime, and the
    TP-consistent status. Subclasses bind the transport.
    """

    def __init__(
        self,
        rid: str,
        recv_req: TokenizedGenerateReqInput,
        mm_processor,
        encoder_urls,
        model_type,
        host_name,
        receive_count,
        embedding_pool: Optional["EmbeddingPool"] = None,
        zmq_context=None,
        embedding_port=None,
        registration_runner: Optional[_ReceiveRegistrationRunner] = None,
    ):
        self.rid = rid
        self.recv_req = recv_req
        self.mm_inputs = None
        self.error = None
        self.thread = None
        self.mm_processor = mm_processor
        self.encoder_urls = encoder_urls
        self.model_type = model_type
        self.lease_pool_slots = model_type in _POOL_SLOT_LEASE_MODEL_TYPES
        self.host_name = host_name
        self.receive_count = receive_count
        self.num_items_assigned = recv_req.num_items_assigned
        self.zmq_context = zmq_context or zmq.Context()
        if embedding_port is None:
            self.embedding_port, self.recv_socket = get_zmq_socket_on_host(
                self.zmq_context, zmq.PULL, host=host_name
            )
        else:
            self.embedding_port = embedding_port
            self.recv_socket = None
        logger.info(f"Waiting for input {self.embedding_port = }")
        self.recv_embedding_data = None
        # ok=1 pending=0 fail=-1
        self.status = WaitingMMRequestStatus.PENDING
        self.error_msg = None
        self.error_code = None
        self.start_time = time.time()
        # Optional GPU pool bounding received embeddings (zmq_to_scheduler):
        # _try_recv_mm_data stages parts into one slot, staying PENDING while
        # the pool is full.
        self.embedding_pool = embedding_pool
        self.embeddings_buffer = None
        self._pool_slot_id: Optional[int] = None
        # Success-path finalizer handle so abort can release the slot early.
        self._mm_finalizer: Optional[Callable[[], None]] = None
        self._pool_full_warned = False
        self.registration_runner = registration_runner
        self.registration_future = None
        self.registration_error = None
        self.registration_lock = threading.Lock()

    @abstractmethod
    def send_encode_request(self) -> None:
        """Kick off the transport-specific encode / receive flow."""

    def _try_recv_mm_data(self):
        if self.status != WaitingMMRequestStatus.PENDING:
            return

        with self.registration_lock:
            registration_error, self.registration_error = (
                self.registration_error,
                None,
            )
        if registration_error is not None:
            self._fail_and_release(*registration_error)
            return

        # A complete request can remain pending while the GPU pool is full.
        # Retry assembly on every scheduler tick, including shared-socket mode.
        if self.recv_embedding_data is not None and self.recv_embedding_data.ready:
            if self._assemble_mm_inputs_from_embeddings():
                self.close_recv_socket()
            return

        if self.recv_socket is None:
            return

        while self.recv_embedding_data is None or not self.recv_embedding_data.ready:
            try:
                parts = self.recv_socket.recv_multipart(flags=zmq.NOBLOCK, copy=False)
            except zmq.Again:
                # No data available yet, wait a bit and retry
                return
            except zmq.ZMQError:
                # Socket closed by another path (e.g. the RDMA receive thread
                # after an encoder error); status is already terminal.
                return
            self.consume_parts(parts)
            if self.status != WaitingMMRequestStatus.PENDING:
                return

    def consume_parts(self, parts) -> None:
        """Consume one message from either a per-request or shared ZMQ socket."""
        if self.status != WaitingMMRequestStatus.PENDING:
            return

        try:
            recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
            if not self._is_valid_embedding_part(recv_obj):
                return
            if getattr(recv_obj, "error_msg", None) is not None:
                logger.warning(
                    f"Received error signal from encoder for {self.rid}: "
                    f"{recv_obj.error_msg} {recv_obj.error_code = }"
                )
                self._fail_and_release(recv_obj.error_msg, recv_obj.error_code)
                return
            # ZMQ materializes frame 1; RDMA already wrote the registered buffer.
            self._extract_embedding_from_buffer(recv_obj, parts)
            self.recv_embedding_data = _aggregate_embedding_part(
                self.recv_embedding_data, recv_obj, self.model_type
            )
        except Exception as e:
            # A malformed message must fail this request, not the scheduler loop.
            logger.exception("Failed to decode embedding message for rid=%s", self.rid)
            self._fail_and_release(f"Failed to decode embedding message: {e}")
            return

        if (
            self.recv_embedding_data.ready
            and self._assemble_mm_inputs_from_embeddings()
        ):
            self.close_recv_socket()

    def close_recv_socket(self) -> None:
        if self.recv_socket is not None:
            self.recv_socket.close()
            self.recv_socket = None

    def _fail_and_release(self, error_msg, error_code=None) -> None:
        """Terminal failure: record the error, free buffers, close the socket."""
        self.error_msg = error_msg
        self.error_code = error_code
        self.status = WaitingMMRequestStatus.FAIL
        self.release_resources()
        self.close_recv_socket()

    def _is_valid_embedding_part(self, recv_obj) -> bool:
        """Check for and drop stale or out-of-sync payloads; normalize the part req_id to the original rid."""
        return _embedding_part_matches_request(recv_obj, self.recv_req.rid)

    @abstractmethod
    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        """Materialize ``recv_obj.embedding`` from one received part message."""

    @abstractmethod
    def _prepare_embedding_buffer(self) -> bool:
        """Make ``embeddings_buffer`` ready for assembly, or leave it None
        for the CPU-concat path. False = not ready yet, stay PENDING."""

    def _view_dtype(self):
        """dtype of the bytes in ``embeddings_buffer``."""
        return self.recv_embedding_data.dtype

    def _assemble_mm_inputs_from_embeddings(self) -> bool:
        """Assemble mm_inputs from the received embeddings and mark
        SUCCESS/FAIL. Failures are caught so they still reach the TP-wide
        status all-reduce.

        Returns True when done so the caller closes the recv socket; False
        when the buffer is not ready yet (stay PENDING, retry next tick) or
        the request can never fit the pool (already FAILed, socket closed).
        """
        try:
            if not self._prepare_embedding_buffer():
                return False
            if self.embeddings_buffer is not None:
                # Zero-copy per-modality views into the GPU buffer; slot
                # lifetime is bound to mm_inputs GC in _finish_assemble.
                recv_embedding = _view_pool_buffer_by_modality(
                    self.embeddings_buffer,
                    self.recv_embedding_data,
                    self._view_dtype(),
                )
            else:
                recv_embedding = self.recv_embedding_data.get_embedding(is_concat=True)
            self._finish_assemble(recv_embedding)
            # Releases whatever is still attached: no-op once the slot was
            # detached; RDMA's override also deregisters non-pool buffers.
            self._cleanup_gpu_buffer()
        except Exception as e:
            self._fail_assemble(e)
        return True

    def _finish_assemble(self, recv_embedding) -> None:
        """Build validated mm data, bind its pool slot, then publish it."""
        mm_inputs = self.mm_processor.get_validated_mm_data(
            _select_mm_processor_prompt(self.recv_req, self.mm_processor),
            recv_embedding,
            **self.recv_embedding_data.get_mm_extra_meta(),
        )
        self.recv_embedding_data.inject_item_hashes(mm_inputs)
        self._bind_pool_slot_to_mm_inputs(mm_inputs)
        self.recv_req.mm_inputs = mm_inputs
        self.recv_req.input_ids = array("q", mm_inputs.input_ids)
        self.status = WaitingMMRequestStatus.SUCCESS

    def _fail_assemble(self, e: Exception) -> None:
        logger.exception("Failed to assemble multimodal inputs for rid=%s", self.rid)
        self._fail_and_release(f"Failed to assemble multimodal inputs: {e}")

    def _bind_pool_slot_to_mm_inputs(self, mm_inputs) -> bool:
        """Bind pool-slot release to mm_inputs' lifetime. Returns True if bound."""
        if (
            mm_inputs is None
            or self._pool_slot_id is None
            or self.embedding_pool is None
        ):
            return False
        # Keep the handle so abort can release the slot immediately.
        if self.lease_pool_slots:
            # The scheduler rebuilds mm_inputs into a new MultimodalInputs that shares
            # only the items, so the items (not mm_inputs) must own the slot.
            lease = EmbeddingSlotLease(self.embedding_pool, self._pool_slot_id)
            _attach_slot_leases(mm_inputs, [lease])
            self._mm_finalizer = lease.release
        else:
            self._mm_finalizer = self.embedding_pool.release_on_gc(
                mm_inputs, self._pool_slot_id
            )
        _mark_keep_device_embedding(mm_inputs)
        if self.embedding_pool.is_shared_host:
            _mark_shared_host_embeddings(mm_inputs)
        # Detach so _cleanup_gpu_buffer no-ops; the lease/finalizer now owns release.
        self._pool_slot_id = None
        self.embeddings_buffer = None
        return True

    def _cleanup_gpu_buffer(self):
        if self._pool_slot_id is not None and self.embedding_pool is not None:
            self.embedding_pool.release(self._pool_slot_id)
            self._pool_slot_id = None
        self.embeddings_buffer = None

    def release_resources(self):
        """Free pool/GPU resources on abort/fail/timeout. Idempotent."""
        registration_future, self.registration_future = (
            self.registration_future,
            None,
        )
        if registration_future is not None and not registration_future.done():
            registration_future.cancel()
        self._cleanup_gpu_buffer()
        finalizer, self._mm_finalizer = self._mm_finalizer, None
        if finalizer is not None:
            finalizer()  # at-most-once; a later GC call becomes a no-op


# For zmq_to_scheduler: embedding parts arrive as ZMQ payload frames and
# are optionally staged into the GPU EmbeddingPool.
class WaitingZmqRequest(WaitingMMRequestBase):
    def _start_registration(self, coroutine) -> None:
        if self.registration_runner is None:
            coroutine.close()
            self._fail_and_release(
                "Encoder receive registration runner is unavailable",
                int(HTTPStatus.INTERNAL_SERVER_ERROR),
            )
            return

        self.registration_future = self.registration_runner.submit(coroutine)
        self.registration_future.add_done_callback(self._on_registration_done)

    def _on_registration_done(self, future) -> None:
        if future.cancelled():
            return
        error = future.exception()
        if error is None:
            return
        logger.error(
            "Failed to register encoder receive URL for rid=%s: %s",
            self.rid,
            error,
            exc_info=error,
        )
        with self.registration_lock:
            self.registration_error = (
                f"Failed to register receive URL with encoder: {error}",
                int(HTTPStatus.BAD_GATEWAY),
            )

    def send_encode_request(self):
        async def _send_single_request(session, url, payload):
            try:
                async with session.post(
                    url, json=payload, allow_redirects=False
                ) as response:
                    # Redirects are not followed, and raise_for_status()
                    # accepts 3xx: require the real success status explicitly
                    # so a proxied redirect fails fast instead of stalling the
                    # request waiting for encoder data that never arrives.
                    if response.status != 200:
                        raise RuntimeError(
                            f"encoder /scheduler_receive_url returned "
                            f"HTTP {response.status}"
                        )
                    return await response.text()
            except Exception as e:
                logger.error(f"Failed to send request to {url}: {e}")
                raise

        async def send_embedding_port(req_id, receive_count, host_name, embedding_port):
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
                )
            ) as session:
                tasks = []
                logger.info(f"{self.num_items_assigned = } ")

                # Calculate part_idx_offset similar to encode() method
                modalities = list(self.num_items_assigned.keys())
                _, modality_num_parts = calculate_modality_num_parts(
                    modalities, self.num_items_assigned
                )

                part_idx_offset = 0
                for modality in modalities:
                    assigned_nums = self.num_items_assigned[modality]
                    num_parts = modality_num_parts[modality]
                    cum_idx = 0
                    for idx, assigned_num in enumerate(assigned_nums):
                        if assigned_num == 0:
                            continue
                        part_idx = part_idx_offset + cum_idx
                        part_req_id = create_part_req_id(req_id, part_idx)
                        encoder_url = self.encoder_urls[idx]
                        target_url = f"{encoder_url}/scheduler_receive_url"
                        payload = {
                            "req_id": part_req_id,
                            "receive_count": receive_count,
                            "receive_url": NetworkAddress(
                                host_name, embedding_port
                            ).to_host_port_str(),
                            "modality": modality.name,
                        }
                        logger.info(
                            f"Preparing to send to {target_url} with part_req_id={part_req_id}"
                        )
                        task = _send_single_request(session, target_url, payload)
                        tasks.append(task)
                        cum_idx += 1
                    part_idx_offset += num_parts

                if not tasks:
                    logger.info("No tasks to send.")
                    return
                logger.info(f"Concurrently sending {len(tasks)} requests...")
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for i, result in enumerate(results):
                    if isinstance(result, asyncio.TimeoutError):
                        timeout_val = envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
                        logger.error(
                            f"Request {i} to encoder /scheduler_receive_url timed out "
                            f"({timeout_val}s) for req_id={req_id}"
                        )
                    elif isinstance(result, Exception):
                        logger.error(
                            f"Request {i} to encoder /scheduler_receive_url failed for "
                            f"req_id={req_id}: {result}",
                            exc_info=result,
                        )
                    else:
                        logger.debug(f"Request {i} succeeded.")
                failed = [r for r in results if isinstance(r, BaseException)]
                if failed:
                    raise failed[0]

        self._start_registration(
            send_embedding_port(
                self.recv_req.rid,
                self.receive_count,
                self.host_name,
                self.embedding_port,
            )
        )

    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        """ZMQ transport carries the embedding bytes as frame 1. Clone so we
        don't depend on the ZMQ buffer after the next recv."""
        buffer = parts[1].buffer if hasattr(parts[1], "buffer") else parts[1]
        recv_obj.embedding = (
            torch.frombuffer(buffer, dtype=recv_obj.dtype)
            .reshape(recv_obj.shape)
            .clone()
        )

    def _prepare_embedding_buffer(self) -> bool:
        """Stage the CPU parts into the GPU pool when one is configured;
        without a pool the CPU-concat path is used (buffer stays None)."""
        if self.embedding_pool is None:
            return True
        return self._try_stage_into_pool()

    def _try_stage_into_pool(self) -> bool:
        """Copy the received parts into one pooled GPU slot, packed in part
        order (modality-contiguous by construction, see _extract_url_data —
        _view_pool_buffer_by_modality asserts this).

        Returns True once ``self.embeddings_buffer`` views the slot; False
        when the pool is currently full (retry next tick) or the request can
        never fit (marked FAIL, socket closed).
        """
        if self.embeddings_buffer is not None:
            return True
        parts = self.recv_embedding_data.embedding_list
        total_bytes = sum(p.nbytes for p in parts if p is not None)
        if total_bytes > self.embedding_pool.size_bytes:
            error_msg = (
                f"EmbeddingPool cannot fit {total_bytes // (1024 * 1024)}MB "
                f"(pool is {self.embedding_pool.size_bytes // (1024 * 1024)}MB). "
                f"Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
            )
            logger.error(f"{error_msg} rid={self.rid}")
            self._fail_and_release(error_msg)
            return False
        staged = self.embedding_pool.try_stage([p for p in parts if p is not None])
        if staged is None:
            if not self._pool_full_warned:
                logger.warning(
                    f"EmbeddingPool full; rid={self.rid} pending for "
                    f"{total_bytes // (1024 * 1024)}MB. Raise "
                    f"SGLANG_EMBEDDING_POOL_SIZE_MB if this is frequent."
                )
                self._pool_full_warned = True
            return False
        self.embeddings_buffer, self._pool_slot_id = staged
        # Drop the CPU clones now that they live in the pool.
        for i in range(len(parts)):
            parts[i] = None
        return True


class WaitingZmqRequestGrpc(WaitingZmqRequest):
    def send_encode_request(self):
        async def send_embedding_port(req_id, receive_count, host_name, embedding_port):
            tasks = []
            # gRPC image-only: flatten modality dict to flat list
            assigned = list(self.num_items_assigned.values())[0]
            logger.info(f"num_items_assigned={assigned}")

            for idx, assigned_num in enumerate(assigned):
                if assigned_num == 0:
                    continue
                encoder_url = self.encoder_urls[idx]
                receive_url = f"{host_name}:{embedding_port}"
                target_url = f"{encoder_url}/SchedulerReceiveUrl"
                logger.info(f"Preparing to send to {target_url}")
                tasks.append(
                    _grpc_scheduler_receive_url(
                        _grpc_target(encoder_url),
                        req_id,
                        receive_url,
                        receive_count,
                    )
                )

            if not tasks:
                logger.info("No tasks to send.")
                return
            logger.info(f"Concurrently sending {len(tasks)} requests...")
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Request {i} failed: {result}")
                else:
                    logger.debug(f"Request {i} succeeded.")
            failed = [r for r in results if isinstance(r, BaseException)]
            if failed:
                raise failed[0]

        self._start_registration(
            send_embedding_port(
                self.recv_req.rid,
                self.receive_count,
                self.host_name,
                self.embedding_port,
            )
        )


class WaitingRDMARequest(WaitingMMRequestBase):
    def __init__(
        self,
        rid,
        recv_req,
        mm_processor,
        encoder_urls,
        host_name,
        receive_count,
        zmq_context,
        embeddings_engine,
        dtype,
        gpu_id=0,
        model_type: Optional[str] = None,
        embedding_pool=None,
        embedding_port=None,
    ):
        super().__init__(
            rid=rid,
            recv_req=recv_req,
            mm_processor=mm_processor,
            encoder_urls=encoder_urls,
            model_type=model_type,
            host_name=host_name,
            receive_count=receive_count,
            embedding_pool=embedding_pool,
            zmq_context=zmq_context,
            embedding_port=embedding_port,
        )
        self.embeddings_engine = embeddings_engine
        self.dtype = dtype
        self.gpu_id = gpu_id
        # The receive thread owns the buffer while _receive_running; once
        # _terminal latches, it releases the buffer itself on exit so the
        # scheduler thread never has to wait on it.
        self._buffer_lock = threading.Lock()
        self._terminal = False
        self._receive_running = False
        self._receive_error = None
        self._receive_error_lock = threading.Lock()

    def send_encode_request(self):
        # Base-class hook. The tokenizer owns /encode, so this rank only pulls
        # sizes and drives the RDMA receive.
        self._receive_running = True
        threading.Thread(target=self._run_receive_in_thread, daemon=True).start()

    def _run_receive_in_thread(self):
        try:
            asyncio.run(self._pull_meta_and_receive_embedding())
        except Exception as e:
            logger.error(f"RDMA receive failed for rid={self.rid}: {e}")
            self._record_receive_error(str(e))
        finally:
            with self._buffer_lock:
                self._receive_running = False
                if self._terminal:
                    self._release_buffer_locked()

    def _record_receive_error(self, error_msg, error_code=None) -> None:
        """Pass a worker-thread failure to the scheduler thread."""
        with self._receive_error_lock:
            self._receive_error = (error_msg, error_code)

    def _try_recv_mm_data(self):
        with self._receive_error_lock:
            receive_error, self._receive_error = self._receive_error, None
        if receive_error is not None:
            self._fail_and_release(*receive_error)
            return
        super()._try_recv_mm_data()

    async def _check_encoder_responses(self, responses, endpoint: str) -> bool:
        """Record network failures for the scheduler thread to consume."""
        error = await _extract_encoder_error(responses, endpoint, f"rid={self.rid}")
        if error is None:
            return True
        self._record_receive_error(*error)
        return False

    async def _post_send_with_retry(self, session, url, payload, attempts: int = 2):
        """POST /send, retrying once on a dropped connection.

        A busy encoder can reset a connection (keep-alive close, worker churn).
        /send is idempotent for a given req_id and destination address, so a
        fresh attempt is safe and keeps a transient reset from failing a
        request that is otherwise fine.
        """
        last_error = None
        timeout = aiohttp.ClientTimeout(
            total=envs.SGLANG_ENCODER_SEND_HTTP_TIMEOUT_S.get()
        )
        for attempt in range(attempts):
            try:
                return await session.post(
                    url,
                    json=payload,
                    timeout=timeout,
                    allow_redirects=False,
                )
            except aiohttp.ClientConnectionError as error:
                last_error = error
                if attempt + 1 < attempts:
                    logger.warning(
                        "Encoder /send connection error for rid=%s (attempt %d/%d): %s",
                        self.rid,
                        attempt + 1,
                        attempts,
                        error,
                    )
                    await asyncio.sleep(0.2)
        raise last_error

    async def _pull_meta_and_receive_embedding(self):
        """Pull per-part sizes, allocate the landing buffer, then drive /send.

        The tokenizer owns /encode; part_idx numbering matches it because both
        derive it from the num_items_assigned frozen onto the request.
        """
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get())
        ) as session:
            prepared = await self._pull_part_meta(session)
            if prepared is None:
                return
            await self._receive_into_buffer(session, *prepared)

    async def _pull_part_meta(self, session):
        """Phase 1: per-part sizes, blocking until the encode publishes."""
        modalities = list(self.num_items_assigned.keys())
        _, modality_num_parts = calculate_modality_num_parts(
            modalities, self.num_items_assigned
        )
        encode_requests = []

        total_num_parts = sum(modality_num_parts.values())
        part_idx_offset = 0
        for modality in modalities:
            assigned_nums = self.num_items_assigned[modality]
            cum_idx = 0
            for idx, assigned_num in enumerate(assigned_nums):
                if assigned_num == 0:
                    continue
                part_idx = part_idx_offset + cum_idx
                encode_requests.append(
                    {
                        "encoder_idx": idx,
                        "part_idx": part_idx,
                        "req_id": create_part_req_id(self.recv_req.rid, part_idx),
                    }
                )
                cum_idx += 1
            part_idx_offset += modality_num_parts[modality]

        tasks = [
            session.post(
                f"{self.encoder_urls[r['encoder_idx']]}/scheduler_receive_meta_data",
                json={"req_id": r["req_id"], "part_idx": r["part_idx"]},
                allow_redirects=False,
            )
            for r in encode_requests
        ]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        if not await self._check_encoder_responses(
            responses, "/scheduler_receive_meta_data"
        ):
            return None
        response_json_list = [await r.json() for r in responses]

        embedding_sizes, response_sorted, total_bytes = (
            _sort_responses_and_compute_total_bytes(
                response_json_list, total_num_parts
            )
        )
        return encode_requests, embedding_sizes, response_sorted, total_bytes

    async def _receive_into_buffer(
        self, session, encode_requests, embedding_sizes, response_sorted, total_bytes
    ):
        """Phase 2/3: allocate this rank's landing buffer and drive /send."""
        total_num_parts = len(embedding_sizes)
        if total_bytes > 0:
            if self.embedding_pool is not None:
                alloc_result = await asyncio.to_thread(
                    self.embedding_pool.alloc, total_bytes
                )
                if alloc_result is None:
                    # Oversize or alloc timeout — fatal for this request.
                    self._record_receive_error(
                        f"EmbeddingPool could not allocate "
                        f"{total_bytes // (1024 * 1024)}MB (oversize or "
                        f"timeout). Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
                    )
                    return
                pool_view, buffer_address, slot_id = alloc_result
                with self._buffer_lock:
                    self.embeddings_buffer = pool_view
                    self._pool_slot_id = slot_id
                logger.info(
                    f"Pool-allocated Mooncake landing buffer "
                    f"(host={getattr(self.embedding_pool, 'on_host', False)}): "
                    f"rid={self.rid}, size={total_bytes}, "
                    f"addr={buffer_address}, slot={slot_id}"
                )
            else:
                gpu_buffer = torch.empty(
                    total_bytes, dtype=torch.uint8, device=f"cuda:{self.gpu_id}"
                )
                self.embeddings_engine.register(
                    gpu_buffer.data_ptr(), gpu_buffer.nbytes
                )
                buffer_address = gpu_buffer.data_ptr()
                with self._buffer_lock:
                    self.embeddings_buffer = gpu_buffer
                logger.info(
                    f"Per-request registered Mooncake GPU landing buffer "
                    f"(pool disabled): rid={self.rid}, size={total_bytes}, "
                    f"addr={buffer_address}"
                )
        else:
            self.embeddings_buffer = None
            buffer_address = 0

        # Abort/timeout may have latched _terminal; don't start RDMA into
        # a buffer that will be released when this thread exits.
        with self._buffer_lock:
            if self._terminal:
                return

        # Phase 2 cont: POST /send. Metadata carries no routing, so the
        # shard comes from our own part map.
        encoder_idx_by_part = {
            r["part_idx"]: r["encoder_idx"] for r in encode_requests
        }
        offset = 0
        send_tasks = []
        for idx in range(total_num_parts):
            rj = response_sorted[idx]
            rj.update(
                {
                    "prefill_host": self.host_name,
                    "embedding_port": self.embedding_port,
                    "session_id": self.embeddings_engine.session_id,
                    "buffer_address": offset + buffer_address,
                    # Frees the embedding once all of us have taken it.
                    "receive_count": self.receive_count,
                }
            )
            send_tasks.append(
                # Bounded on purpose: a stuck /send holds this rank's slot for
                # the generic encoder timeout (30 min) otherwise. A dropped
                # connection gets one fresh attempt.
                self._post_send_with_retry(
                    session,
                    f"{self.encoder_urls[encoder_idx_by_part[idx]]}/send",
                    rj,
                )
            )
            offset += embedding_sizes[idx]

        # Phase 3: Wait for RDMA transfers to complete
        send_responses = await asyncio.gather(*send_tasks, return_exceptions=True)
        if not await self._check_encoder_responses(send_responses, "/send"):
            return
        logger.info(f"RDMA transfers completed for rid={self.rid}")

    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        # The embedding already landed in the pre-registered GPU buffer via
        # RDMA; the completion message carries no payload, so
        # recv_obj.embedding stays None.
        pass

    def _prepare_embedding_buffer(self) -> bool:
        # The receive thread already landed the embedding via RDMA (or left
        # the buffer None for the zero-byte case).
        return True

    def _view_dtype(self):
        # Parts carry no payload (aggregate dtype is None); use the model
        # dtype the receiver was constructed with.
        return self.dtype

    def _cleanup_gpu_buffer(self):
        """Latch _terminal and release the GPU buffer. While the receive
        thread runs it owns the buffer (RDMA may be in flight), so release
        is deferred to its exit hook instead of blocking here. Idempotent."""
        with self._buffer_lock:
            self._terminal = True
            if not self._receive_running:
                self._release_buffer_locked()

    def _release_buffer_locked(self):
        """Caller must hold _buffer_lock."""
        if self.embeddings_buffer is None:
            return
        if self._pool_slot_id is not None:
            # Pool-backed: the backing tensor stays registered; just free the slot.
            self.embedding_pool.release(self._pool_slot_id)
            self._pool_slot_id = None
        else:
            try:
                self.embeddings_engine.deregister(self.embeddings_buffer.data_ptr())
            except Exception:
                logger.exception("Failed to deregister GPU buffer for rid=%s", self.rid)
        self.embeddings_buffer = None


class SharedWaitingRDMARequest(WaitingRDMARequest):
    """Mooncake receive against the cross-process shared host arena.

    The owner (rank 0) posts the real ``/send``, so the encoder performs one
    RDMA write for the whole TP group. Every other rank posts a metadata-only
    ``/send`` -- it still needs the completion ack that carries shapes, offsets
    and item hashes -- and waits for the owner's DATA_READY before assembling
    from its own mapping of the same physical pages.

    Slot ownership: ``_pool_slot_id`` is the request id, and ``embedding_pool``
    is the arena, whose ``release``/``release_on_gc`` acknowledge the slot once
    this rank's reads are fenced. The lease machinery above is unchanged.
    """

    def __init__(self, *args, shared_arena, is_owner: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.arena = shared_arena
        self._is_owner = is_owner
        # True once a slot was requested; assembly must then wait for the
        # owner's DATA_READY, not just for the metadata acks.
        self._expects_buffer = False
        self._failed_acked = False
        # Set when this rank's /send died without proving the encoder stopped
        # writing; the ack then retires the slot range instead of recycling it.
        self._drain_unknown = False
        # True once the slot was handed to the mm_inputs lease. From then on
        # the *consumer* owns the release: `_pool_slot_id` is None by design,
        # so "no buffer" must not be read as "this rank can never read the
        # arena again".
        self._lease_bound = False

    def _bind_pool_slot_to_mm_inputs(self, mm_inputs) -> bool:
        # Same lock as _should_ack_on_thread_exit: otherwise the receive
        # thread could observe the detached buffer (super() nulls it) before
        # the flag below is set, and acknowledge a slot that the consumer now
        # owns.
        with self._buffer_lock:
            bound = super()._bind_pool_slot_to_mm_inputs(mm_inputs)
            if bound:
                self._lease_bound = True
        return bound

    def _ack_once(self) -> None:
        """Tell the owner this rank is done with the request (idempotent)."""
        if self._failed_acked:
            return
        self._failed_acked = True
        try:
            self.arena.release(self.rid, drain_unknown=self._drain_unknown)
        except Exception:
            logger.exception(
                "Shared arena: failed to acknowledge rid=%s", self.rid
            )

    def _release_buffer_locked(self):
        """Release the arena slot in the hook the base class runs *after* the
        receive thread has exited.

        The base ``_cleanup_gpu_buffer`` latches ``_terminal`` and defers this
        call while a transfer may still be running; acking there instead would
        report a safe release before the owner's ``/send`` had a chance to
        fail with a timeout/5xx, and the later ``_drain_unknown`` could never
        be retracted (``_ack_once`` is once-only).

        The base hook also calls ``embedding_pool.release(slot)`` with default
        arguments, which would drop ``_drain_unknown``; the arena slot is
        always acknowledged through ``_ack_once`` here.
        """
        if self._pool_slot_id is not None:
            self._ack_once()
            self._pool_slot_id = None
        self.embeddings_buffer = None

    def release_resources(self):
        """A failed request still has to acknowledge, even if it never got a
        slot: the owner only frees once every rank of the group answered.

        A rank that already owns a slot must not ack here: its receive thread
        may still have an RDMA write (owner) or a chunk copy (peer) in flight,
        and the base class defers that release to the thread's exit or to
        ``_cleanup_gpu_buffer``, which knows when the buffer is idle. A rank
        whose slot was bound to the mm_inputs lease also must not ack here:
        ``super().release_resources()`` ran the lease finalizer, which is the
        single safe release for that slot.
        """
        super().release_resources()
        with self._buffer_lock:
            owns_buffer = self._pool_slot_id is not None or self._receive_running
        if not owns_buffer and not self._lease_bound:
            self._ack_once()

    def _run_receive_in_thread(self):
        try:
            super()._run_receive_in_thread()
        finally:
            # The thread owns the buffer while it runs. Once it is gone and
            # this rank holds no buffer, it can never read the arena for this
            # rid again, so acknowledge unconditionally. Gating this on the
            # terminal status lost acks: the scheduler thread can fail the
            # request while this thread is still unwinding (status still
            # PENDING here, and the scheduler saw _receive_running=True, so it
            # did not ack either), and the owner then held the slot until TTL
            # and abandoned it.
            if self._should_ack_on_thread_exit():
                self._ack_once()

    def _should_ack_on_thread_exit(self) -> bool:
        """Whether the receive thread may acknowledge on its way out.

        The thread owns the buffer while it runs; once it is gone and this
        rank holds no buffer, it can never read the arena for this rid again.
        A bound lease is different: the scheduler may assemble (and detach the
        buffer) between this thread clearing ``_receive_running`` and this
        check. The consumer still reads the arena through the lease, so only
        the lease may release the slot.
        """
        with self._buffer_lock:
            owns_buffer = (
                self._pool_slot_id is not None
                or self.embeddings_buffer is not None
            )
        return not owns_buffer and not self._lease_bound

    async def _receive_into_buffer(
        self, session, encode_requests, embedding_sizes, response_sorted, total_bytes
    ):
        total_num_parts = len(embedding_sizes)
        buffer_address = 0
        if total_bytes > 0:
            self._expects_buffer = True
            assign = await asyncio.to_thread(
                self.arena.request_slot, self.rid, total_bytes
            )
            if assign is None:
                reason = (
                    f"SharedEmbeddingArena could not allocate "
                    f"{total_bytes // (1024 * 1024)}MB for rid={self.rid}"
                )
                self.arena.mark_failed(self.rid, reason)
                self._record_receive_error(reason)
                return
            slot_offset, _ = assign
            with self._buffer_lock:
                self.embeddings_buffer = self.arena.view(slot_offset, total_bytes)
                self._pool_slot_id = self.rid
            if self._is_owner:
                # Only the owner's address is registered with mooncake.
                buffer_address = self.arena.base + slot_offset
            logger.info(
                "Shared arena slot: rid=%s size=%dMB offset=%d owner=%s",
                self.rid,
                total_bytes // (1024 * 1024),
                slot_offset,
                self._is_owner,
            )
        else:
            self.embeddings_buffer = None

        # Abort/timeout may have latched _terminal; don't start RDMA into
        # a buffer that will be released when this thread exits.
        with self._buffer_lock:
            if self._terminal:
                return

        encoder_idx_by_part = {
            r["part_idx"]: r["encoder_idx"] for r in encode_requests
        }
        offset = 0
        send_tasks = []
        for idx in range(total_num_parts):
            rj = response_sorted[idx]
            rj.update(
                {
                    "prefill_host": self.host_name,
                    "embedding_port": self.embedding_port,
                    "session_id": self.embeddings_engine.session_id,
                    "buffer_address": offset + buffer_address,
                    "receive_count": self.receive_count,
                }
            )
            if not self._is_owner:
                # Peer: metadata ack only, the owner moves the bytes.
                rj["meta_only"] = True
            send_tasks.append(
                # Bounded on purpose: a stuck /send holds this rank's slot for
                # the generic encoder timeout (30 min) otherwise. A dropped
                # connection gets one fresh attempt.
                self._post_send_with_retry(
                    session,
                    f"{self.encoder_urls[encoder_idx_by_part[idx]]}/send",
                    rj,
                )
            )
            offset += embedding_sizes[idx]

        send_responses = await asyncio.gather(*send_tasks, return_exceptions=True)
        if self._is_owner and any(
            _send_may_have_written(resp) for resp in send_responses
        ):
            # The encoder keeps a zero-copy transfer alive after its HTTP
            # caller goes away, so a write may still be in flight into this
            # slot. A timeout, a dropped connection, or a 5xx (the DP
            # dispatcher reports a worker timeout as an HTTP 504 envelope)
            # proves nothing; only an explicit 4xx proves the transfer never
            # started.
            self._drain_unknown = True
        if not await self._check_encoder_responses(send_responses, "/send"):
            self.arena.mark_failed(self.rid, "encoder /send failed")
            return

        if total_bytes <= 0:
            return
        if self._is_owner:
            # The transfer completed inside /send; publish it for the peers.
            self.arena.mark_data_ready(self.rid)
            logger.info(
                "Shared arena RDMA landed: rid=%s size=%dMB",
                self.rid,
                total_bytes // (1024 * 1024),
            )
        else:
            timeout = envs.SGLANG_ENCODER_RECV_TIMEOUT.get()
            if not await asyncio.to_thread(
                self.arena.wait_data_ready, self.rid, timeout
            ):
                reason = self.arena.failure_reason(self.rid)
                self._record_receive_error(reason)
                return

        # One-time proof that every rank's mapping sees the owner's bytes.
        global _shared_arena_head_logged
        if not _shared_arena_head_logged and self.embeddings_buffer is not None:
            _shared_arena_head_logged = True
            logger.info(
                "Shared arena view check: rid=%s owner=%s head=%s",
                self.rid,
                self._is_owner,
                self.embeddings_buffer[:16].tolist(),
            )

    def _prepare_embedding_buffer(self) -> bool:
        # Assembly must not read the slot before the owner's RDMA committed,
        # and must not run before this rank's own slot assignment arrived.
        if not self._expects_buffer:
            return True
        return self.embeddings_buffer is not None and self.arena.is_data_ready(
            self.rid
        )


def _release_glm_received_part(pool, engine, buffer, slot):
    if slot is not None:
        pool.release(slot)
    elif buffer.nbytes:
        engine.deregister(buffer.data_ptr())


class GlmWaitingRDMARequest(WaitingRDMARequest):
    """Source GLM per-part pipeline on main's scheduler-owned GPU receive pool."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._part_buffers = {}
        self._part_finalizers = []
        self._posted_rdma = False
        self._received_all_parts = False

    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        if recv_obj.dtype is not None and recv_obj.dtype != self.dtype:
            raise ValueError(
                f"Encoder embedding dtype {recv_obj.dtype} does not match {self.dtype}"
            )
        return super()._extract_embedding_from_buffer(recv_obj, parts)

    async def _pull_meta_and_receive_embedding(self):
        routes = self.recv_req.encoder_part_routes
        if not routes:
            # Requests emitted by older tokenizer workers retain main's layout.
            return await super()._pull_meta_and_receive_embedding()
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get())
        ) as session:

            async def receive_part(route):
                headers = {"Request-Id": route["req_id"]}
                url = self.encoder_urls[route["encoder_idx"]]
                try:
                    async with session.post(
                        f"{url}/scheduler_receive_meta_data",
                        json={"req_id": route["req_id"], "part_idx": route["part_idx"]},
                        headers=headers,
                        allow_redirects=False,
                    ) as response:
                        if not await self._check_encoder_responses(
                            [response], "/scheduler_receive_meta_data"
                        ):
                            return False
                        metadata = await response.json()
                    nbytes = metadata["embedding_size"]
                    if nbytes < 0:
                        raise ValueError("Negative encoder embedding size")
                    if self.embedding_pool is not None and nbytes:
                        allocation = await asyncio.to_thread(
                            self.embedding_pool.alloc, nbytes
                        )
                        if allocation is None:
                            raise RuntimeError(
                                f"EmbeddingPool cannot allocate {nbytes} bytes for {route['req_id']}"
                            )
                        buffer, address, slot = allocation
                    else:
                        buffer = torch.empty(
                            nbytes, dtype=torch.uint8, device=f"cuda:{self.gpu_id}"
                        )
                        address, slot = (buffer.data_ptr() if nbytes else 0), None
                        if nbytes:
                            ret = self.embeddings_engine.register(address, nbytes)
                            if ret not in (None, 0):
                                raise RuntimeError(f"Mooncake register failed: {ret}")
                    with self._buffer_lock:
                        self._part_buffers[route["part_idx"]] = (buffer, slot, nbytes)
                        if self._terminal:
                            return False
                        self._posted_rdma = True
                    payload = {
                        **metadata,
                        "req_id": route["req_id"],
                        "part_idx": route["part_idx"],
                        "prefill_host": self.host_name,
                        "embedding_port": self.embedding_port,
                        "session_id": self.embeddings_engine.session_id,
                        "buffer_address": address,
                        "receive_count": self.receive_count,
                    }
                    async with session.post(
                        f"{url}/send",
                        json=payload,
                        headers=headers,
                        allow_redirects=False,
                    ) as response:
                        return await self._check_encoder_responses([response], "/send")
                except Exception as error:
                    # Report immediately; sibling transfers still own their buffers
                    # until this receive thread drains, just like main's lifecycle.
                    self._record_receive_error(str(error))
                    return False

            results = await asyncio.gather(*(receive_part(route) for route in routes))
            self._received_all_parts = all(results)

    def _assemble_mm_inputs_from_embeddings(self):
        if not self.recv_req.encoder_part_routes:
            return super()._assemble_mm_inputs_from_embeddings()
        # ACK arrival alone does not prove every HTTP /send drained successfully.
        if self._receive_running or not self._received_all_parts:
            return False
        try:
            groups = defaultdict(list)
            for idx, shape in enumerate(self.recv_embedding_data.embedding_shape_list):
                buffer, _, nbytes = self._part_buffers[idx]
                if shape is None or nbytes != int(np.prod(shape)) * self.dtype.itemsize:
                    raise ValueError(f"Encoder part {idx} shape/byte length mismatch")
                part = buffer[:nbytes].view(self.dtype).reshape(shape)
                groups[self.recv_embedding_data.modality_list[idx]].append(part)
            embeddings = {
                modality: EmbeddingChunks(parts) for modality, parts in groups.items()
            }
            self._finish_assemble(embeddings)
            self._cleanup_gpu_buffer()
        except Exception as error:
            self._fail_assemble(error)
        return True

    def _bind_pool_slot_to_mm_inputs(self, mm_inputs):
        if not self.recv_req.encoder_part_routes:
            return super()._bind_pool_slot_to_mm_inputs(mm_inputs)
        # GPU views remain live through model consumption. Bind every part's
        # allocation to the current main MM object; abort can still free it early.
        for buffer, slot, nbytes in self._part_buffers.values():
            if slot is not None:
                finalizer = self.embedding_pool.release_on_gc(mm_inputs, slot)
            elif nbytes:
                finalizer = weakref.finalize(
                    mm_inputs,
                    _release_glm_received_part,
                    self.embedding_pool,
                    self.embeddings_engine,
                    buffer,
                    slot,
                )
            else:
                continue
            self._part_finalizers.append(finalizer)
        _mark_keep_device_embedding(mm_inputs)
        self._part_buffers.clear()
        return True

    def _release_part(self, buffer, slot):
        if slot is not None:
            self.embedding_pool.release(slot)
        elif buffer.nbytes:
            self.embeddings_engine.deregister(buffer.data_ptr())

    def _release_buffer_locked(self):
        super()._release_buffer_locked()
        parts, self._part_buffers = self._part_buffers, {}
        for buffer, slot, _ in parts.values():
            if self._posted_rdma and not self._received_all_parts:
                # A failed HTTP/transfer waiter can leave posted DMA writes.
                defer_rdma_release(self._release_part, buffer, slot)
            else:
                self._release_part(buffer, slot)

    def release_resources(self):
        super().release_resources()
        finalizers, self._part_finalizers = self._part_finalizers, []
        for finalizer in finalizers:
            finalizer()


async def _extract_encoder_error(responses, endpoint, context, encode_requests=None):
    """Return the first ``(message, status)`` error, or None.

    Pure check — logs each error but has no other side effects; the caller
    decides how to react. ``encode_requests`` optionally enriches each log
    line with the matching request's encoder label.
    """
    for i, resp in enumerate(responses):
        ctx = context
        if encode_requests is not None:
            label = encode_requests[i].get(
                "encoder_url", f"idx={encode_requests[i].get('encoder_idx')}"
            )
            ctx = f"{context}, encoder={label}"
        if isinstance(resp, asyncio.TimeoutError):
            timeout_val = envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
            logger.error(
                f"Encoder {endpoint} timeout ({timeout_val}s) for {ctx} (request {i})"
            )
            return (
                f"Encoder {endpoint} timeout ({timeout_val}s)",
                int(HTTPStatus.GATEWAY_TIMEOUT),
            )
        if isinstance(resp, Exception):
            logger.error(
                f"Encoder {endpoint} failed for {ctx} (request {i}): {resp}",
                exc_info=resp,
            )
            return str(resp), int(HTTPStatus.BAD_GATEWAY)
        if resp.status != 200:
            try:
                err = await resp.json()
                msg = err.get("message", "Unknown error")
            except Exception:
                msg = await resp.text()
            logger.error(f"Encoder {endpoint} returned error {resp.status}: {msg}")
            return msg, int(resp.status)
    return None


def _sort_responses_and_compute_total_bytes(response_json_list, total_num_parts):
    """Sort responses by part_idx and compute total embedding bytes."""
    embedding_sizes = [None] * total_num_parts
    response_sorted = [None] * total_num_parts
    for rj in response_json_list:
        idx = rj["part_idx"]
        embedding_sizes[idx] = rj["embedding_size"]
        response_sorted[idx] = rj
    total_bytes = sum(s for s in embedding_sizes if s is not None)
    return embedding_sizes, response_sorted, total_bytes


class EmbeddingPool:
    """Persistent GPU buffer pool for received multimodal embeddings.

    Allocator: first-fit on a free-segment list with 256-byte alignment.
    `alloc()` blocks on a Condition when the pool is full and resumes once
    a peer `release()`s a slot; `try_alloc()` is the non-blocking variant
    for callers that re-poll (the zmq_to_scheduler tick). Each successful
    alloc returns a slot_id that must be passed back to release() when the
    consumer is done with the buffer. With `engine` set (mooncake), the
    buffer is registered once so encoder RDMA writes land in pool slots.
    A release may carry a CUDA event; the slot is reused only after it
    completes, since encoder RDMA writes are not ordered with the stream.
    """

    _ALIGN = 256
    # Arbitrary; how often a blocked alloc() re-checks deferred releases.
    _DEFERRED_POLL_S = 0.001
    # A GPU pool holds the full embedding on every rank; CP row filtering is
    # only valid for the shared host arena (see SharedEmbeddingArena).
    is_shared_host = False

    def __init__(self, gpu_id: int, size_bytes: int, engine=None):
        self.gpu_id = gpu_id
        self.size_bytes = size_bytes
        self.buffer = torch.empty(
            size_bytes, dtype=torch.uint8, device=f"cuda:{gpu_id}"
        )
        self.base = self.buffer.data_ptr()
        self.engine = engine
        if engine is not None:
            engine.register(self.base, self.buffer.nbytes)
        self._segments_free: List[Tuple[int, int]] = [(0, size_bytes)]
        self._inflight: Dict[int, Tuple[int, int]] = {}
        # (ready_event, offset, aligned): released on CPU, still read by queued kernels.
        self._deferred_free: List[Tuple[torch.cuda.Event, int, int]] = []
        self._next_slot_id = 0
        self._total_inflight = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        logger.info(
            f"EmbeddingPool allocated: gpu={gpu_id}, "
            f"size={size_bytes // (1024 * 1024)}MB, base=0x{self.base:x}, "
            f"rdma_registered={engine is not None}"
        )

    def try_alloc(self, nbytes: int) -> Optional[Tuple[torch.Tensor, int, int]]:
        """Non-blocking alloc: ``(tensor_view, gpu_addr, slot_id)``, or
        ``None`` when the pool is currently full (oversize requests also get
        ``None`` — callers detect those via ``size_bytes``)."""
        aligned = (nbytes + self._ALIGN - 1) & ~(self._ALIGN - 1)
        with self._lock:
            return self._try_alloc_locked(nbytes, aligned)

    def try_stage(
        self, parts: List[torch.Tensor]
    ) -> Optional[Tuple[torch.Tensor, int]]:
        """Copy CPU part tensors into one slot, packed in list order.

        Returns ``(slot_view, slot_id)``, or ``None`` when the pool is
        currently full. Seam for future async staging (copy streams).
        """
        alloc_result = self.try_alloc(sum(p.nbytes for p in parts))
        if alloc_result is None:
            return None
        slot_view, _, slot_id = alloc_result
        offset = 0
        for part in parts:
            nbytes = part.nbytes
            slot_view[offset : offset + nbytes].copy_(part.flatten().view(torch.uint8))
            offset += nbytes
        return slot_view, slot_id

    def release_on_gc(self, obj, slot_id: int) -> weakref.finalize:
        """Release ``slot_id`` when ``obj`` is GC'd; the returned finalizer
        can be called early to release now (at-most-once either way)."""
        return weakref.finalize(obj, self.release, slot_id)

    def alloc(
        self, nbytes: int, timeout: float = 60.0
    ) -> Optional[Tuple[torch.Tensor, int, int]]:
        """Allocate `nbytes` from the pool.

        Returns ``(tensor_view, gpu_addr, slot_id)`` on success, or ``None``
        when (a) the request is bigger than the pool itself or (b) the wait
        for a free slot exceeds ``timeout`` seconds.

        When the pool is full of in-flight slots, this call blocks the
        calling thread on a Condition until a peer ``release()`` opens
        enough contiguous space.

        NOTE: no ordering guarantee — notify_all + lock race means
        large requests can starve behind small ones, plus thundering-herd.
        """
        if nbytes > self.size_bytes:
            logger.error(
                f"EmbeddingPool: requested {nbytes // (1024 * 1024)}MB "
                f"exceeds pool capacity {self.size_bytes // (1024 * 1024)}MB. "
                f"Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
            )
            return None
        aligned = (nbytes + self._ALIGN - 1) & ~(self._ALIGN - 1)
        deadline = time.monotonic() + timeout
        warned = False
        with self._cond:
            while True:
                slot = self._try_alloc_locked(nbytes, aligned)
                if slot is not None:
                    return slot
                if not warned:
                    inflight_mb = self._total_inflight // (1024 * 1024)
                    cap_mb = self.size_bytes // (1024 * 1024)
                    logger.warning(
                        f"EmbeddingPool full: "
                        f"{inflight_mb}/{cap_mb}MB in-flight across "
                        f"{len(self._inflight)} requests; queueing a "
                        f"{nbytes // (1024 * 1024)}MB request. Raise "
                        f"SGLANG_EMBEDDING_POOL_SIZE_MB if this is frequent."
                    )
                    warned = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.error(
                        f"EmbeddingPool alloc timed out after "
                        f"{timeout}s waiting for {nbytes // (1024 * 1024)}MB."
                    )
                    return None
                if self._deferred_free:
                    # No release() fires when a deferred event completes; poll for it.
                    remaining = min(remaining, self._DEFERRED_POLL_S)
                self._cond.wait(timeout=remaining)

    def _try_alloc_locked(
        self, nbytes: int, aligned: int
    ) -> Optional[Tuple[torch.Tensor, int, int]]:
        self._reap_deferred_locked()
        for i, (off, length) in enumerate(self._segments_free):
            if length >= aligned:
                if length == aligned:
                    self._segments_free.pop(i)
                else:
                    self._segments_free[i] = (off + aligned, length - aligned)
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                self._inflight[slot_id] = (off, aligned)
                self._total_inflight += aligned
                view = self.buffer[off : off + nbytes]
                return view, self.base + off, slot_id
        return None

    def release(
        self,
        slot_id: int,
        ready_event: Optional[torch.cuda.Event] = None,
        safe_reuse: bool = False,
    ) -> None:
        """Return a previously-allocated slot to the free list and wake any
        blocked alloc() waiters. With ``ready_event``, the space is reused only
        once the event has completed. Idempotent per slot_id.

        ``safe_reuse`` is accepted for interface parity with the shared host
        arena, which skips its reuse delay for normal completions; a device
        pool has no quarantine, so it is ignored here."""
        with self._cond:
            seg = self._inflight.pop(slot_id, None)
            if seg is None:
                return
            off, aligned = seg
            if ready_event is not None and not ready_event.query():
                self._deferred_free.append((ready_event, off, aligned))
                return
            self._free_locked(off, aligned)

    def _reap_deferred_locked(self) -> None:
        if not self._deferred_free:
            return
        still_pending = []
        for ready_event, off, aligned in self._deferred_free:
            if ready_event.query():
                self._free_locked(off, aligned)
            else:
                still_pending.append((ready_event, off, aligned))
        self._deferred_free = still_pending

    def _free_locked(self, off: int, aligned: int) -> None:
        self._total_inflight -= aligned
        self._coalesce_free_locked(off, aligned)
        self._cond.notify_all()

    def _coalesce_free_locked(self, off: int, length: int) -> None:
        self._segments_free.append((off, length))
        self._segments_free.sort()
        merged: List[Tuple[int, int]] = []
        for s_off, s_len in self._segments_free:
            if merged and merged[-1][0] + merged[-1][1] == s_off:
                p_off, p_len = merged[-1]
                merged[-1] = (p_off, p_len + s_len)
            else:
                merged.append((s_off, s_len))
        self._segments_free = merged


class EmbeddingSlotLease:
    """Owns one EmbeddingPool slot on behalf of the mm items that view it.

    Released at most once: early by the embedding consumer once the request's
    last prefill chunk has read it, or by GC when the last holding item dies
    (abort, or a model path that never calls the early hook).
    """

    __slots__ = ("_last_use", "_finalizer", "__weakref__")

    def __init__(self, pool: EmbeddingPool, slot_id: int):
        # A cell, not an attribute: the finalizer must not reference self.
        self._last_use: List[Optional[torch.cuda.Event]] = [None]
        self._finalizer = weakref.finalize(
            self, _release_slot_after_last_use, pool, slot_id, self._last_use
        )

    def mark_used(self, event: Optional[torch.cuda.Event]) -> None:
        if event is not None:
            self._last_use[0] = event

    def release(self, event: Optional[torch.cuda.Event] = None) -> None:
        self.mark_used(event)
        self._finalizer()


def _release_slot_after_last_use(pool, slot_id, last_use) -> None:
    # The consumer releases only after its last read of the slot, fenced by the
    # recorded event: the transfer completed and every reader is done, so a
    # host arena may hand the range out again without the reuse delay.
    pool.release(slot_id, ready_event=last_use[0], safe_reuse=True)


def _attach_slot_leases(mm_inputs, leases: List[EmbeddingSlotLease]) -> None:
    for item in mm_inputs.mm_items:
        item.attach_pool_slot_leases(leases)


def _iter_part_ranges(embedding_data, dtype):
    """Yield ``(part_idx, shape, byte_start, byte_end)`` for each non-None
    part, packed in part order — the buffer layout shared by the encoder's
    RDMA writes and EmbeddingPool.try_stage."""
    elem_size = torch.tensor([], dtype=dtype).element_size()
    offset = 0
    for i in range(embedding_data.num_parts):
        shape = embedding_data.embedding_shape_list[i]
        if shape is None:
            continue
        nbytes = shape[0] * shape[1] * elem_size
        yield i, shape, offset, offset + nbytes
        offset += nbytes


def _view_pool_buffer_by_modality(raw_buffer, embedding_data, dtype):
    """Zero-copy view of raw_buffer as {modality: [total_tokens, hidden]}.

    Parts of the same modality are contiguous in raw_buffer (the encoder
    writes them modality-outer), so each modality is one reshape of the byte
    range — no per-part split, no torch.cat copy.

    Caller must keep raw_buffer's storage alive while the returned views are
    in use. The pool path binds slot release to mm_inputs GC via finalize.
    """
    # mod -> [byte_start, byte_end, total_tokens, hidden]
    mod_info: Dict[Modality, List[int]] = {}
    for i, shape, start, end in _iter_part_ranges(embedding_data, dtype):
        mod = embedding_data.modality_list[i]
        info = mod_info.get(mod)
        if info is None:
            mod_info[mod] = [start, end, shape[0], shape[1]]
        else:
            assert info[3] == shape[1], (
                f"hidden_dim mismatch in modality {mod}: {info[3]} vs {shape[1]}"
            )
            assert info[1] == start, f"non-contiguous parts in modality {mod}"
            info[1] = end
            info[2] += shape[0]
    return {
        mod: raw_buffer[s:e].view(dtype).reshape(tokens, hidden)
        for mod, (s, e, tokens, hidden) in mod_info.items()
    }


class MMReceiverBase(ABC):
    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
    ):
        self.context = zmq.asyncio.Context(20)
        # Scheduler-side receive is polled synchronously. Keep one regular ZMQ
        # context alive for the process instead of creating a temporary context
        # whose destruction also closes its per-request socket.
        self.scheduler_context = zmq.Context()
        self.encoder_transfer_backend = get_disagg().encoder_transfer_backend
        # When ``encode_urls`` is shared with an :class:`EncoderBootstrapServer`
        # (tokenizer manager process), it grows / shrinks in place as encoders
        # register or unregister; the receiver always sees the current set.
        # When None (e.g. in a scheduler subprocess that has no in-process
        # bootstrap), fall back to a snapshot of the static --encoder-urls.
        self.encode_urls: List[str] = (
            encode_urls if encode_urls is not None else list(get_disagg().encoder_urls)
        )
        self.recv_timeout = envs.SGLANG_ENCODER_RECV_TIMEOUT.get()
        self.host = get_local_ip_auto(get_serving().host)
        # A scheduler-side receiver works across its TP group; the tokenizer
        # side has no placement.
        parallel = get_parallel()
        self.pp_rank = parallel.pp_rank if scheduler is not None else None
        self.tp_rank = parallel.tp_rank if scheduler is not None else None
        self.tp_size = parallel.tp_size
        self.tp_group = parallel.tp_group if scheduler is not None else None
        if (
            scheduler is not None
            and get_parallel().attn_dp_enabled
            and get_parallel().attn_cp_size == 1
        ):
            # Work requests are routed independently to each attention DP group.
            # Global TP collectives would wait on ranks with different requests.
            self.tp_group = scheduler.attn_tp_group
            self.tp_size = get_parallel().attn_tp_size
            self.tp_rank = get_parallel().attn_tp_rank
        self.nnodes = get_parallel().nnodes
        self.hostname = get_local_ip_auto()
        self.waiting_list: List[WaitingMMRequestBase] = []
        self.waiting_by_rid: Dict[str, WaitingMMRequestBase] = {}
        self.registration_runner = None
        self.scheduler_embedding_port = None
        self.scheduler_recv_socket = None
        if (
            self.encoder_transfer_backend == "zmq_to_scheduler"
            and scheduler is not None
        ):
            self.registration_runner = _ReceiveRegistrationRunner(
                f"encoder-receive-registration-{self.tp_rank}"
            )
            (
                self.scheduler_embedding_port,
                self.scheduler_recv_socket,
            ) = get_zmq_socket_on_host(
                self.scheduler_context, zmq.PULL, host=self.hostname
            )
            logger.info(
                "Scheduler TP rank %s reuses ZMQ embedding port %s",
                self.tp_rank,
                self.scheduler_embedding_port,
            )
        self.scheduler = scheduler
        self.gpu_id = get_device().gpu_id if scheduler is not None else 0
        self.wait_timeout = envs.SGLANG_ENCODER_RECV_TIMEOUT.get()
        self.embedding_pool = None
        # Set only when SGLANG_EMBEDDING_POOL_SHARING=hsa_ipc; then
        # self.embedding_pool is the same object (duck-typed for the leases).
        self.shared_arena = None

        self.model_type = (
            getattr(hf_config, "model_type", "").lower()
            if hf_config is not None
            else None
        )
        if self.encoder_transfer_backend == "mooncake":
            self.dtype = dtype
            self.embeddings_engine = get_mooncake_transfer_engine()
            if self.embeddings_engine is None:
                from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                    init_mooncake_transfer_engine,
                )

                self.embeddings_engine = init_mooncake_transfer_engine(
                    hostname=self.host,
                    ib_device=(
                        get_disagg().disaggregation_ib_device
                        or get_exec().moe.mooncake_ib_device
                    ),
                )
            pool_mb = envs.SGLANG_EMBEDDING_POOL_SIZE_MB.get()
            if (
                "glm" in (self.model_type or "")
                and not envs.SGLANG_EMBEDDING_POOL_SIZE_MB.is_set()
                and envs.SGLANG_MC_RDMA_POOL_MAX_MB.get() > 0
            ):
                pool_mb = envs.SGLANG_MC_RDMA_POOL_MAX_MB.get()
            if pool_mb and pool_mb > 0 and scheduler is not None:
                sharing = (
                    envs.SGLANG_EMBEDDING_POOL_SHARING.get() or "off"
                ).strip().lower()
                if sharing == "hsa_ipc":
                    # One pinned host arena per node, mapped by every rank.
                    # This is a collective allocation: every rank must enter.
                    if not self._shared_arena_supported():
                        raise ValueError(
                            "SGLANG_EMBEDDING_POOL_SHARING=hsa_ipc requires a "
                            f"single-node group with tp_size > 1 "
                            f"(tp_size={self.tp_size}, nnodes={self.nnodes})"
                        )
                    if "glm" in (self.model_type or ""):
                        # GLM has its own per-part receive protocol; the shared
                        # path replaces that waiting class and would silently
                        # mis-assemble its parts.
                        raise ValueError(
                            "SGLANG_EMBEDDING_POOL_SHARING=hsa_ipc is not "
                            "supported for GLM models"
                        )
                    from sglang.srt.disaggregation.encoder.shared_arena import (
                        SharedEmbeddingArena,
                    )

                    self.shared_arena = SharedEmbeddingArena(
                        group=self.tp_group,
                        rank_in_group=self.tp_rank,
                        size_bytes=pool_mb * 1024 * 1024,
                        engine=self.embeddings_engine,
                    )
                    if envs.SGLANG_EMBEDDING_POOL_CTL_IPC.get():
                        # The bootstrap port alone is not unique: with
                        # attention DP every attn_tp subgroup has its own
                        # rank-0 owner, and every PP stage builds its own
                        # arena, all sharing the port. Add those ranks so the
                        # owners cannot unlink each other's owner.ipc.
                        parallel = get_parallel()
                        # Mirror the group selection above: only when the
                        # arena is per attn_tp_group does the DP rank differ
                        # within one arena group.
                        attn_dp_rank = (
                            parallel.attn_dp_rank
                            if parallel.attn_dp_enabled
                            and parallel.attn_cp_size == 1
                            else 0
                        )
                        self.shared_arena.enable_control_channel(
                            _arena_ctl_group_id(
                                get_disagg().encoder_bootstrap_port,
                                attn_dp_rank,
                                self.pp_rank or 0,
                            )
                        )
                    self.embedding_pool = self.shared_arena
                elif sharing != "off":
                    raise ValueError(
                        "SGLANG_EMBEDDING_POOL_SHARING must be 'off' or "
                        f"'hsa_ipc', got {sharing!r}"
                    )
                else:
                    try:
                        self.embedding_pool = EmbeddingPool(
                            self.gpu_id,
                            pool_mb * 1024 * 1024,
                            engine=self.embeddings_engine,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to allocate EmbeddingPool, "
                            "falling back to per-request register"
                        )
                        self.embedding_pool = None
            if hf_config is not None:
                self._init_mm_processor(server_args, hf_config)
        elif self.encoder_transfer_backend == "zmq_to_scheduler":
            # Unlike mooncake, do NOT apply the default pool size: explicitly
            # set SGLANG_EMBEDDING_POOL_SIZE_MB=<MB> to bound received
            # embeddings on GPU; unset/0 keeps the unpooled CPU receive.
            if envs.SGLANG_EMBEDDING_POOL_SIZE_MB.is_set() and scheduler is not None:
                pool_mb = envs.SGLANG_EMBEDDING_POOL_SIZE_MB.get()
                if pool_mb and pool_mb > 0:
                    try:
                        self.embedding_pool = EmbeddingPool(
                            self.gpu_id, pool_mb * 1024 * 1024
                        )
                    except Exception:
                        logger.exception(
                            "Failed to allocate EmbeddingPool, "
                            "falling back to unpooled receive"
                        )
                        self.embedding_pool = None
            if hf_config is not None:
                self._init_mm_processor(
                    server_args,
                    hf_config,
                    model_config=(
                        getattr(self.scheduler, "model_config", None)
                        if self.scheduler is not None
                        else None
                    ),
                )

    def _shared_arena_supported(self) -> bool:
        """HSA IPC shares physical pages between local processes only."""
        return (
            self.tp_group is not None
            and self.nnodes == 1
            and self.tp_size > 1
            and self.tp_rank is not None
        )

    def _init_mm_processor(
        self,
        server_args: "ServerArgs",
        hf_config: "PretrainedConfig",
        model_config=None,
    ):
        """Load processor and initialize mm_processor, shared by all backends."""
        transport_mode = determine_tensor_transport_mode()
        import_processors("sglang.srt.multimodal.processors")

        extra_kwargs = {}
        if get_serving().tokenizer_backend is not None:
            extra_kwargs["tokenizer_backend"] = get_serving().tokenizer_backend

        _processor = get_processor(
            get_serving().tokenizer_path,
            tokenizer_mode=get_serving().tokenizer_mode,
            trust_remote_code=get_model().trust_remote_code,
            revision=get_model().revision,
            image_processor_backend=resolve_image_processor_backend(get_mm()),
            special_token_escape_seed=get_serving().glm_special_token_escape_seed,
            **extra_kwargs,
        )

        enable_adaptive_dispatch_to_encoder = (
            get_disagg().enable_adaptive_dispatch_to_encoder
        )
        mm_processor_kwargs = {}
        if model_config is not None:
            mm_processor_kwargs["model_config"] = model_config
        self.mm_processor = get_mm_processor(
            hf_config,
            server_args,
            _processor,
            transport_mode,
            skip_mm_pool=not enable_adaptive_dispatch_to_encoder,
            **mm_processor_kwargs,
        )

    @abstractmethod
    def process_waiting_requests(self, recv_reqs):
        pass

    def abort_waiting_requests(self, recv_req) -> None:
        """Mark matching waiting requests FAIL and free their resources; the
        next process_waiting_requests tick reports the abort through the
        existing FAIL channel. AbortReq is broadcast, so every TP rank does
        this and the status all-reduce stays consistent."""
        for waiting_req in self.waiting_list:
            if not (recv_req.abort_all or waiting_req.rid.startswith(recv_req.rid)):
                continue
            if waiting_req.status in (
                WaitingMMRequestStatus.PENDING,
                WaitingMMRequestStatus.SUCCESS,
            ):
                waiting_req._fail_and_release("Aborted by user", error_code=400)
                waiting_req.release_resources()
                logger.info(f"Abort waiting mm request. rid={waiting_req.rid}")

    async def recv_mm_data(
        self, request_obj, mm_processor, prompt, need_wait_for_mm_inputs=True
    ):
        req_id = None
        recv_socket = None
        encode_task = None
        recv_task = None
        send_time = time.monotonic()
        try:
            # ``self.encode_urls`` is shared by reference with the bootstrap
            # server (when running) so it always reflects the current set.
            # Snapshot once for the duration of this request to avoid races
            # against concurrent register / unregister.
            encode_urls = list(self.encode_urls)

            if len(encode_urls) == 0 or not need_wait_for_mm_inputs:
                return None
            req_id = uuid.uuid4().hex
            embedding_port, recv_socket = get_zmq_socket_on_host(
                self.context, zmq.PULL, host=self.host
            )
            mm_data = self._extract_url_data(request_obj)
            modalities = [m.get("modality") for m in mm_data]
            logger.info(
                f"[{req_id}] Sending encode request to E, "
                f"modalities={modalities}, num_items={len(mm_data)}"
            )
            send_time = time.monotonic()
            encode_task = asyncio.create_task(
                self.encode(
                    req_id,
                    mm_data,
                    embedding_port,
                    "encode",
                    encode_urls=encode_urls,
                )
            )
            # Parts stream onto the socket while other parts are still
            # encoding, so receive concurrently with the dispatch; the dispatch
            # result only matters for failing fast when nothing will arrive.
            recv_task = asyncio.create_task(
                self._recv_mm_data(req_id, recv_socket, mm_processor, prompt)
            )
            done, _ = await asyncio.wait(
                {encode_task, recv_task},
                timeout=self.recv_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if (
                done
                and recv_task not in done
                and (
                    encode_task.exception() is not None
                    or encode_task.result() is not None
                )
            ):
                logger.warning(
                    f"[{req_id}] Encoder dispatch failed; skipping embedding wait"
                )
                return None
            result = await asyncio.wait_for(
                recv_task,
                timeout=self.recv_timeout - (time.monotonic() - send_time),
            )
            elapsed = time.monotonic() - send_time
            logger.info(f"[{req_id}] Received embedding from E in {elapsed:.3f}s")
            return result
        except asyncio.TimeoutError:
            elapsed = time.monotonic() - send_time
            logger.warning(f"[{req_id}] Embedding recv timeout after {elapsed:.3f}s")
            return None
        finally:
            tasks = [task for task in (encode_task, recv_task) if task is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if recv_socket is not None:
                recv_socket.close(linger=0)

    async def _recv_mm_data(self, req_id, recv_socket, mm_processor, prompt):
        """zmq_to_tokenizer receive: embedding parts arrive as 2-frame ZMQ
        messages on the tokenizer's PULL socket. (mooncake/zmq_to_scheduler lands on scheduler ranks via
        WaitingMMRequest.)"""
        if req_id is None:
            return None

        recv_embedding_data: MultiModalEmbeddingData = None

        try:
            while recv_embedding_data is None or not recv_embedding_data.ready:
                parts = await recv_socket.recv_multipart(copy=False)
                if not parts:
                    continue
                recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
                if not _embedding_part_matches_request(recv_obj, req_id):
                    continue
                if getattr(recv_obj, "error_msg", None) is not None:
                    logger.warning(
                        f"Encoder error for req_id={req_id}: {recv_obj.error_msg} "
                        f"error_code={getattr(recv_obj, 'error_code', None)}"
                    )
                    return None
                logger.debug("recv_obj=%s", recv_obj)
                if len(parts) < 2:
                    logger.error(
                        "zmq_to_tokenizer expected 2-part message, got %d parts",
                        len(parts),
                    )
                    return None
                buffer = parts[1].buffer if hasattr(parts[1], "buffer") else parts[1]
                # Clone so we don't depend on ZMQ buffer after next recv.
                recv_obj.embedding = (
                    torch.frombuffer(buffer, dtype=recv_obj.dtype)
                    .reshape(recv_obj.shape)
                    .clone()
                )
                recv_embedding_data = _aggregate_embedding_part(
                    recv_embedding_data, recv_obj, self.model_type
                )

            recv_embedding = recv_embedding_data.get_embedding(is_concat=True)
            output = mm_processor.get_validated_mm_data(
                prompt,
                recv_embedding,
                **recv_embedding_data.get_mm_extra_meta(),
            )
            recv_embedding_data.inject_item_hashes(output)
            return output
        except Exception:
            logger.exception(
                "Failed to receive encoder embeddings for req_id=%s", req_id
            )
            return None
        finally:
            recv_socket.close()

    def send_encode_request(
        self, obj, time_stats_json=None, on_dispatch_error=None
    ) -> Optional[threading.Event]:
        return self._send_encode_request(
            obj,
            time_stats_json=time_stats_json,
            on_dispatch_error=on_dispatch_error,
        )

    def _send_encode_request(
        self, obj, time_stats_json=None, on_dispatch_error=None
    ) -> Optional[threading.Event]:
        mm_data = self._extract_url_data(obj)
        if obj.rid is None:
            obj.rid = uuid.uuid4().hex

        # ``self.encode_urls`` is the shared list maintained by the bootstrap
        # server (and pre-populated with --encoder-urls); take a snapshot for
        # the duration of this dispatch.
        encode_urls = list(self.encode_urls)

        if mm_data and encode_urls:
            logger.info(
                f"Dispatching {len(mm_data)} mm items to {len(encode_urls)} "
                f"encoder(s) {encode_urls} for request {obj.rid}"
            )
            obj.need_wait_for_mm_inputs = True

            num_items_assigned = self._assign_items_by_modality(
                mm_data, len(encode_urls)
            )
            obj.num_items_assigned = num_items_assigned
            # Freeze the encoder URL snapshot onto obj so the scheduler
            # subprocess uses the same list when indexing encoder_idx.
            obj.encoder_urls = encode_urls
            prepared_requests = None
            if self.encoder_transfer_backend == "mooncake" and "glm" in (
                self.model_type or ""
            ):
                prepared_requests = build_glm_encode_requests(
                    obj.rid,
                    mm_data,
                    num_items_assigned,
                    encode_urls,
                    self.host,
                    time_stats_json,
                )
                obj.encoder_part_routes = encoder_part_routes(prepared_requests)

            scheduler_dispatch_ready = threading.Event()

            encode_thread = threading.Thread(
                target=self._run_encode_in_thread,
                args=(
                    obj.rid,
                    mm_data,
                    "encode",
                    num_items_assigned,
                    encode_urls,
                    time_stats_json,
                    scheduler_dispatch_ready,
                    on_dispatch_error,
                    prepared_requests,
                ),
                daemon=True,
            )
            # Only this dispatch thread still needs the raw media bytes.
            # Keep truthy per-item markers until tokenization validates counts.
            if "glm" in (self.model_type or ""):
                self._release_raw_media_after_extract(obj)
            encode_thread.start()
            return scheduler_dispatch_ready
        else:
            # No encoder URLs available: the bootstrap server has none
            # registered (typical right after an encoder restart). Falling back
            # to "process without disaggregation" is only safe when the request
            # carries no raw media; otherwise the language-only scheduler has
            # no vision tower, raises inside the model forward, and takes the
            # whole scheduler process down. Fail this request instead - both
            # call sites (tokenizer ingress and the scheduler retry path) turn
            # the exception into a per-request error, and the client can retry
            # once an encoder is registered.
            if mm_data:
                raise RuntimeError(
                    f"No encoder URLs registered while dispatching request "
                    f"{obj.rid}; refusing to serve multimodal input without "
                    "encoder disaggregation"
                )
            obj.need_wait_for_mm_inputs = False
            return None

    def _sync_fail_info_across_tp(self, waiting_req: WaitingMMRequestBase) -> None:
        """Share encoder error fields across TP ranks before abort.

        The encoder sends ZMQ error signals to each TP rank's receive socket,
        but they can arrive at different times. ``all_reduce`` on status makes
        every rank enter FAIL together while only some ranks have populated
        ``error_msg`` / ``error_code``. attn_tp_rank 0 streams the abort to the
        client, so merge the best-known payload from all ranks first.
        """
        if self.tp_size <= 1 or self.tp_group is None:
            return

        gathered = self.tp_group.all_gather_object(
            (waiting_req.error_msg, waiting_req.error_code)
        )
        best_msg = waiting_req.error_msg
        best_code = waiting_req.error_code
        for msg, code in gathered:
            if msg is not None:
                best_msg = msg
            if code is not None:
                best_code = code
        waiting_req.error_msg = best_msg
        waiting_req.error_code = best_code

    # For zmq_to_scheduler
    def _drain_scheduler_embeddings(self):
        if self.scheduler_recv_socket is None:
            return

        while True:
            try:
                parts = self.scheduler_recv_socket.recv_multipart(
                    flags=zmq.NOBLOCK, copy=False
                )
            except zmq.Again:
                return

            try:
                recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
            except Exception as error:
                logger.warning(
                    "Dropping malformed embedding data from the shared "
                    "scheduler socket: %s",
                    error,
                )
                continue
            rid = _resolve_embedding_part_request_id(recv_obj)
            if rid is None:
                continue
            waiting_req = self.waiting_by_rid.get(rid)
            if waiting_req is None:
                logger.warning(
                    "Dropping embedding data for inactive request %s", recv_obj.req_id
                )
                continue
            waiting_req.consume_parts(parts)

    def _process_waiting_requests(self, recv_reqs, waiting_cls, **extra_kwargs):
        new_recv_reqs = []
        abort_reqs = []
        for recv_req in recv_reqs:
            if isinstance(recv_req, EncoderDispatchErrorReq):
                waiting_req = self.waiting_by_rid.get(recv_req.rid)
                if waiting_req is None:
                    logger.debug(
                        "Ignoring encoder dispatch error for inactive request %s",
                        recv_req.rid,
                    )
                else:
                    waiting_req._fail_and_release(
                        recv_req.error_msg, recv_req.error_code
                    )
                continue

            if (
                isinstance(recv_req, TokenizedGenerateReqInput)
                and recv_req.need_wait_for_mm_inputs is True
            ):
                # Use the URL snapshot frozen by the tokenizer when it
                # computed num_items_assigned -- the encoder_idx values in
                # that assignment must index into this exact list.  Falling
                # back to ``self.encode_urls`` would only matter if the
                # tokenizer never set encoder_urls (legacy / static path).
                encode_urls = recv_req.encoder_urls or list(self.encode_urls)

                waiting_req = None
                local_error = None
                try:
                    waiting_req = waiting_cls(
                        rid=recv_req.rid,
                        recv_req=recv_req,
                        mm_processor=self.mm_processor,
                        encoder_urls=encode_urls,
                        model_type=self.model_type,
                        host_name=self.hostname,
                        receive_count=self.tp_size,
                        zmq_context=(
                            None
                            if self.scheduler_recv_socket is not None
                            else self.scheduler_context
                        ),
                        embedding_port=self.scheduler_embedding_port,
                        **extra_kwargs,
                    )
                    self.waiting_by_rid[waiting_req.rid] = waiting_req
                    waiting_req.send_encode_request()
                except Exception as error:
                    local_error = f"{type(error).__name__}: {error}"
                    logger.exception(
                        "Failed to start multimodal receive for rid=%s", recv_req.rid
                    )

                # The status all-reduce below requires every TP rank to append
                # exactly the same requests. Agree on startup before appending.
                rank_errors = (
                    [local_error]
                    if self.tp_size <= 1
                    else self.tp_group.all_gather_object(local_error)
                )
                failed_ranks = [
                    rank for rank, error in enumerate(rank_errors) if error is not None
                ]
                if failed_ranks:
                    details = "; ".join(
                        f"rank {rank}: {rank_errors[rank]}" for rank in failed_ranks
                    )
                    error_msg = f"Failed to start multimodal receive ({details})"
                    logger.error(error_msg)
                    if waiting_req is not None:
                        try:
                            waiting_req.release_resources()
                        except Exception:
                            logger.exception(
                                "Failed to release multimodal receive resources "
                                "for rid=%s",
                                waiting_req.rid,
                            )
                        try:
                            waiting_req.close_recv_socket()
                        except Exception:
                            logger.exception(
                                "Failed to close multimodal receive socket for rid=%s",
                                waiting_req.rid,
                            )
                        self.waiting_by_rid.pop(waiting_req.rid, None)
                    abort_reqs.append(
                        (
                            self.create_req(recv_req),
                            error_msg,
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                    )
                    continue

                self.waiting_list.append(waiting_req)
            else:
                new_recv_reqs.append(recv_req)

        if len(self.waiting_list) == 0:
            return new_recv_reqs, abort_reqs

        self._drain_scheduler_embeddings()
        current_time = time.time()
        local_status = []
        for waiting_req in self.waiting_list:
            # Per-request sockets receive here; shared-socket requests use this
            # tick to retry pool staging after _drain_scheduler_embeddings().
            waiting_req._try_recv_mm_data()
            if current_time - waiting_req.start_time > self.wait_timeout:
                waiting_req.status = WaitingMMRequestStatus.TIMEOUT
                waiting_req.release_resources()
                waiting_req.close_recv_socket()
            local_status.append(waiting_req.status)

        local_status = torch.tensor(local_status, device="cpu", dtype=torch.int32)

        torch.distributed.all_reduce(
            local_status,
            op=torch.distributed.ReduceOp.MIN,
            group=self.tp_group.cpu_group,
        )

        new_waiting = []
        for i, waiting_req in enumerate(self.waiting_list):
            status_value = local_status[i].item()
            if status_value == WaitingMMRequestStatus.SUCCESS:
                new_recv_reqs.append(waiting_req.recv_req)
            elif status_value == WaitingMMRequestStatus.FAIL:
                self._sync_fail_info_across_tp(waiting_req)
                logger.error(
                    f"Waiting request {waiting_req.rid} failed: {waiting_req.error_msg} {waiting_req.error_code = }"
                )
                # A peer's FAIL can force-abort this locally PENDING/SUCCESS
                # rank, so release any buffer/slot it still holds.
                waiting_req.release_resources()
                abort_reqs.append(
                    (
                        self.create_req(waiting_req.recv_req),
                        waiting_req.error_msg,
                        waiting_req.error_code,
                    )
                )
            elif status_value == WaitingMMRequestStatus.TIMEOUT:
                logger.error(
                    f"Timed out waiting for image embeddings for request {waiting_req.rid}"
                )
                waiting_req.release_resources()
                abort_reqs.append(
                    (
                        self.create_req(waiting_req.recv_req),
                        f"Timeout waiting for image embedding after {self.wait_timeout}s",
                        HTTPStatus.REQUEST_TIMEOUT,
                    )
                )
            else:  # status_value == WaitingMMRequestStatus.PENDING
                new_waiting.append(waiting_req)
                continue
            waiting_req.close_recv_socket()
            self.waiting_by_rid.pop(waiting_req.rid, None)

        self.waiting_list = new_waiting
        return new_recv_reqs, abort_reqs

    def _run_encode_in_thread(
        self,
        req_id,
        mm_data,
        endpoint_encode,
        num_items_assigned,
        encode_urls=None,
        time_stats_json=None,
        scheduler_dispatch_ready=None,
        on_dispatch_error=None,
        prepared_requests=None,
    ):
        # ``embedding_port`` is always None on this path: zmq_to_scheduler /
        # mooncake ranks register their receive ports with the encoder later
        # via /scheduler_receive_url, so the dispatch itself carries no port.
        dispatch_kwargs = {}
        if prepared_requests is not None:
            dispatch_kwargs["prepared_requests"] = prepared_requests
        try:
            dispatch_error = asyncio.run(
                self.encode(
                    req_id=req_id,
                    mm_data=mm_data,
                    embedding_port=None,
                    endpoint_encode=endpoint_encode,
                    num_items_assigned=num_items_assigned,
                    encode_urls=encode_urls,
                    time_stats_json=time_stats_json,
                    **dispatch_kwargs,
                )
            )
        except Exception as e:
            logger.error(f"Encode failed for request {req_id}: {e}", exc_info=True)
            dispatch_error = EncoderDispatchErrorReq(
                rid=req_id,
                error_msg=str(e),
                error_code=int(HTTPStatus.BAD_GATEWAY),
            )

        if dispatch_error is not None and on_dispatch_error is not None:
            scheduler_dispatch_ready.wait()
            on_dispatch_error(dispatch_error)

    def create_req(self, recv_req: TokenizedGenerateReqInput):
        req = Req(
            recv_req.rid,
            recv_req.input_text,
            recv_req.input_ids,
            recv_req.sampling_params,
            return_logprob=recv_req.return_logprob,
            top_logprobs_num=recv_req.top_logprobs_num,
            token_ids_logprob=recv_req.token_ids_logprob,
            stream=recv_req.stream,
            lora_id=recv_req.lora_id,
            input_embeds=recv_req.input_embeds,
            custom_logit_processor=recv_req.custom_logit_processor,
            require_reasoning=recv_req.require_reasoning,
            return_hidden_states=recv_req.return_hidden_states,
            return_routed_experts=recv_req.return_routed_experts,
            routed_experts_start_len=recv_req.routed_experts_start_len,
            eos_token_ids=self.scheduler.model_config.hf_eos_token_id,
            bootstrap_host=recv_req.bootstrap_host,
            bootstrap_port=recv_req.bootstrap_port,
            bootstrap_room=recv_req.bootstrap_room,
            disagg_mode=self.scheduler.disaggregation_mode,
            routed_dp_rank=recv_req.routed_dp_rank,
            disagg_prefill_dp_rank=recv_req.disagg_prefill_dp_rank,
            vocab_size=self.scheduler.model_config.vocab_size,
            priority=recv_req.priority,
            metrics_collector=(
                self.scheduler.metrics_collector
                if self.scheduler.metrics_reporter.enable_metrics
                else None
            ),
            extra_key=recv_req.extra_key,
            cache_salt=recv_req.cache_salt,
            http_worker_ipc=recv_req.http_worker_ipc,
            dllm_config=self.scheduler.dllm_config,
        )
        req.tokenizer = self.scheduler.tokenizer
        return req

    def _assign_items_by_modality(
        self, mm_data, encoder_num, random_shuffle=True
    ) -> Dict:
        """
        Assign multimodal items across encoders by modality with cross-modality load balancing.

        Args:
            mm_data: List of multimodal data items, each with a "modality" key
            encoder_num: Number of encoders
            random_shuffle: Whether to shuffle the encoder indices

        Returns:
            Dictionary mapping modality to list of assignment counts per encoder
            Format: {modality: [count_for_encoder_0, count_for_encoder_1, ...]}
        """
        encode_idx = list(range(encoder_num))
        if random_shuffle:
            random.shuffle(encode_idx)
        # Get unique modalities with order preserved
        modalities = list(dict.fromkeys(mm_item.get("modality") for mm_item in mm_data))
        # Use OrderedDict to explicitly maintain modality order
        num_items_assigned = OrderedDict()
        current_offset = 0

        for modality in modalities:
            mm_data_modality = [
                mm_item for mm_item in mm_data if mm_item.get("modality") == modality
            ]
            num_items = len(mm_data_modality)
            if num_items == 0:
                continue

            base = num_items // len(encode_idx)
            remainder = num_items % len(encode_idx)
            # Rotate assignments based on current_offset to balance load across modalities
            assignments = [0] * len(encode_idx)
            for i in range(len(encode_idx)):
                # keep shuffle order when assigning items to encoders
                pos_in_shuffled = (current_offset + i) % len(encode_idx)
                actual_encoder_idx = encode_idx[pos_in_shuffled]
                assignments[actual_encoder_idx] = base + (1 if i < remainder else 0)
            num_items_assigned[modality] = assignments
            current_offset = (current_offset + remainder) % len(encode_idx)

        return num_items_assigned

    _RAW_MM_RELEASED_MARKER = "<released-to-encoder>"

    def _release_raw_media_after_extract(self, request_obj) -> None:
        """Drop raw media payload references once _extract_url_data owns them.

        _extract_url_data builds payloads that share (not copy) the base64/URL
        string references, so after it returns the request object's raw fields
        have no remaining reader on the encode path. Replacing them here frees
        the media bytes for the whole encoder wait (up to
        SGLANG_ENCODER_RECV_TIMEOUT) instead of holding them until scheduler
        dispatch. A truthy, length-preserving marker per item keeps
        contains_mm_input(), mm-limit validation and item counting truthful;
        the tokenizer manager's _release_raw_multimodal_payload nulls the
        fields for real after dispatch.
        """
        for attr in ("image_data", "video_data", "audio_data"):
            data = getattr(request_obj, attr, None)
            if data is None:
                continue
            if isinstance(data, list):
                setattr(request_obj, attr, [self._RAW_MM_RELEASED_MARKER] * len(data))
            else:
                setattr(request_obj, attr, self._RAW_MM_RELEASED_MARKER)

    def _extract_url_data(self, request_obj: GenerateReqInput) -> List[Dict]:
        def is_frame_sequence(items):
            return (
                isinstance(items, (list, tuple))
                and bool(items)
                and all(
                    isinstance(item, dict) and "url" in item and "timestamp" in item
                    for item in items
                )
            )

        def flatten_mm_items(items, preserve_video_frames=False):
            if not isinstance(items, list) or (
                preserve_video_frames and is_frame_sequence(items)
            ):
                return [items]

            flat = []
            for item in items:
                if isinstance(item, (list, tuple)):
                    if preserve_video_frames and is_frame_sequence(item):
                        flat.append(item)
                    else:
                        flat.extend(flatten_mm_items(list(item), preserve_video_frames))
                else:
                    flat.append(item)
            return flat

        def to_raw_url(mm_item):
            if isinstance(mm_item, (ImageData, VideoData)) or hasattr(mm_item, "url"):
                return mm_item.url
            if isinstance(mm_item, dict):
                # tolerate {"url": ...} shaped payloads
                return mm_item.get("url", mm_item)
            return mm_item

        mm_data = []
        image_hashes = request_obj.mm_content_hashes
        image_index = 0
        for mm_items, modality in [
            (request_obj.image_data, Modality.IMAGE),
            (request_obj.video_data, Modality.VIDEO),
            (request_obj.audio_data, Modality.AUDIO),
        ]:
            if mm_items:
                mm_items = flatten_mm_items(mm_items, modality == Modality.VIDEO)
                for mm_item in mm_items:
                    if mm_item is None:
                        continue
                    raw_url = to_raw_url(mm_item)
                    if raw_url is None:
                        continue
                    entry = {
                        "url": raw_url,
                        "modality": modality,
                    }
                    entry.update(
                        media_preprocess_kwargs(mm_item, defaults={"detail": "auto"})
                    )
                    if modality == Modality.IMAGE:
                        inline_hash = (
                            mm_item.content_hash
                            if isinstance(mm_item, ImageData)
                            else (
                                mm_item.get("content_hash")
                                if isinstance(mm_item, dict)
                                else None
                            )
                        )
                        explicit_hash = (
                            image_hashes[image_index]
                            if image_hashes is not None
                            and image_index < len(image_hashes)
                            else None
                        )
                        entry["content_hash"] = explicit_hash or inline_hash
                        image_index += 1
                    mm_data.append(entry)
        if image_hashes is not None and image_index != len(image_hashes):
            raise ValueError(
                f"mm_content_hashes has {len(image_hashes)} entries for "
                f"{image_index} images"
            )
        return mm_data


class MMReceiverHTTP(MMReceiverBase):
    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
    ):
        super().__init__(
            server_args,
            dtype=dtype,
            hf_config=hf_config,
            scheduler=scheduler,
            encode_urls=encode_urls,
        )

    # For zmq_to_scheduler and mooncake
    def process_waiting_requests(self, recv_reqs):
        if self.encoder_transfer_backend == "mooncake":
            if self.shared_arena is not None:
                # Every rank runs this once per scheduler iteration, so it is
                # also the collective that carries slot assignments and acks.
                self.shared_arena.tick()
                return self._process_waiting_requests(
                    recv_reqs,
                    SharedWaitingRDMARequest,
                    embeddings_engine=self.embeddings_engine,
                    dtype=self.dtype,
                    gpu_id=self.gpu_id,
                    embedding_pool=self.shared_arena,
                    shared_arena=self.shared_arena,
                    is_owner=self.shared_arena.is_owner,
                )
            return self._process_waiting_requests(
                recv_reqs,
                GlmWaitingRDMARequest
                if "glm" in (self.model_type or "")
                else WaitingRDMARequest,
                embeddings_engine=self.embeddings_engine,
                dtype=self.dtype,
                gpu_id=self.gpu_id,
                embedding_pool=self.embedding_pool,
            )
        return self._process_waiting_requests(
            recv_reqs,
            WaitingZmqRequest,
            embedding_pool=self.embedding_pool,
            registration_runner=self.registration_runner,
        )

    async def encode(
        self,
        req_id,
        mm_data,
        embedding_port,
        endpoint_encode,
        num_items_assigned=None,
        encode_urls=None,
        time_stats_json=None,
        prepared_requests=None,
    ):
        if len(mm_data) == 0:
            return

        effective_urls = encode_urls if encode_urls is not None else self.encode_urls

        if prepared_requests is not None:
            encode_requests = prepared_requests
        else:
            # get unique modalities with order preserved
            modalities = [mm_item.get("modality") for mm_item in mm_data]
            modalities = list(dict.fromkeys(modalities))
            encode_requests = []

            if num_items_assigned is None:
                num_items_assigned = self._assign_items_by_modality(
                    mm_data, len(effective_urls)
                )

            # Calculate total num_parts across all modalities
            total_num_parts, modality_num_parts = calculate_modality_num_parts(
                modalities, num_items_assigned
            )

            part_idx_offset = 0
            for modality in modalities:
                num_items_assigned_modality = num_items_assigned.get(modality)
                mm_data_modality = [
                    mm_item
                    for mm_item in mm_data
                    if mm_item.get("modality") == modality
                ]

                num_parts = modality_num_parts[modality]
                cum_num_items = 0
                cum_idx = 0
                for idx, assigned_num in enumerate(num_items_assigned_modality):
                    if assigned_num == 0:
                        continue
                    part_idx = part_idx_offset + cum_idx
                    part_req_id = create_part_req_id(req_id, part_idx)
                    encode_requests.append(
                        {
                            "encoder_idx": idx,
                            "encoder_url": effective_urls[idx],
                            "mm_items": [
                                _encoder_media_item(mm_item)
                                for mm_item in mm_data_modality[
                                    cum_num_items : cum_num_items + assigned_num
                                ]
                            ],
                            "num_parts": total_num_parts,
                            "part_idx": part_idx,
                            "req_id": part_req_id,  # use part_req_id to avoid key collision
                            "modality": modality.name,  # convert enum to string for json serialization
                            "prefill_host": self.host,
                            "embedding_port": embedding_port,
                            "time_stats_json": time_stats_json,
                        }
                    )
                    cum_idx += 1
                    cum_num_items += assigned_num
                part_idx_offset += num_parts

        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get())
        ) as session:
            # Send encode requests

            tasks = [
                session.post(
                    f"{effective_urls[encode_request['encoder_idx']]}/{endpoint_encode}",
                    json=encode_request,
                    headers={"Request-Id": encode_request["req_id"]},
                    allow_redirects=False,
                )
                for encode_request in encode_requests
            ]

            responses = await asyncio.gather(*tasks, return_exceptions=True)
            # Dispatch only. The embedding never comes back through this call:
            # zmq_to_tokenizer is pushed to our PULL socket during /encode,
            # zmq_to_scheduler to the ports its ranks registered, and mooncake
            # by RDMA once those ranks have pulled sizes and driven /send.
            error = await _extract_encoder_error(
                responses, "HTTP request", f"req_id={req_id}", encode_requests
            )
            if error is None:
                return None
            return EncoderDispatchErrorReq(
                rid=req_id,
                error_msg=error[0],
                error_code=error[1],
            )


class MMReceiverGrpc(MMReceiverBase):
    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
    ):
        if get_disagg().encoder_transfer_backend == "mooncake":
            # The RDMA receive path (WaitingRDMARequest + /meta + /send) only
            # exists for HTTP encoders; gRPC has no RDMA-capable receive.
            raise NotImplementedError(
                "mooncake encoder_transfer_backend requires HTTP encoders; "
                "use zmq_to_scheduler / zmq_to_tokenizer with gRPC."
            )
        super().__init__(
            server_args,
            dtype=dtype,
            hf_config=hf_config,
            scheduler=scheduler,
            encode_urls=encode_urls,
        )

    # For zmq_to_scheduler
    def process_waiting_requests(self, recv_reqs):
        return self._process_waiting_requests(
            recv_reqs,
            WaitingZmqRequestGrpc,
            registration_runner=self.registration_runner,
        )

    async def encode(
        self,
        req_id,
        mm_data,
        embedding_port,
        endpoint_encode,
        num_items_assigned=None,
        encode_urls=None,
    ):
        if not mm_data:
            return

        effective_urls = encode_urls if encode_urls is not None else self.encode_urls

        # gRPC currently only supports image; flatten new dict formats to simple lists
        if mm_data and isinstance(mm_data[0], dict):
            non_image = [
                item.get("modality")
                for item in mm_data
                if item.get("modality") != Modality.IMAGE
            ]
            if non_image:
                raise NotImplementedError(
                    f"gRPC encode only supports IMAGE modality, got: {non_image}"
                )
            img_data = [item.get("url") for item in mm_data]
        else:
            img_data = mm_data
        if isinstance(num_items_assigned, dict):
            num_items_assigned = list(num_items_assigned.values())[0]

        encode_requests = []
        if num_items_assigned is None:
            encode_idx = list(range(len(effective_urls)))
            random.shuffle(encode_idx)
            num_items_assigned = [
                (idx + len(img_data)) // len(effective_urls) for idx in encode_idx
            ]
        num_parts = sum(1 for x in num_items_assigned if x != 0)
        cum_num_items = 0
        cum_idx = 0
        for idx, assigned_num in enumerate(num_items_assigned):
            if assigned_num == 0:
                continue
            start = cum_num_items
            end = cum_num_items + assigned_num
            encode_requests.append(
                {
                    "encoder_idx": idx,
                    "mm_items": img_data[start:end],
                    "num_parts": num_parts,
                    "part_idx": cum_idx,
                    "req_id": req_id,
                    "prefill_host": self.host,
                    "embedding_port": embedding_port,
                }
            )
            cum_idx += 1
            cum_num_items += assigned_num

        grpc_tasks = [
            asyncio.to_thread(
                _grpc_encode_request,
                _grpc_target(effective_urls[encode_request["encoder_idx"]]),
                encode_request,
            )
            for encode_request in encode_requests
        ]
        await _gather_blocking_grpc_calls(grpc_tasks)


def _validate_transport_mode(transport_mode: str, encoder_urls):
    if transport_mode == "grpc":
        invalid_prefix = "http://"
        error_msg = (
            "EPD MMReceiver: grpc mode requires grpc:// encoder URLs. "
            "Set SGLANG_ENCODER_MM_RECEIVER_MODE=http for http:// URLs."
        )
    elif transport_mode == "http":
        invalid_prefix = "grpc://"
        error_msg = (
            "EPD MMReceiver: http mode requires http:// encoder URLs. "
            "Set SGLANG_ENCODER_MM_RECEIVER_MODE=grpc for grpc:// URLs."
        )
    else:
        return

    if any(url.startswith(invalid_prefix) for url in encoder_urls):
        raise ValueError(error_msg)


_MM_RECEIVER_BY_MODE = {
    "grpc": MMReceiverGrpc,
    "http": MMReceiverHTTP,
}


def create_mm_receiver(
    server_args: ServerArgs,
    dtype: Optional[torch.dtype] = None,
    hf_config: Optional[PretrainedConfig] = None,
    scheduler: Optional["Scheduler"] = None,
    transport_mode: Optional[str] = None,
    encode_urls: Optional[List[str]] = None,
):
    if transport_mode is None:
        transport_mode = envs.SGLANG_ENCODER_MM_RECEIVER_MODE.get()
        logger.debug(f"MMReceiver transport_mode from env: {transport_mode}")

    _validate_transport_mode(transport_mode, encode_urls or get_disagg().encoder_urls)
    logger.info(f"EPD MMReceiver: using transport_mode={transport_mode}")

    receiver_cls = _MM_RECEIVER_BY_MODE.get(transport_mode)
    if receiver_cls is None:
        raise ValueError(f"Unsupported transport_mode: {transport_mode}")
    return receiver_cls(
        server_args,
        dtype=dtype,
        hf_config=hf_config,
        scheduler=scheduler,
        encode_urls=encode_urls,
    )
