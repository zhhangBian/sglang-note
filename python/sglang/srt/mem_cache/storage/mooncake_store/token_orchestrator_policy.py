# SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
# SPDX-License-Identifier: Apache-2.0

"""Linker-side policy engine, cancelable SSD->DRAM prefetch scheduler,
recompute-advice filter, and lock-free telemetry collector for TokenOrchestrator.

Strictly Linker Mode: operates exclusively on L2 (Mooncake DRAM) <-> L3
(Mooncake SSD) policies and Linker lookup/load/offload hooks without modifying
GPU L1 page tables, attention kernels, or Radix Tree core eviction heaps.
"""

from __future__ import annotations

import heapq
import logging
import math
import threading
import time
import urllib.request
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MAX_TTL_MS = 300_000  # 5 minutes hard upper bound (no permanent PIN)
DEFAULT_MAX_POLICY_PAGES = 65_536
DEFAULT_MAX_PREFETCH_CONCURRENCY = 1
DEFAULT_MAX_PREFETCH_BPS = 1 * 1024 * 1024 * 1024  # 1 GiB/s TCP-safe per-worker cap
DEFAULT_PREFETCH_BURST_BYTES = 256 * 1024 * 1024  # 256 MiB max burst (1 chunk)
DEFAULT_PREFETCH_CHUNK_PAGES = 16
DEFAULT_PREFETCH_DEDUP_TTL_S = 2.0
DEFAULT_HIGH_PRIORITY_YIELD_CAP_S = -1.0  # <0: strict yield while on-demand reads run
DEFAULT_MAX_MASTER_PROMOTION_IN_FLIGHT = 2
DEFAULT_EVICTION_RATE_WINDOW_S = 60.0
DEFAULT_EST_OBJECT_BYTES = 16 * 1024 * 1024  # Fallback only if size unknown

VALID_TIER_MODES = frozenset(
    {"prefer_dram", "normal", "deprioritize_l2", "suppress_l3_write"}
)
VALID_SCOPES = frozenset({"segment", "session", "pool"})
PRIORITY_RANK = {
    "on_demand": 0,
    "high": 1,
    "normal": 2,
    "background": 3,
}
_EMPTY_SET: frozenset[str] = frozenset()


@dataclass
class TierPolicyEntry:
    mode: str
    priority_score: float
    expires_at: float
    ttl_ms: int
    revision: int
    session_id: str = ""
    segment_id: str = ""
    reason: str | None = None


@dataclass
class WorkerRecomputeThreshold:
    max_recompute_tokens: int
    t_io_queue_ms: float
    prefill_tok_per_sec: float
    expires_at: float


class BoundedPolicyTable:
    """Thread-safe bounded TTL policy store with O(1) zero-lock inactive fast paths."""

    def __init__(
        self,
        *,
        max_ttl_ms: int = DEFAULT_MAX_TTL_MS,
        max_pages: int = DEFAULT_MAX_POLICY_PAGES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_ttl_ms = max(1, int(max_ttl_ms))
        self.max_pages = max(16, int(max_pages))
        self._clock = clock
        self._lock = threading.RLock()

        # Lock-free fast-path guards checked on Linker hot paths.
        self.has_active_tier_policies: bool = False
        self.has_active_suppress: bool = False
        self.has_active_recompute_advice: bool = False

        self._page_policies: OrderedDict[str, TierPolicyEntry] = OrderedDict()
        self._session_policies: dict[str, TierPolicyEntry] = {}
        self._pool_suppress_until: float = 0.0
        self._pool_suppress_revision: int = 0

        self._segment_pages: dict[str, set[str]] = {}
        self._session_segments: dict[str, set[str]] = {}
        self._segment_revisions: dict[str, int] = {}

        # Recompute advice state (worker-wide threshold + per-segment/session).
        self._worker_recompute: WorkerRecomputeThreshold | None = None
        self._session_dram_only_from: dict[str, tuple[int, float]] = {}
        self._recompute_skip_pages: OrderedDict[str, float] = OrderedDict()

    def _clamp_ttl_ms(self, ttl_ms: int | None) -> int:
        if ttl_ms is None or ttl_ms <= 0:
            return min(30_000, self.max_ttl_ms)
        return min(int(ttl_ms), self.max_ttl_ms)

    def _refresh_fast_flags_locked(self, now: float) -> None:
        pool_sup = self._pool_suppress_until > now
        any_session_pin = False
        any_session_sup = False
        for sid in list(self._session_policies):
            entry = self._session_policies[sid]
            if entry.expires_at <= now:
                del self._session_policies[sid]
            elif entry.mode == "suppress_l3_write":
                any_session_sup = True
            elif entry.mode in ("prefer_dram", "deprioritize_l2"):
                any_session_pin = True

        any_page_pin = False
        any_page_sup = False
        # Prune expired entries from oldest end and scan active flags.
        expired_pages = [
            h for h, e in self._page_policies.items() if e.expires_at <= now
        ]
        for h in expired_pages:
            self._remove_page_policy_locked(h)
        for entry in self._page_policies.values():
            if entry.mode == "suppress_l3_write":
                any_page_sup = True
            elif entry.mode in ("prefer_dram", "deprioritize_l2"):
                any_page_pin = True

        self.has_active_suppress = pool_sup or any_session_sup or any_page_sup
        self.has_active_tier_policies = any_session_pin or any_page_pin

        if (
            self._worker_recompute is not None
            and self._worker_recompute.expires_at <= now
        ):
            self._worker_recompute = None
        for sid in [
            k for k, (_, exp) in self._session_dram_only_from.items() if exp <= now
        ]:
            del self._session_dram_only_from[sid]
        for h in [k for k, exp in self._recompute_skip_pages.items() if exp <= now]:
            del self._recompute_skip_pages[h]

        self.has_active_recompute_advice = (
            self._worker_recompute is not None
            or bool(self._session_dram_only_from)
            or bool(self._recompute_skip_pages)
        )

    def _remove_page_policy_locked(self, page_hash: str) -> None:
        entry = self._page_policies.pop(page_hash, None)
        if entry is not None and entry.segment_id:
            seg_set = self._segment_pages.get(entry.segment_id)
            if seg_set is not None:
                seg_set.discard(page_hash)
                if not seg_set:
                    del self._segment_pages[entry.segment_id]

    def apply_tier_policy(
        self,
        *,
        scope: str,
        mode: str,
        ttl_ms: int | None,
        session_id: str = "",
        segment_id: str = "",
        pages: Sequence[str] = (),
        priority_score: float = 0.0,
        revision: int = 0,
        reason: str | None = None,
    ) -> tuple[int, str | None]:
        if scope not in VALID_SCOPES:
            return 0, f"invalid_scope:{scope}"
        if mode not in VALID_TIER_MODES:
            return 0, f"invalid_mode:{mode}"

        bounded_ttl = self._clamp_ttl_ms(ttl_ms)
        now = self._clock()
        expires_at = now + bounded_ttl / 1000.0
        rev = max(0, int(revision))

        with self._lock:
            if segment_id and rev > 0:
                prev_rev = self._segment_revisions.get(segment_id, 0)
                if rev < prev_rev:
                    return 0, "stale_revision"
                self._segment_revisions[segment_id] = rev

            affected = 0
            if scope == "pool":
                if mode == "suppress_l3_write":
                    if rev == 0 or rev >= self._pool_suppress_revision:
                        self._pool_suppress_until = expires_at
                        self._pool_suppress_revision = rev
                    affected = 1
                elif mode == "normal":
                    self._pool_suppress_until = 0.0
                    self._pool_suppress_revision = max(
                        self._pool_suppress_revision, rev
                    )
                    affected = 1
                else:
                    return 0, f"unsupported_pool_mode:{mode}"
            elif scope == "session":
                if not session_id:
                    return 0, "missing_session_id"
                if mode == "normal":
                    affected = (
                        1 if self._session_policies.pop(session_id, None) else 0
                    )
                else:
                    existing = self._session_policies.get(session_id)
                    if (
                        existing is not None
                        and existing.expires_at > now
                        and rev > 0
                        and rev < existing.revision
                    ):
                        return 0, "stale_revision"
                    self._session_policies[session_id] = TierPolicyEntry(
                        mode=mode,
                        priority_score=float(priority_score),
                        expires_at=expires_at,
                        ttl_ms=bounded_ttl,
                        revision=rev,
                        session_id=session_id,
                        segment_id=segment_id,
                        reason=reason,
                    )
                    affected = 1
            else:
                # scope == "segment"
                target_pages = list(pages)
                if not target_pages and segment_id:
                    target_pages = list(self._segment_pages.get(segment_id, ()))
                if mode == "normal":
                    for h in target_pages:
                        if h in self._page_policies:
                            self._remove_page_policy_locked(h)
                            affected += 1
                else:
                    for h in target_pages:
                        existing = self._page_policies.get(h)
                        if (
                            existing is not None
                            and existing.expires_at > now
                            and rev > 0
                            and existing.segment_id == segment_id
                            and rev < existing.revision
                        ):
                            continue
                        if existing is not None:
                            self._remove_page_policy_locked(h)
                        self._page_policies[h] = TierPolicyEntry(
                            mode=mode,
                            priority_score=float(priority_score),
                            expires_at=expires_at,
                            ttl_ms=bounded_ttl,
                            revision=rev,
                            session_id=session_id,
                            segment_id=segment_id,
                            reason=reason,
                        )
                        self._page_policies.move_to_end(h)
                        if segment_id:
                            self._segment_pages.setdefault(segment_id, set()).add(h)
                        affected += 1
                    if session_id and segment_id and target_pages:
                        self._session_segments.setdefault(session_id, set()).add(
                            segment_id
                        )
                    while len(self._page_policies) > self.max_pages:
                        oldest_hash, _ = next(iter(self._page_policies.items()))
                        self._remove_page_policy_locked(oldest_hash)

            self._refresh_fast_flags_locked(now)
            return affected, None

    def release_segment(
        self,
        *,
        session_id: str = "",
        segment_id: str = "",
        pages: Sequence[str] = (),
    ) -> list[str]:
        now = self._clock()
        released_set: set[str] = set()
        released_order: list[str] = []

        def _mark(h: str) -> None:
            if h not in released_set:
                released_set.add(h)
                released_order.append(h)

        with self._lock:
            for h in pages:
                _mark(h)
                self._remove_page_policy_locked(h)
                self._recompute_skip_pages.pop(h, None)

            if segment_id:
                seg_pages = self._segment_pages.pop(segment_id, set())
                for h in seg_pages:
                    _mark(h)
                    self._page_policies.pop(h, None)
                    self._recompute_skip_pages.pop(h, None)
                self._segment_revisions.pop(segment_id, None)
                if session_id and session_id in self._session_segments:
                    self._session_segments[session_id].discard(segment_id)
                    if not self._session_segments[session_id]:
                        del self._session_segments[session_id]
            elif session_id and not pages:
                # Session-level release: clear session policy + all segments.
                self._session_policies.pop(session_id, None)
                self._session_dram_only_from.pop(session_id, None)
                for seg_id in self._session_segments.pop(session_id, set()):
                    for h in self._segment_pages.pop(seg_id, set()):
                        _mark(h)
                        self._page_policies.pop(h, None)
                        self._recompute_skip_pages.pop(h, None)
                    self._segment_revisions.pop(seg_id, None)
                # Also sweep any page policies tagged directly with session_id.
                for h in [
                    k
                    for k, e in self._page_policies.items()
                    if e.session_id == session_id
                ]:
                    _mark(h)
                    self._remove_page_policy_locked(h)

            self._refresh_fast_flags_locked(now)
        return released_order

    def should_suppress_l3_write(
        self, session_id: str | None, page_hashes: Sequence[str]
    ) -> tuple[bool, frozenset[str] | set[str]]:
        if not self.has_active_suppress:
            return False, _EMPTY_SET
        now = self._clock()
        with self._lock:
            if self._pool_suppress_until > now:
                return True, _EMPTY_SET
            if session_id:
                sess = self._session_policies.get(session_id)
                if (
                    sess is not None
                    and sess.expires_at > now
                    and sess.mode == "suppress_l3_write"
                ):
                    return True, _EMPTY_SET
            suppressed: set[str] = set()
            pruned = False
            for h in page_hashes:
                entry = self._page_policies.get(h)
                if entry is None:
                    continue
                if entry.expires_at <= now:
                    self._remove_page_policy_locked(h)
                    pruned = True
                elif entry.mode == "suppress_l3_write":
                    suppressed.add(h)
            if pruned or (
                self._pool_suppress_until > 0.0 and self._pool_suppress_until <= now
            ):
                self._pool_suppress_until = (
                    0.0
                    if self._pool_suppress_until <= now
                    else self._pool_suppress_until
                )
                self._refresh_fast_flags_locked(now)
            if page_hashes and len(suppressed) == len(set(page_hashes)):
                return True, suppressed
            return False, suppressed

    def write_pin_policies_for_pages(
        self, session_id: str | None, page_hashes: Sequence[str]
    ) -> list[tuple[str, int | None]] | None:
        """Return per-page (soft_pin_action, ttl_ms) for Mooncake write path.

        Returns None when all pages use the default 'preserve' action so callers
        stay on the zero-overhead single-batch write path.
        """
        if not self.has_active_tier_policies or not page_hashes:
            return None
        now = self._clock()
        with self._lock:
            sess_action: tuple[str, int | None] | None = None
            if session_id:
                sess = self._session_policies.get(session_id)
                if sess is not None:
                    if sess.expires_at <= now:
                        del self._session_policies[session_id]
                    elif sess.mode == "prefer_dram":
                        rem = max(
                            1,
                            min(self.max_ttl_ms, int((sess.expires_at - now) * 1000)),
                        )
                        sess_action = ("enable", rem)
                    elif sess.mode == "deprioritize_l2":
                        sess_action = ("disable", None)

            policies: list[tuple[str, int | None]] = []
            any_non_default = False
            pruned = False
            for h in page_hashes:
                entry = self._page_policies.get(h)
                chosen: tuple[str, int | None] = sess_action or ("preserve", None)
                if entry is not None:
                    if entry.expires_at <= now:
                        self._remove_page_policy_locked(h)
                        pruned = True
                    elif entry.mode == "prefer_dram":
                        rem = max(
                            1,
                            min(self.max_ttl_ms, int((entry.expires_at - now) * 1000)),
                        )
                        chosen = ("enable", rem)
                    elif entry.mode == "deprioritize_l2":
                        chosen = ("disable", None)
                if chosen[0] != "preserve":
                    any_non_default = True
                policies.append(chosen)

            if pruned:
                self._refresh_fast_flags_locked(now)
            return policies if any_non_default else None

    def is_suppressed_page(self, page_hash: str, session_id: str = "") -> bool:
        if not self.has_active_suppress:
            return False
        now = self._clock()
        with self._lock:
            if self._pool_suppress_until > now:
                return True
            if session_id:
                sess = self._session_policies.get(session_id)
                if (
                    sess is not None
                    and sess.expires_at > now
                    and sess.mode == "suppress_l3_write"
                ):
                    return True
            entry = self._page_policies.get(page_hash)
            if entry is None:
                return False
            if entry.expires_at <= now:
                self._remove_page_policy_locked(page_hash)
                self._refresh_fast_flags_locked(now)
                return False
            return entry.mode == "suppress_l3_write"

    def is_deprioritized_page(self, page_hash: str, session_id: str = "") -> bool:
        if not self.has_active_tier_policies and not self.has_active_suppress:
            return False
        now = self._clock()
        with self._lock:
            if self._pool_suppress_until > now:
                return True
            if session_id:
                sess = self._session_policies.get(session_id)
                if (
                    sess is not None
                    and sess.expires_at > now
                    and sess.mode in ("deprioritize_l2", "suppress_l3_write")
                ):
                    return True
            entry = self._page_policies.get(page_hash)
            if entry is None:
                return False
            if entry.expires_at <= now:
                self._remove_page_policy_locked(page_hash)
                self._refresh_fast_flags_locked(now)
                return False
            return entry.mode in ("deprioritize_l2", "suppress_l3_write")

    def apply_recompute_advice(
        self,
        *,
        scope: str,
        decision: str,
        ttl_ms: int | None,
        session_id: str = "",
        pages: Sequence[str] = (),
        max_recompute_tokens: int | None = None,
        dram_only_from_token: int | None = None,
        t_io_queue_ms: float | None = None,
        prefill_tok_per_sec: float | None = None,
    ) -> tuple[int, str | None]:
        if scope not in ("segment", "worker_threshold"):
            return 0, f"invalid_recompute_scope:{scope}"
        if decision not in ("skip_l3_read", "allow_l3_read"):
            return 0, f"invalid_recompute_decision:{decision}"

        bounded_ttl = self._clamp_ttl_ms(ttl_ms)
        now = self._clock()
        expires_at = now + bounded_ttl / 1000.0

        with self._lock:
            affected = 0
            if scope == "worker_threshold":
                if decision == "allow_l3_read":
                    self._worker_recompute = None
                    affected = 1
                else:
                    self._worker_recompute = WorkerRecomputeThreshold(
                        max_recompute_tokens=max(0, int(max_recompute_tokens or 0)),
                        t_io_queue_ms=max(0.0, float(t_io_queue_ms or 0.0)),
                        prefill_tok_per_sec=max(0.0, float(prefill_tok_per_sec or 0.0)),
                        expires_at=expires_at,
                    )
                    affected = 1
            else:
                if decision == "allow_l3_read":
                    for h in pages:
                        if self._recompute_skip_pages.pop(h, None) is not None:
                            affected += 1
                    if session_id and self._session_dram_only_from.pop(
                        session_id, None
                    ):
                        affected += 1
                else:
                    for h in pages:
                        self._recompute_skip_pages[h] = expires_at
                        self._recompute_skip_pages.move_to_end(h)
                        affected += 1
                    while len(self._recompute_skip_pages) > self.max_pages:
                        self._recompute_skip_pages.popitem(last=False)
                    if session_id and dram_only_from_token is not None:
                        self._session_dram_only_from[session_id] = (
                            max(0, int(dram_only_from_token)),
                            expires_at,
                        )
                        affected = max(affected, 1)

            self._refresh_fast_flags_locked(now)
            return affected, None

    def evaluate_recompute_truncation(
        self,
        page_hashes: Sequence[str],
        restorable_pages: list[int],
        *,
        page_size: int,
        replica_is_dram_fn: Callable[[list[str]], list[bool]],
        session_id: str | None = None,
        device_hit_len: int = 0,
    ) -> tuple[list[int], int]:
        """Truncate SSD-only suffix under active RECOMPUTE_ADVICE while preserving
        strict contiguous prefix consistency and never skipping DRAM-hot pages.

        Returns (new_restorable_pages, skipped_tokens).
        """
        if (
            not self.has_active_recompute_advice
            or not restorable_pages
            or not page_hashes
        ):
            return restorable_pages, 0

        max_hit = min(restorable_pages[-1], len(page_hashes))
        if max_hit <= 0:
            return restorable_pages, 0

        now = self._clock()
        with self._lock:
            worker_thresh = self._worker_recompute
            if worker_thresh is not None and worker_thresh.expires_at <= now:
                self._worker_recompute = None
                worker_thresh = None

            sess_cutoff: int | None = None
            if session_id and session_id in self._session_dram_only_from:
                cutoff, exp = self._session_dram_only_from[session_id]
                if exp <= now:
                    del self._session_dram_only_from[session_id]
                else:
                    sess_cutoff = cutoff

            matched_skip_indices: list[int] = []
            if self._recompute_skip_pages:
                for idx in range(max_hit):
                    h = page_hashes[idx]
                    exp = self._recompute_skip_pages.get(h)
                    if exp is not None:
                        if exp <= now:
                            del self._recompute_skip_pages[h]
                        else:
                            matched_skip_indices.append(idx)

            if (
                worker_thresh is None
                and sess_cutoff is None
                and not matched_skip_indices
            ):
                self._refresh_fast_flags_locked(now)
                return restorable_pages, 0

        # Query DRAM vs SSD residency outside the policy lock (1 batched RPC).
        try:
            in_dram = replica_is_dram_fn(list(page_hashes[:max_hit]))
        except Exception:
            logger.debug("Replica residency probe failed during recompute evaluation", exc_info=True)
            return restorable_pages, 0

        if len(in_dram) != max_hit:
            return restorable_pages, 0

        # Longest contiguous DRAM-resident prefix from page 0.
        l_dram = 0
        while l_dram < max_hit and in_dram[l_dram]:
            l_dram += 1

        if l_dram >= max_hit:
            # Every matched page is already hot in DRAM; never skip fast DRAM loads.
            return restorable_pages, 0

        truncate_to = max_hit

        # 1. Explicit segment skip pages: truncate at earliest advised SSD-only page.
        for idx in matched_skip_indices:
            if not in_dram[idx]:
                truncate_to = min(truncate_to, idx)
                break

        # 2. Per-session dram_only_from_token cutoff.
        if sess_cutoff is not None:
            cutoff_page = max(0, (sess_cutoff - device_hit_len) // max(1, page_size))
            for idx in range(cutoff_page, max_hit):
                if not in_dram[idx]:
                    truncate_to = min(truncate_to, idx)
                    break

        # 3. Worker-wide congestion threshold: compare SSD tail vs GPU recompute.
        if worker_thresh is not None:
            ssd_tail_tokens = (max_hit - l_dram) * page_size
            should_skip = False
            if worker_thresh.max_recompute_tokens > 0:
                # Router solved `T_io_queue + T_xfer_ssd(L) >= T_recompute(L)` for cap L.
                should_skip = ssd_tail_tokens <= worker_thresh.max_recompute_tokens
            elif (
                worker_thresh.t_io_queue_ms > 0.0
                and worker_thresh.prefill_tok_per_sec > 0.0
            ):
                t_recompute_ms = (
                    ssd_tail_tokens / worker_thresh.prefill_tok_per_sec
                ) * 1000.0
                if worker_thresh.t_io_queue_ms >= t_recompute_ms:
                    should_skip = True
            if should_skip:
                truncate_to = min(truncate_to, l_dram)

        if truncate_to >= max_hit:
            return restorable_pages, 0

        # Strictly contiguous truncation preserving only valid stop boundaries <= truncate_to.
        new_restorable = [p for p in restorable_pages if p <= truncate_to]
        new_max = new_restorable[-1] if new_restorable else 0
        skipped_tokens = max(0, (max_hit - new_max) * page_size)
        return new_restorable, skipped_tokens

    def summary_counts(self) -> dict[str, int]:
        now = self._clock()
        with self._lock:
            self._refresh_fast_flags_locked(now)
            return {
                "page_policies": len(self._page_policies),
                "session_policies": len(self._session_policies),
                "pool_suppress_active": int(self._pool_suppress_until > now),
                "recompute_active": int(self.has_active_recompute_advice),
            }


def parse_prometheus_text(text: str) -> dict[str, float]:
    """Parse Prometheus exposition text into summed metric_name -> float."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        series, raw_val = parts
        name = series.partition("{")[0]
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            totals[name] = totals.get(name, 0.0) + val
    return totals


class MasterMetricsScraper:
    """Best-effort off-loop Mooncake Master /metrics scraper for L2 DRAM telemetry."""

    def __init__(
        self,
        metrics_url: str,
        timeout_s: float = 0.15,
        eviction_rate_window_s: float = DEFAULT_EVICTION_RATE_WINDOW_S,
    ) -> None:
        self.metrics_url = metrics_url
        self.timeout_s = timeout_s
        self.eviction_rate_window_s = max(1.0, float(eviction_rate_window_s))
        self._last_evicted_bytes: float | None = None
        self._last_evicted_keys: float | None = None
        self._elapsed_s: float = 0.0
        self._evict_history: deque[tuple[float, float]] = deque()

    def sample(
        self, window_s: float, est_bytes_per_object: int = DEFAULT_EST_OBJECT_BYTES
    ) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(
                self.metrics_url, timeout=self.timeout_s
            ) as resp:
                text = resp.read().decode("utf-8", errors="replace")
        except (OSError, ValueError):
            return {}

        parsed = parse_prometheus_text(text)
        used = _first_present(
            parsed,
            (
                "master_allocated_bytes",
                "master_allocated_size",
                "master_memory_usage",
                "mem_pool_used_bytes",
                "mooncake_master_allocated_size",
            ),
        )
        capacity = _first_present(
            parsed,
            (
                "master_total_capacity_bytes",
                "master_total_capacity",
                "master_memory_capacity",
                "mem_pool_capacity_bytes",
                "mooncake_master_total_capacity",
            ),
        )
        evicted_bytes = _first_present(
            parsed,
            (
                "master_evicted_size_bytes_mem",
                "master_evicted_size_bytes",
                "master_evicted_size_total",
                "master_evicted_bytes_mem",
                "master_evicted_bytes_total",
            ),
        )
        evicted_keys = _first_present(
            parsed,
            ("master_evicted_key_count_mem", "master_evicted_key_count"),
        )

        self._elapsed_s += max(1e-3, float(window_s))
        evict_delta = 0
        cur_evicted_total: float | None = None
        if evicted_bytes is not None:
            cur_evicted_total = float(evicted_bytes)
            if self._last_evicted_bytes is not None:
                if evicted_bytes < self._last_evicted_bytes:
                    self._evict_history.clear()
                evict_delta = max(0, int(evicted_bytes - self._last_evicted_bytes))
            self._last_evicted_bytes = evicted_bytes
        elif evicted_keys is not None:
            cur_evicted_total = float(evicted_keys) * est_bytes_per_object
            if self._last_evicted_keys is not None:
                if evicted_keys < self._last_evicted_keys:
                    self._evict_history.clear()
                key_delta = max(0.0, evicted_keys - self._last_evicted_keys)
                evict_delta = int(key_delta * est_bytes_per_object)
            self._last_evicted_keys = evicted_keys

        # Smooth discrete batch evictions (e.g. Mooncake 5% watermark batches every ~30s)
        # over a rolling sliding window so Router T_stay reflects steady-state turnover
        # instead of oscillating between 0 B/s and 18 GB/s on 500ms scrapes.
        evict_rate_bps = 0.0
        if cur_evicted_total is not None:
            self._evict_history.append((self._elapsed_s, cur_evicted_total))
            cutoff = self._elapsed_s - self.eviction_rate_window_s
            while len(self._evict_history) >= 2 and self._evict_history[1][0] <= cutoff:
                self._evict_history.popleft()
            if len(self._evict_history) >= 2:
                oldest_t, oldest_val = self._evict_history[0]
                span_s = self._elapsed_s - oldest_t
                if span_s > 0.0:
                    evict_rate_bps = max(0.0, cur_evicted_total - oldest_val) / span_s
        elif window_s > 0.0:
            evict_rate_bps = evict_delta / window_s

        promo_in_flight = _first_present(
            parsed,
            ("master_promotion_in_flight",),
        )

        out: dict[str, Any] = {
            "dram_eviction_bytes_delta": evict_delta,
            "dram_eviction_rate_bps": evict_rate_bps,
        }
        if promo_in_flight is not None:
            out["master_promotion_in_flight"] = max(0, int(promo_in_flight))
        if used is not None:
            out["dram_used_bytes"] = max(0, int(used))
        if capacity is not None and capacity > 0:
            out["dram_capacity_bytes"] = int(capacity)
            if used is not None:
                out["dram_occupancy"] = min(1.0, max(0.0, used / capacity))
        return out


def _first_present(mapping: dict[str, float], keys: Sequence[str]) -> float | None:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def sample_inprocess_sglang_gauges() -> dict[str, Any]:
    """Read SGLang in-process Prometheus gauges off the scheduler thread (0 hot-path cost)."""
    try:
        from prometheus_client import REGISTRY
    except ImportError:
        return {}

    result: dict[str, float] = {}
    targets = {
        "sglang:num_queue_reqs",
        "sglang:num_running_reqs",
        "sglang:token_usage",
        "sglang:kv_used_tokens",
        "sglang:kv_evictable_tokens",
        "sglang:kv_available_tokens",
        "sglang:linker_offloads_in_flight",
        "sglang:queue_time_seconds",
        "sglang:prompt_tokens_histogram",
        "sglang:prefill_effective_tokens",
        "sglang:prefill_effective_tokens_total",
        "sglang:scheduler_stage_seconds",
        "sglang:scheduler_stage_seconds_total",
    }
    try:
        for collector in list(REGISTRY._collector_to_names):
            names = REGISTRY._collector_to_names.get(collector, ())
            if not any(
                n in targets or n.removesuffix("_total") in targets for n in names
            ):
                continue
            for metric in collector.collect():
                m_base = metric.name.removesuffix("_total")
                if metric.name not in targets and m_base not in targets:
                    continue
                for sample in metric.samples:
                    if sample.name.endswith("_bucket") or sample.name.endswith(
                        "_created"
                    ):
                        continue
                    # Prefer TP0 when tp_rank label is present.
                    tp_label = sample.labels.get("tp_rank")
                    if tp_label is not None and tp_label != "0":
                        continue
                    if m_base == "sglang:prefill_effective_tokens":
                        mode = sample.labels.get("mode")
                        if mode == "input":
                            key = "sglang:prefill_input_tokens_total"
                        elif mode == "device_hit":
                            key = "sglang:prefill_device_hit_tokens_total"
                        elif mode == "host_hit":
                            key = "sglang:prefill_host_hit_tokens_total"
                        elif mode == "storage_hit":
                            key = "sglang:prefill_storage_hit_tokens_total"
                        else:
                            continue
                    elif m_base == "sglang:scheduler_stage_seconds":
                        if sample.labels.get("category") != "run_batch":
                            continue
                        key = "sglang:run_batch_seconds_total"
                    else:
                        key = sample.name
                    result[key] = result.get(key, 0.0) + float(sample.value)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return {}
    return result


class LinkerTelemetryCollector:
    """Ultra-lightweight Linker telemetry aggregator (zero Scheduler hot-loop overhead)."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock_ms: Callable[[], int] = lambda: int(time.time() * 1000),
        master_scraper: MasterMetricsScraper | None = None,
        engine_gauge_sampler: Callable[[], dict[str, Any]] | None = None,
        layer_done_counter: Any = None,
        dram_capacity_bytes: int = 0,
        default_gpu_kv_total_tokens: int = 0,
    ) -> None:
        self._clock = clock
        self._wall_clock_ms = wall_clock_ms
        self._master_scraper = master_scraper
        self._engine_gauge_sampler = engine_gauge_sampler
        self._layer_done_counter = layer_done_counter
        self._default_dram_capacity_bytes = max(0, int(dram_capacity_bytes))
        self._default_gpu_kv_total_tokens = max(0, int(default_gpu_kv_total_tokens))

        self._lock = threading.Lock()
        self.on_demand_idle_cond = threading.Condition(self._lock)

        # Live gauges (read by PrefetchScheduler for strict on-demand preemption
        # and Mooncake Master promotion queue backpressure).
        self.active_on_demand_reads: int = 0
        self.inflight_load_bytes: int = 0
        self.inflight_prefetch_ops: int = 0
        self.inflight_prefetch_bytes: int = 0
        self.master_promotion_in_flight: int = 0

        # EWMA & rolling window stats.
        self._io_queue_ewma_ms: float = 0.0
        self._io_latencies_ms: deque[float] = deque(maxlen=64)
        self._local_load_bw_ewma_bps: float = 0.0
        self._offload_bw_ewma_bps: float = 0.0

        # Per-window delta accumulators.
        self._last_snapshot_mono: float = clock()
        self._last_blocked_total_s: float = 0.0
        self._explicit_stall_ms_delta: float = 0.0
        self._offload_bytes_delta: int = 0
        self._offload_duration_ms_delta: float = 0.0
        self._suppressed_l3_write_bytes_delta: int = 0
        self._prefetch_submitted_bytes_delta: int = 0
        self._prefetch_canceled_ops_delta: int = 0
        self._prefetch_expired_ops_delta: int = 0
        self._recompute_fallback_count_delta: int = 0
        self._recompute_fallback_tokens_delta: int = 0

        # Previous engine counter snapshots for rate deltas & EWMA smoothing.
        self._last_queue_sum: float | None = None
        self._last_queue_cnt: float | None = None
        self._queue_wait_ewma_ms: float = 0.0
        self._last_prompt_sum: float | None = None
        self._last_prefill_input_sum: float | None = None
        self._last_device_hit_sum: float | None = None
        self._last_host_hit_sum: float | None = None
        self._last_storage_hit_sum: float | None = None
        self._gpu_l1_hit_ratio_ewma: float | None = None
        self._last_run_batch_s: float | None = None
        self._prefill_tps_ewma: float | None = None

    def on_demand_load_start(self, est_bytes: int) -> None:
        est = max(0, int(est_bytes))
        with self._lock:
            self.active_on_demand_reads += 1
            self.inflight_load_bytes += est

    def on_demand_load_end(
        self,
        est_bytes: int,
        bytes_read: int,
        elapsed_s: float,
        stall_s: float = 0.0,
        io_queue_s: float | None = None,
    ) -> None:
        est = max(0, int(est_bytes))
        read_b = max(0, int(bytes_read))
        io_q_ms = max(
            0.0, float(elapsed_s if io_queue_s is None else io_queue_s) * 1000.0
        )
        with self._lock:
            self.active_on_demand_reads = max(0, self.active_on_demand_reads - 1)
            self.inflight_load_bytes = max(0, self.inflight_load_bytes - est)
            if io_q_ms > 0.0:
                self._io_latencies_ms.append(io_q_ms)
                if self._io_queue_ewma_ms == 0.0:
                    self._io_queue_ewma_ms = io_q_ms
                else:
                    self._io_queue_ewma_ms = (
                        0.75 * self._io_queue_ewma_ms + 0.25 * io_q_ms
                    )
            if read_b > 0 and elapsed_s > 0.0:
                bw = read_b / elapsed_s
                self._local_load_bw_ewma_bps = (
                    bw
                    if self._local_load_bw_ewma_bps == 0.0
                    else 0.75 * self._local_load_bw_ewma_bps + 0.25 * bw
                )
            if stall_s > 0.0:
                self._explicit_stall_ms_delta += stall_s * 1000.0
            if self.active_on_demand_reads == 0:
                self.on_demand_idle_cond.notify_all()

    def on_offload_complete(
        self, offload_bytes: int, elapsed_s: float, suppressed_bytes: int = 0
    ) -> None:
        off_b = max(0, int(offload_bytes))
        sup_b = max(0, int(suppressed_bytes))
        elapsed_ms = max(0.0, float(elapsed_s) * 1000.0)
        with self._lock:
            self._offload_bytes_delta += off_b
            self._offload_duration_ms_delta += elapsed_ms
            self._suppressed_l3_write_bytes_delta += sup_b
            if off_b > 0 and elapsed_s > 0.0:
                bw = off_b / elapsed_s
                self._offload_bw_ewma_bps = (
                    bw
                    if self._offload_bw_ewma_bps == 0.0
                    else 0.75 * self._offload_bw_ewma_bps + 0.25 * bw
                )

    def on_prefetch_inflight_delta(self, ops_delta: int, bytes_delta: int) -> None:
        with self._lock:
            self.inflight_prefetch_ops = max(0, self.inflight_prefetch_ops + ops_delta)
            self.inflight_prefetch_bytes = max(
                0, self.inflight_prefetch_bytes + bytes_delta
            )

    def on_prefetch_outcome(
        self, *, submitted_bytes: int = 0, canceled: int = 0, expired: int = 0
    ) -> None:
        with self._lock:
            self._prefetch_submitted_bytes_delta += max(0, int(submitted_bytes))
            self._prefetch_canceled_ops_delta += max(0, int(canceled))
            self._prefetch_expired_ops_delta += max(0, int(expired))

    def on_recompute_fallback(self, skipped_tokens: int) -> None:
        if skipped_tokens <= 0:
            return
        with self._lock:
            self._recompute_fallback_count_delta += 1
            self._recompute_fallback_tokens_delta += int(skipped_tokens)

    def snapshot_and_reset_deltas(
        self, *, est_bytes_per_object: int = DEFAULT_EST_OBJECT_BYTES
    ) -> dict[str, Any]:
        """Build exact #21 WorkerTelemetry payload and reset per-window deltas."""
        now = self._clock()
        ts_ms = self._wall_clock_ms()

        with self._lock:
            window_s = max(1e-3, now - self._last_snapshot_mono)
            window_ms = max(1, int(window_s * 1000.0))
            self._last_snapshot_mono = now

            counter_stall_ms = 0.0
            if self._layer_done_counter is not None:
                total_blocked = float(
                    getattr(self._layer_done_counter, "total_blocked_seconds", 0.0)
                )
                delta_s = max(0.0, total_blocked - self._last_blocked_total_s)
                self._last_blocked_total_s = total_blocked
                counter_stall_ms = delta_s * 1000.0

            stall_ms_delta = counter_stall_ms + self._explicit_stall_ms_delta
            self._explicit_stall_ms_delta = 0.0

            latencies = sorted(self._io_latencies_ms)
            p95_ms = (
                latencies[
                    min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)
                ]
                if latencies
                else 0.0
            )
            io_ewma_ms = self._io_queue_ewma_ms
            local_load_bw = self._local_load_bw_ewma_bps
            offload_bw = self._offload_bw_ewma_bps

            offload_bytes = self._offload_bytes_delta
            offload_dur_ms = self._offload_duration_ms_delta
            suppressed_bytes = self._suppressed_l3_write_bytes_delta
            pf_sub_bytes = self._prefetch_submitted_bytes_delta
            pf_canceled = self._prefetch_canceled_ops_delta
            pf_expired = self._prefetch_expired_ops_delta
            recomp_cnt = self._recompute_fallback_count_delta
            recomp_tok = self._recompute_fallback_tokens_delta

            self._offload_bytes_delta = 0
            self._offload_duration_ms_delta = 0.0
            self._suppressed_l3_write_bytes_delta = 0
            self._prefetch_submitted_bytes_delta = 0
            self._prefetch_canceled_ops_delta = 0
            self._prefetch_expired_ops_delta = 0
            self._recompute_fallback_count_delta = 0
            self._recompute_fallback_tokens_delta = 0

            active_reads = self.active_on_demand_reads
            inflight_load = self.inflight_load_bytes
            inflight_pf_ops = self.inflight_prefetch_ops
            inflight_pf_bytes = self.inflight_prefetch_bytes

        # Off-lock best-effort scrapes (never block Scheduler or Linker I/O).
        master_info = (
            self._master_scraper.sample(window_s, est_bytes_per_object)
            if self._master_scraper is not None
            else {}
        )
        promo_inflight = master_info.get("master_promotion_in_flight")
        if promo_inflight is not None:
            with self._lock:
                prev_promo = self.master_promotion_in_flight
                self.master_promotion_in_flight = max(0, int(promo_inflight))
                if self.master_promotion_in_flight < prev_promo:
                    self.on_demand_idle_cond.notify_all()
        engine_raw = (
            self._engine_gauge_sampler()
            if self._engine_gauge_sampler is not None
            else {}
        )

        waiting_reqs = int(engine_raw.get("sglang:num_queue_reqs", 0))
        running_reqs = int(engine_raw.get("sglang:num_running_reqs", 0))
        gpu_kv_usage = engine_raw.get("sglang:token_usage")

        t_queue_est_ms = 0.0
        q_sum = engine_raw.get("sglang:queue_time_seconds_sum")
        q_cnt = engine_raw.get("sglang:queue_time_seconds_count")
        if q_sum is not None and q_cnt is not None:
            if (
                self._last_queue_sum is not None
                and self._last_queue_cnt is not None
                and q_cnt > self._last_queue_cnt
            ):
                inst_q_ms = max(
                    0.0,
                    (q_sum - self._last_queue_sum)
                    / (q_cnt - self._last_queue_cnt)
                    * 1000.0,
                )
                self._queue_wait_ewma_ms = (
                    inst_q_ms
                    if self._queue_wait_ewma_ms == 0.0
                    else 0.6 * self._queue_wait_ewma_ms + 0.4 * inst_q_ms
                )
            elif waiting_reqs == 0 and running_reqs == 0:
                self._queue_wait_ewma_ms = 0.0
            self._last_queue_sum = q_sum
            self._last_queue_cnt = q_cnt
            t_queue_est_ms = self._queue_wait_ewma_ms

        prefill_in = engine_raw.get("sglang:prefill_input_tokens_total")
        prev_prefill_input = self._last_prefill_input_sum
        run_batch_s = engine_raw.get("sglang:run_batch_seconds_total")
        if prefill_in is not None:
            if (
                self._last_prefill_input_sum is not None
                and prefill_in > self._last_prefill_input_sum
            ):
                delta_tok = prefill_in - self._last_prefill_input_sum
                active_s = window_s
                if (
                    run_batch_s is not None
                    and self._last_run_batch_s is not None
                    and run_batch_s > self._last_run_batch_s
                ):
                    net_compute_s = (
                        (run_batch_s - self._last_run_batch_s) - stall_ms_delta / 1000.0
                    )
                    if net_compute_s >= 0.01:
                        active_s = net_compute_s
                inst_tps = min(200_000.0, max(100.0, delta_tok / max(1e-3, active_s)))
                self._prefill_tps_ewma = (
                    inst_tps
                    if self._prefill_tps_ewma is None
                    else 0.7 * self._prefill_tps_ewma + 0.3 * inst_tps
                )
            self._last_prefill_input_sum = prefill_in
            if run_batch_s is not None:
                self._last_run_batch_s = run_batch_s
        else:
            p_sum = engine_raw.get("sglang:prompt_tokens_histogram_sum")
            if p_sum is not None:
                if self._last_prompt_sum is not None and p_sum > self._last_prompt_sum:
                    inst_tps = min(
                        200_000.0,
                        max(100.0, (p_sum - self._last_prompt_sum) / window_s),
                    )
                    self._prefill_tps_ewma = (
                        inst_tps
                        if self._prefill_tps_ewma is None
                        else 0.7 * self._prefill_tps_ewma + 0.3 * inst_tps
                    )
                self._last_prompt_sum = p_sum
        prefill_tps: float | None = self._prefill_tps_ewma

        dev_hit = engine_raw.get("sglang:prefill_device_hit_tokens_total")
        host_hit = engine_raw.get("sglang:prefill_host_hit_tokens_total")
        stor_hit = engine_raw.get("sglang:prefill_storage_hit_tokens_total")
        if dev_hit is not None or stor_hit is not None:
            cur_dev = float(dev_hit or 0.0)
            cur_host = float(host_hit or 0.0)
            cur_stor = float(stor_hit or 0.0)
            cur_inp = float(prefill_in or 0.0)
            if self._last_device_hit_sum is not None:
                d_dev = max(0.0, cur_dev - self._last_device_hit_sum)
                d_host = max(0.0, cur_host - (self._last_host_hit_sum or 0.0))
                d_stor = max(0.0, cur_stor - (self._last_storage_hit_sum or 0.0))
                d_inp = (
                    max(0.0, cur_inp - prev_prefill_input)
                    if prev_prefill_input is not None
                    else 0.0
                )
                d_total = d_dev + d_host + d_stor + d_inp
                if d_total > 0.0:
                    inst_l1_hit = min(1.0, max(0.0, d_dev / d_total))
                    self._gpu_l1_hit_ratio_ewma = (
                        inst_l1_hit
                        if self._gpu_l1_hit_ratio_ewma is None
                        else 0.6 * self._gpu_l1_hit_ratio_ewma + 0.4 * inst_l1_hit
                    )
            self._last_device_hit_sum = cur_dev
            self._last_host_hit_sum = cur_host
            self._last_storage_hit_sum = cur_stor

        kv_used = engine_raw.get("sglang:kv_used_tokens")
        kv_evictable = engine_raw.get("sglang:kv_evictable_tokens")
        kv_avail = engine_raw.get("sglang:kv_available_tokens")
        gpu_kv_total_tokens: int | None = None
        if kv_used is not None or kv_evictable is not None or kv_avail is not None:
            total_est = round(
                max(0.0, float(kv_used or 0.0))
                + max(0.0, float(kv_evictable or 0.0))
                + max(0.0, float(kv_avail or 0.0))
            )
            if total_est > 0:
                gpu_kv_total_tokens = int(total_est)
        if gpu_kv_total_tokens is None and self._default_gpu_kv_total_tokens > 0:
            gpu_kv_total_tokens = self._default_gpu_kv_total_tokens

        gpu_kv_evictable_tokens: int | None = (
            max(0, round(float(kv_evictable)))
            if kv_evictable is not None
            else None
        )
        offloads_raw = engine_raw.get("sglang:linker_offloads_in_flight")
        linker_offloads_in_flight: int | None = (
            max(0, round(float(offloads_raw)))
            if offloads_raw is not None
            else None
        )

        dram_cap = master_info.get(
            "dram_capacity_bytes", self._default_dram_capacity_bytes
        )
        dram_used = master_info.get("dram_used_bytes", 0)
        dram_occ = master_info.get(
            "dram_occupancy",
            (min(1.0, dram_used / dram_cap) if dram_cap > 0 else 0.0),
        )

        payload: dict[str, Any] = {
            "ts_ms": ts_ms,
            "window_ms": window_ms,
            "waiting_reqs": waiting_reqs,
            "running_reqs": running_reqs,
            "waiting_tokens": 0,
            "t_queue_est_ms": round(t_queue_est_ms, 3),
            "dram_used_bytes": dram_used,
            "dram_capacity_bytes": dram_cap,
            "dram_occupancy": round(float(dram_occ), 4),
            "dram_eviction_bytes_delta": master_info.get(
                "dram_eviction_bytes_delta", 0
            ),
            "dram_eviction_rate_bps": round(
                float(master_info.get("dram_eviction_rate_bps", 0.0)), 2
            ),
            "t_io_queue_ewma_ms": round(io_ewma_ms, 3),
            "t_io_queue_p95_ms": round(p95_ms, 3),
            "linker_ssd_stall_ms_delta": round(max(0.0, stall_ms_delta)),
            "active_on_demand_reads": active_reads,
            "inflight_load_bytes": inflight_load,
            "inflight_prefetch_ops": inflight_pf_ops,
            "inflight_prefetch_bytes": inflight_pf_bytes,
            "local_load_bw_bps": round(local_load_bw, 2),
            "offload_throughput_bps": round(offload_bw, 2),
            "offload_bytes_delta": offload_bytes,
            "offload_duration_ms_delta": round(max(0.0, offload_dur_ms)),
            "suppressed_l3_write_bytes_delta": suppressed_bytes,
            "prefetch_submitted_bytes_delta": pf_sub_bytes,
            "prefetch_canceled_ops_delta": pf_canceled,
            "prefetch_expired_ops_delta": pf_expired,
            "recompute_fallback_count_delta": recomp_cnt,
            "recompute_fallback_tokens_delta": recomp_tok,
        }
        if gpu_kv_usage is not None:
            payload["gpu_kv_usage_ratio"] = round(float(gpu_kv_usage), 4)
        if gpu_kv_total_tokens is not None:
            payload["gpu_kv_total_tokens"] = gpu_kv_total_tokens
        if gpu_kv_evictable_tokens is not None:
            payload["gpu_kv_evictable_tokens"] = gpu_kv_evictable_tokens
        if self._gpu_l1_hit_ratio_ewma is not None:
            payload["gpu_l1_hit_ratio"] = round(float(self._gpu_l1_hit_ratio_ewma), 4)
        if linker_offloads_in_flight is not None:
            payload["linker_offloads_in_flight"] = linker_offloads_in_flight
        if prefill_tps is not None:
            payload["prefill_tok_per_sec"] = round(float(prefill_tps), 2)
        return payload


@dataclass(order=True)
class _PrefetchItem:
    sort_key: tuple[int, float, float, int]
    op_id: str = field(compare=False)
    session_id: str = field(compare=False)
    segment_id: str = field(compare=False)
    pages: list[str] = field(compare=False)
    deadline_mono: float = field(compare=False)
    max_objects: int = field(compare=False)
    byte_budget: int = field(compare=False)
    cancelable: bool = field(compare=False)
    cancel_token: str = field(compare=False)
    priority_rank: int = field(compare=False)
    enqueued_mono: float = field(compare=False)


def expand_layout_keys(
    layout: dict[str, Any],
    pages: Sequence[str],
    *,
    max_objects: int = 0,
) -> list[tuple[str, str]]:
    """Expand logical page hashes into physical Mooncake object keys in prefix order.

    Returns list of (logical_page_hash, physical_object_key), preserving
    contiguous prefix order across pages so budget truncation always keeps
    an unbroken prefix from page 0.
    """
    if not pages:
        return []
    key_prefix = str(layout.get("key_prefix", ""))
    pools = layout.get("pools", ())
    n_pages = len(pages)

    # Precompute active start index per pool based on trailing_pages window.
    pool_specs: list[tuple[int, list[str]]] = []
    for pool in pools:
        trailing = int(pool.get("trailing_pages", 0))
        start_idx = max(0, n_pages - trailing) if trailing > 0 else 0
        suffixes = [str(s) for s in pool.get("suffixes", ())]
        if suffixes:
            pool_specs.append((start_idx, suffixes))

    expanded: list[tuple[str, str]] = []
    seen: set[str] = set()
    limit = max(0, int(max_objects))
    for idx, page_hash in enumerate(pages):
        for start_idx, suffixes in pool_specs:
            if idx < start_idx:
                continue
            for suffix in suffixes:
                obj_key = f"{key_prefix}{page_hash}{suffix}"
                if obj_key in seen:
                    continue
                seen.add(obj_key)
                expanded.append((page_hash, obj_key))
                if limit and len(expanded) >= limit:
                    return expanded
    return expanded


class PrefetchScheduler:
    """Priority-ordered, byte-budgeted, cancelable, on-demand-preempted SSD->DRAM prefetch."""

    def __init__(
        self,
        *,
        layout: dict[str, Any],
        policy_table: BoundedPolicyTable,
        telemetry: LinkerTelemetryCollector,
        prefetch_fn: Callable[[list[str]], list[int]],
        replica_residency_fn: Callable[[list[str]], dict[str, tuple[bool, bool, int]]] | None = None,
        reply_fn: Callable[[str, dict[str, Any]], None],
        max_concurrency: int = DEFAULT_MAX_PREFETCH_CONCURRENCY,
        max_prefetch_bps: int = DEFAULT_MAX_PREFETCH_BPS,
        max_burst_bytes: int = DEFAULT_PREFETCH_BURST_BYTES,
        chunk_pages: int = DEFAULT_PREFETCH_CHUNK_PAGES,
        dedup_ttl_s: float = DEFAULT_PREFETCH_DEDUP_TTL_S,
        high_priority_yield_cap_s: float = DEFAULT_HIGH_PRIORITY_YIELD_CAP_S,
        max_master_promotion_in_flight: int = DEFAULT_MAX_MASTER_PROMOTION_IN_FLIGHT,
        est_object_bytes: int = DEFAULT_EST_OBJECT_BYTES,
        max_queue_size: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._layout = layout
        self._policy_table = policy_table
        self._telemetry = telemetry
        self._prefetch_fn = prefetch_fn
        self._replica_residency_fn = replica_residency_fn
        self._reply_fn = reply_fn

        self.max_concurrency = max(1, int(max_concurrency))
        self.max_prefetch_bps = max(0, int(max_prefetch_bps))
        self.max_burst_bytes = max(0, int(max_burst_bytes))
        self.chunk_pages = max(1, int(chunk_pages))
        self.dedup_ttl_s = max(0.0, float(dedup_ttl_s))
        self.high_priority_yield_cap_s = float(high_priority_yield_cap_s)
        self.max_master_promotion_in_flight = max(0, int(max_master_promotion_in_flight))
        self.est_object_bytes = max(1, int(est_object_bytes))
        self.max_queue_size = max(1, int(max_queue_size))
        self._clock = clock

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._heap: list[_PrefetchItem] = []
        self._seq: int = 0
        self._stop: bool = False

        self._canceled_ops: set[str] = set()
        self._canceled_tokens: set[str] = set()
        self._canceled_segments: set[str] = set()
        self._canceled_sessions: set[str] = set()

        # Token-bucket rate limiter state (burst capped to avoid Mooncake TCP spikes).
        self._bucket_capacity: float = (
            float(min(self.max_prefetch_bps, self.max_burst_bytes))
            if self.max_prefetch_bps > 0 and self.max_burst_bytes > 0
            else float(self.max_prefetch_bps)
        )
        self._bucket_bytes: float = self._bucket_capacity
        self._bucket_last_refill: float = clock()

        # Short-TTL physical-key dedup cache.
        self._recent_keys: OrderedDict[str, float] = OrderedDict()

        # Lightweight outcome counters (logged on stop for run-level auditability).
        self._stats: dict[str, int] = {
            "submitted_ops": 0,
            "partial_ops": 0,
            "already_dram_ops": 0,
            "expired_ops": 0,
            "canceled_ops": 0,
            "budget_capped_ops": 0,
            "no_eligible_ops": 0,
            "missing_ops": 0,
            "yield_events": 0,
            "submitted_objs": 0,
            "submitted_bytes": 0,
            "skipped_dram_pages": 0,
            "skipped_budget_pages": 0,
        }

        self._workers: list[threading.Thread] = []

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def _inc_stats(self, **deltas: int) -> None:
        with self._lock:
            for k, v in deltas.items():
                if v:
                    self._stats[k] = self._stats.get(k, 0) + v

    def start(self) -> None:
        with self._lock:
            if self._workers:
                return
            self._stop = False
            for i in range(self.max_concurrency):
                t = threading.Thread(
                    target=self._worker_loop,
                    name=f"tokencache-prefetch-{i}",
                    daemon=True,
                )
                t.start()
                self._workers.append(t)

    def stop(self, timeout_s: float = 2.0) -> None:
        with self._lock:
            self._stop = True
            self._cond.notify_all()
        with self._telemetry.on_demand_idle_cond:
            self._telemetry.on_demand_idle_cond.notify_all()
        for t in self._workers:
            t.join(timeout=timeout_s)
        self._workers.clear()
        logger.info("PrefetchScheduler stats: %s", self.get_stats())

    def submit(
        self,
        *,
        op_id: str,
        session_id: str,
        segment_id: str,
        pages: Sequence[str],
        priority_class: str = "normal",
        priority_score: float = 0.0,
        deadline_rel_s: float = 5.0,
        max_objects: int = 0,
        byte_budget: int = 0,
        cancelable: bool = True,
        cancel_token: str = "",
    ) -> bool:
        now = self._clock()
        deadline_mono = now + max(0.0, float(deadline_rel_s))
        if deadline_mono <= now:
            self._telemetry.on_prefetch_outcome(expired=1)
            self._inc_stats(expired_ops=1)
            self._reply_fn(
                op_id,
                {
                    "status": "expired",
                    "code": "deadline_exceeded",
                    "submitted": 0,
                    "missing": 0,
                    "submitted_bytes": 0,
                    "skipped_dram_pages": 0,
                    "skipped_budget_pages": 0,
                    "non_retractable_bytes": 0,
                    "affected_pages": 0,
                    "elapsed_ms": 0,
                },
            )
            return False

        rank = PRIORITY_RANK.get(priority_class, PRIORITY_RANK["normal"])
        with self._lock:
            if len(self._heap) >= self.max_queue_size:
                self._reply_fn(
                    op_id,
                    {
                        "status": "deferred",
                        "code": "prefetch_queue_full",
                        "submitted": 0,
                        "missing": 0,
                        "submitted_bytes": 0,
                        "skipped_dram_pages": 0,
                        "skipped_budget_pages": 0,
                        "non_retractable_bytes": 0,
                        "affected_pages": 0,
                        "elapsed_ms": 0,
                    },
                )
                return False
            self._seq += 1
            # Clear stale cancellations targeting this new op/segment/session.
            self._canceled_ops.discard(op_id)
            if cancel_token:
                self._canceled_tokens.discard(cancel_token)
            if segment_id:
                self._canceled_segments.discard(segment_id)
            if session_id:
                self._canceled_sessions.discard(session_id)

            item = _PrefetchItem(
                sort_key=(rank, -float(priority_score), deadline_mono, self._seq),
                op_id=op_id,
                session_id=session_id,
                segment_id=segment_id,
                pages=list(pages),
                deadline_mono=deadline_mono,
                max_objects=max(0, int(max_objects)),
                byte_budget=max(0, int(byte_budget)),
                cancelable=bool(cancelable),
                cancel_token=cancel_token,
                priority_rank=rank,
                enqueued_mono=now,
            )
            heapq.heappush(self._heap, item)
            self._cond.notify()
        return True

    def cancel(
        self,
        *,
        op_id: str = "",
        cancel_token: str = "",
        segment_id: str = "",
        session_id: str = "",
    ) -> int:
        """Cancel queued or multi-chunk in-flight prefetches in O(1) + queue sweep."""
        canceled_queued: list[_PrefetchItem] = []
        with self._lock:
            if op_id:
                self._canceled_ops.add(op_id)
            if cancel_token:
                self._canceled_tokens.add(cancel_token)
            if segment_id:
                self._canceled_segments.add(segment_id)
            if session_id:
                self._canceled_sessions.add(session_id)

            kept: list[_PrefetchItem] = []
            for item in self._heap:
                if item.cancelable and self._matches_cancel(
                    item, op_id, cancel_token, segment_id, session_id
                ):
                    canceled_queued.append(item)
                else:
                    kept.append(item)
            if canceled_queued:
                heapq.heapify(kept)
                self._heap = kept
            # Bound cancel tombstone sets.
            for s in (
                self._canceled_ops,
                self._canceled_tokens,
                self._canceled_segments,
                self._canceled_sessions,
            ):
                if len(s) > 4096:
                    s.clear()
            self._cond.notify_all()

        for item in canceled_queued:
            self._telemetry.on_prefetch_outcome(canceled=1)
            self._inc_stats(canceled_ops=1)
            elapsed_ms = int(max(0.0, (self._clock() - item.enqueued_mono) * 1000.0))
            self._reply_fn(
                item.op_id,
                {
                    "status": "cancelled",
                    "code": "canceled_before_dispatch",
                    "submitted": 0,
                    "missing": 0,
                    "submitted_bytes": 0,
                    "skipped_dram_pages": 0,
                    "skipped_budget_pages": 0,
                    "non_retractable_bytes": 0,
                    "affected_pages": 0,
                    "elapsed_ms": elapsed_ms,
                },
            )
        return len(canceled_queued)

    @staticmethod
    def _matches_cancel(
        item: _PrefetchItem,
        op_id: str,
        cancel_token: str,
        segment_id: str,
        session_id: str,
    ) -> bool:
        return bool(
            (op_id and item.op_id == op_id)
            or (cancel_token and item.cancel_token == cancel_token)
            or (segment_id and item.segment_id == segment_id)
            or (session_id and item.session_id == session_id)
        )

    def _is_canceled(self, item: _PrefetchItem) -> bool:
        if not item.cancelable:
            return False
        with self._lock:
            return (
                item.op_id in self._canceled_ops
                or (bool(item.cancel_token) and item.cancel_token in self._canceled_tokens)
                or (bool(item.segment_id) and item.segment_id in self._canceled_segments)
                or (bool(item.session_id) and item.session_id in self._canceled_sessions)
            )

    def _wait_for_on_demand_idle(self, item: _PrefetchItem) -> bool:
        """Yield background prefetch strictly while on-demand inference reads run
        or while Mooncake Master's async promotion queue is saturated.

        - `on_demand` (rank 0) never yields.
        - `high` (rank 1) yields strictly while `active_on_demand_reads > 0` by
          default (`high_priority_yield_cap_s < 0`, protecting Mooncake TCP
          transport from concurrent Get + Promotion saturation). Optional
          `high_priority_yield_cap_s >= 0` allows bounded head-start overlap on
          RDMA/non-contending transports when `active_on_demand_reads == 1`.
        - `normal` / `background` (rank >= 2) always yield strictly while any
          on-demand read is active.
        - All `priority_rank > 0` yield while `master_promotion_in_flight >=
          max_master_promotion_in_flight` (when cap > 0).
        """
        if item.priority_rank == 0:
            return True
        yield_start = self._clock()
        yielded = False
        try:
            while True:
                if self._stop or self._is_canceled(item):
                    return False
                now = self._clock()
                if now >= item.deadline_mono:
                    return False
                with self._telemetry.on_demand_idle_cond:
                    active = self._telemetry.active_on_demand_reads
                    promo_busy = (
                        self.max_master_promotion_in_flight > 0
                        and self._telemetry.master_promotion_in_flight
                        >= self.max_master_promotion_in_flight
                    )
                    demand_ok = active == 0 or (
                        item.priority_rank == 1
                        and active == 1
                        and self.high_priority_yield_cap_s >= 0.0
                        and (now - yield_start) >= self.high_priority_yield_cap_s
                    )
                    if demand_ok and not promo_busy:
                        return True
                    yielded = True
                    wait_s = min(0.05 if promo_busy else 0.02, max(0.001, item.deadline_mono - now))
                    if (
                        not promo_busy
                        and item.priority_rank == 1
                        and active == 1
                        and self.high_priority_yield_cap_s > 0.0
                    ):
                        rem_cap = self.high_priority_yield_cap_s - (now - yield_start)
                        if rem_cap > 0.0:
                            wait_s = min(wait_s, max(0.001, rem_cap))
                    self._telemetry.on_demand_idle_cond.wait(timeout=wait_s)
        finally:
            if yielded:
                self._inc_stats(yield_events=1)

    def _acquire_rate_budget(self, num_bytes: int, item: _PrefetchItem) -> bool:
        if self.max_prefetch_bps <= 0 or num_bytes <= 0 or item.priority_rank == 0:
            return True
        required = min(float(num_bytes), self._bucket_capacity)
        while True:
            if self._stop or self._is_canceled(item):
                return False
            now = self._clock()
            if now >= item.deadline_mono:
                return False
            with self._lock:
                dt = max(0.0, now - self._bucket_last_refill)
                self._bucket_last_refill = now
                self._bucket_bytes = min(
                    self._bucket_capacity,
                    self._bucket_bytes + dt * self.max_prefetch_bps,
                )
                if self._bucket_bytes >= required:
                    self._bucket_bytes = max(0.0, self._bucket_bytes - required)
                    return True
                deficit = required - self._bucket_bytes
                sleep_s = min(deficit / self.max_prefetch_bps, 0.05)
            rem = item.deadline_mono - now
            if rem <= 0.0:
                return False
            with self._lock:
                self._cond.wait(timeout=min(sleep_s, rem))

    def _filter_recent_dedup(self, keys: list[str]) -> list[str]:
        if self.dedup_ttl_s <= 0.0 or not keys:
            return keys
        now = self._clock()
        cutoff = now - self.dedup_ttl_s
        fresh: list[str] = []
        with self._lock:
            while self._recent_keys:
                _oldest_k, ts = next(iter(self._recent_keys.items()))
                if ts < cutoff:
                    self._recent_keys.popitem(last=False)
                else:
                    break
            for k in keys:
                if k in self._recent_keys and self._recent_keys[k] >= cutoff:
                    continue
                fresh.append(k)
        return fresh

    def _mark_recent_dedup(self, keys: Sequence[str]) -> None:
        if self.dedup_ttl_s <= 0.0 or not keys:
            return
        now = self._clock()
        with self._lock:
            for k in keys:
                self._recent_keys[k] = now
                self._recent_keys.move_to_end(k)
            while len(self._recent_keys) > 8192:
                self._recent_keys.popitem(last=False)

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                while not self._heap and not self._stop:
                    self._cond.wait(timeout=0.1)
                if self._stop:
                    return
                item = heapq.heappop(self._heap)
            try:
                self._execute_item(item)
            except Exception:
                logger.exception("PrefetchScheduler failed on op_id=%s", item.op_id)
                elapsed_ms = int(
                    max(0.0, (self._clock() - item.enqueued_mono) * 1000.0)
                )
                self._reply_fn(
                    item.op_id,
                    {
                        "status": "failed",
                        "code": "internal_error",
                        "submitted": 0,
                        "missing": 0,
                        "submitted_bytes": 0,
                        "skipped_dram_pages": 0,
                        "skipped_budget_pages": 0,
                        "non_retractable_bytes": 0,
                        "affected_pages": 0,
                        "elapsed_ms": elapsed_ms,
                    },
                )

    def _execute_item(self, item: _PrefetchItem) -> None:
        start_mono = self._clock()
        if self._is_canceled(item):
            self._telemetry.on_prefetch_outcome(canceled=1)
            self._inc_stats(canceled_ops=1)
            self._reply_fn(
                item.op_id,
                {
                    "status": "cancelled",
                    "code": "canceled_before_dispatch",
                    "submitted": 0,
                    "missing": 0,
                    "submitted_bytes": 0,
                    "skipped_dram_pages": 0,
                    "skipped_budget_pages": 0,
                    "non_retractable_bytes": 0,
                    "affected_pages": 0,
                    "elapsed_ms": int((start_mono - item.enqueued_mono) * 1000.0),
                },
            )
            return

        if start_mono >= item.deadline_mono:
            self._telemetry.on_prefetch_outcome(expired=1)
            self._inc_stats(expired_ops=1)
            self._reply_fn(
                item.op_id,
                {
                    "status": "expired",
                    "code": "deadline_exceeded",
                    "submitted": 0,
                    "missing": 0,
                    "submitted_bytes": 0,
                    "skipped_dram_pages": 0,
                    "skipped_budget_pages": 0,
                    "non_retractable_bytes": 0,
                    "affected_pages": 0,
                    "elapsed_ms": int((start_mono - item.enqueued_mono) * 1000.0),
                },
            )
            return

        # Skip suppressed pages (and deprioritized pages for speculative normal/background prefetches).
        # Explicit on_demand/high prefetches override stale write-time deprioritize_l2 hints.
        if item.priority_rank <= 1:
            eligible_pages = [
                h
                for h in item.pages
                if not self._policy_table.is_suppressed_page(h, item.session_id)
            ]
        else:
            eligible_pages = [
                h
                for h in item.pages
                if not self._policy_table.is_deprioritized_page(h, item.session_id)
            ]
        pairs = expand_layout_keys(
            self._layout, eligible_pages, max_objects=item.max_objects
        )
        if not pairs:
            self._inc_stats(no_eligible_ops=1)
            self._reply_fn(
                item.op_id,
                {
                    "status": "skipped",
                    "code": "no_eligible_keys",
                    "submitted": 0,
                    "missing": 0,
                    "submitted_bytes": 0,
                    "skipped_dram_pages": 0,
                    "skipped_budget_pages": 0,
                    "non_retractable_bytes": 0,
                    "affected_pages": 0,
                    "elapsed_ms": int((self._clock() - start_mono) * 1000.0),
                },
            )
            return

        # Determine chunk size in physical keys (aligned to chunk_pages).
        keys_per_page = max(1, len(pairs) // max(1, len(eligible_pages)))
        chunk_key_len = max(1, self.chunk_pages * keys_per_page)

        submitted_objs = 0
        missing_objs = 0
        submitted_bytes = 0
        non_retractable_bytes = 0
        skipped_dram_pages_set: set[str] = set()
        skipped_budget_pages_set: set[str] = set()
        submitted_pages_set: set[str] = set()
        remaining_budget = item.byte_budget if item.byte_budget > 0 else None
        canceled_midway = False
        expired_midway = False
        budget_exhausted = False

        for offset in range(0, len(pairs), chunk_key_len):
            if self._is_canceled(item):
                canceled_midway = True
                break
            if self._clock() >= item.deadline_mono:
                expired_midway = True
                break
            if not self._wait_for_on_demand_idle(item):
                if self._is_canceled(item):
                    canceled_midway = True
                else:
                    expired_midway = True
                break

            chunk = pairs[offset : offset + chunk_key_len]
            chunk_keys = [k for _, k in chunk]
            key_to_page = {k: p for p, k in chunk}

            # Optional residency check: skip DRAM-hot objects & size SSD-only ones.
            to_prefetch: list[tuple[str, int]] = []
            if self._replica_residency_fn is not None:
                residency = self._replica_residency_fn(chunk_keys)
                for obj_key in chunk_keys:
                    in_dram, on_disk, size_b = residency.get(
                        obj_key, (False, False, 0)
                    )
                    if in_dram:
                        skipped_dram_pages_set.add(key_to_page[obj_key])
                    elif on_disk:
                        to_prefetch.append(
                            (obj_key, size_b if size_b > 0 else self.est_object_bytes)
                        )
                    else:
                        missing_objs += 1
            else:
                to_prefetch = [(obj_key, self.est_object_bytes) for obj_key in chunk_keys]

            if not to_prefetch:
                continue

            # Filter recently submitted dedup keys.
            fresh_keys = set(self._filter_recent_dedup([k for k, _ in to_prefetch]))
            to_prefetch = [(k, b) for k, b in to_prefetch if k in fresh_keys]
            if not to_prefetch:
                continue

            # Enforce byte budget strictly in prefix order.
            dispatch_keys: list[str] = []
            dispatch_bytes = 0
            for obj_key, obj_bytes in to_prefetch:
                if remaining_budget is not None:
                    if obj_bytes > remaining_budget:
                        budget_exhausted = True
                        skipped_budget_pages_set.add(key_to_page[obj_key])
                        continue
                    remaining_budget -= obj_bytes
                dispatch_keys.append(obj_key)
                dispatch_bytes += obj_bytes

            if not dispatch_keys:
                if budget_exhausted:
                    # Also count remaining unvisited pages as skipped_budget.
                    for p_rem, _ in pairs[offset + chunk_key_len :]:
                        skipped_budget_pages_set.add(p_rem)
                    break
                continue

            if not self._acquire_rate_budget(dispatch_bytes, item):
                if self._is_canceled(item):
                    canceled_midway = True
                else:
                    expired_midway = True
                break

            # Dispatch to Mooncake ExistOptions(prefetch_to_memory=True).
            self._telemetry.on_prefetch_inflight_delta(1, dispatch_bytes)
            try:
                results = self._prefetch_fn(dispatch_keys)
            finally:
                self._telemetry.on_prefetch_inflight_delta(-1, -dispatch_bytes)

            self._mark_recent_dedup(dispatch_keys)
            chunk_sub_bytes = 0
            for obj_key, res in zip(dispatch_keys, results):
                if res == 1:
                    submitted_objs += 1
                    submitted_pages_set.add(key_to_page[obj_key])
                    obj_b = next(b for k, b in to_prefetch if k == obj_key)
                    chunk_sub_bytes += obj_b
                elif res == 0:
                    missing_objs += 1
            submitted_bytes += chunk_sub_bytes
            non_retractable_bytes += chunk_sub_bytes
            self._telemetry.on_prefetch_outcome(submitted_bytes=chunk_sub_bytes)

            if budget_exhausted:
                for p_rem, _ in pairs[offset + chunk_key_len :]:
                    skipped_budget_pages_set.add(p_rem)
                break

        elapsed_ms = int(max(0.0, (self._clock() - start_mono) * 1000.0))
        stat_deltas: dict[str, int] = {
            "submitted_objs": submitted_objs,
            "submitted_bytes": submitted_bytes,
            "skipped_dram_pages": len(skipped_dram_pages_set),
            "skipped_budget_pages": len(skipped_budget_pages_set),
        }
        if canceled_midway:
            self._telemetry.on_prefetch_outcome(canceled=1)
            status = "partial" if submitted_objs > 0 else "cancelled"
            code = "canceled_with_non_retractable" if submitted_objs > 0 else "canceled"
            stat_deltas["canceled_ops"] = 1
            if submitted_objs > 0:
                stat_deltas["partial_ops"] = 1
        elif expired_midway:
            self._telemetry.on_prefetch_outcome(expired=1)
            status = "partial" if submitted_objs > 0 else "expired"
            code = "deadline_exceeded"
            stat_deltas["expired_ops"] = 1
            if submitted_objs > 0:
                stat_deltas["partial_ops"] = 1
        elif submitted_objs == 0 and skipped_dram_pages_set and missing_objs == 0:
            status = "completed"
            code = "already_in_dram"
            stat_deltas["already_dram_ops"] = 1
        elif submitted_objs == 0 and missing_objs > 0:
            status = "missing"
            code = None
            stat_deltas["missing_ops"] = 1
        elif budget_exhausted or missing_objs > 0:
            status = "partial" if submitted_objs > 0 else "skipped"
            code = "byte_budget_cap" if budget_exhausted else "partial_missing"
            stat_deltas["partial_ops"] = 1
            if budget_exhausted:
                stat_deltas["budget_capped_ops"] = 1
        else:
            status = "submitted"
            code = None
            stat_deltas["submitted_ops"] = 1
        self._inc_stats(**stat_deltas)

        self._reply_fn(
            item.op_id,
            {
                "status": status,
                "code": code,
                "submitted": submitted_objs,
                "missing": missing_objs,
                "submitted_bytes": submitted_bytes,
                "skipped_dram_pages": len(skipped_dram_pages_set),
                "skipped_budget_pages": len(skipped_budget_pages_set),
                "non_retractable_bytes": non_retractable_bytes,
                "affected_pages": len(submitted_pages_set | skipped_dram_pages_set),
                "elapsed_ms": elapsed_ms,
            },
        )
