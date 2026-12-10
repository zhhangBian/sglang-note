# SPDX-License-Identifier: Apache-2.0
"""Owner-thread control of the GPU radix cache and its external linker."""

from __future__ import annotations

import hashlib
import logging
import threading
from array import array
from collections import OrderedDict, defaultdict
from concurrent.futures import Future
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING

import msgspec
from sglang.srt.managers.kv_control.contracts import (
    ContentSpan,
    ControlError,
    Demote,
    ExecutionUpdate,
    Location,
    ResolvedTarget,
    Status,
    TargetOutcome,
    TokenRange,
    Value,
    cache_compatibility,
    validated,
)
from sglang.srt.managers.kv_control.controller import ExecutionRequest
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import DecLockRefParams
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode


@dataclass(frozen=True)
class CopySelection:
    node: UnifiedTreeNode
    component: ComponentType
    start: int
    end: int


@dataclass
class _Hint:
    work: ExecutionRequest
    start: int
    future: Future[list[int] | None]


@dataclass
class _Demotion:
    work: ExecutionRequest
    anchor: int
    lock: DecLockRefParams
    end: int
    submission_failed: bool = False
    cancelled: bool = False


class ResidencyEntry(Value):
    branch_index: int
    descriptor: ContentSpan
    coverage_kind: str
    window_size: int | None
    lock_ref: int
    location: Location = Location(tier="gpu")


class ResidencySnapshot(Value):
    namespace: str
    engine_epoch: str
    cache_generation: int
    observed_at: float
    items: tuple[ResidencyEntry, ...]
    missing: tuple[TargetOutcome, ...]


@dataclass(frozen=True)
class _Row:
    selection: CopySelection
    branch: int
    prefix: tuple[int, ...]
    compatibility: object
    kind: str = "tokens"
    window: int | None = None


class UnifiedCacheExecutor:
    """One cache, namespace, epoch and owner thread with explicit capabilities.

    Cache reconstruction/reset invalidates this adapter. Construct a new adapter
    with the owner's new epoch after reset. Namespace changes also need a new
    cache configuration; a new control label cannot relabel existing KV.
    """

    def __init__(self, cache, *, engine_id: str, engine_epoch: str):
        self.cache = cache
        self.core = cache.tree_core
        self.control_state = getattr(self.core, "control_state", None)
        if self.control_state is None:
            raise ControlError("unsupported", "KV control is disabled")
        if threading.get_ident() != cache._kv_control_owner_thread:
            raise ControlError(
                "wrong_owner", "Bind cache control on the cache owner thread"
            )
        self.control_state.bind(engine_id, engine_epoch)
        self.config = self.control_state.config
        self.engine_id, self.engine_epoch = engine_id, engine_epoch
        windows = cache.window_slots()
        window_sizes = "+".join(
            str(cache.components[slot].sliding_window_size) for slot in windows
        )
        self.layout_id = "python:{}:p{}:w{}".format(
            "+".join(ct.name.lower() for ct in self.core.component_types),
            self.core.page_size,
            window_sizes or "0",
        )
        if cache.tp_world_size > 1:
            self.layout_id += f":tp{cache.tp_world_size}"
        self.generation = self.control_state.generation
        self._thread = threading.get_ident()
        self.cache_salt_transform = None
        self.protection = None
        self.max_pinned_gpu_ratio = 0.25
        self.max_hints = 4
        self.waiting_queue = ()
        self.max_prefetch_backlog_ratio: float | None = 1.0
        self.max_prefetch_lookahead_ratio: float | None = 0.0625
        self.prefetch_lookahead_requests: int = 1
        self._lookahead_hinted: OrderedDict[str, None] = OrderedDict()
        self._lookahead_inflight: list[Future] = []
        self.prepare_shards = lambda prepare: prepare()
        self.shard_values = lambda value: [value]
        self.all_shards_ready = bool
        self._jobs: dict[str, _Hint | _Demotion] = {}

    def _reason(self):
        if self.control_state.generation != self.generation:
            return "Cache generation changed; construct a new epoch-bound executor"
        return self.cache._kv_control_unsupported_reason

    def _check(self, target):
        if threading.get_ident() != self._thread:
            raise ControlError(
                "wrong_owner", "Cache control must run on its owning thread"
            )
        if (
            target.engine_epoch != self.engine_epoch
            or self.control_state.generation != self.generation
        ):
            raise ControlError("stale_epoch", "Cache control generation changed")
        if target.namespace != self.config.namespace:
            raise ControlError("incompatible_namespace", "Cache namespace differs")
        if reason := self._reason():
            raise ControlError("unsupported", reason)

    def capabilities(self):
        reason = self._reason()
        linker = (
            self.cache.linker.cache_linker if self.cache.linker and not reason else None
        )
        return {
            "namespace": self.config.namespace,
            "pin_protections": (
                ({"tier": "gpu", "condition": "eviction_exclusion"},)
                if not reason and self.protection is not None
                else ()
            ),
            "engine_epoch": self.engine_epoch,
            "cache_generation": self.generation,
            "tree_core": "python",
            "layout_id": self.layout_id,
            "components": tuple(ct.name.lower() for ct in self.core.component_types),
            "directions": {
                "prefetch": (("storage_ssd", "storage_dram"),)
                if linker and linker.supports_storage_memory_prefetch()
                else (),
                "demote": (("gpu", "storage"),) if linker else (),
                "storage_backend": linker.storage_backend if linker else None,
                "page_alignment": self.core.page_size,
            },
            "reason": reason,
        }

    def _compatibility(self, content):
        compatibility = cache_compatibility(content)
        if compatibility.extra_key is not None or compatibility.is_multimodal:
            raise ControlError(
                "unsupported", "LoRA/extra-key and multimodal targets are unsupported"
            )
        if compatibility.layout_id not in (None, self.layout_id):
            raise ControlError("unsupported", "Unsupported cache layout")
        return msgspec.structs.replace(
            compatibility,
            layout_id=self.layout_id,
            cache_salt=self.cache_salt_transform(compatibility.cache_salt)
            if self.cache_salt_transform is not None
            else compatibility.cache_salt,
        )

    def _walk(self, tokens, compatibility):
        key = RadixKey(
            array("q", tokens),
            extra_key=compatibility.extra_key,
            cache_salt=compatibility.cache_salt,
        )
        node, offset, path = self.core.root_node, 0, []
        while offset + self.core.page_size <= len(key):
            child = node.children.get(key.child_key_at(offset, self.core.page_size))
            if child is None:
                break
            if child.key.is_bigram:
                raise ControlError("unsupported", "Bigram radix content is unsupported")
            matched = child.key.match_at(key, offset, self.core.page_size)
            if not matched:
                break
            path.append((child, offset, offset + len(child.key), offset + matched))
            if len(path) > self.config.max_query_nodes:
                raise ControlError("capacity", "Radix traversal exceeds query budget")
            offset += matched
            if matched != len(child.key):
                break
            node = child
        return path

    def _content_id(self, prefix, component, compatibility):
        body = (self.config.namespace, compatibility, component.name, prefix)
        return hashlib.sha256(msgspec.json.encode(body)).hexdigest()

    @staticmethod
    def _gap(branch, component, start, end, *, point=False, code="missing_copy"):
        return TargetOutcome(
            branch_index=branch,
            coverage=TokenRange(
                component=component.name.lower(), start_token=start, end_token=end
            ),
            coverage_kind="checkpoint" if point else "tokens",
            status=Status.MISSING if code == "missing_copy" else Status.UNSUPPORTED,
            location=Location(tier="gpu"),
            code=code,
        )

    def _select(
        self,
        prefix,
        compatibility,
        branch,
        start,
        end,
        components,
    ):
        rows, missing = [], []
        path = self._walk(prefix[:end], compatibility)
        for component in components:
            if component == ComponentType.MAMBA:
                candidate = next(
                    ((node, lo, hi) for node, lo, hi, _ in path if hi == end), None
                )
                if (
                    candidate
                    and candidate[0].component_data[component].value is not None
                ):
                    node, lo, hi = candidate
                    if (
                        node.load_back_pending_id is not None
                        or node.write_through_pending_id is not None
                    ):
                        raise ControlError(
                            "unsupported",
                            "In-flight checkpoints need transfer integration",
                        )
                    if len(node.component_data[component].value) != 1:
                        raise ControlError(
                            "unsupported", "Unsupported checkpoint slot layout"
                        )
                    rows.append(
                        _Row(
                            CopySelection(node, component, end, end),
                            branch,
                            prefix,
                            compatibility,
                            "checkpoint",
                        )
                    )
                else:
                    missing.append(self._gap(branch, component, end, end, point=True))
                continue
            size = (
                self.cache.components[component].sliding_window_size
                if component in self.cache.window_slots()
                else None
            )
            if size is not None:
                size = (
                    (size + self.core.page_size - 1)
                    // self.core.page_size
                    * self.core.page_size
                )
            selected_start = max(start, end - size) if size is not None else start
            cursor = selected_start
            for node, lo, hi, matched in path:
                left, right = max(selected_start, lo), min(end, matched)
                if left >= right:
                    continue
                if (
                    node.load_back_pending_id is not None
                    or node.write_through_pending_id is not None
                ):
                    raise ControlError(
                        "unsupported",
                        "In-flight cache copies need transfer integration",
                    )
                cd = node.component_data[component]
                value = cd.value
                if value is not None:
                    if len(value) != len(node.key):
                        raise ControlError(
                            "unsupported",
                            "Component has an unsupported physical span layout",
                        )
                    if cursor < left:
                        missing.append(self._gap(branch, component, cursor, left))
                    rows.append(
                        _Row(
                            CopySelection(node, component, left, right),
                            branch,
                            prefix,
                            compatibility,
                            "window" if size is not None else "tokens",
                            size,
                        )
                    )
                    cursor = right
            if cursor < end:
                missing.append(self._gap(branch, component, cursor, end))
        return rows, missing

    def _resolve(self, target, limit):
        self._check(target)
        if type(limit) is not int or not 1 <= limit <= self.config.max_result_targets:
            raise ControlError("capacity", "Invalid cache result budget")
        start, end = target.requested.start_token, target.requested.end_token
        page = self.core.page_size
        left, right = (start + page - 1) // page * page, end // page * page
        rows, missing = [], []
        if (left, right) != (start, end):
            if not target.allow_clip:
                raise ControlError("unsupported", "Target range is not page-aligned")
            if start < min(left, end):
                missing.append(
                    self._gap(
                        0, ComponentType.FULL, start, min(left, end), code="unaligned"
                    )
                )
            if max(right, left) < end:
                missing.append(
                    self._gap(
                        0, ComponentType.FULL, max(right, left), end, code="unaligned"
                    )
                )
        if left < right:
            rows, gaps = self._select(
                target.content.token_ids,
                self._compatibility(target.content),
                0,
                left,
                right,
                self.core.component_types,
            )
            missing.extend(gaps)
        if len(rows) + len(missing) > limit:
            raise ControlError("capacity", "Cache result scope exceeds budget")
        return rows, missing

    def _descriptor(self, row):
        selected = row.selection
        return ContentSpan(
            content_id=self._content_id(
                row.prefix[: selected.end], selected.component, row.compatibility
            ),
            component=selected.component.name.lower(),
            start_token=selected.start,
            end_token=selected.end,
            coverage_kind=row.kind,
            window_size=row.window,
        )

    @property
    def protected_tokens(self):
        return self.core.components_by_type[BASE_COMPONENT_TYPE].pinned_tokens

    def _prefix_key(self, target, *, clip=False):
        self._check(target)
        end = target.requested.end_token
        if target.requested.start_token:
            raise ControlError(
                "unsupported", "Control actions require a complete prefix"
            )
        if end % self.core.page_size and not clip:
            raise ControlError("unaligned", "Target prefix is not page aligned")
        compat = self._compatibility(target.content)
        return RadixKey(
            array("q", target.content.token_ids[:end]), cache_salt=compat.cache_salt
        )

    def _gpu_kv_capacity_tokens(self) -> int:
        allocator = self.cache.token_to_kv_pool_allocator
        return getattr(allocator, "size_full", allocator.size)

    def pin(self, *, ref, payload, scope):
        if self.protection is None:
            raise ControlError("unsupported", "PIN protection is unavailable")
        self.protection.progress()

        def prepare():
            key = self._prefix_key(scope)
            matched, leaf, physical_end = self.core.match_full_device_prefix(key)
            if matched != len(key):
                raise ControlError("missing", "PIN prefix is not resident on the GPU")
            additional = 0
            node = self.core.node_by_id(leaf)
            trim = physical_end - matched
            while node is not self.core.root_node:
                cd = node.component_data[BASE_COMPONENT_TYPE]
                if not cd.pin_ref:
                    additional += len(cd.value) - (trim if node.id == leaf else 0)
                node = node.parent
            capacity = self._gpu_kv_capacity_tokens()
            if self.protected_tokens + additional > int(
                capacity * self.max_pinned_gpu_ratio
            ):
                raise ControlError("capacity", "GPU PIN budget exceeded")
            return (
                leaf,
                trim,
                TargetOutcome(
                    coverage=TokenRange(
                        start_token=0, end_token=matched, component="full"
                    ),
                    status=Status.COMPLETED,
                    location=Location(tier="gpu", engine_id=self.engine_id),
                    completed_steps=("protection_active",),
                ),
            )

        def prepare_anchor():
            leaf, trim, outcome = self.prepare_shards(prepare)
            if trim:
                node = self.core.node_by_id(leaf)
                prefix, action = self.core._split_node(
                    node.key, node, len(node.key) - trim
                )
                if action is not None:
                    self.cache._apply_cache_action(action)
                leaf = prefix.id
            return leaf, outcome

        return self.protection.apply(
            ref, payload, prepare_anchor, self.cache.session_refs.pin
        )

    def _outcome(self, work, start, end, status, *, steps=(), code=""):
        return TargetOutcome(
            coverage=TokenRange(start_token=start, end_token=end, component="full"),
            location=validated(work.payload.destination, Location),
            completed_steps=steps,
            status=status,
            code=code,
        )

    @staticmethod
    def _running():
        return ExecutionUpdate(status=Status.RUNNING, quiescent=False)

    def _prefetch_backpressured(self) -> bool:
        if self.max_prefetch_backlog_ratio is None or not self.waiting_queue:
            return False
        capacity = self._gpu_kv_capacity_tokens()
        if capacity <= 0:
            return False
        limit = capacity * self.max_prefetch_backlog_ratio
        backlog = 0
        for req in self.waiting_queue:
            token_ids = getattr(req, "origin_input_ids", None)
            if token_ids is not None:
                backlog += len(token_ids)
                if backlog > limit:
                    return True
        return False

    def _active_hints(self) -> int:
        return sum(isinstance(job, _Hint) for job in self._jobs.values())

    def _max_lookahead_pages(self) -> int | None:
        if self.max_prefetch_lookahead_ratio is None:
            return None
        capacity = self._gpu_kv_capacity_tokens()
        if capacity <= 0:
            return None
        return max(
            1, int(capacity * self.max_prefetch_lookahead_ratio) // self.core.page_size
        )

    def maybe_prefetch_queue_head(self) -> None:
        if self.prefetch_lookahead_requests <= 0 or not self.waiting_queue:
            return
        linker = self.cache.linker
        if linker is None or not linker.supports_storage_memory_prefetch():
            return
        self._lookahead_inflight = [
            future for future in self._lookahead_inflight if not future.done()
        ]
        active_rpc = self._active_hints()
        max_pages = self._max_lookahead_pages()
        for req in islice(self.waiting_queue, self.prefetch_lookahead_requests):
            if active_rpc + len(self._lookahead_inflight) >= self.max_hints:
                break
            rid = getattr(req, "rid", None)
            if not rid or rid in self._lookahead_hinted:
                continue
            try:
                future = linker.prefetch_hit_to_storage_memory(rid, max_pages=max_pages)
            except Exception:
                logger.debug("Queue head storage hint failed", exc_info=True)
                continue
            if future is None:
                continue
            self._lookahead_hinted[rid] = None
            if len(self._lookahead_hinted) > 512:
                self._lookahead_hinted.popitem(last=False)
            if not future.done():
                self._lookahead_inflight.append(future)

    def start(self, work: ExecutionRequest) -> ExecutionUpdate:
        try:
            key = self.prepare_shards(
                lambda: self._prefix_key(
                    work.target,
                    clip=work.target.allow_clip and work.payload.allow_partial,
                )
            )
        except ControlError as error:
            return ExecutionUpdate(
                status=(
                    Status.UNSUPPORTED
                    if error.code in ("unsupported", "unaligned")
                    else Status.REJECTED
                ),
                quiescent=True,
                code=error.code,
                reason=str(error),
            )
        linker = self.cache.linker
        if linker is None:
            return ExecutionUpdate(status=Status.UNSUPPORTED, quiescent=True)
        if not isinstance(work.payload, Demote):
            if not self.all_shards_ready(not self._prefetch_backpressured()):
                return ExecutionUpdate(
                    status=Status.DEFERRED, quiescent=True, code="queue_pressure"
                )
            if self._active_hints() >= self.max_hints:
                return ExecutionUpdate(
                    status=Status.DEFERRED, quiescent=True, code="capacity"
                )
            try:
                start, future = linker.prefetch_to_storage_memory(key)
            except Exception as exc:
                start, future = 0, Future()
                future.set_exception(exc)
            if self.all_shards_ready(future is None):
                return ExecutionUpdate(
                    status=Status.MISSING,
                    quiescent=True,
                    code="no_uncached_storage_suffix",
                )
            if future is None:
                # Keep every rank in the same completion collective.
                future = Future()
                future.set_result([])
            self._jobs[work.ref.operation_id] = _Hint(work, start, future)
            return self._running()

        matched, anchor, _ = self.core.match_full_device_prefix(key)
        if not self.all_shards_ready(
            bool(matched) and (matched == len(key) or work.payload.allow_partial)
        ):
            return ExecutionUpdate(
                status=Status.MISSING, quiescent=True, code="gpu_prefix_missing"
            )
        rows = self._demote_rows(anchor, matched)
        if not self.all_shards_ready(
            len(rows) + (matched < work.target.requested.end_token)
            <= work.max_result_targets
        ):
            return ExecutionUpdate(
                status=Status.DEFERRED, quiescent=True, code="capacity"
            )
        missing = [
            node.id
            for node, _, _ in reversed(rows)
            if not node.external_cache_stored and node.write_through_pending_id is None
        ]
        # Native linkers commit ACKs in queue order across TP ranks.
        plan = tuple(
            (
                start,
                end,
                node.external_cache_stored,
                node.write_through_pending_id is not None,
            )
            for node, start, end in rows
        )
        if any(peer != plan for peer in self.shard_values(plan)):
            return ExecutionUpdate(
                status=Status.DEFERRED, quiescent=True, code="shard_prefix_mismatch"
            )
        if not missing and not any(row[-1] for row in plan):
            return self._reclaim(work, rows)
        lock = self.cache.inc_lock_ref(anchor).to_dec_params()
        job = _Demotion(work, anchor, lock, matched)
        self._jobs[work.ref.operation_id] = job
        try:
            linker.offload_nodes(missing)
        except Exception:
            # Writes already accepted by the linker retain their native holds.
            job.submission_failed = True
        return self._running()

    def _demote_rows(self, anchor, end):
        node = self.core.node_by_id(anchor)
        path = []
        while node is not self.core.root_node:
            path.append(node)
            node = node.parent
        offset = 0
        rows = []
        for node in reversed(path):
            stop = offset + len(node.key)
            rows.append((node, offset, min(stop, end)))
            offset = stop
        return list(reversed(rows))

    def _reclaim(self, work, rows):
        immediate = work.payload.reclaim_mode == "immediate"
        if self.protection is not None:
            self.protection.progress()
            if not immediate:
                self.protection.release_caller(
                    work.ref.context.caller_id,
                    {
                        node.id
                        for node, start, end in rows
                        if end - start == len(node.key)
                    },
                )
        codes = []
        reclaimable = set()
        for node, start, end in rows:
            if any(cd.lock_ref for cd in node.component_data):
                code = "active_lock"
            elif node.component_data[BASE_COMPONENT_TYPE].pin_ref:
                code = "pinned"
            elif end - start < len(node.key) or (
                immediate
                and any(
                    not child.evicted and child.id not in reclaimable
                    for child in node.children.values()
                )
            ):
                code = "structural_dependency"
            else:
                code = ""
                reclaimable.add(node.id)
            codes.append(code)

        verdicts = self.shard_values(codes)
        outcomes, steps_seen = [], {}
        tracker = defaultdict(int)
        for i, (node, start, end) in enumerate(rows):
            code = next((codes[i] for codes in verdicts if codes[i]), "")
            steps = ("destination_ready",)
            if not code:
                if immediate:
                    if not self.core._is_device_leaf(node):
                        code = "structural_dependency"
                    else:
                        self.cache._evict_device_leaf(node.id, tracker)
                        steps += ("source_reclaimed",)
                else:
                    node.demoted_at = node.last_access_time
                    steps += ("source_demoted",)
            outcomes.append(
                self._outcome(
                    work,
                    start,
                    end,
                    Status.PARTIAL if code else Status.COMPLETED,
                    steps=steps,
                    code=code,
                )
            )
            steps_seen.update(dict.fromkeys(steps))
        covered_end = rows[0][2]
        requested_end = work.target.requested.end_token
        if covered_end < requested_end:
            outcomes.append(
                self._outcome(
                    work,
                    covered_end,
                    requested_end,
                    Status.MISSING,
                    code="gpu_prefix_missing",
                )
            )
        complete = all(outcome.status == Status.COMPLETED for outcome in outcomes)
        return ExecutionUpdate(
            status=Status.COMPLETED if complete else Status.PARTIAL,
            quiescent=True,
            target_outcomes=tuple(outcomes),
            completed_steps=tuple(steps_seen),
        )

    def begin_poll(self, *, limit):
        if any(isinstance(job, _Demotion) for job in self._jobs.values()):
            if self.cache.linker.pending_offloads:
                self.cache._commit_linker_offloads()

    def poll(self, ref):
        job = self._jobs.get(ref.operation_id)
        if job is None:
            return ExecutionUpdate(status=Status.CANCELLED, quiescent=True)
        if isinstance(job, _Hint):
            if not self.all_shards_ready(job.future.done()):
                return None
            del self._jobs[ref.operation_id]
            try:
                boundaries = self.prepare_shards(
                    lambda: [] if job.future.cancelled() else job.future.result() or []
                )
            except Exception:
                return ExecutionUpdate(
                    status=Status.FAILED, quiescent=True, code="storage_hint_failed"
                )
            shards = self.shard_values((job.start, boundaries))
            if any(start != job.start for start, _ in shards):
                return ExecutionUpdate(
                    status=Status.DEFERRED, quiescent=True, code="shard_prefix_mismatch"
                )
            common = set(boundaries).intersection(*(pages for _, pages in shards))
            end = min(
                job.start + max(common, default=0) * self.core.page_size,
                job.work.target.requested.end_token,
            )
            if end <= job.start:
                return ExecutionUpdate(
                    status=Status.MISSING, quiescent=True, code="storage_prefix_missing"
                )
            complete = job.start == 0 and end == job.work.target.requested.end_token
            steps = ("storage_hint_submitted",)
            return ExecutionUpdate(
                status=Status.COMPLETED if complete else Status.PARTIAL,
                quiescent=True,
                target_outcomes=(
                    self._outcome(
                        job.work, job.start, end, Status.COMPLETED, steps=steps
                    ),
                ),
                completed_steps=steps,
            )

        end = job.work.target.requested.end_token
        rows = self._demote_rows(job.anchor, job.end)
        if not self.all_shards_ready(
            not any(node.write_through_pending_id is not None for node, _, _ in rows)
        ):
            return None
        del self._jobs[ref.operation_id]
        self.cache.dec_lock_ref(job.anchor, job.lock)
        if job.cancelled:
            return ExecutionUpdate(status=Status.CANCELLED, quiescent=True)
        if not self.all_shards_ready(
            not job.submission_failed
            and all(node.external_cache_stored for node, _, _ in rows)
        ):
            return ExecutionUpdate(
                status=Status.FAILED, quiescent=True, code="offload_failed"
            )
        if not self.all_shards_ready(
            len(rows) + (rows[0][2] < end) <= job.work.max_result_targets
        ):
            return ExecutionUpdate(
                status=Status.DEFERRED, quiescent=True, code="capacity"
            )
        return self._reclaim(job.work, rows)

    def cancel(self, ref):
        job = self._jobs.get(ref.operation_id)
        # Hint jobs can share a worker future; let it drain for other callers.
        if isinstance(job, _Demotion):
            job.cancelled = True
        return self.poll(ref)

    def residency(
        self,
        target: ResolvedTarget,
        *,
        limit: int = 256,
        location: Location | None = None,
    ) -> ResidencySnapshot:
        location = validated(location or Location(tier="gpu"), Location)
        if (
            location.engine_id not in (None, self.engine_id)
            or location.backend is not None
            or location.backend_namespace is not None
            or location.tier != "gpu"
        ):
            raise ControlError(
                "unsupported", "Residency inspection supports the local GPU tier"
            )
        location = msgspec.structs.replace(location, engine_id=self.engine_id)
        rows, missing = self._resolve(target, limit)
        return ResidencySnapshot(
            namespace=self.config.namespace,
            engine_epoch=self.engine_epoch,
            cache_generation=self.generation,
            observed_at=self.control_state.clock(),
            items=tuple(
                ResidencyEntry(
                    branch_index=row.branch,
                    descriptor=self._descriptor(row),
                    coverage_kind=row.kind,
                    window_size=row.window,
                    lock_ref=row.selection.node.component_data[
                        row.selection.component
                    ].lock_ref,
                    location=location,
                )
                for row in rows
            ),
            missing=tuple(
                msgspec.structs.replace(gap, location=location) for gap in missing
            ),
        )
