from __future__ import annotations

import hashlib
import json
import math
import logging
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from copy import deepcopy
from queue import Empty, Queue

import numpy as np
import torch

from sglang.kernels.ops.memory.scatter_ranges import scatter_ranges
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.storage.mooncake_store.linker_hint_receiver import (
    LinkerHintReceiver,
    LocalPolicyBroadcaster,
    LocalPolicySubscriber,
)
from sglang.srt.mem_cache.storage.mooncake_store.token_orchestrator_policy import (
    DEFAULT_EST_OBJECT_BYTES,
    DEFAULT_MAX_TTL_MS,
    BoundedPolicyTable,
    LinkerTelemetryCollector,
    MasterMetricsScraper,
    sample_inprocess_sglang_gauges,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    LookupCoverage,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
)
from sglang.srt.utils import freeze_gc, get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()

DEFAULT_LOAD_LAYER_GROUP = 8
DEFAULT_LOAD_THREADS = 4
MAX_RANGES_PER_READ = 4096


def _storage_suffix(
    *, rank_replicated: bool, tp_rank: int, attn_cp_rank: int | None, pp_rank: int
) -> str:
    parts = []
    if not rank_replicated:
        parts.append(f"tp{tp_rank}")
    if attn_cp_rank is not None:
        parts.append(f"cp{attn_cp_rank}")
    parts.append(f"pp{pp_rank}")
    return "_".join(parts)


_LEASE_RENEW_ATTEMPTS = 4


def _shared_pool_suffix(
    *,
    tp_shared: bool,
    tp_rank: int,
    attn_cp_rank: int | None,
    pp_rank: int,
    dcp_sharded: bool,
    dcp_size: int,
    dcp_rank: int,
) -> str:
    """Key suffix for a pool whose pages are byte-identical across attention TP.
    The versioned shared term keeps it from aliasing an older per-rank object."""
    parts = ["tpshared_v1" if tp_shared else f"tp{tp_rank}"]
    if dcp_sharded:
        parts.append(f"dcp{dcp_size}r{dcp_rank}")
    if attn_cp_rank is not None:
        parts.append(f"cp{attn_cp_rank}")
    parts.append(f"pp{pp_rank}")
    return "_".join(parts)


def _storage_sharing(
    pools,
    *,
    rank_replicated: bool,
    tp_rank: int,
    tp_size: int,
    attn_cp_rank: int | None,
    pp_rank: int,
    offload_owner: bool,
    dcp_size: int,
    dcp_rank: int,
):
    """Per-pool key suffixes and the pools this rank offloads. A pool replicated
    across attention TP is written by TP rank 0 (or the first DCP block) only."""
    dcp_sharded = {name for name, pool in pools.items() if pool.dcp_sharded}
    tp_shared = {
        name
        for name, pool in pools.items()
        if not rank_replicated and tp_size > 1 and pool.tp_replicated
    }
    suffixes = {
        name: _shared_pool_suffix(
            tp_shared=name in tp_shared,
            tp_rank=tp_rank,
            attn_cp_rank=attn_cp_rank,
            pp_rank=pp_rank,
            dcp_sharded=name in dcp_sharded,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        for name in tp_shared | dcp_sharded
    }
    offload_pools = {
        name
        for name in pools
        if offload_owner
        and (
            name not in tp_shared or tp_rank < (dcp_size if name in dcp_sharded else 1)
        )
    }
    return suffixes, offload_pools, tp_shared


def _should_tcp_sync_load(
    *,
    protocol: str,
    load_mode: str,
    tp_size: int,
    tp_group,
    dist_initialized: bool,
    override: bool | None = None,
) -> bool:
    """Return whether layer-wise loads must complete across TP ranks before
    ``forward()`` begins.

    Mooncake's ``TcpTransport`` invokes synchronous ``cudaMemcpy()`` inside its
    ``asio`` I/O pool threads. Under ``TP > 1``, overlapping layer-wise loads
    with ``forward()`` can deadlock when a faster rank enters an NCCL collective
    while its ``asio`` I/O threads block in ``cudaMemcpy()`` and starve a slower
    peer waiting inside ``LayerWiseLoadCounter.wait_until()``.
    """
    if override is not None:
        return bool(override)
    return (
        protocol.lower() == "tcp"
        and load_mode == "layer_wise"
        and tp_size > 1
        and tp_group is not None
        and dist_initialized
    )


def _restorable_prefixes(transfer: PoolTransfer, page_exists: list[bool]) -> list[int]:
    num_pages = len(page_exists)
    if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
        boundary = page_exists.index(False) if False in page_exists else num_pages
        return list(range(1, boundary + 1))
    if transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
        window = max(1, len(transfer.keys))
        return [
            prefix
            for prefix in range(1, num_pages + 1)
            if all(page_exists[max(0, prefix - window) : prefix])
        ]
    raise ValueError(f"Unsupported pool hit policy under PP: {transfer.hit_policy}")


class MooncakeDirectLinker(UnifiedCacheLinker):
    supports_batched_lookup = True

    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        components,
        extra_config=None,
        storage=None,
        forward_stream=None,
    ):
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers

        tp_rank = 0
        tp_size = get_parallel().tp_size
        tp_group = params.attn_tp_cache_group or params.tp_cache_group
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(group=tp_group)
            tp_size = torch.distributed.get_world_size(group=tp_group)
        rank_replicated = self.pool_group.rank_replicated
        self.offload_owner = not rank_replicated or tp_rank == 0
        extra_config = deepcopy(extra_config or {})
        self.load_layer_group = max(
            1,
            int(extra_config.get("linker_load_layer_group", DEFAULT_LOAD_LAYER_GROUP)),
        )
        self.load_threads = max(
            1, int(extra_config.get("linker_load_threads", DEFAULT_LOAD_THREADS))
        )
        self.load_mode = extra_config.pop("load_mode", "layer_wise")
        self.prefetch_async_lookup = extra_config.pop("prefetch_async_lookup", False)
        tcp_sync_override = extra_config.pop("linker_tcp_sync_load", None)
        # TODO: unlike `HiCacheController._generate_storage_config`, this sets no
        # `dp_rank`. Aligning the storage-config producers changes persisted
        # storage keys, so it waits for a storage-key format change.
        storage_config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
            attn_cp_rank=params.attn_cp_rank,
            attn_cp_size=params.attn_cp_size,
            is_mla_model=rank_replicated,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=get_model().model_path,
            extra_config=extra_config,
        )
        if storage is None:
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            self.storage = MooncakeStore(storage_config, mem_pool=None)
        else:
            self.storage = storage
        self._tp_size = tp_size
        storage_protocol = str(
            getattr(getattr(self.storage, "config", None), "protocol", "") or ""
        ).lower()
        self._tcp_sync_load = _should_tcp_sync_load(
            protocol=storage_protocol,
            load_mode=self.load_mode,
            tp_size=tp_size,
            tp_group=tp_group,
            dist_initialized=(
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ),
            override=tcp_sync_override,
        )
        self.device = device_module.current_device()
        # Whole-object reads into this device buffer, then one scatter launch:
        # NVLink range reads cost a fixed few us each, which dominates for
        # peer-HBM segments that otherwise deliver hundreds of GB/s.
        staging_mb = int(extra_config.get("linker_load_staging_mb", 0))
        self.staging = None
        if staging_mb > 0:
            if self.storage.config.protocol != "nvlink":
                raise ValueError(
                    "linker_load_staging_mb requires protocol 'nvlink', "
                    f"got {self.storage.config.protocol!r}."
                )
            self.staging = torch.empty(
                staging_mb << 20, dtype=torch.uint8, device=self.device
            )
            self.load_stream = device_module.Stream(device=self.device)
        self.storage.mem_pool_host = self.pool_group
        self.storage.registered_pools = self.pools
        # A page-interleaved page has one owner rank, and a load may place it
        # on another CP rank than the one that offloaded it.
        kv_sharded = any(pool.placement is not None for pool in self.pools.values())
        key_cp_rank = None if kv_sharded else params.attn_cp_rank
        storage_suffix = _storage_suffix(
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            attn_cp_rank=key_cp_rank,
            pp_rank=params.pp_rank,
        )
        self.storage.mla_suffix = storage_suffix
        self.storage.mha_suffix = storage_suffix
        self.storage.pool_suffixes, self.offload_pools, tp_shared = _storage_sharing(
            self.pools,
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            tp_size=tp_size,
            attn_cp_rank=key_cp_rank,
            pp_rank=params.pp_rank,
            offload_owner=self.offload_owner,
            dcp_size=get_parallel().attn_dcp_size,
            dcp_rank=get_parallel().attn_dcp_rank,
        )
        logger.info(
            "Mooncake direct linker storage topology: "
            "rank_replicated=%s, tp_rank=%d/%d, offload_owner=%s, suffix=%s, "
            "tp_shared=%s, offload_pools=%s, tcp_sync_load=%s",
            rank_replicated,
            tp_rank,
            tp_size,
            self.offload_owner,
            storage_suffix,
            sorted(tp_shared),
            sorted(self.offload_pools),
            self._tcp_sync_load,
        )
        self.pp_rank = params.pp_rank
        local_suffixes = {
            name: self.storage.pool_suffixes.get(name, storage_suffix)
            for name in self.pools
        }
        # PP0 probes every stage's keys, so it records each stage's suffixes.
        self.pp_stage_suffixes = self._gather_pp_stage_suffixes(params, local_suffixes)
        if self.pp_stage_suffixes is not None:
            self.uniform_attn_keys = self._attn_group_keys_are_uniform(
                params, local_suffixes
            )
            logger.info(
                "Mooncake direct linker attention-group keys uniform=%s",
                self.uniform_attn_keys,
            )

        self.hint_receiver = None
        self._policy_subscriber = None
        hint_cfg = None
        if hints := extra_config.get("session_hints"):
            if (
                params.attn_cp_size > 1
                or get_parallel().attn_dcp_size > 1
                or kv_sharded
            ):
                raise ValueError("session_hints requires unsharded CP and DCP")
            with open(hints) as config_file:
                hint_cfg = json.load(config_file)
            if not hint_cfg.get("workers"):
                host = getattr(server_args, "host", "127.0.0.1") or "127.0.0.1"
                if host in ("0.0.0.0", "::"):
                    host = "127.0.0.1"
                port = getattr(server_args, "port", 30000)
                hint_cfg["workers"] = [f"http://{host}:{port}"]
            if not hint_cfg.get("namespace"):
                hint_cfg["namespace"] = (
                    getattr(server_args, "served_model_name", None)
                    or get_model().model_path
                    or "default"
                )
        max_ttl_ms = int(
            (hint_cfg or {}).get(
                "max_ttl_ms",
                extra_config.get("max_ttl_ms", DEFAULT_MAX_TTL_MS),
            )
        )
        self.policy_table = BoundedPolicyTable(max_ttl_ms=max_ttl_ms)
        self._est_page_bytes = self._estimate_page_bytes()
        self.register_buffers()
        self.mla_broadcaster = None
        self.tp_group = tp_group
        self.broadcast_loads = {}
        if (
            self.load_mode == "layer_wise"
            and server_args.enable_linker_mla_dedup
            and rank_replicated
            and tp_size > 1
        ):
            self.mla_broadcaster = LinkerMLADedupBroadcaster.build(
                self.pool_group,
                params.tp_cache_group,
                params.attn_tp_cache_group,
                kv_sharded=kv_sharded,
            )
            logger.info(
                "MLA linker rank-0 loading enabled: tp_rank=%d/%d", tp_rank, tp_size
            )
        self.layer_done_counter = LayerWiseLoadCounter(
            self.num_layers,
            self._broadcast_loaded_layers if self.mla_broadcaster else None,
        )
        master_scraper = None
        engine_sampler = None
        if hint_cfg is not None and tp_rank == 0 and params.pp_rank == 0:
            explicit_metrics_url = hint_cfg.get("master_metrics_url")
            if explicit_metrics_url:
                master_scraper = MasterMetricsScraper(str(explicit_metrics_url))
            else:
                master_addr = getattr(self.storage.config, "master_server_address", "")
                metrics_port = getattr(self.storage.config, "master_metrics_port", 0)
                if master_addr and metrics_port:
                    master_ip = master_addr.split(":")[0]
                    master_scraper = MasterMetricsScraper(
                        f"http://{master_ip}:{metrics_port}/metrics"
                    )
            engine_sampler = sample_inprocess_sglang_gauges
        dram_capacity = int(getattr(self.storage.config, "global_segment_size", 0) or 0)
        raw_kv_size = getattr(params.token_to_kv_pool_allocator, "size", None)
        if not isinstance(raw_kv_size, int) or raw_kv_size <= 0:
            raw_kv_size = getattr(kvcache, "size", 0)
        gpu_kv_total_tokens = (
            raw_kv_size if isinstance(raw_kv_size, int) and raw_kv_size > 0 else 0
        )
        self.telemetry = LinkerTelemetryCollector(
            master_scraper=master_scraper,
            engine_gauge_sampler=engine_sampler,
            layer_done_counter=self.layer_done_counter,
            dram_capacity_bytes=dram_capacity,
            default_gpu_kv_total_tokens=gpu_kv_total_tokens,
        )
        if hint_cfg is not None:
            if "est_object_bytes" not in hint_cfg and self._est_page_bytes > 0:
                hint_cfg["est_object_bytes"] = self._est_page_bytes
            broadcaster = None
            pub_endpoint: list[str | None] = [None]
            if tp_rank == 0 and params.pp_rank == 0:
                if (
                    tp_size > 1
                    and torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                ):
                    broadcaster = LocalPolicyBroadcaster(str(hint_cfg["secret"]))
                    pub_endpoint[0] = broadcaster.endpoint
                self.hint_receiver = LinkerHintReceiver(
                    storage=self.storage,
                    config=hint_cfg,
                    layout=self._hint_layout(params, tp_size),
                    tenant_id=self.storage.config.tenant_id,
                    policy_table=self.policy_table,
                    telemetry=self.telemetry,
                    policy_broadcaster=broadcaster,
                )
            if (
                params.pp_rank == 0
                and tp_size > 1
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                src_rank = (
                    torch.distributed.get_process_group_ranks(tp_group)[0]
                    if tp_group is not None
                    else 0
                )
                torch.distributed.broadcast_object_list(
                    pub_endpoint, src=src_rank, group=tp_group
                )
                if tp_rank > 0 and pub_endpoint[0]:
                    self._policy_subscriber = LocalPolicySubscriber(
                        pub_endpoint[0],
                        str(hint_cfg["secret"]),
                        self.policy_table,
                    )
        self.pending_loads: dict[str, list[PoolTransfer]] = {}
        self.gc_frozen = False
        self.lookup_queue: Queue[
            tuple[Future[list[int]], str, list[PoolTransfer]] | None
        ] = Queue()
        self.load_queue: Queue[
            tuple[int, dict[str, list[PoolTransfer]], object]
            | tuple[Future[bool], list[PoolTransfer], object, int]
            | None
        ] = Queue()
        self.offload_queue: Queue[
            tuple[list[PoolTransfer], int, list[object], str | None] | None
        ] = Queue()
        self.offload_results: Queue[bool] = Queue()
        self.stats = {"lookup": 0, "load": 0, "offload": 0}
        self.total_prefetch_tokens = 0
        self.total_prefetch_busy_us = 0
        self.total_prefetch_reqs = 0
        self.load_io_executor = ThreadPoolExecutor(
            self.load_threads, thread_name_prefix=f"mooncake-load-io-tp{tp_rank}"
        )
        self.lookup_thread: threading.Thread | None = None
        if self.load_mode == "prefetch" and self.prefetch_async_lookup:
            self.lookup_thread = threading.Thread(
                target=self.lookup_thread_func,
                daemon=True,
                name=f"mooncake-lookup-tp{tp_rank}",
            )
            self.lookup_thread.start()
        self.load_thread = threading.Thread(
            target=self.load_thread_func,
            daemon=True,
            name=f"mooncake-load-tp{tp_rank}",
        )
        self.load_thread.start()
        self.offload_thread = threading.Thread(
            target=self.offload_thread_func,
            daemon=True,
            name=f"mooncake-offload-tp{tp_rank}",
        )
        self.offload_thread.start()
        if self.hint_receiver:
            self.hint_receiver.start()
        if self._policy_subscriber:
            self._policy_subscriber.start()

    def _estimate_page_bytes(self) -> int:
        """Exact per-rank KV object bytes per page (falls back to heuristic if unavailable)."""
        try:
            kv_pool = self.pools.get(PoolName.KV)
            if kv_pool is None:
                return DEFAULT_EST_OBJECT_BYTES
            buffer_meta = getattr(kv_pool, "buffer_meta", None)
            if buffer_meta:
                exact_bytes = sum(
                    int(size) for component in buffer_meta for _, _, size in component
                )
                if exact_bytes > 0:
                    return exact_bytes
            buffers = kv_pool.get_hybrid_pool_buffer()
            if not buffers:
                return DEFAULT_EST_OBJECT_BYTES
            total_bytes = sum(int(b.nbytes) for b in buffers)
            first_dim = int(buffers[0].shape[0]) if buffers[0].ndim > 0 else 0
            if first_dim > 0 and total_bytes > 0:
                return max(1, int(total_bytes // first_dim) * self.page_size)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            logger.debug("Could not infer KV page bytes; using fallback estimate")
        return DEFAULT_EST_OBJECT_BYTES

    def _hint_layout(self, params, tp_size):
        """Use the same writer selection and physical keys as offload."""
        replicated = self.pool_group.rank_replicated
        pools = {}
        for name, pool in self.pools.items():
            window = 0
            if pool.indices_from_pool == PoolName.SWA:
                window = math.ceil(params.swa_retain_window / self.page_size)
            elif pool.indices_from_pool == PoolName.MAMBA:
                window = 1
            pools[name] = dict(pool=name, suffixes=[], trailing_pages=window)
        for stage in range(params.pp_size):
            for rank in range(1 if replicated else tp_size):
                topology = dict(
                    rank_replicated=replicated,
                    tp_rank=rank,
                    attn_cp_rank=params.attn_cp_rank,
                    pp_rank=stage,
                )
                suffixes, owners, _ = _storage_sharing(
                    self.pools,
                    **topology,
                    tp_size=tp_size,
                    offload_owner=True,
                    dcp_size=1,
                    dcp_rank=0,
                )
                for name in owners:
                    keys, _ = self.storage._get_hybrid_page_component_keys(
                        [""],
                        PoolTransfer(name=name),
                        suffixes.get(name, _storage_suffix(**topology)),
                    )
                    pools[name]["suffixes"].extend(keys)
        return dict(
            page_size=self.page_size,
            key_prefix=self.storage._tag_keys([""])[0],
            pools=[pools[name] for name in sorted(pools)],
        )

    def register_buffers(self) -> None:
        seen = set()
        for pool in self.pools.values():
            for buffer in pool.get_hybrid_pool_buffer():
                storage = buffer.untyped_storage()
                allocation = (int(storage.data_ptr()), int(storage.nbytes()))
                if allocation in seen:
                    continue
                seen.add(allocation)
                self._register_buffer(*allocation)
        if self.staging is not None:
            self._register_buffer(self.staging.data_ptr(), self.staging.numel())

    def _register_buffer(self, ptr: int, size: int) -> None:
        result = self.storage.store.register_buffer(ptr, size)
        if result not in (0, None):
            raise RuntimeError(
                f"Failed to register GPU KV buffer with Mooncake, error code: {result}."
            )

    def _gather_pp_stage_suffixes(
        self, params: CacheInitParams, local_suffixes: dict
    ) -> list[dict] | None:
        if params.pp_size <= 1:
            return None
        gathered: list = [None] * params.pp_size
        torch.distributed.all_gather_object(
            gathered, local_suffixes, group=params.pp_cache_group
        )
        return gathered

    def _attn_group_keys_are_uniform(
        self, params: CacheInitParams, local_suffixes: dict
    ) -> bool:
        local = (local_suffixes, self.pp_stage_suffixes)
        uniform = True
        for group in (params.attn_cp_cache_group, params.attn_tp_cache_group):
            if group is None or torch.distributed.get_world_size(group) <= 1:
                continue
            gathered: list = [None] * torch.distributed.get_world_size(group)
            torch.distributed.all_gather_object(gathered, local, group=group)
            uniform = uniform and all(peer == local for peer in gathered)
        return uniform

    def _record_lookup(self, rid: str, restorable: list[int]) -> None:
        self.stats["lookup"] += 1
        if restorable:
            logger.info(
                "Mooncake direct linker lookup hit: rid=%s pages=%d candidates=%d",
                rid,
                restorable[-1],
                len(restorable),
            )

    def lookup_many(
        self, requests: Sequence[tuple[str, list[PoolTransfer]]]
    ) -> list[list[int]]:
        # Under PP, one query probes every stage's keys of every request.
        if self.pp_stage_suffixes is None or self.pp_rank != 0:
            return super().lookup_many(requests)
        keys: list[str] = []
        plans = []
        for index, (rid, transfers) in enumerate(requests):
            expanded = self.pool_group.resolve_transfers(transfers)
            kv = next(
                transfer for transfer in transfers if transfer.name == PoolName.KV
            )
            page_keys = list(kv.keys)
            if not expanded or not page_keys:
                continue
            rows = []
            for stage_suffixes in self.pp_stage_suffixes:
                for transfer in expanded:
                    component_keys, _ = self.storage._get_hybrid_page_component_keys(
                        page_keys, transfer, stage_suffixes[transfer.name]
                    )
                    rows.append((transfer, len(keys)))
                    keys.extend(self.storage._tag_keys(component_keys))
            plans.append((index, len(page_keys), rows))
        exists = self.storage._batch_exist(keys) if keys else []
        results: list[list[int]] = [[] for _ in requests]
        for index, num_pages, rows in plans:
            restorable = set(range(1, num_pages + 1))
            for transfer, start in rows:
                page_exists = [
                    result == 1 for result in exists[start : start + num_pages]
                ]
                restorable.intersection_update(
                    _restorable_prefixes(transfer, page_exists)
                )
            results[index] = sorted(restorable)
            self._record_lookup(requests[index][0], results[index])
        return results

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        if self.pp_stage_suffixes is not None and self.pp_rank == 0:
            return self.lookup_many([(rid, transfers)])[0]
        expanded = self.pool_group.resolve_transfers(transfers)
        if not expanded:
            return []
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        page_keys = list(kv.keys)
        if not page_keys:
            return []
        result = self.storage.batch_exists_v2(page_keys, expanded)
        restorable = result.restorable_prefix_pages or []
        policy_table = getattr(self, "policy_table", None)
        if (
            restorable
            and policy_table is not None
            and policy_table.has_active_recompute_advice
        ):
            restorable = self._apply_recompute_advice(
                rid=rid,
                kv_transfer=kv,
                page_keys=page_keys,
                restorable=restorable,
            )
        self._record_lookup(rid, restorable)
        return restorable

    def _apply_recompute_advice(
        self,
        *,
        rid: str,
        kv_transfer: PoolTransfer,
        page_keys: list[str],
        restorable: list[int],
    ) -> list[int]:
        """Truncate SSD-only suffix under active RECOMPUTE_ADVICE while keeping
        contiguous DRAM-hot prefix intact (zero L1 Radix Tree intrusion)."""
        policy_table = self.policy_table

        def _replica_is_dram(pages: list[str]) -> list[bool]:
            comp_keys, mult = self.storage._get_hybrid_page_component_keys(
                pages, kv_transfer
            )
            tagged = self.storage._tag_keys(comp_keys)
            residency = self.storage.batch_get_replica_residency(tagged)
            if not residency:
                return [True] * len(pages)
            out: list[bool] = []
            for idx in range(len(pages)):
                group = tagged[idx * mult : (idx + 1) * mult]
                out.append(all(residency.get(k, (True, False, 0))[0] for k in group))
            return out

        # Note: UnifiedCacheLinker.lookup() receives request `rid` rather than
        # Router `session_id`. Worker-wide `worker_threshold` and explicit
        # page-hash `recompute_skip_pages` match regardless of session_id;
        # per-session `dram_only_from_token` matches when `rid == session_id`.
        new_restorable, skipped_tokens = policy_table.evaluate_recompute_truncation(
            page_keys,
            restorable,
            page_size=self.page_size,
            replica_is_dram_fn=_replica_is_dram,
            session_id=rid,
        )
        if skipped_tokens > 0:
            telemetry = getattr(self, "telemetry", None)
            if telemetry is not None:
                telemetry.on_recompute_fallback(skipped_tokens)
            logger.debug(
                "RECOMPUTE_ADVICE truncated rid=%s from %d to %d pages (skipped_tokens=%d)",
                rid,
                restorable[-1],
                new_restorable[-1] if new_restorable else 0,
                skipped_tokens,
            )
        return new_restorable

    def lookup_coverage(
        self,
        transfers: list[PoolTransfer],
        hashes: list[str],
        rid: str = "",
    ) -> LookupCoverage:
        children = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        keys, pools = [], []
        for child in children:
            object_keys, width = self.storage._get_hybrid_page_component_keys(
                hashes, child
            )
            pools.append((child, len(keys), width))
            keys.extend(self.storage._tag_keys(object_keys))
        exists = self.storage._batch_exist(keys) if keys else []
        prefix_lengths = range(1, len(hashes) + 1)
        available = set(prefix_lengths) if pools else set()
        valid_ends = available.copy()
        for child, offset, width in pools:
            pages = {
                page + 1
                for page in range(len(hashes))
                if all(
                    exists[offset + page * width + part] == 1 for part in range(width)
                )
            }
            if child.hit_policy == PoolHitPolicy.ALL_PAGES:
                available &= pages
            elif child.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = len(child.keys)
                run = 0
                for page in prefix_lengths:
                    run = run + 1 if page in pages else 0
                    if run < min(page, trailing):
                        valid_ends.discard(page)
            else:
                raise ValueError(
                    f"Unsupported mixed prefetch policy: {child.hit_policy}"
                )
        return LookupCoverage(
            available_pages=sorted(available),
            valid_end_pages=sorted(available & valid_ends),
        )

    def submit_lookup(
        self, rid: str, transfers: list[PoolTransfer]
    ) -> Future[list[int]] | None:
        if self.lookup_thread is None or not self.lookup_thread.is_alive():
            return None
        future = Future()
        self.lookup_queue.put((future, rid, list(transfers)))
        return future

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        # Query establishes a boundary at which every component is restorable;
        # insert then removes pages already resident in L1. Loading is therefore
        # intentionally partial and may contain only a side pool such as SWA.
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self.pending_loads:
            raise RuntimeError(f"Mooncake load for rid={rid} is already queued.")
        self.pending_loads[rid] = expanded
        return True

    def prefetch(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        if self.load_mode != "prefetch" or not self.load_thread.is_alive():
            return None
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return None
        kv_tokens = sum(
            len(t.keys) * self.page_size for t in transfers if t.name == PoolName.KV
        )
        self.freeze_gc_once()
        ready = self.record_transfer_ready()
        future = Future()
        self.load_queue.put((future, expanded, ready, kv_tokens))
        return future

    def load_all_layers(self, transfers: list[PoolTransfer]) -> bool:
        telemetry = getattr(self, "telemetry", None)
        est_page_b = getattr(self, "_est_page_bytes", DEFAULT_EST_OBJECT_BYTES)
        est_bytes = sum(len(t.keys) * est_page_b for t in transfers)
        bytes_read = 0
        t0 = time.perf_counter()
        if telemetry is not None:
            telemetry.on_demand_load_start(est_bytes)
        try:
            if self.staging is not None:
                batches = {
                    t.name: (
                        self.storage._tag_keys(
                            self.storage._get_hybrid_page_component_keys(
                                list(t.keys), t
                            )[0]
                        ),
                        self.pools[t.name].prepare_locations(t.host_indices),
                    )
                    for t in transfers
                }
                keys = [key for pool_keys, _ in batches.values() for key in pool_keys]
                # Ranged reads need a get session, like the layer-wise path.
                if list(self.storage.store.batch_get_session_start(keys)) != [0] * len(
                    keys
                ):
                    self.storage.store.batch_get_session_end(keys)
                    return False
                try:
                    self._load_staged(batches)
                    bytes_read = est_bytes
                finally:
                    self.storage.store.batch_get_session_end(keys)
                return True
            for transfer in transfers:
                keys, multiplier = self.storage._get_hybrid_page_component_keys(
                    list(transfer.keys), transfer
                )
                keys = self.storage._tag_keys(keys)
                ptrs, sizes = self.storage._build_pool_buffer_meta(
                    self.pools[transfer.name],
                    transfer.host_indices,
                    keys,
                    multiplier,
                    None,
                )
                received = self.storage._get_batch_zero_copy_impl(keys, ptrs, sizes)
                expected = [sum(s) if isinstance(s, list) else s for s in sizes]
                # Require every byte of every layer, including short reads.
                if list(received) != expected:
                    return False
                bytes_read += sum(expected)
            return True
        finally:
            if telemetry is not None:
                telemetry.on_demand_load_end(
                    est_bytes, bytes_read, time.perf_counter() - t0
                )

    def cancel_queued_load(self, rid: str) -> bool:
        return self.pending_loads.pop(rid, None) is not None

    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        # An MLA dedup peer's layers complete at start; its data arrives through
        # the broadcast on the forward stream, ordered before any later reuse.
        return self.layer_done_counter.finish(counter_index)

    def freeze_gc_once(self) -> None:
        if self.gc_frozen:
            return
        # Transfer metadata creates many short-lived lists. Keep the mature
        # model graph out of cyclic GC scans before load or offload traffic.
        freeze_gc("Mooncake direct linker")
        self.gc_frozen = True

    def start_layer_wise_loading(self) -> int:
        broadcaster = self.mla_broadcaster
        if broadcaster is not None:
            # Compare the logical load order (not local slots), including empty
            # batches, before deciding collectively whether this batch can
            # broadcast.
            plan = [
                (rid, [(t.name, list(t.keys)) for t in transfers])
                for rid, transfers in self.pending_loads.items()
            ]
            digest = hashlib.sha256(repr(plan).encode()).digest()
            digests = [None] * torch.distributed.get_world_size(self.tp_group)
            torch.distributed.all_gather_object(digests, digest, group=self.tp_group)
            if any(other != digest for other in digests):
                logger.warning("MLA linker load plans differ; using all-rank reads.")
                broadcaster = None
        tcp_sync = bool(getattr(self, "_tcp_sync_load", False))
        has_tp_group = (
            tcp_sync
            and getattr(self, "tp_group", None) is not None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size(self.tp_group) > 1
        )
        if tcp_sync and has_tp_group:
            has_loads = [None] * torch.distributed.get_world_size(self.tp_group)
            torch.distributed.all_gather_object(
                has_loads, bool(self.pending_loads), group=self.tp_group
            )
            if not any(has_loads):
                return -1
            if not self.pending_loads:
                # Another TP rank is finishing a TCP load; wait on the CPU
                # group before entering forward() so no NCCL collective stalls
                # while peer TCP I/O threads execute synchronous cudaMemcpy().
                torch.distributed.barrier(group=self.tp_group)
                return -1
        elif not self.pending_loads:
            return -1
        self.freeze_gc_once()
        pending = self.pending_loads
        self.pending_loads = {}

        counter_index = self.layer_done_counter.update_producer()
        if broadcaster is not None:
            indices = {}
            for transfers in pending.values():
                for transfer in transfers:
                    indices.setdefault(transfer.name, []).append(transfer.host_indices)
            prepared = broadcaster.prepare_broadcast(
                {name: torch.cat(parts) for name, parts in indices.items()},
                device_module.current_stream(),
            )
            if not broadcaster.is_src:
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(counter_index, layer)
        ready = self.record_transfer_ready()
        if broadcaster is not None:
            self.broadcast_loads[counter_index] = (0, prepared, ready)
        if broadcaster is None or broadcaster.is_src:
            self.load_queue.put((counter_index, pending, ready))
        self.stats["load"] += len(pending)
        if tcp_sync:
            self._wait_for_layer_wise_load_ready(
                counter_index,
                wait_queue=(broadcaster is None or broadcaster.is_src),
            )
            if has_tp_group:
                torch.distributed.barrier(group=self.tp_group)
        return counter_index

    def _wait_for_layer_wise_load_ready(
        self, counter_index: int, *, wait_queue: bool = True
    ) -> None:
        """Wait for all layers of ``counter_index`` to resolve without consuming
        the counter entry, preserving blocked-seconds telemetry and letting
        :meth:`finish_layer_wise_loading` report any failure cleanly."""
        start = time.perf_counter()
        load_thread = getattr(self, "load_thread", None)
        if wait_queue and load_thread is not None and load_thread.is_alive():
            self.load_queue.join()
        futures = self.layer_done_counter.futures.get(counter_index)
        if futures:
            for future in futures:
                future.exception()
        waited = time.perf_counter() - start
        self.layer_done_counter.blocked_seconds[counter_index] = (
            self.layer_done_counter.blocked_seconds.get(counter_index, 0.0) + waited
        )
        self.layer_done_counter.total_blocked_seconds += waited

    def _broadcast_loaded_layers(self, index: int, threshold: int) -> None:
        batch = self.broadcast_loads.get(index)
        if batch is None:
            return
        first, prepared, ready = batch
        if first == 0:
            ready.wait(device_module.current_stream())
        # KV access may wait several times per layer, or skip sparse layers.
        # Launch each broadcast exactly once, in order, on the forward stream.
        for layer in range(first, threshold + 1):
            self.mla_broadcaster.broadcast_loaded_layer(layer, prepared)
        if threshold == self.num_layers - 1:
            del self.broadcast_loads[index]
        else:
            self.broadcast_loads[index] = (
                max(first, threshold + 1),
                prepared,
                ready,
            )

    def load_thread_func(self) -> None:
        while True:
            task = self.load_queue.get()
            try:
                if task is None:
                    return
                completion, pending, ready = task[:3]
                prefetch = isinstance(completion, Future)
                if prefetch and not completion.set_running_or_notify_cancel():
                    continue
                try:
                    if prefetch:
                        ready.synchronize()
                        t0 = time.perf_counter()
                        ok = self.load_all_layers(pending)
                        kv_tokens = task[3]
                        if ok and kv_tokens > 0:
                            self.total_prefetch_tokens += kv_tokens
                            self.total_prefetch_busy_us += max(
                                1, int((time.perf_counter() - t0) * 1e6)
                            )
                            self.total_prefetch_reqs += 1
                        completion.set_result(ok)
                    else:
                        self.load_layer_wise(completion, list(pending.values()), ready)
                except BaseException as error:
                    if prefetch:
                        completion.set_result(False)
                    else:
                        self.layer_done_counter.fail(completion, error)
                    logger.exception(
                        "Mooncake %s load batch failed",
                        "prefetch" if prefetch else "layer-wise",
                    )
            finally:
                self.load_queue.task_done()

    def lookup_thread_func(self) -> None:
        while True:
            task = self.lookup_queue.get()
            try:
                if task is None:
                    return
                future, rid, transfers = task
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    future.set_result(self.lookup(rid, transfers))
                except BaseException as error:
                    future.set_exception(error)
            finally:
                self.lookup_queue.task_done()

    def load_layer_wise(
        self,
        counter_index: int,
        request_transfers: list[list[PoolTransfer]],
        ready_event=None,
    ) -> None:
        session_keys = []
        futures: list[list[Future]] = []
        telemetry = getattr(self, "telemetry", None)
        est_page_b = getattr(self, "_est_page_bytes", DEFAULT_EST_OBJECT_BYTES)
        est_bytes = sum(
            len(t.keys) * est_page_b
            for transfers in request_transfers
            for t in transfers
        )
        load_started = False
        load_succeeded = False
        t0 = 0.0
        first_group_ts: list[float] = []
        try:
            batches: dict[PoolName, tuple[list[str], list[int]]] = {}
            for transfers in request_transfers:
                for transfer in transfers:
                    keys, _ = batches.setdefault(transfer.name, ([], []))
                    component_keys, _ = self.storage._get_hybrid_page_component_keys(
                        list(transfer.keys), transfer
                    )
                    keys.extend(self.storage._tag_keys(component_keys))
            # Locations need only the page indices, so resolving them overlaps
            # the forward that may still use the slots.
            if ready_event is not None:
                ready_event.synchronize_indices()
            for transfers in request_transfers:
                for transfer in transfers:
                    batches[transfer.name][1].extend(
                        self.pools[transfer.name].prepare_locations(
                            transfer.host_indices
                        )
                    )
            batches = {
                name: (keys, np.asarray(locations, dtype=np.int64))
                for name, (keys, locations) in batches.items()
            }
            # Range building needs only the locations. Its Python contends with
            # the I/O threads for the GIL, so finish it before any read starts.
            groups = [
                range(start, min(start + self.load_layer_group, self.num_layers))
                for start in range(0, self.num_layers, self.load_layer_group)
            ]
            reads = []
            if self.staging is None:
                reads = [
                    [
                        read
                        for name, (keys, locations) in batches.items()
                        for read in self._range_get_reads(name, keys, locations, group)
                    ]
                    for group in groups
                ]
            # Wait before opening sessions so the slot fence does not consume
            # their leases.
            if ready_event is not None:
                ready_event.synchronize()
            # Track every submitted key: a failed batch can still open some sessions.
            session_keys = [key for keys, _ in batches.values() for key in keys]
            if telemetry is not None and session_keys:
                t0 = time.perf_counter()
                telemetry.on_demand_load_start(est_bytes)
                load_started = True
            if session_keys:
                result = self.storage.store.batch_get_session_start(session_keys)
                if list(result) != [0] * len(session_keys):
                    raise RuntimeError(
                        f"Mooncake get session start failed: keys={len(session_keys)}, "
                        f"results={result}"
                    )
            if self.staging is not None:
                self._load_staged(batches)
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(counter_index, layer)
                load_succeeded = True
                return
            completed = 0
            for group_reads in reads:
                group_futures = []
                futures.append(group_futures)
                # Retain each future even if a later submit fails.
                for read in group_reads:
                    group_futures.append(
                        self.load_io_executor.submit(self._range_get, *read)
                    )
                # Publish groups that landed during this submit: the next submit
                # can take longer than the earlier groups' reads.
                completed = self._complete_groups(
                    counter_index,
                    groups,
                    futures,
                    completed,
                    block=False,
                    first_group_ts=first_group_ts,
                )
            self._complete_groups(
                counter_index,
                groups,
                futures,
                completed,
                block=True,
                first_group_ts=first_group_ts,
            )
            load_succeeded = True
        except BaseException as error:
            # Failure wakes consumers, which may release the destination rows.
            # Stop every submitted write before publishing it.
            pending = [future for group_futures in futures for future in group_futures]
            for future in pending:
                future.cancel()
            wait(pending)
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("Mooncake layer-wise load batch failed")
        finally:
            if load_started and telemetry is not None:
                elapsed_s = time.perf_counter() - t0
                io_queue_s = (
                    max(0.0, first_group_ts[0] - t0) if first_group_ts else elapsed_s
                )
                telemetry.on_demand_load_end(
                    est_bytes,
                    est_bytes if load_succeeded else 0,
                    elapsed_s,
                    io_queue_s=io_queue_s,
                )
            if session_keys:
                try:
                    self.storage.store.batch_get_session_end(session_keys)
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load session cleanup failed")

    def _complete_groups(
        self,
        counter_index: int,
        groups: list[range],
        futures: list[list[Future]],
        completed: int,
        *,
        block: bool,
        first_group_ts: list[float] | None = None,
    ) -> int:
        """Complete submitted groups in order, from ``completed``; return the next one.

        Without ``block``, stop at the first group with a read still in flight.
        Order matters: the MLA broadcast of the layers up to a waited one
        assumes they all landed. A failed read raises from here.
        """
        for group_index in range(completed, len(futures)):
            group_futures = futures[group_index]
            if not block and not all(future.done() for future in group_futures):
                return group_index
            for future in group_futures:
                future.result()
            if group_index == 0 and first_group_ts is not None and not first_group_ts:
                first_group_ts.append(time.perf_counter())
            for layer in groups[group_index]:
                self.layer_done_counter.complete(counter_index, layer)
        return len(futures)

    def _load_staged(self, batches: dict) -> None:
        """Read whole objects of every pool into the staging buffer with one
        Mooncake call per chunk, then scatter their per-layer ranges into the
        device pools with one kernel launch."""
        keys, object_sizes, range_keys, src_offsets, dst_ptrs, range_sizes = (
            [] for _ in range(6)
        )
        for name, (pool_keys, locations) in batches.items():
            meta = self.pools[name].get_prepared_layers_range_meta(
                locations, range(self.num_layers)
            )
            if meta is None or not pool_keys:
                continue
            ptrs, sizes, offsets = (np.asarray(m, dtype=np.int64) for m in meta)
            first = len(keys)
            keys.extend(pool_keys)
            object_sizes.append((offsets + sizes).max(axis=1))
            range_keys.append(np.repeat(np.arange(first, len(keys)), ptrs.shape[1]))
            src_offsets.append(offsets.ravel())
            dst_ptrs.append(ptrs.ravel())
            range_sizes.append(sizes.ravel())
        if not keys:
            return
        object_sizes, range_keys, src_offsets, dst_ptrs, range_sizes = (
            np.concatenate(parts)
            for parts in (object_sizes, range_keys, src_offsets, dst_ptrs, range_sizes)
        )
        if np.bitwise_or.reduce(src_offsets | dst_ptrs | range_sizes) & 7:
            raise ValueError("Staged linker loads need 8-byte aligned ranges.")
        # Slots are 64-byte aligned so every staged range stays 8-byte aligned.
        slots = (object_sizes + 63) // 64 * 64
        capacity = self.staging.numel()
        if slots.max() > capacity:
            raise ValueError(
                "linker_load_staging_mb is smaller than one object "
                f"({int(slots.max())} bytes)."
            )
        start = first_range = 0
        while start < len(keys):
            end = start + int(
                np.searchsorted(np.cumsum(slots[start:]), capacity, "right")
            )
            base = self.staging.data_ptr() + np.concatenate(
                ([0], np.cumsum(slots[start : end - 1]))
            )
            self._range_get(
                "staged",
                keys[start:end],
                base[:, None].tolist(),
                object_sizes[start:end, None].tolist(),
                [[0]] * (end - start),
            )
            # Ranges are grouped by key, so a key chunk owns a contiguous run.
            last_range = int(np.searchsorted(range_keys, end))
            chunk = slice(first_range, last_range)
            table = torch.from_numpy(
                np.stack(
                    (
                        base[range_keys[chunk] - start] + src_offsets[chunk],
                        dst_ptrs[chunk],
                        range_sizes[chunk],
                    )
                )
            )
            # I/O threads start on device 0; launch on the pool's device.
            with (
                device_module.device(self.device),
                device_module.stream(self.load_stream),
            ):
                table = table.to(self.device)
                scatter_ranges(table[0], table[1], table[2])
            # The next chunk reuses the staging buffer.
            self.load_stream.synchronize()
            start, first_range = end, last_range

    def _range_get_reads(
        self, name: PoolName, keys: list[str], locations: np.ndarray, group: range
    ) -> list[tuple]:
        """One pool's range gets for one layer group, split across the I/O threads."""
        meta = self.pools[name].get_prepared_layers_range_meta(locations, group)
        if meta is None or not keys:
            return []
        ptrs, sizes, offsets = meta
        # Mooncake's RDMA submit is quadratic in queued ranges, so bound each read.
        # TODO(alphabetc1): remove once Mooncake fixes its submit path.
        step = min(
            -(-len(keys) // self.load_threads),
            max(1, MAX_RANGES_PER_READ // len(sizes[0])),
        )
        return [
            (
                name,
                keys[start : start + step],
                ptrs[start : start + step],
                sizes[start : start + step],
                offsets[start : start + step],
            )
            for start in range(0, len(keys), step)
        ]

    def _get_layer_ranges(self, keys, ptrs, sizes, offsets):
        store = self.storage.store
        result = store.batch_get_into_multi_buffer_ranges(keys, ptrs, sizes, offsets)
        if result is None or isinstance(result, int):
            return result
        result = list(result)
        if len(result) != len(keys):
            return result
        expected = [sum(item) for item in sizes]
        # A long load can outlive its read leases: the first read of a lapsed key
        # reports -707, later reads -600. A renewal can race reads still in flight
        # on the old lease, so renew and retry a few times with backoff.
        for attempt in range(_LEASE_RENEW_ATTEMPTS):
            expired = [
                i
                for i, (value, want) in enumerate(zip(result, expected))
                if value != want
            ]
            if not expired or any(result[i] not in (-707, -600) for i in expired):
                return result
            if attempt:
                time.sleep(0.05 * 2 ** (attempt - 1))
            lapsed = list(dict.fromkeys(keys[i] for i in expired))
            renewed = list(store.batch_get_session_start(lapsed))
            if renewed != [0] * len(lapsed):
                raise RuntimeError(
                    f"Mooncake get session renewal failed: keys={len(lapsed)}, "
                    f"result_sample={renewed[:8]}"
                )
            retried = store.batch_get_into_multi_buffer_ranges(
                [keys[i] for i in expired],
                [ptrs[i] for i in expired],
                [sizes[i] for i in expired],
                [offsets[i] for i in expired],
            )
            if retried is None or isinstance(retried, int):
                return retried
            retried = list(retried)
            if len(retried) != len(expired):
                raise RuntimeError(
                    "Mooncake renewed range get returned wrong result count"
                )
            for index, value in zip(expired, retried):
                result[index] = value
        return result

    def _range_get(self, name: str, keys, ptrs, sizes, offsets) -> None:
        result = self._get_layer_ranges(keys, ptrs, sizes, offsets)
        expected = [sum(item) for item in sizes]
        if result is None or isinstance(result, int) or list(result) != expected:
            raise RuntimeError(
                f"Mooncake range get failed for pool={name}: "
                f"transferred={result}, expected={expected}"
            )

    def offload(
        self, transfers: list[PoolTransfer], session_id: str | None = None
    ) -> bool:
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return False
        self.freeze_gc_once()
        # A rank that writes none of these pools still ACKs through the queue,
        # so completions stay in offload order on every rank.
        expanded = [t for t in expanded if t.name in self.offload_pools]
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        tokens = len(kv.keys) * self.page_size
        ready = self.record_transfer_ready()
        self.offload_queue.put((expanded, tokens, ready, session_id))
        return True

    def offload_thread_func(self) -> None:
        while True:
            task = self.offload_queue.get()
            try:
                if task is None:
                    return
                expanded, tokens, ready, session_id = task
                ready.synchronize()
                # A shard rank may own none of the pages; it still ACKs in order.
                expanded = [transfer for transfer in expanded if transfer.keys]
                policy_table = getattr(self, "policy_table", None)
                telemetry = getattr(self, "telemetry", None)
                est_page_b = getattr(self, "_est_page_bytes", DEFAULT_EST_OBJECT_BYTES)
                suppressed_bytes = 0

                if (
                    expanded
                    and policy_table is not None
                    and policy_table.has_active_suppress
                ):
                    logical_keys = [k for t in expanded for k in t.keys]
                    suppress_all, suppressed_keys = (
                        policy_table.should_suppress_l3_write(session_id, logical_keys)
                    )
                    if suppress_all:
                        suppressed_bytes = sum(len(t.keys) * est_page_b for t in expanded)
                        expanded = []
                    elif suppressed_keys:
                        kept_transfers = []
                        for t in expanded:
                            keep_idx = [
                                i
                                for i, k in enumerate(t.keys)
                                if k not in suppressed_keys
                            ]
                            if not keep_idx:
                                suppressed_bytes += len(t.keys) * est_page_b
                                continue
                            if len(keep_idx) == len(t.keys):
                                kept_transfers.append(t)
                            else:
                                page_span = (
                                    len(t.host_indices) // len(t.keys)
                                    if t.host_indices is not None and len(t.keys) > 0
                                    else 0
                                )
                                if page_span > 0 and t.host_indices is not None:
                                    suppressed_bytes += (
                                        len(t.keys) - len(keep_idx)
                                    ) * est_page_b
                                    idx_tensor = (
                                        t.host_indices.reshape(len(t.keys), page_span)[
                                            keep_idx
                                        ].reshape(-1)
                                    )
                                    kept_transfers.append(
                                        PoolTransfer(
                                            name=t.name,
                                            host_indices=idx_tensor,
                                            device_indices=t.device_indices,
                                            keys=[t.keys[i] for i in keep_idx],
                                            hit_policy=t.hit_policy,
                                            block_pages=t.block_pages,
                                            start_owner=t.start_owner,
                                        )
                                    )
                                else:
                                    # Fallback keeps the whole transfer intact;
                                    # do not charge unsuppressed bytes.
                                    kept_transfers.append(t)
                        expanded = kept_transfers

                extra_dict: dict = {}
                if session_id:
                    extra_dict["session_id"] = session_id
                if (
                    expanded
                    and policy_table is not None
                    and policy_table.has_active_tier_policies
                ):
                    logical_keys = list(dict.fromkeys(k for t in expanded for k in t.keys))
                    pin_list = policy_table.write_pin_policies_for_pages(
                        session_id, logical_keys
                    )
                    if pin_list is not None:
                        extra_dict["key_pin_policies"] = dict(
                            zip(logical_keys, pin_list)
                        )
                extra_info = (
                    HiCacheStorageExtraInfo(extra_info=extra_dict)
                    if extra_dict
                    else None
                )

                t0 = time.perf_counter()
                results = (
                    self.storage.batch_set_v2(expanded, extra_info) if expanded else {}
                )
                elapsed_s = time.perf_counter() - t0
                success = all(all(pool_results) for pool_results in results.values())
                if telemetry is not None:
                    written_bytes = (
                        sum(len(t.keys) * est_page_b for t in expanded)
                        if success
                        else 0
                    )
                    telemetry.on_offload_complete(
                        written_bytes, elapsed_s, suppressed_bytes=suppressed_bytes
                    )
                if success:
                    self.stats["offload"] += 1
                    if self.stats["offload"] == 1:
                        logger.info("Mooncake direct linker offload: tokens=%d", tokens)
                self.offload_results.put(success)
            except BaseException:
                logger.exception("Mooncake offload failed")
                self.offload_results.put(False)
            finally:
                self.offload_queue.task_done()

    def num_completed_offloads(self) -> int:
        return self.offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self.offload_results.get_nowait()

    def reset(self) -> None:
        self.pending_loads.clear()
        # Both load modes must stop writing before any destination is recycled.
        self.lookup_queue.join()
        self.load_queue.join()
        self.offload_queue.join()
        self.broadcast_loads.clear()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        self.layer_done_counter.reset()

    def close(self) -> None:
        self.reset()
        if self.lookup_thread is not None:
            self.lookup_queue.put(None)
        self.load_queue.put(None)
        self.offload_queue.put(None)
        if self.lookup_thread is not None:
            self.lookup_thread.join()
        self.load_thread.join()
        self.offload_thread.join()
        self.load_io_executor.shutdown()
        logger.info("Mooncake direct linker stats: %s", self.stats)
        if self.hint_receiver:
            self.hint_receiver.close()
        if getattr(self, "_policy_subscriber", None):
            self._policy_subscriber.close()
        self.storage.close()
        if self.mla_broadcaster is not None:
            self.mla_broadcaster.destroy()
