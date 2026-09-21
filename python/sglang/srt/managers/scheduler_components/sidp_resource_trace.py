"""Opt-in research observer. No tensor values, CUDA sync, or scheduling changes.

Set SIDP_RESOURCE_TRACE_DIR to write one JSONL per process/rank. Method-boundary
samples are NOT guaranteed to capture all internal allocator transients. Ordinary
observation errors disable observation. The explicit research budget clamp below
changes the initialization input and fails startup if it cannot be applied or
recorded; it is enabled separately. Intended for short probes.
"""
import dataclasses
import functools
import json
import logging
import os
import time
from pathlib import Path


def _budget_record(kvc, fields):
    directory = Path(os.environ["SIDP_RESOURCE_TRACE_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"budget_pp{kvc.ps.pp_rank}_tp{kvc.ps.tp_rank}.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    record.update(fields)
    if "input_budget_bytes" in record and "kv_budget_bytes" in record:
        record["mamba_reserved_bytes"] = record["input_budget_bytes"] - record["kv_budget_bytes"]
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, default=str) + "\n")
    temporary.replace(path)


def probe_cache_budget(kvc, profiled_bytes):
    """Optional experiment input clamp, never a change to the pool allocator.

    Requires tracing and may only REDUCE the profiled budget. An explicitly
    requested invalid clamp fails startup; ordinary observation stays fail-open.
    """
    raw = os.environ.get("SIDP_RESOURCE_CACHE_BUDGET_BYTES")
    budget = int(raw) if raw is not None else profiled_bytes
    if not 0 < budget <= profiled_bytes:
        raise ValueError(f"Probe cache budget {budget} must be positive and <= profiled {profiled_bytes}")
    try:
        _budget_record(kvc, dict(profiled_bytes=profiled_bytes, input_budget_bytes=budget,
                                explicit_budget_clamp=raw is not None,
                                layer_start=kvc.layer_info.start_layer, layer_end=kvc.layer_info.end_layer))
    except Exception:
        if raw is not None:
            raise
        logging.exception("Unable to record resource budget profile")
    return budget


def record_cache_budget_resolution(kvc, budget, local, constrained):
    try:
        _budget_record(kvc, dict(kv_budget_bytes=budget,
                                local_before_token_cap_and_pp_min=dataclasses.asdict(local),
                                after_token_cap_and_pp_min=dataclasses.asdict(constrained)))
    except Exception:
        if os.environ.get("SIDP_RESOURCE_CACHE_BUDGET_BYTES") is not None:
            raise
        logging.exception("Unable to record resource pool resolution")


def tensor_ledger(roots):
    import torch

    seen, storages, rows = set(), set(), []

    def visit(value, path, depth=0):
        if id(value) in seen or depth > 7:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr())
            unique = key not in storages
            storages.add(key)
            rows.append(dict(path=path, shape=list(value.shape), dtype=str(value.dtype),
                             device=str(value.device), tensor_bytes=value.numel() * value.element_size(),
                             unique_storage_bytes=storage.nbytes() if unique else 0))
        elif isinstance(value, dict):
            for key, child in value.items():
                visit(child, f"{path}.{key}", depth + 1)
        elif isinstance(value, (list, tuple)):
            for i, child in enumerate(value):
                visit(child, f"{path}[{i}]", depth + 1)
        elif type(value).__module__.startswith("sglang.srt.mem_cache"):
            fields = dict(getattr(value, "__dict__", {}))
            slots = getattr(type(value), "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for key in slots:
                if not key.startswith("__") and hasattr(value, key):
                    fields.setdefault(key, getattr(value, key))
            for key, child in fields.items():
                if not callable(child):
                    visit(child, f"{path}.{key}", depth + 1)

    for key, value in roots.items():
        visit(value, key)
    return rows


class ResourceTrace:
    def __init__(self, scheduler, directory):
        self.s = scheduler
        self.seq = 0
        self.max_events = int(os.environ.get("SIDP_RESOURCE_TRACE_MAX_EVENTS", "200000"))
        self.disabled = False
        self.phase_file = Path(directory) / "phase.json"
        self.phase_mtime = None
        self.phase = {}
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.rank = dict(pp=scheduler.ps.pp_rank, tp=scheduler.ps.tp_rank,
                         dp=scheduler.ps.dp_rank, pid=os.getpid())
        self.file = open(Path(directory) / f"pp{self.rank['pp']}_tp{self.rank['tp']}_{os.getpid()}.jsonl",
                         "w", buffering=1)

    def snapshot(self):
        s = self.s
        stats = dataclasses.asdict(s.pool_stats_observer.get_pool_stats())
        capacities = {"full": s.full_tokens_per_layer if s.is_hybrid_swa else s.max_total_num_tokens}
        if s.is_hybrid_swa:
            capacities["swa"] = s.swa_tokens_per_layer
        if s.is_hybrid_ssm:
            capacities["mamba"] = s.req_to_token_pool.mamba_pool.size
        pools = {}
        for name, capacity in capacities.items():
            free = stats[f"{name}_available_size"]
            evictable = stats[f"{name}_evictable_size"]
            pools[name] = dict(capacity=capacity, free=free, evictable=evictable,
                               held=capacity - free, non_evictable=capacity - free - evictable)
        return dict(pools=pools, request_slots_free=s.req_to_token_pool.available_size(),
                    waiting=len(s.waiting_queue), mb=getattr(s, "current_pp_mb_id", None))

    @staticmethod
    def batch_info(batch):
        if batch is None or not hasattr(batch, "reqs"):
            return None
        reqs = []
        for req in batch.reqs:
            item = dict(rid=req.rid, input_len=len(req.origin_input_ids),
                        output_len=len(req.output_ids), matched_len=len(req.prefix_indices))
            for key in ("cached_tokens", "extend_input_len", "kv_committed_len", "kv_allocated_len",
                        "cache_protected_len", "swa_evicted_seqlen", "req_pool_idx", "is_retracted",
                        "mamba_next_track_idx", "mamba_last_track_seqlen", "mamba_lazy_is_insert"):
                v = getattr(req, key, None)
                if isinstance(v, (str, int, float, bool)) or v is None:
                    item[key] = v
            # Never read CUDA tensor values or synchronize to observe indices.
            for key in ("mamba_pool_idx", "mamba_ping_pong_track_buffer"):
                value = getattr(req, key, None)
                if value is not None and hasattr(value, "device"):
                    item[key] = dict(device=str(value.device), shape=list(value.shape))
                    if value.device.type == "cpu" and value.numel() <= 8:
                        item[key]["cpu_indices"] = value.tolist()
            reqs.append(item)
        return dict(mode=str(batch.forward_mode), requests=reqs)

    def emit(self, event, batch=None, **extra):
        if self.disabled:
            return
        try:
            if self.seq >= self.max_events:
                self.file.write(json.dumps(dict(event="trace_limit_reached", rank=self.rank)) + "\n")
                self.disabled = True
                logging.warning("SIDP resource trace stopped at %s events", self.max_events)
                return
            self.seq += 1
            if self.phase_file.exists():
                mtime = self.phase_file.stat().st_mtime_ns
                if mtime != self.phase_mtime:
                    self.phase = json.loads(self.phase_file.read_text())
                    self.phase_mtime = mtime
            record = dict(seq=self.seq, time_ns=time.monotonic_ns(), event=event,
                          rank=self.rank, probe_phase=self.phase, **self.snapshot(), **extra)
            if batch is not None:
                record["batch"] = self.batch_info(batch)
            self.file.write(json.dumps(record, default=str) + "\n")
        except Exception:
            self.disabled = True
            logging.exception("SIDP resource trace disabled after observation error")

    def wrap(self, obj, method, label, scheduler_method=False):
        original = getattr(obj, method, None)
        if original is None or not callable(original):
            return

        @functools.wraps(original)
        def observed(*args, **kwargs):
            batch = next((a for a in args if hasattr(a, "reqs")), None)
            operation = {}
            if args and hasattr(args[0], "rid"):
                operation["request_id"] = args[0].rid
            if args and isinstance(args[0], int):
                operation["requested_count"] = args[0]
            active = not scheduler_method or batch is not None or bool(self.s.waiting_queue) or bool(
                getattr(getattr(self.s, "running_batch", None), "reqs", [])) or bool(
                getattr(getattr(self.s, "last_batch", None), "reqs", []))
            if active:
                self.emit(label + ".before", batch, **operation)
            try:
                result = original(*args, **kwargs)
            except Exception as exc:
                self.emit(label + ".error", batch, error=repr(exc))
                raise
            result_batch = getattr(result, "batch_to_run", result)
            if active or (result_batch is not None and hasattr(result_batch, "reqs")):
                self.emit(label + ".after", result_batch if hasattr(result_batch, "reqs") else batch,
                          returned_none=result is None, **operation)
            return result

        setattr(obj, method, observed)

    def install(self):
        s = self.s
        roots = {"token_allocator": s.token_to_kv_pool_allocator,
                 "request_pool": s.req_to_token_pool}
        self.emit("initialized", server_args=vars(s.server_args),
                  cache_class=type(s.tree_cache).__name__, tensors=tensor_ledger(roots),
                  effective_max_running=s.max_running_requests,
                  layer_start=getattr(s.tp_worker.model_runner, "start_layer", None),
                  layer_end=getattr(s.tp_worker.model_runner, "end_layer", None))
        for method in ("get_next_batch_to_run", "run_batch", "process_batch_result"):
            self.wrap(s, method, "scheduler." + method, True)
        if hasattr(s.req_to_token_pool, "mamba_allocator"):
            from sglang.srt.managers.schedule_batch import ScheduleBatch

            self.wrap(ScheduleBatch, "mamba_lazy_prealloc_at_boundary", "mamba.lazy_prealloc")
            self.wrap(s, "mamba_lazy_post_decode_at_boundary", "mamba.lazy_post_decode")
        # The flush wrapper captured the bound method before this observer was
        # installed. Trace its callback, including idle flushes, so a probe can
        # wait for every PP stage before changing its external phase marker.
        if hasattr(s, "flush_wrapper"):
            self.wrap(s.flush_wrapper, "_flush_cache", "scheduler.flush_cache")
        objects = dict(roots, tree=s.tree_cache)
        allocator = s.token_to_kv_pool_allocator
        for name in ("full_attn_allocator", "swa_attn_allocator"):
            if hasattr(allocator, name):
                objects[name] = getattr(allocator, name)
        if hasattr(s.req_to_token_pool, "mamba_allocator"):
            objects["mamba_allocator"] = s.req_to_token_pool.mamba_allocator
        for name, obj in objects.items():
            for method in ("alloc", "alloc_extend", "alloc_decode", "free", "free_swa",
                           "free_group_begin", "free_group_end", "free_mamba_cache",
                           "evict", "cache_finished_req", "cache_unfinished_req",
                           "_alloc_ping_pong_buffer", "donate_mamba_ping_pong_slot",
                           "set_mamba_ping_pong_slot"):
                self.wrap(obj, method, name + "." + method)


def maybe_install_resource_trace(scheduler):
    directory = os.environ.get("SIDP_RESOURCE_TRACE_DIR")
    if not directory:
        return
    try:
        trace = ResourceTrace(scheduler, directory)
        trace.install()
        scheduler._sidp_resource_trace = trace
    except Exception:
        logging.exception("Unable to install SIDP resource trace; inference continues")
