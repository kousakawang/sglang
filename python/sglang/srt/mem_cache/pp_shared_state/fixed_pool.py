# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""Fixed PP2 normal/shared/Host storage for eager FA3 experiments.

Logical ids encode fixed request positions, not allocations from a token free
list. Callers must restore/save shared state when alternating PP slots. This
module provides storage and mapping only, not admission or DMA scheduling.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.mem_cache.memory_pool import (
    KVCache,
    _set_kv_buffer_impl,
    unwrap_write_loc,
)
from sglang.srt.mem_cache.pp_shared_state.fixed_layout import FixedPPKVLayout


@triton.jit
def _map_fixed_indices(
    logical,
    bases,
    output,
    count,
    columns,
    row_stride,
    column_stride,
    H: tl.constexpr,
    REQUESTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(
        logical + (i // columns) * row_stride + (i % columns) * column_stride,
        mask=i < count,
        other=0,
    ).to(tl.int64)
    valid = (token >= 0) & (token <= REQUESTS * H)
    tl.device_assert(valid, "FixedPPKVPool: invalid logical token id")
    real = (token > 0) & valid
    request = (token - 1) // H
    offset = (token - 1) % H
    base = tl.load(bases + request, mask=real & (i < count), other=0)
    physical = tl.where(real, base + offset, 0)
    tl.store(output + i, physical, mask=i < count)


class FixedPPKVPool(KVCache):
    """Unequal per-layer buffers, plus one pinned Host extent per shared state.

    ``size`` is a *logical* capacity. Only the fixed request-position driver may
    create these ids; a conventional token allocator is not compatible.
    Mapping workspaces are reused on a single eager CUDA stream. Returned read
    mappings remain valid until the next read mapping on that stream, and write
    mappings until the next write mapping. They are intentionally separate.
    """

    requires_layerwise_indices = True

    def __init__(
        self,
        layout: FixedPPKVLayout,
        *,
        device: str = "cuda",
        gpu_budget_bytes: int,
        host_budget_bytes: int,
    ):
        estimate = layout.memory_bytes()
        for name, budget, needed in (
            ("GPU", gpu_budget_bytes, estimate["gpu_total"]),
            ("Host", host_budget_bytes, estimate["host_total"]),
        ):
            if type(budget) is not int or budget < needed:
                raise ValueError(f"{name} budget {budget!r} cannot fit {needed} bytes")
        device_obj = torch.device(device)
        if device_obj.type != "cuda":
            raise ValueError("FixedPPKVPool supports CUDA only")
        if device_obj.index is None:
            device_obj = torch.device("cuda", torch.cuda.current_device())
        if device_obj.index != torch.cuda.current_device():
            raise ValueError("Select the pool's CUDA device before constructing it")

        super().__init__(
            size=layout.logical_capacity,
            page_size=1,
            dtype=torch.bfloat16,
            layer_num=layout.layer_num,
            device=str(device_obj),
            enable_memory_saver=False,
            start_layer=layout.start_layer,
            end_layer=layout.start_layer + layout.layer_num,
            allocation_label="Fixed PP",
        )
        if self.enable_custom_mem_pool:
            raise NotImplementedError("Custom CUDA memory pools are not supported here")
        self.layout = layout
        self.head_num = layout.head_num
        self.head_dim = self.v_head_dim = layout.head_dim
        self.row_dim = self.v_row_dim = layout.head_num * layout.head_dim
        self.kv_cache_layout = "nhd"
        self.use_hnd = False
        self.device_module = torch.cuda
        self._mapping_stream = None
        self.allow_experimental_cuda_graph = False

        # One backing allocation avoids paying CUDA allocator rounding for each
        # large layer tensor. All layer/plane views are disjoint; only request
        # mappings within a layer alias the shared suffix across PP slots.
        kv_bytes = estimate["normal"] + estimate["shared_used"] + estimate["sink"]
        self._gpu_storage = torch.zeros(
            kv_bytes + estimate["shared_slack"], dtype=torch.uint8, device=self.device
        )
        gpu_values = self._gpu_storage[:kv_bytes].view(self.dtype)
        self._host_storage = torch.zeros(
            estimate["host_total"] // self.dtype.itemsize,
            dtype=self.dtype,
            pin_memory=True,
        )
        gpu_offset = host_offset = 0
        self.k_buffer, self.v_buffer = [], []
        self.host_k_buffer, self.host_v_buffer = [], []
        for index, shared in enumerate(layout.shared_requests_per_layer):
            layer = layout.start_layer + index
            shape = (layout.physical_rows(layer), self.head_num, self.head_dim)
            elements = shape[0] * self.row_dim
            for buffers in (self.k_buffer, self.v_buffer):
                buffers.append(
                    gpu_values[gpu_offset : gpu_offset + elements].view(shape)
                )
                gpu_offset += elements
            host_shape = (
                len(layout.slot_sizes) * shared * layout.max_tokens_per_request,
                self.head_num,
                self.head_dim,
            )
            host_elements = host_shape[0] * self.row_dim
            for buffers in (self.host_k_buffer, self.host_v_buffer):
                buffers.append(
                    self._host_storage[host_offset : host_offset + host_elements].view(
                        host_shape
                    )
                )
                host_offset += host_elements
        assert gpu_offset == gpu_values.numel()
        assert host_offset == self._host_storage.numel()

        # Frozen B includes unused space. Keep a real allocation, not just a ledger.
        self.shared_slack = self._gpu_storage[kv_bytes:]
        self._bases = torch.tensor(
            layout.base_table(), dtype=torch.int32, device=self.device
        )
        max_locations = max(layout.slot_sizes) * layout.max_tokens_per_request
        self._read_locations = torch.empty(
            max_locations, dtype=torch.int32, device=self.device
        )
        self._write_locations = torch.empty(
            max_locations, dtype=torch.int64, device=self.device
        )
        self._initialized = torch.cuda.Event()
        self._initialized.record()
        self._finalize_allocation_log(self.size)
        if self.allocation_bytes() != estimate:
            raise RuntimeError("Fixed PP KV allocation does not match its byte plan")

    def _eager_stream(self):
        if torch.cuda.current_device() != torch.device(self.device).index:
            raise RuntimeError("Fixed PP KV accessed from a different CUDA device")
        if self.allow_experimental_cuda_graph:
            # Opt-in experiment only: serialized PP forwards and graph replays
            # share these workspaces. Capture/warmup may use a different stream.
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Fixed PP KV mapping is eager-only")
        stream = torch.cuda.current_stream()
        if self._mapping_stream is None:
            stream.wait_event(self._initialized)
            self._mapping_stream = stream.cuda_stream
        elif self._mapping_stream != stream.cuda_stream:
            raise RuntimeError(
                "Fixed PP KV mapping workspaces require one forward stream"
            )

    def _map(self, layer_id, logical, *, read):
        index = self.layout.layer_index(layer_id)
        if logical.device != torch.device(self.device) or logical.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Logical indices must be int32/int64 on the pool's GPU")
        if read:
            if (
                logical.ndim != 2
                or logical.shape[0] > max(self.layout.slot_sizes)
                or logical.shape[1] > self.layout.max_tokens_per_request
            ):
                raise ValueError("Page table exceeds the fixed batch/history workspace")
            columns = logical.shape[1]
            row_stride, column_stride = logical.stride()
            workspace = self._read_locations
        else:
            if logical.ndim != 1 or logical.numel() > self._write_locations.numel():
                raise ValueError("Write locations exceed the fixed prefill workspace")
            columns = 1
            row_stride, column_stride = logical.stride(0), 0
            workspace = self._write_locations
        self._eager_stream()
        mapped = workspace[: logical.numel()].view(logical.shape)
        if logical.numel():
            _map_fixed_indices[(triton.cdiv(logical.numel(), 256),)](
                logical,
                self._bases[index],
                mapped,
                logical.numel(),
                columns,
                row_stride,
                column_stride,
                H=self.layout.max_tokens_per_request,
                REQUESTS=self.layout.request_count,
                BLOCK=256,
                debug=True,
            )
        return mapped

    def map_page_table(self, layer_id: int, logical: torch.Tensor):
        return self._map(layer_id, logical, read=True)

    def map_write_locations(self, layer_id: int, logical: torch.Tensor):
        return self._map(layer_id, logical, read=False)

    def get_key_buffer(self, layer_id: int):
        return self.k_buffer[self.layout.layer_index(layer_id)]

    def get_value_buffer(self, layer_id: int):
        return self.v_buffer[self.layout.layer_index(layer_id)]

    def get_kv_buffer(self, layer_id: int):
        return self.get_key_buffer(layer_id), self.get_value_buffer(layer_id)

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        layer_id_override=None,
        dcp_kv_mask=None,
    ):
        loc, swa_loc, full_loc = unwrap_write_loc(loc_info)
        if any(
            x is not None for x in (swa_loc, full_loc, k_scale, v_scale, dcp_kv_mask)
        ):
            raise NotImplementedError(
                "Fixed PP KV supports unscaled plain MHA writes only"
            )
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        index = self.layout.layer_index(layer_id)
        shape = (loc.numel(), self.head_num, self.head_dim)
        for cache in (cache_k, cache_v):
            if (
                tuple(cache.shape) != shape
                or cache.dtype != self.dtype
                or cache.device != torch.device(self.device)
            ):
                raise ValueError(
                    "KV data must match the fixed BF16 NHD shape and device"
                )
        physical = self.map_write_locations(layer_id, loc)
        _set_kv_buffer_impl(
            cache_k,
            cache_v,
            self.k_buffer[index],
            self.v_buffer[index],
            physical,
            row_dim=self.row_dim,
            store_dtype=self.store_dtype,
            device_module=self.device_module,
            size_limit=self.layout.physical_rows(layer_id),
        )

    def gpu_request_view(self, layer_id, slot, request, start=0, end=None):
        end = self.layout.max_tokens_per_request if end is None else end
        self.layout.validate_range(start, end)
        base = self.layout.gpu_base(layer_id, slot, request)
        k, v = self.get_kv_buffer(layer_id)
        return k[base + start : base + end], v[base + start : base + end]

    def host_request_view(self, layer_id, slot, request, start=0, end=None):
        end = self.layout.max_tokens_per_request if end is None else end
        self.layout.validate_range(start, end)
        base = self.layout.host_base(layer_id, slot, request)
        index = self.layout.layer_index(layer_id)
        return (
            self.host_k_buffer[index][base + start : base + end],
            self.host_v_buffer[index][base + start : base + end],
        )

    def get_kv_size_bytes(self):
        return tuple(
            sum(t.numel() * t.element_size() for t in buffers)
            for buffers in (self.k_buffer, self.v_buffer)
        )

    def allocation_bytes(self):
        report = self.layout.memory_bytes()
        actual_kv = sum(self.get_kv_size_bytes())
        actual_mapping = sum(
            t.numel() * t.element_size()
            for t in (self._bases, self._read_locations, self._write_locations)
        )
        actual_host = sum(
            t.numel() * t.element_size()
            for t in self.host_k_buffer + self.host_v_buffer
        )
        report.update(
            shared_slack=self.shared_slack.numel(),
            mapping=actual_mapping,
            gpu_total=actual_kv + self.shared_slack.numel() + actual_mapping,
            host_total=actual_host,
        )
        return report

    def move_kv_cache(self, *args, **kwargs):
        raise NotImplementedError("Fixed PP KV request positions cannot be relocated")
