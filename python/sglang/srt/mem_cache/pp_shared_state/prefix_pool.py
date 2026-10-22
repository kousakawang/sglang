"""One addressable K/V arena: aliased prefix banks plus disjoint normal/tail KV.

Experimental fixed cohorts only. Reuses the existing FA3 per-layer mapping
hook and the BF16 write path; no attention backend fork is needed.
"""

import torch
import triton
import triton.language as tl
from sglang.srt.mem_cache.memory_pool import KVCache
from sglang.srt.mem_cache.pp_shared_state.fixed_pool import FixedPPKVPool


@triton.jit
def _map_prefix(
    logical,
    prefix,
    tail,
    lengths,
    output,
    count,
    columns,
    rs,
    cs,
    H: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(
        logical + (i // columns) * rs + (i % columns) * cs, mask=i < count, other=0
    ).to(tl.int64)
    valid = (token >= 0) & (token <= B * H)
    tl.device_assert(valid, "PrefixKVPool invalid logical token")
    real = (token > 0) & valid & (i < count)
    q = (token - 1) // H
    t = (token - 1) % H
    length = tl.load(lengths + q, mask=real, other=0)
    pb = tl.load(prefix + q, mask=real, other=0)
    tb = tl.load(tail + q, mask=real, other=0)
    physical = tl.where(t < length, pb + t, tb + t - length)
    physical = tl.where(real & (t < length + T), physical, 0)
    tl.store(output + i, physical, mask=i < count)


class PrefixKVPool(FixedPPKVPool):
    def __init__(self, layout, *, device="cuda", gpu_budget_bytes):
        estimate = layout.memory_bytes()
        if estimate["gpu_total"] > gpu_budget_bytes:
            raise ValueError("Prefix KV exceeds G")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Prefix KV requires CUDA")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        KVCache.__init__(
            self,
            size=layout.logical_capacity,
            page_size=1,
            dtype=torch.bfloat16,
            layer_num=layout.layer_num,
            device=str(device),
            enable_memory_saver=False,
            start_layer=layout.start_layer,
            end_layer=layout.start_layer + layout.layer_num,
            allocation_label="Fixed TP prefix",
        )
        if self.enable_custom_mem_pool:
            raise NotImplementedError("Custom pools unsupported")
        self.layout = layout
        self.head_num = layout.head_num
        self.head_dim = self.v_head_dim = layout.head_dim
        self.row_dim = self.v_row_dim = layout.head_num * layout.head_dim
        self.kv_cache_layout = "nhd"
        self.use_hnd = False
        self.device_module = torch.cuda
        self._mapping_stream = None
        self.allow_experimental_cuda_graph = False
        prefix, tail, rows = layout.tables()
        self._gpu_storage = torch.zeros(
            (2, rows, self.head_num, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.k_buffer = [self._gpu_storage[0]] * layout.layer_num
        self.v_buffer = [self._gpu_storage[1]] * layout.layer_num
        shape = (
            2,
            len(layout.selected),
            layout.shared_requests,
            layout.prefix_capacity,
            self.head_num,
            self.head_dim,
        )
        self._host_storage = torch.zeros(shape, dtype=self.dtype, pin_memory=True)
        self.host_index = {layer: i for i, layer in enumerate(layout.selected)}
        self._prefix = torch.tensor(prefix, dtype=torch.int32, device=self.device)
        self._tail = torch.tensor(tail, dtype=torch.int32, device=self.device)
        self.prompt_lengths = torch.full(
            (layout.request_count,),
            layout.prefix_capacity,
            dtype=torch.int32,
            device=self.device,
        )
        self._read_locations = torch.empty(
            layout.logical_capacity, dtype=torch.int32, device=self.device
        )
        self._write_locations = torch.empty(
            layout.logical_capacity, dtype=torch.int64, device=self.device
        )
        self._initialized = torch.cuda.Event()
        self._initialized.record()
        self._finalize_allocation_log(self.size)

    def _map(self, layer_id, logical, *, read):
        index = self.layout.layer_index(layer_id)
        if logical.device != torch.device(self.device) or logical.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Logical ids must be int32/int64 on the pool GPU")
        if read:
            if (
                logical.ndim != 2
                or logical.shape[0] > self.layout.request_count
                or logical.shape[1] > self.layout.max_tokens_per_request
            ):
                raise ValueError("Page table exceeds prefix workspace")
            columns = logical.shape[1]
            rs, cs = logical.stride()
            workspace = self._read_locations
        else:
            if logical.ndim != 1 or logical.numel() > self.layout.logical_capacity:
                raise ValueError("Write workspace exceeded")
            columns = 1
            rs = logical.stride(0)
            cs = 0
            workspace = self._write_locations
        self._eager_stream()
        out = workspace[: logical.numel()].view(logical.shape)
        if logical.numel():
            _map_prefix[(triton.cdiv(logical.numel(), 256),)](
                logical,
                self._prefix[index],
                self._tail[index],
                self.prompt_lengths,
                out,
                logical.numel(),
                columns,
                rs,
                cs,
                H=self.layout.max_tokens_per_request,
                B=self.layout.request_count,
                T=self.layout.tail_capacity,
                BLOCK=256,
                num_warps=4,
                debug=True,
            )
        return out

    def get_kv_size_bytes(self):
        return self._gpu_storage[0].nbytes, self._gpu_storage[1].nbytes

    def allocation_bytes(self):
        estimate = self.layout.memory_bytes()
        actual = self._gpu_storage.nbytes + sum(
            t.nbytes
            for t in (
                self._prefix,
                self._tail,
                self.prompt_lengths,
                self._read_locations,
                self._write_locations,
            )
        )
        assert (
            actual == estimate["gpu_total"]
            and self._host_storage.nbytes == estimate["host_total"]
        )
        return estimate

    def prefix_views(self, layer, request=None):
        i = self.layout.layer_index(layer)
        bank = self.layout.bank_for_layer[i]
        if bank < 0:
            raise ValueError("Normal layer has no shared prefix")
        p = self.layout.prefix_capacity
        x = self.layout.shared_requests
        start = 1 + bank * x * p
        end = start + x * p
        if request is not None:
            if not 0 <= request < x:
                raise ValueError("Request does not use shared prefix")
            start += request * p
            end = start + p
        host = self._host_storage[:, self.host_index[i]]
        if request is not None:
            host = host[:, request]
        return [
            (buf[start:end], host[c].reshape(-1, self.head_num, self.head_dim))
            for c, buf in enumerate(self.get_kv_buffer(layer))
        ]
