# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""P1 storage/mapping tests; copies below are fixtures, not a DMA scheduler."""

from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend,
    FlashAttentionMetadata,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
from sglang.srt.mem_cache.pp_shared_state.fixed_layout import FixedPPKVLayout
from sglang.srt.mem_cache.pp_shared_state.fixed_pool import FixedPPKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def make_pool(layout):
    budget = layout.memory_bytes()
    return FixedPPKVPool(
        layout,
        gpu_budget_bytes=budget["gpu_total"],
        host_budget_bytes=budget["host_total"],
    )


def make_layout():
    return FixedPPKVLayout(
        (2, 3),
        (0, 1, 2),
        19,
        2,
        64,
        start_layer=40,
        shared_budget_bytes=3 * 19 * 512 + 257,
    )


def logical_table(layout, slot, order, width):
    return torch.tensor(
        [
            [layout.logical_token(slot, request, t) for t in range(width)]
            for request in order
        ],
        device="cuda",
        dtype=torch.int32,
    )


def test_storage_aliases_pin_contiguity_and_accounting():
    layout = make_layout()
    pool = make_pool(layout)
    assert pool.allocation_bytes() == layout.memory_bytes()
    assert pool.shared_slack.nbytes == 257
    for buffers in (
        pool.k_buffer + pool.v_buffer,
        pool.host_k_buffer + pool.host_v_buffer,
    ):
        ranges = sorted(
            (t.data_ptr(), t.data_ptr() + t.nbytes) for t in buffers if t.numel()
        )
        assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
    layer_pointers = set()
    for layer in range(40, 43):
        k, v = pool.get_kv_buffer(layer)
        assert k.shape == (layout.physical_rows(layer), 2, 64)
        assert k.data_ptr() != v.data_ptr()
        layer_pointers.add(k.data_ptr())
        for request in range(2):
            a = pool.gpu_request_view(layer, 0, request)
            b = pool.gpu_request_view(layer, 1, request)
            shared = layout.is_shared(layer, 0, request)
            assert (a[0].data_ptr() == b[0].data_ptr()) == shared
            for view in a + b:
                assert view.is_contiguous()
            if shared:
                ha = pool.host_request_view(layer, 0, request)
                hb = pool.host_request_view(layer, 1, request)
                assert ha[0].data_ptr() != hb[0].data_ptr()
                assert all(t.is_pinned() and t.is_contiguous() for t in ha + hb)
                assert ha[1].data_ptr() != ha[0].data_ptr()
            else:
                with pytest.raises(ValueError, match="Normal"):
                    pool.host_request_view(layer, 0, request)
        # Consecutive shared request extents form one large contiguous span.
        x = layout.shared_requests_per_layer[layer - 40]
        if x > 1:
            for views in (pool.gpu_request_view, pool.host_request_view):
                a, _ = views(layer, 1, 0)
                b, _ = views(layer, 1, 1)
                assert a.data_ptr() + a.nbytes == b.data_ptr()
    assert len(layer_pointers) == 3


def test_all_normal_pool_has_no_host_allocation():
    layout = FixedPPKVLayout((2, 3), (0, 0), 7, 1, 64)
    pool = make_pool(layout)
    assert pool._host_storage.numel() == pool.shared_slack.numel() == 0
    assert pool.allocation_bytes()["host_total"] == 0
    table = logical_table(layout, 1, [2, 0, 1], 7)
    torch.testing.assert_close(pool.map_page_table(0, table), table, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mapping_strides_reordering_padding_and_workspace_reuse(dtype):
    layout = make_layout()
    pool = make_pool(layout)
    logical = logical_table(layout, 1, [2, 0, 1], 14).to(dtype)
    logical[1, 6] = 0
    logical = logical[:, ::2]  # Noncontiguous page table.
    original = logical.clone()
    read_ptr, write_ptr = None, None
    for layer in (40, 42, 41, 40):
        expected = torch.tensor(
            [
                [layout.physical_token(layer, t) for t in row]
                for row in logical.cpu().tolist()
            ],
            device="cuda",
            dtype=torch.int32,
        )
        mapped = pool.map_page_table(layer, logical)
        assert mapped.dtype == torch.int32
        torch.testing.assert_close(mapped, expected, rtol=0, atol=0)
        write = pool.map_write_locations(layer, logical[2, ::2])
        assert write.dtype == torch.int64
        torch.testing.assert_close(write, expected[2, ::2].long(), rtol=0, atol=0)
        torch.testing.assert_close(mapped, expected, rtol=0, atol=0)
        assert mapped.data_ptr() != write.data_ptr()
        if read_ptr is not None:
            assert mapped.data_ptr() == read_ptr
            assert write.data_ptr() == write_ptr
        read_ptr, write_ptr = mapped.data_ptr(), write.data_ptr()
    torch.testing.assert_close(original, logical, rtol=0, atol=0)
    assert pool.map_page_table(40, logical[:0]).shape == (0, 7)
    assert pool.map_write_locations(40, logical[0, :0]).numel() == 0


def test_writes_slot_switch_and_host_roundtrip_preserve_normal():
    layout = make_layout()
    pool = make_pool(layout)
    for layer in range(40, 43):
        snapshots = {}
        for slot, size in enumerate(layout.slot_sizes):
            table = logical_table(layout, slot, list(range(size)), 19)
            k = torch.randn(size * 19, 2, 64, device="cuda", dtype=torch.bfloat16)
            v = torch.randn_like(k)
            pool.set_kv_buffer(NS(layer_id=layer), KVWriteLoc(table.flatten()), k, v)
            for request in range(size):
                gpu = pool.gpu_request_view(layer, slot, request)
                expected = (
                    k[request * 19 : (request + 1) * 19],
                    v[request * 19 : (request + 1) * 19],
                )
                for got, want in zip(gpu, expected):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
                snapshots[slot, request] = tuple(t.clone() for t in expected)
                if layout.is_shared(layer, slot, request):
                    for host, source in zip(
                        pool.host_request_view(layer, slot, request), gpu
                    ):
                        host.copy_(source)
        for slot in (0, 1, 0):
            for request in range(layout.slot_sizes[slot]):
                gpu = pool.gpu_request_view(layer, slot, request)
                if layout.is_shared(layer, slot, request):
                    for target, host in zip(
                        gpu, pool.host_request_view(layer, slot, request)
                    ):
                        target.copy_(host)
                for got, want in zip(gpu, snapshots[slot, request]):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_budget_rejected_before_allocation_and_invalid_api_inputs():
    layout = make_layout()
    budget = layout.memory_bytes()
    allocated = torch.cuda.memory_allocated()
    for which in ("gpu", "host"):
        with pytest.raises(ValueError, match="budget"):
            FixedPPKVPool(
                layout,
                gpu_budget_bytes=budget["gpu_total"] - (which == "gpu"),
                host_budget_bytes=budget["host_total"] - (which == "host"),
            )
        assert torch.cuda.memory_allocated() == allocated
    pool = make_pool(layout)
    table = logical_table(layout, 0, [0, 1], 3)
    for bad in (table.cpu(), table.float(), table.flatten(), table.expand(4, -1, -1)):
        with pytest.raises(ValueError):
            pool.map_page_table(40, bad)
    with pytest.raises(ValueError):
        pool.get_key_buffer(39)
    with pytest.raises(ValueError):
        pool.gpu_request_view(40, 0, 0, 0, 20)
    data = torch.zeros(6, 2, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="BF16"):
        pool.set_kv_buffer(NS(layer_id=40), table.flatten(), data.float(), data)
    with pytest.raises(NotImplementedError):
        pool.set_kv_buffer(
            NS(layer_id=40), KVWriteLoc(table.flatten(), table.flatten()), data, data
        )
    pool.map_page_table(40, table)
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(
        RuntimeError, match="one forward stream"
    ):
        pool.map_page_table(40, table)


def make_backend(pool, layout):
    args = ServerArgs(
        model_path="dummy",
        disable_cuda_graph=True,
        disable_radix_cache=True,
        enable_deterministic_inference=True,
    )
    get_context().set_server_args(args)
    runner = NS(
        sliding_window_size=None,
        device="cuda",
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=None,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="bfloat16",
        page_size=1,
        is_draft_worker=False,
        req_to_token_pool=NS(size=layout.request_count, req_to_token=None),
        ps=NS(attn_cp_size=1, tp_size=1),
        server_args=args,
        model_config=NS(
            is_encoder_decoder=False,
            context_len=layout.max_tokens_per_request + 2,
            attention_arch=AttentionArch.MHA,
            is_local_attention_model=False,
            head_dim=layout.head_dim,
            hf_text_config=NS(num_attention_heads=4),
            get_num_kv_heads=lambda tp: layout.head_num,
        ),
    )
    backend = FlashAttentionBackend(runner, fa_impl_ver=3)
    if getattr(pool, "requires_layerwise_indices", False):
        assert backend.max_context_len == layout.max_tokens_per_request
    return backend


def dense_attention(q, k, v, query_start):
    # Independent float32 reference, including grouped-query and causal masking.
    kh = k.float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    vh = v.float().repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    logits = torch.einsum("qhd,khd->hqk", q.float(), kh) * q.shape[-1] ** -0.5
    mask = torch.arange(k.shape[0], device=q.device)[None, :] > (
        query_start + torch.arange(q.shape[0], device=q.device)[:, None]
    )
    return torch.einsum(
        "hqk,khd->qhd", logits.masked_fill(mask, -torch.inf).softmax(-1), vh
    )


def test_real_fa3_prefill_and_growing_decode_match_native_pool_and_dense_reference():
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("FA3 requires SM90")
    torch.manual_seed(29)
    layout = make_layout()
    shared = make_pool(layout)
    native = MHATokenToKVPool(
        size=layout.logical_capacity,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=3,
        device="cuda",
        enable_memory_saver=False,
        start_layer=40,
        end_layer=43,
        enable_alt_stream=False,
    )
    backends = [make_backend(p, layout) for p in (shared, native)]
    prefix = {
        (s, r): 5 + r * 3 for s, n in enumerate(layout.slot_sizes) for r in range(n)
    }
    for step in range(4):
        for slot in (0, 1):
            # Reorder requests; mapping cannot assume batch row == request position.
            order = list(reversed(range(layout.slot_sizes[slot])))
            lengths = [prefix[slot, r] + step for r in order]
            qlens = lengths if step == 0 else [1] * len(order)
            logical = logical_table(layout, slot, order, max(lengths))
            for row, length in enumerate(lengths):
                logical[row, length:] = 0
            original = logical.clone()
            locations = torch.cat(
                [
                    (
                        logical[row, 0:length]
                        if step == 0
                        else logical[row, length - 1 : length]
                    )
                    for row, length in enumerate(lengths)
                ]
            ).long()
            qcu = [0]
            for length in qlens:
                qcu.append(qcu[-1] + length)
            kcu = [0]
            for length in lengths:
                kcu.append(kcu[-1] + length)
            metadata = FlashAttentionMetadata(
                page_table=logical,
                cache_seqlens_int32=torch.tensor(
                    lengths, device="cuda", dtype=torch.int32
                ),
                cu_seqlens_q=torch.tensor(qcu, device="cuda", dtype=torch.int32),
                cu_seqlens_k=torch.tensor(kcu, device="cuda", dtype=torch.int32),
                max_seq_len_q=max(qlens),
                max_seq_len_k=max(lengths),
            )
            batch = NS(
                forward_mode=ForwardMode.EXTEND if step == 0 else ForwardMode.DECODE,
                spec_info=None,
                out_cache_loc=locations,
                batch_size=len(order),
                attn_cp_metadata=None,
            )
            for backend in backends:
                backend.forward_metadata = metadata
            for layer_id in range(40, 43):
                layer = RadixAttention(4, 64, 64**-0.5, 2, layer_id)
                # Explicit synchronous fixture restoration. P1 has no DMA orchestration.
                if step:
                    for row, request in enumerate(order):
                        if layout.is_shared(layer_id, slot, request):
                            for gpu, host in zip(
                                shared.gpu_request_view(
                                    layer_id, slot, request, 0, lengths[row] - 1
                                ),
                                shared.host_request_view(
                                    layer_id, slot, request, 0, lengths[row] - 1
                                ),
                            ):
                                gpu.copy_(host)
                q = torch.randn(sum(qlens), 4, 64, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(sum(qlens), 2, 64, device="cuda", dtype=torch.bfloat16)
                v = torch.randn_like(k)
                outputs = []
                for backend in backends:
                    fn = backend.forward_extend if step == 0 else backend.forward_decode
                    outputs.append(fn(q, k, v, layer, batch).view_as(q))
                torch.testing.assert_close(
                    outputs[0], outputs[1], rtol=0.005, atol=0.005
                )
                for row, request in enumerate(order):
                    indices = logical[row, : lengths[row]].long()
                    nk, nv = native.get_kv_buffer(layer_id)
                    expected = dense_attention(
                        q[qcu[row] : qcu[row + 1]],
                        nk[indices],
                        nv[indices],
                        lengths[row] - qlens[row],
                    )
                    torch.testing.assert_close(
                        outputs[0][qcu[row] : qcu[row + 1]].float(),
                        expected,
                        rtol=0.015,
                        atol=0.015,
                    )
                    gpu = shared.gpu_request_view(
                        layer_id, slot, request, 0, lengths[row]
                    )
                    for got, want in zip(gpu, (nk[indices], nv[indices])):
                        torch.testing.assert_close(got, want, rtol=0, atol=0)
                    if layout.is_shared(layer_id, slot, request):
                        for host, source in zip(
                            shared.host_request_view(
                                layer_id, slot, request, 0, lengths[row]
                            ),
                            gpu,
                        ):
                            host.copy_(source)
                torch.testing.assert_close(logical, original, rtol=0, atol=0)


def test_backend_rejects_unsupported_attention_mode():
    layout = make_layout()
    backend = make_backend(make_pool(layout), layout)
    layer = RadixAttention(4, 64, 64**-0.5, 2, 40)
    batch = NS(spec_info=None, forward_mode=ForwardMode.DECODE)
    for field, value in (("fa_impl_ver", 4), ("attn_cp_size", 2), ("has_swa", True)):
        old = getattr(backend, field)
        setattr(backend, field, value)
        with pytest.raises(NotImplementedError, match="plain decoder"):
            backend._fixed_pp_pool_for_forward(layer, batch)
        setattr(backend, field, old)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
