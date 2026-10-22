"""Real FA3 + asynchronous bank reuse + resident tail + fixed Graph checks."""

from types import SimpleNamespace as NS
import pytest
import torch
from test_fixed_pp_kv_pool import make_backend, dense_attention
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionMetadata
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pp_shared_state.prefix_layout import PrefixKVLayout
from sglang.srt.mem_cache.pp_shared_state.prefix_pool import PrefixKVPool
from sglang.srt.mem_cache.pp_shared_state.prefix_allocator import PrefixKVAllocator
from sglang.srt.mem_cache.pp_shared_state.prefix_transfer import PrefixKVTransfer
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def setup_pool():
    layout = PrefixKVLayout(3, 2, (0, 1, 0, 1, -1, 0), 8, 4, 2, 64)
    pool = PrefixKVPool(layout, gpu_budget_bytes=layout.memory_bytes()["gpu_total"])
    return layout, pool


def test_allocation_aliases_tails_and_request_boundaries():
    layout, pool = setup_pool()
    allocator = PrefixKVAllocator(pool)
    assert pool.allocation_bytes() == layout.memory_bytes()
    assert pool._host_storage.is_pinned()
    p, t, rows = layout.tables()
    assert p[0][:2] == p[2][:2] == p[5][:2]
    assert p[0][2] != p[2][2]
    tails = [set(range(base, base + 4)) for layer in t for base in layer]
    assert sum(map(len, tails)) == len(set().union(*tails))
    reqs = [NS(rid=str(q)) for q in range(3)]
    lengths = [5, 7, 8]
    batch = NS(
        reqs=reqs,
        prefix_lens=[0] * 3,
        seq_lens_cpu=torch.tensor(lengths),
        extend_lens=lengths,
    )
    loc = allocator.allocate_fixed_extend(batch)
    dec = allocator.allocate_fixed_decode(batch, 1)
    for i in range(6):
        mapped = pool.map_write_locations(i, dec).cpu().tolist()
        assert mapped == t[i]  # actual prompt boundary, not prefix_capacity
    with pytest.raises(RuntimeError, match="full"):
        allocator.allocate_fixed_extend(batch)
    batch.seq_lens_cpu += 4
    with pytest.raises(ValueError, match="tail"):
        allocator.allocate_fixed_decode(batch, 1)
    allocator.free(loc)
    allocator.free(dec)
    allocator.clear()
    assert allocator.available_size() == layout.logical_capacity


def test_fa3_prefill_decode_matches_native_and_dense_reference():
    torch.manual_seed(57)
    layout, pool = setup_pool()
    transfer = PrefixKVTransfer(pool)
    native = MHATokenToKVPool(
        size=layout.logical_capacity,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=64,
        layer_num=6,
        device="cuda",
        enable_memory_saver=False,
        enable_alt_stream=False,
    )
    backends = [make_backend(p, layout) for p in (pool, native)]
    lengths = [5, 7, 8]
    pool.prompt_lengths.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
    calls = [(0, [q]) for q in range(3)] + [(step, [2, 0, 1]) for step in range(1, 5)]
    host_snapshot = None
    for step, order in calls:
        lens = [lengths[q] + step for q in order]
        qlens = lens if step == 0 else [1] * len(order)
        table = torch.tensor(
            [
                [layout.logical_token(q, t) if t < n else 0 for t in range(max(lens))]
                for q, n in zip(order, lens)
            ],
            device="cuda",
            dtype=torch.int32,
        )
        original = table.clone()
        locations = torch.cat(
            [
                table[row, :n] if step == 0 else table[row, n - 1 : n]
                for row, n in enumerate(lens)
            ]
        ).long()
        qcu = [0]
        kcu = [0]
        for qn, kn in zip(qlens, lens):
            qcu.append(qcu[-1] + qn)
            kcu.append(kcu[-1] + kn)
        meta = FlashAttentionMetadata(
            page_table=table,
            cache_seqlens_int32=torch.tensor(lens, device="cuda", dtype=torch.int32),
            cu_seqlens_q=torch.tensor(qcu, device="cuda", dtype=torch.int32),
            cu_seqlens_k=torch.tensor(kcu, device="cuda", dtype=torch.int32),
            max_seq_len_q=max(qlens),
            max_seq_len_k=max(lens),
        )
        batch = NS(
            forward_mode=ForwardMode.EXTEND if step == 0 else ForwardMode.DECODE,
            spec_info=None,
            out_cache_loc=locations,
            batch_size=len(order),
            attn_cp_metadata=None,
        )
        for backend in backends:
            backend.forward_metadata = meta
        transfer.prepare(order, step > 0)
        transfer.begin(step > 0)
        for i in range(6):
            transfer.before_layer(i)
            layer = RadixAttention(4, 64, 64**-0.5, 2, i)
            q = torch.randn(sum(qlens), 4, 64, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(sum(qlens), 2, 64, device="cuda", dtype=torch.bfloat16)
            v = torch.randn_like(k)
            outputs = []
            for backend in backends:
                fn = backend.forward_extend if step == 0 else backend.forward_decode
                outputs.append(fn(q, k, v, layer, batch).view_as(q))
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0.005, atol=0.005)
            mapped = pool.map_page_table(i, table)
            nk, nv = native.get_kv_buffer(i)
            pk, pv = pool.get_kv_buffer(i)
            for row, n in enumerate(lens):
                ids = table[row, :n].long()
                physical = mapped[row, :n].long()
                torch.testing.assert_close(pk[physical], nk[ids], rtol=0, atol=0)
                torch.testing.assert_close(pv[physical], nv[ids], rtol=0, atol=0)
                ref = dense_attention(
                    q[qcu[row] : qcu[row + 1]], nk[ids], nv[ids], n - qlens[row]
                )
                torch.testing.assert_close(
                    outputs[0][qcu[row] : qcu[row + 1]].float(),
                    ref,
                    rtol=0.015,
                    atol=0.015,
                )
            transfer.after_layer(i)
        transfer.end()
        torch.cuda.synchronize()
        torch.testing.assert_close(table, original, rtol=0, atol=0)
        if step == 0 and order == [2]:
            host_snapshot = pool._host_storage.clone()
        elif step:
            torch.testing.assert_close(
                pool._host_storage, host_snapshot, rtol=0, atol=0
            )  # no decode D2H


def test_graph_replays_real_prefix_and_dynamic_private_tail():
    layout, pool = setup_pool()
    pool.allow_experimental_cuda_graph = True
    transfer = PrefixKVTransfer(pool)
    pool.prompt_lengths.fill_(5)
    for i in layout.selected:
        for c in range(2):
            pool._host_storage[c, pool.host_index[i]].fill_(i + c + 1)
    loc = torch.tensor([layout.logical_token(0, 5)], device="cuda", dtype=torch.int64)
    table = torch.tensor(
        [[layout.logical_token(0, t) for t in range(6)]],
        device="cuda",
        dtype=torch.int32,
    )
    values = torch.full((1, 2, 64), 23, device="cuda", dtype=torch.bfloat16)
    sums = torch.empty((6,), device="cuda", dtype=torch.float32)

    def forward():
        transfer.begin(True)
        for i in range(6):
            transfer.before_layer(i)
            pool.set_kv_buffer(NS(layer_id=i), loc, values, values)
            mapped = pool.map_page_table(i, table)
            torch.sum(
                pool.get_key_buffer(i)[mapped.long()].float(),
                dim=(0, 1, 2, 3),
                out=sums[i],
            )
            transfer.after_layer(i)
        transfer.end()

    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for cohort, prompt in enumerate((5, 7)):
        # The captured mapping must reload actual input lengths after a flush.
        pool.prompt_lengths.fill_(prompt)
        values.fill_(23 + cohort)
        for i in range(6):
            base = layout.tables()[1][i][0]
            pool.get_key_buffer(i)[base : base + 4].zero_()
        for step in range(4):
            # Addresses are fixed; Host contents and new-token location change.
            loc.fill_(layout.logical_token(0, prompt + step))
            table[0, 5] = loc[0]
            for i in layout.selected:
                pool._host_storage[0, pool.host_index[i]].fill_(10 + i + step)
            graph.replay()
            torch.cuda.synchronize()
            for i in layout.selected:
                assert sums[i].item() == (5 * (10 + i + step) + 23 + cohort) * 128
                base = layout.tables()[1][i][0]
                assert bool(
                    (
                        pool.get_key_buffer(i)[base : base + step + 1] == 23 + cohort
                    ).all()
                )
