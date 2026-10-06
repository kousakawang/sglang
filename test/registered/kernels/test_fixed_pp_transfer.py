from types import SimpleNamespace as NS

import pytest
import torch
from test_fixed_pp_kv_pool import logical_table, make_layout, make_pool

from sglang.srt.mem_cache.pp_shared_state.fixed_allocator import FixedPPKVAllocator
from sglang.srt.mem_cache.pp_shared_state.fixed_transfer import FixedPPKVTransfer
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_fixed_allocator_cohort_binding_growth_and_reset():
    pool = make_pool(make_layout())
    allocator = FixedPPKVAllocator(pool)
    locs = []
    for slot, count in enumerate(pool.layout.slot_sizes):
        allocator.current_slot = slot
        reqs = [NS(rid=f"s{slot}r{r}") for r in range(count)]
        batch = NS(
            reqs=reqs,
            prefix_lens=[0] * count,
            extend_lens=[7] * count,
            seq_lens_cpu=torch.tensor([7] * count),
        )
        loc = allocator.allocate_fixed_extend(batch)
        torch.testing.assert_close(
            loc,
            logical_table(pool.layout, slot, list(range(count)), 7).flatten().long(),
        )
        locs.append(loc)
        decode = allocator.allocate_fixed_decode(batch, 1)
        assert decode.cpu().tolist() == [
            pool.layout.logical_token(slot, r, 7) for r in range(count)
        ]
        locs.append(decode)
        allocator.current_slot = 1 - slot
        with pytest.raises(RuntimeError, match="moved"):
            allocator.allocate_fixed_decode(batch, 1)
    assert allocator.available_size() == allocator.size - 40
    with pytest.raises(RuntimeError, match="live"):
        allocator.clear()
    for loc in locs:
        allocator.free(loc)
    allocator.clear()
    assert allocator.available_size() == allocator.size
    assert allocator.next_position == [0, 0]


def test_eager_async_copies_restore_history_save_tail_and_preserve_other_states():
    layout = make_layout()
    pool = make_pool(layout)
    transfer = FixedPPKVTransfer(pool)
    expected = {}
    checks = []
    for step in range(4):
        for slot, count in enumerate(layout.slot_sizes):
            length = 7 + step
            transfer.prepare([(slot, r, length) for r in range(count)], decode=step > 0)
            transfer.begin(step > 0)
            for index in range(3):
                layer = 40 + index
                transfer.before_layer(index)
                for request in range(count):
                    gpu = pool.gpu_request_view(layer, slot, request)
                    for component, value in enumerate(gpu):
                        key = (layer, slot, request, component)
                        if step:
                            checks.append(
                                torch.eq(value[: length - 1], expected[key]).all()
                            )
                        start = 0 if step == 0 else length - 1
                        value[start:length].fill_(
                            10 * slot + 3 * index + request + component + step
                        )
                        expected[key] = value[:length].clone()
                transfer.after_layer(index)
            transfer.end()
    torch.cuda.synchronize()
    assert all(bool(check) for check in checks)
    for key, want in expected.items():
        layer, slot, request, component = key
        if layout.is_shared(layer, slot, request):
            host = pool.host_request_view(layer, slot, request)[component]
            torch.testing.assert_close(
                host[: want.shape[0]], want.cpu(), rtol=0, atol=0
            )


def test_two_graphs_fixed_host_banks_and_dma_replay():
    layout = make_layout()
    pool = make_pool(layout)
    pool.allow_experimental_cuda_graph = True
    transfer = FixedPPKVTransfer(pool, graph_approx=True, graph_prefetch_tokens=8)
    for key, values in transfer.host_views.items():
        for value in values:
            value.fill_(key[1] + 1)
    graphs = []
    tables = []
    checks = [torch.empty((), dtype=torch.int64, device="cuda") for _ in range(2)]
    for slot in (0, 1):
        transfer.capture_slot = slot
        table = logical_table(layout, slot, list(range(layout.slot_sizes[slot])), 8)
        tables.append(table)

        def forward():
            transfer.begin(True)
            for index in range(3):
                transfer.before_layer(index)
                pool.map_page_table(40 + index, table)
                if index == 1:
                    gpu = pool.gpu_request_view(41, slot, 0)[0]
                    torch.sum(
                        gpu[:7], dim=(0, 1, 2), dtype=torch.int64, out=checks[slot]
                    )
                transfer.after_layer(index)
            transfer.end()

        forward()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()
        graphs.append(graph)
    transfer.capture_slot = None
    for _ in range(5):
        graphs[0].replay()
        graphs[1].replay()
    torch.cuda.synchronize()
    assert int(checks[0]) == 7 * 2 * 64
    assert int(checks[1]) == 2 * 7 * 2 * 64
