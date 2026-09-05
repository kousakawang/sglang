"""Generation-flag RAW/WAR for fixed-order DMA without dynamic-owner state."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.sidp import (
    load_sidp_sm_copy_module,
    publish_generation,
    reset_forward_state,
    wait_generation,
)
from sglang.srt.layers.sidp.scheduler import (
    contiguous_slice_groups,
    cycle_fill_generation,
    cycle_reuse_requirement,
    dma_slice_ranges,
)

if TYPE_CHECKING:
    from sglang.srt.layers.sidp.sidp_manager import SidpManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DmaCopyFragment:
    """One graph-stable contiguous memcpy node."""

    source_ptr: int
    destination_ptr: int
    nbytes: int


@dataclass(frozen=True)
class DmaLayerSlicePlan:
    """All encoded components of one layer, partitioned by logical slice."""

    layer_id: int
    slot: int
    total_nbytes: int
    slices: tuple[tuple[DmaCopyFragment, ...], ...]


class SidpFixedDmaFlagBackend:
    """Keep fixed DMA copies while replacing per-slot Events with generations.

    This deliberately does not inherit ``SidpCycleBackend``: fixed DMA has no
    runtime-selected source, so it must not allocate owner-control state, raw
    IPC mappings, indirect copy descriptors, or dynamic profiling traces.
    """

    BACKOFF_NS = 500
    DEVICE_TIMEOUT_S = 30
    SMALL_DMA_FRAGMENT_BYTES = 32 * 1024 * 1024

    def __init__(self, manager: SidpManager):
        self.manager = manager
        self.device = torch.cuda.current_device()
        num_slots = manager._cycle_cache_depth * len(manager._remote_positions)
        if num_slots <= 0:
            raise RuntimeError("SiDP fixed DMA flag backend requires remote slots")

        properties = torch.cuda.get_device_properties(self.device)
        # torch reports clock_rate in kHz, i.e. cycles per millisecond.
        self.timeout_clocks = int(
            properties.clock_rate * 1000 * self.DEVICE_TIMEOUT_S
        )
        self.fill_gen = torch.empty(num_slots, dtype=torch.int32, device=self.device)
        self.comp_gen = torch.empty(num_slots, dtype=torch.int32, device=self.device)
        self.error_state = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._cycle_groups = self._build_cycle_groups()

        # Compile/load before model CUDA Graph capture starts.
        load_sidp_sm_copy_module()
        reset_forward_state(self.fill_gen, self.comp_gen, 0, self.error_state)
        torch.cuda.current_stream().synchronize()

    def _build_cycle_groups(
        self,
    ) -> dict[int, tuple[tuple[DmaLayerSlicePlan, ...], ...]]:
        manager = self.manager
        cycle_groups = {}
        small_fragments: list[tuple[int, str, int, int]] = []
        max_copy_nodes = 0

        for cycle, layer_ids in manager._cycle_layers.items():
            layer_plans = []
            copy_nodes = 0
            for layer_id in layer_ids:
                slot = manager._layer_to_slot[layer_id]
                per_slice: list[list[DmaCopyFragment]] = [
                    [] for _ in range(manager.dma_slices)
                ]
                total_nbytes = 0
                for param_name, source in manager.peer_views[layer_id].items():
                    destination = manager._transfer_buffers[slot][param_name]
                    if set(source.extra_tensors) != set(destination.extra_tensors):
                        raise RuntimeError(
                            "SiDP DMA slice extra-buffer schema mismatch: "
                            f"layer={layer_id}, param={param_name}"
                        )
                    components = [
                        ("<main>", source.tensor, destination.tensor),
                        *(
                            (
                                name,
                                source_tensor,
                                destination.extra_tensors[name],
                            )
                            for name, source_tensor in source.extra_tensors.items()
                        ),
                    ]
                    for component_name, source_tensor, destination_tensor in components:
                        if destination_tensor.nbytes < source_tensor.nbytes:
                            raise RuntimeError(
                                "SiDP DMA slice destination is smaller than source: "
                                f"layer={layer_id}, param={param_name}, "
                                f"component={component_name}, "
                                f"source={source_tensor.nbytes}, "
                                f"destination={destination_tensor.nbytes}"
                            )
                        total_nbytes += source_tensor.nbytes
                        ranges = dma_slice_ranges(
                            source_tensor.nbytes, manager.dma_slices
                        )
                        for slice_index, (start, end) in enumerate(ranges):
                            fragment_nbytes = end - start
                            if (
                                manager.dma_slices > 1
                                and fragment_nbytes < self.SMALL_DMA_FRAGMENT_BYTES
                            ):
                                small_fragments.append(
                                    (
                                        layer_id,
                                        f"{param_name}:{component_name}",
                                        slice_index,
                                        fragment_nbytes,
                                    )
                                )
                            # An overly large user-selected slice count may
                            # produce empty logical ranges. They need no memcpy
                            # node; the final layer publish still happens only
                            # after all non-empty ranges in the ordered plan.
                            if fragment_nbytes == 0:
                                continue
                            per_slice[slice_index].append(
                                DmaCopyFragment(
                                    source_ptr=source_tensor.data_ptr() + start,
                                    destination_ptr=(
                                        destination_tensor.data_ptr() + start
                                    ),
                                    nbytes=fragment_nbytes,
                                )
                            )
                            copy_nodes += 1
                layer_plans.append(
                    DmaLayerSlicePlan(
                        layer_id=layer_id,
                        slot=slot,
                        total_nbytes=total_nbytes,
                        slices=tuple(tuple(items) for items in per_slice),
                    )
                )
            cycle_groups[cycle] = tuple(
                contiguous_slice_groups(layer_plans, manager.dma_slice_groups)
            )
            max_copy_nodes = max(max_copy_nodes, copy_nodes)

        if manager.dma_slices > 1 and manager.dp_rank == 0:
            if small_fragments:
                minimum = min(item[3] for item in small_fragments)
                examples = ", ".join(
                    f"layer={layer}/{component}/slice={slice_index}:"
                    f"{nbytes / (1024 * 1024):.2f}MiB"
                    for layer, component, slice_index, nbytes in small_fragments[:4]
                )
                logger.warning(
                    "SiDP DMA slicing produced %d logical component fragments "
                    "below 32 MiB (minimum=%.2f MiB; examples: %s). Small DMA "
                    "nodes may reduce copy-engine efficiency.",
                    len(small_fragments),
                    minimum / (1024 * 1024),
                    examples,
                )
            logger.warning(
                "SiDP fixed DMA slicing is enabled: slices=%d, groups=%d, "
                "maximum copy nodes per cycle=%d. This is an opt-in "
                "communication-dominant workload optimization.",
                manager.dma_slices,
                manager.dma_slice_groups,
                max_copy_nodes,
            )
        return cycle_groups

    def reset_forward(self, *, cycle_zero_resident: bool) -> None:
        resident_slots = (
            len(self.manager._remote_positions) if cycle_zero_resident else 0
        )
        reset_forward_state(
            self.fill_gen, self.comp_gen, resident_slots, self.error_state
        )

    def wait_layer(self, layer_id: int) -> None:
        cycle = layer_id // self.manager.dp_size
        if cycle == 0:
            return
        wait_generation(
            self.fill_gen,
            self.manager._layer_to_slot[layer_id],
            cycle_fill_generation(cycle, self.manager._cycle_cache_depth),
            self.BACKOFF_NS,
            self.timeout_clocks,
            self.error_state,
        )

    def record_consumed(self, layer_id: int) -> None:
        cycle = layer_id // self.manager.dp_size
        publish_generation(
            self.comp_gen,
            self.manager._layer_to_slot[layer_id],
            cycle_fill_generation(cycle, self.manager._cycle_cache_depth),
        )

    def enqueue_cycle(
        self,
        cycle: int,
        *,
        target_fill_gen: int | None = None,
        required_comp_gen: int | None = None,
    ) -> None:
        if target_fill_gen is None:
            target_fill_gen = cycle_fill_generation(
                cycle, self.manager._cycle_cache_depth
            )
        if required_comp_gen is None:
            required_comp_gen = cycle_reuse_requirement(
                cycle, self.manager._cycle_cache_depth
            )

        with torch.cuda.stream(self.manager.comm_stream):
            for group in self._cycle_groups[cycle]:
                for slice_index in range(self.manager.dma_slices):
                    for layer_plan in group:
                        if slice_index == 0:
                            # WAR is per slot generation, not per fragment.
                            # Once the old reader is done, every slice may
                            # overwrite its disjoint byte range in stream order.
                            wait_generation(
                                self.comp_gen,
                                layer_plan.slot,
                                required_comp_gen,
                                self.BACKOFF_NS,
                                self.timeout_clocks,
                                self.error_state,
                            )
                            if self.manager._graph_profiler is not None:
                                self.manager._graph_profiler.record_copy_start(
                                    layer_plan.layer_id,
                                    layer_plan.total_nbytes,
                                    self.manager.comm_stream,
                                )
                        for fragment in layer_plan.slices[slice_index]:
                            self.manager.memcpy.async_copy(
                                fragment.destination_ptr,
                                fragment.source_ptr,
                                fragment.nbytes,
                                self.manager.comm_stream.cuda_stream,
                            )
                        if slice_index == self.manager.dma_slices - 1:
                            if self.manager._graph_profiler is not None:
                                self.manager._graph_profiler.record_copy_end(
                                    layer_plan.layer_id, self.manager.comm_stream
                                )
                            # RAW is published only after every main/extra
                            # fragment of this layer. Earlier fragments may be
                            # interleaved with other owners in the same group.
                            publish_generation(
                                self.fill_gen,
                                layer_plan.slot,
                                target_fill_gen,
                            )

    def trace_snapshot(self) -> None:
        return None

    def debug_validate_cycle(self, cycle: int) -> None:
        """Sample-check the setup-time cycle-zero DMA result."""
        for layer_id in self.manager._cycle_layers[cycle]:
            slot = self.manager._layer_to_slot[layer_id]
            for param_name, source in self.manager.peer_views[layer_id].items():
                destination = self.manager._transfer_buffers[slot][param_name]
                pairs = [("<main>", source.tensor, destination.tensor)]
                pairs.extend(
                    (
                        name,
                        source.extra_tensors[name],
                        destination.extra_tensors[name],
                    )
                    for name in sorted(source.extra_tensors)
                )
                for component_name, source_tensor, destination_tensor in pairs:
                    count = source_tensor.numel()
                    indices = sorted(
                        {
                            0,
                            min(1, count - 1),
                            count // 2,
                            max(0, count - 2),
                            count - 1,
                        }
                    )
                    expected = source_tensor.flatten()[indices].to(self.device)
                    actual = destination_tensor.flatten()[indices]
                    if not torch.equal(expected, actual):
                        raise RuntimeError(
                            "SiDP fixed DMA flag setup validation mismatch: "
                            f"rank={self.manager.dp_rank}, cycle={cycle}, "
                            f"layer={layer_id}, param={param_name}, "
                            f"component={component_name}"
                        )
