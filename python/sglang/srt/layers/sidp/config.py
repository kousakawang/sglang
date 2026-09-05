from dataclasses import dataclass
from enum import Enum


class SidpPrefetchPolicy(str, Enum):
    """How one SiDP cycle orders its remote layer fills."""

    COMPUTE = "compute"
    STATIC_PEAK = "static_peak"
    DYNAMIC_OWNER = "dynamic_owner"


class SidpCopyBackend(str, Enum):
    """Data-movement implementation used by the cycle pipeline."""

    DMA = "dma"
    SM = "sm"


class SidpSlotSync(str, Enum):
    """RAW/WAR protocol for the two-cycle receive slots."""

    EVENT = "event"
    FLAG = "flag"


class SidpDynamicClaimOrder(str, Enum):
    """Priority used while dynamic_owner scans currently eligible owners."""

    ROTATING = "rotating"
    COMPUTE_PRIORITY = "compute_priority"


@dataclass
class SidpConfig:
    dp_size: int
    dp_rank: int
    k: int = 1
    cache_cycles: int = 2
    rdzv_port: int = 0
    rdzv_host: str = "127.0.0.1"
    num_layers: int = 0
    transfer_dtype: str = "same"
    enable_cycle_overlap: bool = False
    prefetch_policy: str = SidpPrefetchPolicy.COMPUTE.value
    copy_backend: str = SidpCopyBackend.DMA.value
    # ServerArgs resolves ``auto`` before constructing SidpConfig. The default
    # fixed compute-order DMA path uses generation flags; Event remains an
    # explicit compatibility/diagnostic mode.
    slot_sync: str = SidpSlotSync.FLAG.value
    # Fixed DMA can split every encoded component into an arbitrary positive
    # number of graph-stable byte ranges. Groups partition the cycle's ordered
    # remote layers before applying slice-major submission.
    dma_slices: int = 1
    dma_slice_groups: int = 1
    # ``rotating`` preserves the original fairness-oriented probe cursor.
    # ``compute_priority`` retries the earliest not-yet-filled layer first,
    # then falls through to later free owners rather than waiting in place.
    dynamic_claim_order: str = SidpDynamicClaimOrder.ROTATING.value
    # Effective decode mode after per-phase Graph resolution, not the legacy
    # CLI bool. Dynamic DMA supports Full decode Graph and eager prefill/fallback.
    disable_cuda_graph: bool = False
    # Validation-only control: keep the fixed-order SM copy backend but use
    # the legacy per-slot CUDA Event RAW/WAR protocol. This isolates the copy
    # backend cost from the generation-flag protocol used by normal SM modes.
    sm_use_event_sync: bool = False
    # Total CTAs launched by each SM-copy component kernel. Zero preserves the
    # bandwidth-oriented default (4 * device SM count); a positive value
    # throttles the copy kernel so model kernels retain more scheduler/SM room.
    sm_copy_ctas: int = 0
    # Compatibility input for out-of-tree callers. Runtime code uses the
    # resolved ``prefetch_policy`` above.
    enable_peak_shifting: bool = False
    enable_debug_logging: bool = False
    enable_graph_profiling: bool = False
    profile_dummy_compute: bool = False
    peak_sync_strategy: str = "none"
    peak_sync_min_raw_bs: int = 64
    peak_sync_max_replays: int = 0
    peak_sync_timeout_s: float = 30.0
    profile_sample_interval: int = 20
    profile_warmup_replays: int = 20
    profile_output_dir: str = "/tmp/sidp_profile"
