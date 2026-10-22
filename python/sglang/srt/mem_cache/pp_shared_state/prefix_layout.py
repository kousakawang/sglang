"""Fixed TP prefix banks; independent per-layer/request decode tails."""

from dataclasses import dataclass
from functools import cached_property


@dataclass(frozen=True)
class PrefixKVLayout:
    request_count: int
    shared_requests: int
    bank_for_layer: tuple
    prefix_capacity: int = 4097
    tail_capacity: int = 256
    head_num: int = 4
    head_dim: int = 128
    start_layer: int = 0

    def __post_init__(self):
        if not 0 < self.shared_requests <= self.request_count:
            raise ValueError("Invalid shared request count")
        if (
            min(self.prefix_capacity, self.tail_capacity, self.head_num, self.head_dim)
            <= 0
        ):
            raise ValueError("Capacities and KV shape must be positive")
        used = set(self.bank_for_layer) - {-1}
        if not used or used != set(range(max(used) + 1)):
            raise ValueError("Banks must be dense, nonnegative ids; -1 means normal")
        if any(self.bank_for_layer.count(k) < 2 for k in used):
            raise ValueError("Every prefix bank must be reused")

    @property
    def banks(self):
        return max(self.bank_for_layer) + 1

    @property
    def layer_num(self):
        return len(self.bank_for_layer)

    @property
    def max_tokens_per_request(self):
        return self.prefix_capacity + self.tail_capacity

    @property
    def logical_capacity(self):
        return self.request_count * self.max_tokens_per_request

    @property
    def slot_sizes(self):
        return (self.request_count,)

    @property
    def selected(self):
        return [i for i, k in enumerate(self.bank_for_layer) if k >= 0]

    def layer_index(self, layer):
        i = layer - self.start_layer
        if not 0 <= i < self.layer_num:
            raise IndexError(layer)
        return i

    def tables(self):
        p = self.prefix_capacity
        x = self.shared_requests
        b = self.request_count
        cursor = 1 + self.banks * x * p
        prefix = []
        tail = []
        for bank in self.bank_for_layer:
            row = []
            for q in range(b):
                if bank >= 0 and q < x:
                    row.append(1 + (bank * x + q) * p)
                else:
                    row.append(cursor)
                    cursor += p
            prefix.append(row)
            tail.append([cursor + q * self.tail_capacity for q in range(b)])
            cursor += b * self.tail_capacity
        return prefix, tail, cursor

    @cached_property
    def row_count(self):
        return self.tables()[2]

    def physical_rows(self, layer):
        return self.row_count

    def memory_bytes(self):
        rows = self.tables()[2]
        unit = 2 * self.head_num * self.head_dim * 2
        mapping = (
            self.layer_num * self.request_count * 8
            + self.request_count * 4
            + self.logical_capacity * 12
        )
        return dict(
            kv=rows * unit,
            mapping=mapping,
            gpu_total=rows * unit + mapping,
            host_total=len(self.selected)
            * self.shared_requests
            * self.prefix_capacity
            * unit,
            shared=self.banks * self.shared_requests * self.prefix_capacity * unit,
            tail=self.layer_num * self.request_count * self.tail_capacity * unit,
        )

    def logical_token(self, request, offset):
        if (
            not 0 <= request < self.request_count
            or not 0 <= offset < self.max_tokens_per_request
        ):
            raise ValueError("Logical position outside prefix/tail capacity")
        return 1 + request * self.max_tokens_per_request + offset
