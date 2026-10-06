# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
"""CPU-only fixed request/layer address plan for the PP2 eager prototype."""

from dataclasses import dataclass


def _integer(name: str, value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class FixedPPKVLayout:
    slot_sizes: tuple[int, int]
    shared_requests_per_layer: tuple[int, ...]
    max_tokens_per_request: int
    head_num: int
    head_dim: int
    start_layer: int = 0
    shared_budget_bytes: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "slot_sizes", tuple(self.slot_sizes))
        object.__setattr__(
            self, "shared_requests_per_layer", tuple(self.shared_requests_per_layer)
        )
        if len(self.slot_sizes) != 2:
            raise ValueError("The fixed prototype requires exactly two PP slots")
        for size in self.slot_sizes:
            _integer("slot size", size, 1)
        for name in ("max_tokens_per_request", "head_num", "head_dim"):
            _integer(name, getattr(self, name), 1)
        _integer("start_layer", self.start_layer)
        if not self.shared_requests_per_layer:
            raise ValueError("At least one local layer is required")
        for count in self.shared_requests_per_layer:
            _integer("shared request count", count)
            if count > min(self.slot_sizes):
                raise ValueError("Shared request count exceeds a slot's request count")
        if self.logical_capacity + 1 > 2**31 - 1:
            raise ValueError("Logical and physical token indices must fit int32")
        if self.shared_budget_bytes is None:
            object.__setattr__(self, "shared_budget_bytes", self.shared_used_bytes)
        _integer("shared_budget_bytes", self.shared_budget_bytes)
        if self.shared_budget_bytes < self.shared_used_bytes:
            raise ValueError("Shared budget is smaller than the fixed layout")

    @property
    def layer_num(self):
        return len(self.shared_requests_per_layer)

    @property
    def request_count(self):
        return sum(self.slot_sizes)

    @property
    def logical_capacity(self):
        return self.request_count * self.max_tokens_per_request

    @property
    def token_bytes(self):
        # BF16 K and V, with equal head dimensions.
        return 2 * 2 * self.head_num * self.head_dim

    @property
    def shared_used_bytes(self):
        return (
            sum(self.shared_requests_per_layer)
            * self.max_tokens_per_request
            * self.token_bytes
        )

    def layer_index(self, layer_id: int):
        _integer("layer_id", layer_id)
        index = layer_id - self.start_layer
        if not 0 <= index < self.layer_num:
            raise ValueError(f"Layer {layer_id} is outside this rank")
        return index

    def request_index(self, slot: int, request: int):
        _integer("slot", slot)
        _integer("request", request)
        if slot >= len(self.slot_sizes) or request >= self.slot_sizes[slot]:
            raise ValueError("Request position is outside this slot")
        return sum(self.slot_sizes[:slot]) + request

    def validate_range(self, start: int, end: int):
        _integer("start", start)
        _integer("end", end)
        if not start <= end <= self.max_tokens_per_request:
            raise ValueError("Token range exceeds the reserved request extent")

    def logical_token(self, slot: int, request: int, token: int):
        _integer("token", token)
        if token >= self.max_tokens_per_request:
            raise ValueError("Token offset exceeds the reserved request extent")
        return (
            1 + self.request_index(slot, request) * self.max_tokens_per_request + token
        )

    def is_shared(self, layer_id: int, slot: int, request: int):
        self.request_index(slot, request)
        return request < self.shared_requests_per_layer[self.layer_index(layer_id)]

    def normal_requests(self, layer_id: int):
        count = self.shared_requests_per_layer[self.layer_index(layer_id)]
        return self.request_count - len(self.slot_sizes) * count

    def physical_rows(self, layer_id: int):
        count = self.shared_requests_per_layer[self.layer_index(layer_id)]
        return (
            1 + (self.normal_requests(layer_id) + count) * self.max_tokens_per_request
        )

    def gpu_base(self, layer_id: int, slot: int, request: int):
        self.request_index(slot, request)
        shared = self.shared_requests_per_layer[self.layer_index(layer_id)]
        if request < shared:
            physical_request = self.normal_requests(layer_id) + request
        else:
            physical_request = sum(size - shared for size in self.slot_sizes[:slot])
            physical_request += request - shared
        return 1 + physical_request * self.max_tokens_per_request

    def host_base(self, layer_id: int, slot: int, request: int):
        if not self.is_shared(layer_id, slot, request):
            raise ValueError("Normal requests have no Host KV allocation")
        shared = self.shared_requests_per_layer[self.layer_index(layer_id)]
        return (slot * shared + request) * self.max_tokens_per_request

    def physical_token(self, layer_id: int, logical_token: int):
        self.layer_index(layer_id)
        _integer("logical_token", logical_token)
        if logical_token == 0:
            return 0
        if logical_token > self.logical_capacity:
            raise ValueError("Logical token is outside the fixed request extents")
        request, offset = divmod(logical_token - 1, self.max_tokens_per_request)
        slot = 0 if request < self.slot_sizes[0] else 1
        request -= sum(self.slot_sizes[:slot])
        return self.gpu_base(layer_id, slot, request) + offset

    def base_table(self):
        return tuple(
            tuple(
                self.gpu_base(layer, slot, request)
                for slot, size in enumerate(self.slot_sizes)
                for request in range(size)
            )
            for layer in range(self.start_layer, self.start_layer + self.layer_num)
        )

    def memory_bytes(self):
        normal = (
            sum(
                self.normal_requests(layer)
                for layer in range(self.start_layer, self.start_layer + self.layer_num)
            )
            * self.max_tokens_per_request
            * self.token_bytes
        )
        sink = self.layer_num * self.token_bytes
        slack = self.shared_budget_bytes - self.shared_used_bytes
        # int32 bases/read table and int64 write locations, preallocated once.
        bases = self.layer_num * self.request_count * 4
        workspace = max(self.slot_sizes) * self.max_tokens_per_request * (4 + 8)
        return dict(
            normal=normal,
            shared_used=self.shared_used_bytes,
            shared_slack=slack,
            shared_reserved=self.shared_budget_bytes,
            sink=sink,
            mapping=bases + workspace,
            gpu_total=normal + self.shared_budget_bytes + sink + bases + workspace,
            host_total=len(self.slot_sizes) * self.shared_used_bytes,
        )
