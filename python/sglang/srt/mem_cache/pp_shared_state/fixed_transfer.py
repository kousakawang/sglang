"""Per-layer real KV copies for the fixed PP2 performance prototype."""

import torch


class FixedPPKVTransfer:
    def __init__(self, pool, *, graph_approx=False, graph_prefetch_tokens=4225):
        self.pool = pool
        self.layout = pool.layout
        self.graph_approx = graph_approx
        self.graph_prefetch_tokens = graph_prefetch_tokens
        self.layout.validate_range(0, graph_prefetch_tokens if graph_approx else 0)
        self.h = torch.cuda.Stream()
        self.d = torch.cuda.Stream()
        self.loaded = [torch.cuda.Event() for _ in range(self.layout.layer_num)]
        self.computed = [torch.cuda.Event() for _ in range(self.layout.layer_num)]
        self.capture_slot = None
        self.entries = []
        self.decode = False
        self.active = False
        self.gpu_views = {}
        self.host_views = {}
        for index, count in enumerate(self.layout.shared_requests_per_layer):
            layer = self.layout.start_layer + index
            for slot in (0, 1):
                for request in range(count):
                    key = (index, slot, request)
                    self.gpu_views[key] = pool.gpu_request_view(layer, slot, request)
                    self.host_views[key] = pool.host_request_view(layer, slot, request)

    def prepare(self, entries, *, decode):
        """Entries are (slot, position, current KV length including new token)."""
        for slot, request, length in entries:
            self.layout.request_index(slot, request)
            self.layout.validate_range(0, length)
        if len({e[0] for e in entries}) > 1:
            raise RuntimeError("A fixed PP forward cannot mix slots")
        self.entries = entries
        self.decode = decode

    def begin(self, decode):
        self.active = bool(self.entries) or self.capture_slot is not None
        if not self.active:
            return
        self.decode = decode
        self.copies = [[] for _ in range(self.layout.layer_num)]
        if decode and self.graph_approx:
            slot = (
                self.capture_slot
                if self.capture_slot is not None
                else self.entries[0][0]
            )
            for i, count in enumerate(self.layout.shared_requests_per_layer):
                for request in range(count):
                    self.copies[i].append((slot, request, self.graph_prefetch_tokens))
        else:
            for i, count in enumerate(self.layout.shared_requests_per_layer):
                self.copies[i] = [e for e in self.entries if e[1] < count]
        compute = torch.cuda.current_stream()
        self.h.wait_stream(compute)
        self.d.wait_stream(compute)
        if decode:
            with torch.cuda.stream(self.h):
                for i, entries in enumerate(self.copies):
                    for slot, request, length in entries:
                        history = length if self.graph_approx else length - 1
                        for gpu, host in zip(
                            self.gpu_views[i, slot, request],
                            self.host_views[i, slot, request],
                        ):
                            gpu[:history].copy_(host[:history], non_blocking=True)
                    if entries:
                        self.loaded[i].record()

    def before_layer(self, index):
        if self.active and self.decode and self.copies[index]:
            torch.cuda.current_stream().wait_event(self.loaded[index])

    def after_layer(self, index):
        if not self.active or not self.copies[index]:
            return
        self.computed[index].record()
        with torch.cuda.stream(self.d):
            self.d.wait_event(self.computed[index])
            for slot, request, length in self.copies[index]:
                start = length - 1 if self.decode else 0
                for gpu, host in zip(
                    self.gpu_views[index, slot, request],
                    self.host_views[index, slot, request],
                ):
                    host[start:length].copy_(gpu[start:length], non_blocking=True)

    def end(self):
        if self.active:
            compute = torch.cuda.current_stream()
            compute.wait_stream(self.h)
            compute.wait_stream(self.d)
