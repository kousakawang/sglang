"""Prefix-only transfers: prefill saves, decode restores; tails never move."""

import torch


class PrefixKVTransfer:
    def __init__(self, pool):
        self.pool = pool
        self.layout = pool.layout
        self.h = torch.cuda.Stream()
        self.d = torch.cuda.Stream()
        self.selected = self.layout.selected
        self.loaded = {i: torch.cuda.Event() for i in self.selected}
        self.read = {i: torch.cuda.Event() for i in self.selected}
        self.saved = {k: torch.cuda.Event() for k in range(self.layout.banks)}
        self.next = {}
        self.first = []
        for bank in range(self.layout.banks):
            uses = [i for i in self.selected if self.layout.bank_for_layer[i] == bank]
            self.first.append(uses[0])
            self.next.update(zip(uses, uses[1:]))
        self.pairs = {
            i: pool.prefix_views(i + self.layout.start_layer) for i in self.selected
        }
        self.request_pairs = {
            (i, q): pool.prefix_views(i + self.layout.start_layer, q)
            for i in self.selected
            for q in range(self.layout.shared_requests)
        }
        self.prefill_requests = []
        self.decode = False
        self.pending_banks = set()

    def prepare(self, positions, decode):
        if not decode:
            self.prefill_requests = [
                q for q in positions if q < self.layout.shared_requests
            ]

    def enqueue(self, i, dependency=None):
        with torch.cuda.stream(self.h):
            if dependency is not None:
                self.h.wait_event(dependency)
            for gpu, host in self.pairs[i]:
                gpu.copy_(host, non_blocking=True)
            self.loaded[i].record()

    def begin(self, decode):
        self.decode = decode
        if decode:
            self.h.wait_stream(torch.cuda.current_stream())
            for i in self.first:
                self.enqueue(i)
        else:
            self.pending_banks = set()
            self.d.wait_stream(torch.cuda.current_stream())

    def before_layer(self, i):
        if i not in self.loaded:
            return
        compute = torch.cuda.current_stream()
        if self.decode:
            compute.wait_event(self.loaded[i])
        elif self.prefill_requests:
            bank = self.layout.bank_for_layer[i]
            if bank in self.pending_banks:
                compute.wait_event(self.saved[bank])

    def after_layer(self, i):
        if i not in self.loaded:
            return
        if self.decode:
            self.read[i].record()
            if i in self.next:
                self.enqueue(self.next[i], self.read[i])
        elif self.prefill_requests:
            bank = self.layout.bank_for_layer[i]
            self.read[i].record()
            with torch.cuda.stream(self.d):
                self.d.wait_event(self.read[i])
                # Only this prefill's request rows: other bank rows can belong
                # to a different layer and must not overwrite its Host snapshot.
                for q in self.prefill_requests:
                    for gpu, host in self.request_pairs[i, q]:
                        host.copy_(gpu, non_blocking=True)
                self.saved[bank].record()
            self.pending_banks.add(bank)

    def end(self):
        torch.cuda.current_stream().wait_stream(self.h if self.decode else self.d)
