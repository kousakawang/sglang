"""Request-position binding for fixed TP cohorts; refill/retract unsupported."""

import torch
from sglang.srt.mem_cache.pp_shared_state.fixed_allocator import FixedPPKVAllocator


class PrefixKVAllocator(FixedPPKVAllocator):
    def clear(self):
        if self.used:
            raise RuntimeError("Cannot reset prefix cohort with live tokens")
        self.positions = {}
        self.next_position = 0
        self.lengths = {}

    def allocate_fixed_extend(self, batch):
        if any(batch.prefix_lens):
            raise NotImplementedError("Prefix prototype requires full prefill")
        if self.next_position + len(batch.reqs) > self.layout.request_count:
            raise RuntimeError("Prefix cohort full; flush before refill")
        loc = []
        for req, length, extend in zip(
            batch.reqs, batch.seq_lens_cpu.tolist(), batch.extend_lens
        ):
            if req.rid in self.positions or length != extend:
                raise RuntimeError("Repeated/chunked prefill unsupported")
            if not 0 < length <= self.layout.prefix_capacity:
                raise ValueError("Input exceeds prefix capacity")
            q = self.next_position
            self.next_position += 1
            self.positions[req.rid] = q
            self.lengths[q] = length
            self._kvcache.prompt_lengths[q].fill_(length)
            base = self.layout.logical_token(q, 0)
            loc.extend(range(base, base + length))
        self.used += len(loc)
        return torch.tensor(loc, dtype=torch.int64, device=self.device)

    def allocate_fixed_decode(self, batch, token_per_req):
        if token_per_req != 1:
            raise NotImplementedError("Single-token decode only")
        loc = []
        for req, length in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
            q = self.position(req)
            if (
                not self.lengths[q]
                <= length
                < self.lengths[q] + self.layout.tail_capacity
            ):
                raise ValueError("Decode exceeds private tail capacity")
            loc.append(self.layout.logical_token(q, length))
        self.used += len(loc)
        if self.used > self.size:
            raise RuntimeError("Prefix logical capacity exceeded")
        return torch.tensor(loc, dtype=torch.int64, device=self.device)
