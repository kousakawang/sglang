"""Fixed-cohort logical token allocator; no admission, migration or refill."""

import torch

from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator


class FixedPPKVAllocator(BaseTokenToKVPoolAllocator):
    def __init__(self, pool):
        super().__init__(pool.size, 1, pool.dtype, pool.device, pool, False)
        self.layout = pool.layout
        self.used = 0
        self.clear()

    def clear(self):
        if self.used:
            raise RuntimeError("Cannot reset fixed PP positions with live KV tokens")
        self.positions = {}
        self.next_position = [0, 0]
        self.current_slot = None

    def available_size(self):
        return self.size - self.used

    def alloc(self, need_size):
        raise RuntimeError("Fixed PP requires request-aware token allocation")

    def free(self, indices):
        # Positions stay reserved until the entire cohort finishes and flushes.
        # Native ChunkCache owns token lifetimes; only its count is needed here.
        self.used -= indices.numel()
        if self.used < 0:
            raise RuntimeError("Fixed PP token accounting underflow")

    def free_group_begin(self):
        pass

    def free_group_end(self):
        pass

    def position(self, req):
        return self.positions[req.rid]

    def allocate_fixed_extend(self, batch):
        slot = self.current_slot
        if slot not in (0, 1):
            raise RuntimeError("Select the runtime PP slot before allocating")
        if any(batch.prefix_lens):
            raise NotImplementedError("Fixed cohort supports full prefill only")
        count = len(batch.reqs)
        if self.next_position[slot] + count > self.layout.slot_sizes[slot]:
            raise RuntimeError("Fixed cohort is full; refill requires a cohort reset")
        lengths = batch.seq_lens_cpu.tolist()
        locations = []
        for req, length, extend in zip(batch.reqs, lengths, batch.extend_lens):
            if req.rid in self.positions or length != extend:
                raise RuntimeError("Fixed PP does not support chunked/repeated prefill")
            self.layout.validate_range(0, length)
            request = self.next_position[slot]
            self.next_position[slot] += 1
            self.positions[req.rid] = (slot, request)
            base = self.layout.logical_token(slot, request, 0)
            locations.extend(range(base, base + length))
        self.used += len(locations)
        return torch.tensor(locations, dtype=torch.int64, device=self.device)

    def allocate_fixed_decode(self, batch, token_per_req):
        if token_per_req != 1:
            raise NotImplementedError("Fixed PP supports single-token decode only")
        locations = []
        for req, length in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
            slot, request = self.position(req)
            if slot != self.current_slot:
                raise RuntimeError("Request moved between fixed PP slots")
            locations.append(self.layout.logical_token(slot, request, length))
        self.used += len(locations)
        if self.used > self.size:
            raise RuntimeError("Fixed PP logical capacity exceeded")
        return torch.tensor(locations, dtype=torch.int64, device=self.device)
