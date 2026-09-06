"""Forward-boundary rendezvous for SiDP Direction A dynamic nptr (Phase 2b).

The coordinated device barrier needs every participating member to agree, each
forward, on how many members will arrive (nptr). Members are independent
processes with no shared clock, so this is a host-side consensus taken at the
one point every member already passes each iteration: right after the scheduler
decides this iteration's batch. Each member votes decode(1)/idle(0); the live
participant count is the sum. Only decode voters run the forward + barrier (which
waits for exactly that many arrivals), so a member that just hit EOS removes
itself by voting 0 -- an explicit exit, never a guess.

Deadlock-free by unconditional all-vote
---------------------------------------
Once coordinated mode is on, EVERY member votes EVERY scheduler iteration and
waits for ALL members' votes for that round. Because everyone always votes, the
per-member round counter never drifts: ``wait(all)`` blocks a fast member until
the slowest has voted for the same round. (This is the proven ForceSyncStrategy
mechanism; its only flaw was idle ranks dropping out -- here idle ranks vote 0.)
A scheduler loop keeps returning to this point even after its requests hit EOS
(batch=None just routes to the idle branch and loops again), so an exited member
keeps voting 0 until new work arrives.

Cost: members keep voting even when the whole cohort is idle. To avoid a busy
CPU spin, the caller sleeps briefly after an all-zero round (handled by the
scheduler's idle path); the rendezvous itself only adds one set + one wait per
iteration, which is negligible next to a forward.

Consensus rides the existing SiDP TCPStore (member 0 is master). Keys:
    sidp/coord/vote/{round}/{rank} -> member r's vote (0/1) for this round
    sidp/coord/nptr/{round}        -> member 0's authoritative live nptr
"""

from __future__ import annotations

from datetime import timedelta


class CoordRendezvous:
    """Per-forward decode/idle consensus that yields the live barrier nptr."""

    def __init__(
        self,
        *,
        store,
        member_rank: int,
        world_size: int,
        timeout_s: float = 30.0,
    ) -> None:
        self.store = store
        self.rank = member_rank
        self.world = world_size
        self.timeout = timedelta(seconds=timeout_s)
        # Monotonic round counter, kept aligned across members by wait(all).
        self._round = 0
        self.last_round = -1  # round used by the most recent rendezvous() call

    def _get_int(self, key: str) -> int:
        raw = self.store.get(key)
        return int(raw.decode() if isinstance(raw, bytes) else raw)

    def rendezvous(self, wants_forward: bool) -> tuple[bool, int]:
        """Reach consensus for this forward boundary.

        Returns ``(participate, live_nptr)``:
          * ``participate`` -- whether THIS member should run its forward now.
          * ``live_nptr``   -- members that will arrive at the barrier this round
            (>=1 when participate is True). 0 means the whole cohort is idle.

        Must be called every scheduler iteration by every member while
        coordinated mode is on, so round numbers stay aligned.
        """
        rnd = self._round
        self.last_round = rnd  # expose the round used (read-only, for observers)
        vote = 1 if wants_forward else 0
        self.store.set(f"sidp/coord/vote/{rnd}/{self.rank}", str(vote))
        keys = [f"sidp/coord/vote/{rnd}/{r}" for r in range(self.world)]
        try:
            self.store.wait(keys, self.timeout)
        except RuntimeError as exc:
            raise RuntimeError(
                f"SiDP rendezvous: member {self.rank} timed out at round {rnd} "
                f"waiting for all {self.world} votes"
            ) from exc

        nptr_key = f"sidp/coord/nptr/{rnd}"
        if self.rank == 0:
            total = sum(
                self._get_int(f"sidp/coord/vote/{rnd}/{r}")
                for r in range(self.world)
            )
            self.store.set(nptr_key, str(total))
        else:
            self.store.wait([nptr_key], self.timeout)
        live = self._get_int(nptr_key)

        self._round = rnd + 1
        # A member only participates in the barrier if it is forwarding; live is
        # the number of forwarding members this round (what the barrier waits on).
        return (wants_forward and live > 0, live)
