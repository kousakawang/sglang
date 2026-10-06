# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0
import dataclasses
import random
import unittest

from sglang.srt.mem_cache.pp_shared_state.fixed_layout import FixedPPKVLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestFixedPPKVLayout(unittest.TestCase):
    def test_mixed_placement_aliases_only_across_slots(self):
        layout = FixedPPKVLayout((2, 3), (0, 1, 2), 5, 1, 2, start_layer=40)
        for layer in range(40, 43):
            occupied = {}
            for slot, count in enumerate(layout.slot_sizes):
                for request in range(count):
                    physical = []
                    for token in range(5):
                        logical = layout.logical_token(slot, request, token)
                        address = layout.physical_token(layer, logical)
                        self.assertGreater(address, 0)
                        self.assertLess(address, layout.physical_rows(layer))
                        physical.append(address)
                        if address in occupied:
                            old_slot, old_request, old_token = occupied[address]
                            self.assertNotEqual(slot, old_slot)
                            self.assertEqual((request, token), (old_request, old_token))
                            self.assertTrue(layout.is_shared(layer, slot, request))
                        occupied[address] = (slot, request, token)
                    self.assertEqual(
                        physical, list(range(physical[0], physical[0] + 5))
                    )
            self.assertEqual(len(occupied), layout.physical_rows(layer) - 1)
            self.assertEqual(layout.physical_token(layer, 0), 0)
        self.assertNotEqual(layout.gpu_base(40, 0, 0), layout.gpu_base(41, 0, 0))

    def test_host_is_independent_and_only_shared(self):
        layout = FixedPPKVLayout((2, 3), (1,), 5, 1, 2)
        self.assertEqual(layout.gpu_base(0, 0, 0), layout.gpu_base(0, 1, 0))
        self.assertEqual(layout.host_base(0, 0, 0), 0)
        self.assertEqual(layout.host_base(0, 1, 0), 5)
        with self.assertRaisesRegex(ValueError, "Normal"):
            layout.host_base(0, 1, 1)

    def test_exact_budget_includes_sink_metadata_and_unused_shared(self):
        layout = FixedPPKVLayout((2, 3), (0, 1, 2), 5, 1, 2, shared_budget_bytes=160)
        self.assertEqual(
            layout.memory_bytes(),
            dict(
                normal=360,
                shared_used=120,
                shared_slack=40,
                shared_reserved=160,
                sink=24,
                mapping=240,
                gpu_total=784,
                host_total=240,
            ),
        )

    def test_all_normal_has_no_host_or_shared_storage(self):
        layout = FixedPPKVLayout((1, 2), (0, 0), 7, 2, 4)
        self.assertEqual(layout.shared_budget_bytes, 0)
        self.assertEqual(layout.memory_bytes()["host_total"], 0)
        self.assertEqual(layout.physical_rows(0), layout.logical_capacity + 1)

    def test_invalid_layouts_and_boundaries(self):
        base = dict(
            slot_sizes=(2, 3),
            shared_requests_per_layer=(1,),
            max_tokens_per_request=5,
            head_num=1,
            head_dim=2,
        )
        for change in (
            dict(slot_sizes=(2,)),
            dict(slot_sizes=(0, 3)),
            dict(shared_requests_per_layer=()),
            dict(shared_requests_per_layer=(-1,)),
            dict(shared_requests_per_layer=(3,)),
            dict(shared_requests_per_layer=(True,)),
            dict(max_tokens_per_request=0),
            dict(head_num=-1),
            dict(start_layer=-1),
            dict(shared_budget_bytes=39),
            dict(shared_budget_bytes=1.5),
            dict(max_tokens_per_request=2**31),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                FixedPPKVLayout(**(base | change))
        layout = FixedPPKVLayout(**base)
        for call in (
            lambda: layout.logical_token(2, 0, 0),
            lambda: layout.logical_token(0, 2, 0),
            lambda: layout.logical_token(0, 0, 5),
            lambda: layout.physical_token(0, -1),
            lambda: layout.physical_token(0, 26),
            lambda: layout.gpu_base(1, 0, 0),
            lambda: layout.validate_range(4, 6),
            lambda: layout.validate_range(4, 3),
        ):
            with self.assertRaises(ValueError):
                call()
        layout.validate_range(5, 5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            layout.start_layer = 2

    def test_qwen25_frozen_budget(self):
        rank0 = [0] + [2] * 37 + [0, 0]
        rank0[16] = 3
        rank1 = [0] + [2] * 38 + [0]
        for layer in (6, 23, 34):
            rank1[layer] = 1
        for rank, x, b, state in (
            (0, rank0, 1390731264, 7987789824),
            (1, rank1, 1337241600, 8005619712),
        ):
            layout = FixedPPKVLayout(
                (6, 7),
                tuple(x),
                4353,
                8,
                128,
                start_layer=rank * 40,
                shared_budget_bytes=b,
            )
            sizes = layout.memory_bytes()
            self.assertEqual(sizes["normal"] + sizes["shared_reserved"], state)
            self.assertLess(sizes["gpu_total"], 8022589440)

    def test_randomized_address_coverage(self):
        rng = random.Random(17)
        for _ in range(30):
            slots = (rng.randint(1, 7), rng.randint(1, 7))
            x = tuple(rng.randint(0, min(slots)) for _ in range(4))
            layout = FixedPPKVLayout(slots, x, rng.randint(1, 17), 1, 2)
            for layer in range(4):
                physical = {
                    layout.physical_token(layer, t)
                    for t in range(layout.logical_capacity + 1)
                }
                self.assertEqual(physical, set(range(layout.physical_rows(layer))))


if __name__ == "__main__":
    unittest.main()
