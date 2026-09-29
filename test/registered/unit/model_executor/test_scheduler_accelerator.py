"""Lifecycle and output-contract checks without allocating a full model."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.scheduler_accelerator import (
    accelerate_forward,
    configure_scheduler_accelerator,
    scheduler_accelerator_runtime,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class Model:
    def __init__(self):
        self.logits_processor = SimpleNamespace(vocab_size=32)
        self.full_calls = 0

    @accelerate_forward
    def forward(self, input_ids, positions, forward_batch, **kwargs):
        self.full_calls += 1
        return "full-model"


def batch(mode=ForwardMode.EXTEND, size=2):
    return SimpleNamespace(
        forward_mode=mode,
        batch_size=size,
        return_logprob=False,
        capture_hidden_mode=None,
        contains_mm_inputs=lambda: False,
        global_num_tokens_cpu=None,
    )


class TestSchedulerAccelerator(unittest.TestCase):
    def test_initialization_and_recapture_use_full_model(self):
        model = Model()
        ids = torch.zeros(17, dtype=torch.int64)
        self.assertEqual(model.forward(ids, ids, batch()), "full-model")
        with scheduler_accelerator_runtime():
            result = model.forward(ids, ids, batch())
        self.assertEqual(result.next_token_logits.shape, (2, 32))
        self.assertEqual(model.full_calls, 1)
        # A direct capture/warmup call remains full after runtime has begun.
        self.assertEqual(model.forward(ids, ids, batch()), "full-model")
        self.assertEqual(model.full_calls, 2)

    def test_logits_contract_and_overlap_ownership(self):
        model = Model()
        ids = torch.zeros(17, dtype=torch.int64)
        with scheduler_accelerator_runtime():
            a = model.forward(ids, ids, batch()).next_token_logits
            b = model.forward(ids, ids, batch(ForwardMode.DECODE)).next_token_logits
            empty = model.forward(ids[:0], ids[:0], batch(ForwardMode.IDLE, 0))
        self.assertEqual(a.dtype, torch.float32)
        self.assertEqual(a.device, ids.device)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue((a.argmax(-1) == 0).all())
        a.fill_(123)
        self.assertFalse(torch.equal(a, b))
        self.assertEqual(empty.next_token_logits.shape, (0, 32))
        self.assertEqual(model.full_calls, 0)

    def test_unsupported_request_fails_and_restores_full_path(self):
        model = Model()
        ids = torch.zeros(1, dtype=torch.int64)
        for key, value in (
            ("return_logprob", True),
            ("capture_hidden_mode", 1),
            ("contains_mm_inputs", lambda: True),
            ("forward_mode", ForwardMode.TARGET_VERIFY),
        ):
            request = batch()
            setattr(request, key, value)
            with self.subTest(key=key):
                with self.assertRaises(ValueError), scheduler_accelerator_runtime():
                    model.forward(ids, ids, request)
                self.assertEqual(model.forward(ids, ids, batch()), "full-model")

    def test_disabled_mode_does_not_restrict_other_models(self):
        runner = SimpleNamespace()
        with envs.SGLANG_SCHEDULER_ACCELERATOR.override(False):
            configure_scheduler_accelerator(runner)
        self.assertFalse(runner.scheduler_accelerator_active)

    def test_enabled_mode_waits_for_warmup_and_rejects_unsupported_model(self):
        args = SimpleNamespace(
            tp_size=1,
            pp_size=1,
            dp_size=1,
            dcp_size=1,
            nnodes=1,
            speculative_algorithm=None,
            enable_lora=False,
            is_embedding=False,
            disaggregation_mode="null",
            tokenizer_worker_num=1,
            enable_return_hidden_states=False,
            return_hidden_states_mode=None,
        )
        runner = SimpleNamespace(device="cuda", server_args=args, model=Model())
        with envs.SGLANG_SCHEDULER_ACCELERATOR.override(True):
            configure_scheduler_accelerator(runner)
            self.assertFalse(runner.scheduler_accelerator_active)
            runner.model = SimpleNamespace(forward=lambda: None)
            with self.assertRaises(ValueError):
                configure_scheduler_accelerator(runner)

    def test_full_forward_keeps_positional_proxy_argument(self):
        proxy = object()
        full = Mock(return_value="full-model")
        decorated = accelerate_forward(full)
        model, ids, request = Model(), torch.zeros(1), batch()
        self.assertEqual(
            decorated(model, ids, ids, request, False, proxy), "full-model"
        )
        self.assertIs(full.call_args.kwargs["pp_proxy_tensors"], proxy)

    def test_both_graph_paths_are_bypassed_without_dropping_runners(self):
        from sglang.srt.model_executor import model_runner as module

        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            with self.subTest(mode=mode):
                decode = Mock()
                prefill = Mock()
                result = object()
                runner = SimpleNamespace(
                    scheduler_accelerator_active=True,
                    device="cuda",
                    decode_cuda_graph_runner=decode,
                    prefill_cuda_graph_runner=prefill,
                    hisparse_coordinator=None,
                    eager_runner=Mock(),
                    _prepare_eager_forward_batch=Mock(),
                    _maybe_execute_deferred_mamba_cow_and_clear=Mock(),
                )
                runner.eager_runner.execute.return_value = result
                with (
                    patch.object(module, "has_forward_context", return_value=True),
                    patch.object(module, "get_global_dwdp_manager", return_value=None),
                ):
                    output = module.ModelRunner._forward_raw(runner, batch(mode), None)
                self.assertIs(output.logits_output, result)
                self.assertFalse(output.can_run_graph)
                decode.execute.assert_not_called()
                prefill.execute.assert_not_called()
                self.assertIs(runner.decode_cuda_graph_runner, decode)
                self.assertIs(runner.prefill_cuda_graph_runner, prefill)
                runner._prepare_eager_forward_batch.assert_called_once()
                runner._maybe_execute_deferred_mamba_cow_and_clear.assert_called_once()


if __name__ == "__main__":
    unittest.main()
