"""Cheap model outputs for measuring the native scheduler, after full warmup."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
_runtime_forward = ContextVar("scheduler_accelerator_forward", default=False)


def configure_scheduler_accelerator(runner):
    runner.scheduler_accelerator_active = False
    if not envs.SGLANG_SCHEDULER_ACCELERATOR.get():
        return
    args = runner.server_args
    if (
        runner.device != "cuda"
        or any(
            getattr(args, name) != 1
            for name in ("tp_size", "pp_size", "dp_size", "dcp_size", "nnodes")
        )
        or args.speculative_algorithm is not None
        or args.enable_lora
        or args.is_embedding
        or args.disaggregation_mode != "null"
        or args.tokenizer_worker_num != 1
        or args.enable_return_hidden_states
        or args.return_hidden_states_mode is not None
        or envs.SGLANG_RUST_SERVER.get()
        or not getattr(runner.model.forward, "supports_scheduler_accelerator", False)
    ):
        raise ValueError(
            "SGLANG_SCHEDULER_ACCELERATOR currently requires Qwen3.5 MoE, CUDA, "
            "TP=PP=DP=DCP=1 and the HTTP server with one tokenizer worker; "
            "speculation, LoRA, embeddings and hidden-state outputs are unsupported."
        )
    logger.info(
        "Scheduler accelerator: full model initialization; "
        "runtime activation follows server warmup"
    )


@contextmanager
def scheduler_accelerator_runtime():
    # Only the live eager dispatch enters this scope. Capture and its warmups
    # call model.forward outside it, including a later graph recapture.
    token = _runtime_forward.set(True)
    try:
        yield
    finally:
        _runtime_forward.reset(token)


def accelerate_forward(full_forward):
    @wraps(full_forward)
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        get_embedding=False,
        pp_proxy_tensors=None,
        **kwargs,
    ):
        if not _runtime_forward.get():
            return full_forward(
                self,
                input_ids,
                positions,
                forward_batch,
                get_embedding=get_embedding,
                pp_proxy_tensors=pp_proxy_tensors,
                **kwargs,
            )

        import torch

        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        if (
            get_embedding
            or forward_batch.return_logprob
            or forward_batch.capture_hidden_mode
            or forward_batch.contains_mm_inputs()
            or forward_batch.forward_mode
            not in (
                ForwardMode.EXTEND,
                ForwardMode.MIXED,
                ForwardMode.DECODE,
                ForwardMode.IDLE,
            )
        ):
            raise ValueError(
                "Scheduler accelerator supports ordinary text generation without "
                "logprob/hidden-state outputs only."
            )
        # One row per request, not per prefill token. Use finite FP32 logits,
        # as the normal logits processor does, and retain native sampling.
        # Each call owns its output: overlap sampling may still use the prior one.
        logits = torch.full(
            (forward_batch.batch_size, self.logits_processor.vocab_size),
            -1.0e4,
            dtype=torch.float32,
            device=input_ids.device,
        )
        logits[:, 0] = 0
        return LogitsProcessorOutput(next_token_logits=logits)

    forward.supports_scheduler_accelerator = True
    return forward
