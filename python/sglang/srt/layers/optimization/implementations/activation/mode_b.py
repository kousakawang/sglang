"""Independent unified Mode B entry for all T006 row counts."""
from __future__ import annotations

from .jit_loader import load_cuda

_MODULE = None
BUILD = None
_UNIFIED_CONFIG = 6


def _module():
    global _MODULE, BUILD
    if _MODULE is None:
        _MODULE, BUILD = load_cuda("mode_b")
    return _MODULE


def run_with_config(op_name, x, out, expert_ids, expert_step, config):
    if op_name != "silu":
        raise ValueError("Mode B supports only silu")
    return _module().run(x, out, expert_ids, expert_step, config)


def run_activation_filtered_mode_b(op_name, x, out, expert_ids, expert_step):
    if op_name != "silu" or expert_step != 1:
        raise ValueError("outside Mode B support domain")
    if x.shape[-1] != 1280 or out.shape != (x.shape[0], 640):
        raise ValueError("outside Mode B support domain")
    _module().run(x, out, expert_ids, expert_step, _UNIFIED_CONFIG)
    return out
