#!/usr/bin/env python3
"""Master-switch, no-import, invalid-mode, and non-winner closed-AOT routing checks."""
import os
import subprocess
import sys
from common import REPO, emit, profile_kernels, require_cuda, set_mode
import torch

MODE = "b" if "mode_b" in str(REPO) else "a"


def subprocess_import(value):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "python")
    env["SGLANG_OPT_MODE"] = value
    code = (
        "import sys, sglang; "
        "assert not any('sglang.srt.layers.optimization.implementations' in name for name in sys.modules); "
        "print('off-no-winner-import-ok')"
    )
    return subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True)


def main():
    off = subprocess_import("off")
    assert off.returncode == 0, off.stderr
    invalid = subprocess_import("not-a-mode")
    assert invalid.returncode != 0 and "SGLANG_OPT_MODE" in invalid.stderr
    other = "b" if MODE == "a" else "a"
    wrong_branch = subprocess_import(other)
    assert wrong_branch.returncode != 0 and "SGLANG_OPT_MODE" in wrong_branch.stderr
    details = {"off_no_import": off.stdout.strip(), "invalid_exit": invalid.returncode,
               "wrong_branch_mode": other, "wrong_branch_exit": wrong_branch.returncode}
    if MODE == "b":
        require_cuda()
        # No Mode B MM winner: even an exact Mode A shape remains original closed AOT.
        set_mode("b")
        import sglang  # noqa: F401
        assert not hasattr(torch.mm, "_sglang_opt_original")
        a = torch.randn(8192, 2560, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(160, 2560, device="cuda", dtype=torch.bfloat16)
        expected = (a.float() @ weight.T.float()).to(torch.bfloat16)
        actual = torch.mm(a, weight.T)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        names = profile_kernels(lambda: torch.mm(a, weight.T))
        assert not any("_gemm_kernel" in name for name in names), names
        details["mode_b_mm"] = {"route": "original_closed_aot", "kernels": names}
        # No Mode B sum-reduce winner: accepted Mode A rows stay on S3 JIT.
        from sglang.kernels.ops.moe import moe_sum_reduce
        x = torch.randn(8192, 10, 2560, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(8192, 2560, device="cuda", dtype=torch.bfloat16)
        def invoke():
            moe_sum_reduce(x, out, 1.0)
            return out
        reference = x.float().sum(dim=1).to(torch.bfloat16)
        torch.testing.assert_close(invoke(), reference, rtol=2e-2, atol=2e-2)
        names = profile_kernels(invoke)
        assert any("moe_sum_reduce" in name for name in names), names
        assert not any("sum_reduce_narrow_kernel" in name for name in names), names
        details["mode_b_sum_reduce"] = {"route": "original_s3_jit", "kernels": names}
    emit("s6.master_switch_and_fallback_routing", [details])


if __name__ == "__main__":
    main()
