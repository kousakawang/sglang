"""Task-local CUDA extension loader with source-identity cache keys."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time

import torch
from torch.utils.cpp_extension import load


def load_cuda(stem: str):
    source = Path(__file__).with_name(f"{stem}.cu")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    name = f"s5_t006_{stem}_{digest}"
    build_root = Path(os.environ.get(
        "S5_T006_BUILD_ROOT", str(Path(__file__).parents[1] / "cache" / "torch")
    ))
    build_dir = build_root / name
    build_dir.mkdir(parents=True, exist_ok=True)
    library = build_dir / f"{name}.so"
    cold = not library.exists()
    started = time.monotonic()
    module = load(
        name=name,
        sources=[str(source)],
        build_directory=str(build_dir),
        extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
        verbose=False,
    )
    elapsed = time.monotonic() - started
    return module, {
        "module": name,
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "build_dir": str(build_dir),
        "cold_build": cold,
        "load_seconds": elapsed,
        "torch_version": torch.__version__,
    }
