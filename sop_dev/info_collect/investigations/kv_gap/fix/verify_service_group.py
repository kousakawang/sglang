#!/usr/bin/env python3
"""Replay the existing four-variant adaptation case and record raw IPC evidence.

Run in the GPU environment, passing wrapper dependencies explicitly. Only stops
processes recorded by run_case.py; leaves the final validated group running.
"""
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import pynvml


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nvml_snapshot():
    devices, membership = [], {}
    for gpu in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        processes = []
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            processes.append(dict(host_pid=process.pid, used_bytes=process.usedGpuMemory))
            membership.setdefault(str(process.pid), []).append(gpu)
        devices.append(dict(gpu=gpu, free_bytes=memory.free, used_bytes=memory.used,
                            processes=processes))
    return dict(devices=devices, process_gpu_membership=membership,
                multi_gpu_processes={pid: gpus for pid, gpus in membership.items() if len(gpus) > 1})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runner', type=Path, required=True)
    parser.add_argument('--previous-run', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--sglang-base-commit', required=True)
    parser.add_argument('--sync-files', nargs='*', default=[])
    args = parser.parse_args()
    run = args.run_dir
    if run.exists():
        raise RuntimeError('Use a fresh run directory; inspect partial runs before retrying')
    run.mkdir(parents=True)
    pynvml.nvmlInit()
    write(run / 'nvml_before_restart.json', nvml_snapshot())

    def invoke(command, variant='baseline', directory=run):
        subprocess.run([sys.executable, str(args.runner), command,
                        '--config', str(args.config), '--run-dir', str(directory),
                        '--variant', variant], check=True)

    invoke('stop', directory=args.previous_run)
    write(run / 'nvml_after_stop.json', nvml_snapshot())
    paths = ['run_test.py', 'run_jsonl_chat_batch.py',
             '/data00/models/Qwen2.5-VL-32B-Instruct/config.json']
    sample = Path('tt_full_posts_en_40M_non_overlap_sample_10000_l1.cn.jsonl')
    with sample.open('rb') as stream:
        selected = b''.join(stream.readline() for _ in range(16))
    write(run / 'verification_environment.json', dict(
        versions={key: importlib.metadata.version(key) for key in
                  ('torch', 'sglang', 'sglang-router', 'transformers')},
        sha256={path: sha(path) for path in paths},
        input=dict(path=str(sample), selected_first_lines=16,
                   sha256=hashlib.sha256(selected).hexdigest()),
        sglang_base_commit=args.sglang_base_commit, runner_sha256=sha(args.runner),
        verification_script_sha256=sha(__file__)))
    variants = ['baseline', 'plan_a_spread8', 'plan_b_tail8', 'plan_c_spread16']
    try:
        for index, variant in enumerate(variants):
            invoke('launch', variant)
            write(run / variant / 'nvml_ready.json', nvml_snapshot())
            invoke('trial', variant)
            snap = nvml_snapshot()
            write(run / variant / 'nvml_after_trial.json', snap)
            if snap['multi_gpu_processes']:
                raise RuntimeError(f'{variant}: processes still occupy multiple GPUs; inspect NVML evidence')
            if variant != 'baseline':
                for rank in range(8):
                    log = (run / variant / f'worker_{rank}.log').read_text()
                    if 'weight IPC=requester_context_raw' not in log or 'torch_peer_views=0' not in log:
                        raise RuntimeError(f'{variant}/{rank}: missing raw weight IPC evidence')
            if index < len(variants) - 1:
                invoke('stop', variant)
        invoke('report', variants[-1])
    except BaseException:
        invoke('stop')
        raise
    finally:
        pynvml.nvmlShutdown()


if __name__ == '__main__':
    main()
