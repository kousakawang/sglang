#!/usr/bin/env python3
"""Isolate CUDA peer-context memory overhead without loading/stopping services.

Uses a fresh process, one byte of tensor payload and NVML snapshots. Each mode
must run in a separate process so contexts from the previous mode cannot leak
into its baseline. CUDA contexts die with this diagnostic process.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import pynvml
import torch


def snapshot(label):
    rows = []
    for index in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        apps = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        rows.append(dict(gpu=index, free_bytes=mem.free, used_bytes=mem.used,
            processes=[dict(host_pid=p.pid, used_bytes=p.usedGpuMemory) for p in apps]))
    return dict(label=label, devices=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['enable_peers', 'device_guard', 'query_peers'], required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError('Use a fresh output path')
    pynvml.nvmlInit()
    trace = [snapshot('before_cuda')]
    torch.cuda.set_device(0)
    tensor = torch.empty(1, dtype=torch.uint8, device='cuda:0')
    torch.cuda.synchronize()
    trace.append(snapshot('own_device_initialized'))
    spec = importlib.util.spec_from_file_location('sidp_cuda_memcpy',
        'sglang/python/sglang/srt/layers/sidp/cuda_memcpy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    memcpy = module.SidpCudaMemcpy()
    for peer in range(1, 8):
        if args.mode == 'enable_peers':
            memcpy.enable_peer_access(peer)
        elif args.mode == 'device_guard':
            with torch.cuda.device(peer):
                pass
        else:
            torch.cuda.can_device_access_peer(0, peer)
        trace.append(snapshot(f'after_peer_{peer}'))
    before_pids = {p['host_pid'] for d in trace[0]['devices'] for p in d['processes']}
    own_pids = sorted({p['host_pid'] for d in trace[1]['devices'] for p in d['processes']} - before_pids)
    if len(own_pids) != 1:
        raise RuntimeError(f'Cannot identify isolated diagnostic host PID: {own_pids}')
    for stage in trace:
        stage['diagnostic_process_bytes_per_gpu'] = [
            sum(p['used_bytes'] for p in d['processes'] if p['host_pid'] in own_pids)
            for d in stage['devices']]
    result = dict(mode=args.mode, container_pid=os.getpid(), diagnostic_host_pid=own_pids[0],
        tensor_payload_bytes=tensor.numel(), torch_version=torch.__version__,
        torch_allocated_bytes_own_device=torch.cuda.memory_allocated(0), trace=trace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(mode=args.mode, host_pid=own_pids[0],
        stages=[dict(label=s['label'], diagnostic_mib=[v/2**20 for v in s['diagnostic_process_bytes_per_gpu']]) for s in trace])))


if __name__ == '__main__':
    main()
