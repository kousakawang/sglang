#!/usr/bin/env python3
"""Compare current source-device PyTorch rebuild with requester-local raw IPC.

Only transfers 1 MiB between two diagnostic processes. No model services are
modified. This is a feasibility probe, not a tested change to SidpManager.
"""
import argparse
import importlib.util
import json
import multiprocessing
from pathlib import Path

import pynvml
import torch


def helper():
    path = 'sglang/python/sglang/srt/layers/sidp/cuda_memcpy.py'
    spec = importlib.util.spec_from_file_location('sidp_memcpy', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SidpCudaMemcpy()


def snapshot(label):
    records = []
    for gpu in range(8):
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        records.append(dict(gpu=gpu, free_bytes=memory.free, processes=[
            dict(host_pid=p.pid, used_bytes=p.usedGpuMemory)
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]))
    return dict(label=label, devices=records)


def owner(connection, mode):
    torch.cuda.set_device(1)
    tensor = torch.full((1 << 20,), 37, dtype=torch.uint8, device='cuda:1')
    torch.cuda.synchronize()
    if mode == 'raw':
        payload = helper().export_ipc_pointer(tensor.data_ptr(), tensor.nbytes)
    else:
        from torch.multiprocessing.reductions import reduce_tensor
        payload = reduce_tensor(tensor)
    connection.send(payload)
    if not connection.poll(120):
        raise TimeoutError('Requester did not finish within probe budget')
    connection.recv()  # Keep owner storage alive until imports are closed.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['raw', 'torch'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError('Use a fresh output')
    pynvml.nvmlInit()
    ctx = multiprocessing.get_context('spawn')
    local, remote = ctx.Pipe()
    child = ctx.Process(target=owner, args=(remote, args.mode))
    child.start()
    try:
        if not local.poll(90):
            raise TimeoutError('Owner did not publish')
        payload = local.recv()
        trace = [snapshot('owner_ready_before_requester_cuda')]
        torch.cuda.set_device(0)
        dst = torch.empty(1 << 20, dtype=torch.uint8, device='cuda:0')
        torch.cuda.synchronize()
        memcpy = helper()
        trace.append(snapshot('requester_device0_ready'))
        baseline_pids = {p['host_pid'] for d in trace[0]['devices'] for p in d['processes']}
        requester_pids = {p['host_pid'] for d in trace[1]['devices'] for p in d['processes']} - baseline_pids
        if len(requester_pids) != 1:
            raise RuntimeError('Cannot identify diagnostic requester process')
        if args.mode == 'raw':
            pointer = memcpy.open_ipc_pointer(payload)
        else:
            fn, fn_args = payload
            with torch.cuda.device(1):
                view = fn(*fn_args)
            pointer = view.data_ptr()
        trace.append(snapshot('after_ipc_import'))
        if args.mode == 'torch':
            memcpy.enable_peer_access(1)
        memcpy.async_copy(dst.data_ptr(), pointer, dst.nbytes, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        correct = bool(torch.all(dst == 37).item())
        trace.append(snapshot('after_copy_and_validation'))
        if not correct:
            raise RuntimeError('Payload validation failed')
        for stage in trace:
            stage['requester_mib_per_gpu'] = [sum(p['used_bytes'] for p in d['processes']
                if p['host_pid'] in requester_pids) / 2**20 for d in stage['devices']]
        if args.mode == 'raw':
            import ctypes
            close = memcpy._driver.cuIpcCloseMemHandle
            close.argtypes = [ctypes.c_uint64]
            close.restype = ctypes.c_int
            if close(ctypes.c_uint64(pointer - payload['offset'])):
                raise RuntimeError('IPC close failed')
        else:
            del view
            import gc
            gc.collect()
        local.send('done')
        child.join(15)
        if child.exitcode != 0:
            raise RuntimeError(f'Owner failed: {child.exitcode}')
        result = dict(mode=args.mode, copy_bytes=1 << 20, correct=correct,
                      requester_host_pid=next(iter(requester_pids)), trace=trace)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(dict(mode=args.mode, correct=correct, stages=[
            dict(label=s['label'], requester_mib_per_gpu=s['requester_mib_per_gpu']) for s in trace])))
    finally:
        if child.is_alive():
            child.terminate()
            child.join(10)


if __name__ == '__main__':
    main()
