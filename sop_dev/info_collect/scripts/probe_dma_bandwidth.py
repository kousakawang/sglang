#!/usr/bin/env python3
"""Qwen FFN-sized raw IPC DMA calibration, one process per GPU, no model load.

All synchronization between processes is outside measured CUDA Graph copies.
This is an isolated bandwidth probe, not a runtime coordination mechanism.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import statistics
import subprocess
import time
import traceback
from pathlib import Path


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def snapshot():
    import pynvml
    pynvml.nvmlInit()
    rows = []
    for index in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        rows.append(dict(gpu=index, name=pynvml.nvmlDeviceGetName(handle),
                         total_bytes=mem.total, free_bytes=mem.free,
                         sm_clock_mhz=pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
                         memory_clock_mhz=pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM),
                         temperature_c=pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
                         processes=[dict(host_pid=p.pid, used_bytes=p.usedGpuMemory)
                                    for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]))
    result = dict(driver=pynvml.nvmlSystemGetDriverVersion(), devices=rows)
    pynvml.nvmlShutdown()
    return result


def worker(rank, connection, barrier, parts, backend_path, warmup, repeats):
    try:
        import torch
        torch.set_num_threads(1)
        torch.cuda.set_device(rank)
        spec = importlib.util.spec_from_file_location('probe_sidp_cuda_memcpy', backend_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        api = module.SidpCudaMemcpy()
        # Byte payloads match gate/up and down sizes; constant source values
        # permit an exact full-buffer correctness check outside timing.
        source = [torch.full((size,), rank * 7 + part + 1, dtype=torch.uint8, device=rank)
                  for part, size in enumerate(parts)]
        slots = [[torch.empty_like(t) for t in source] for _ in range(2)]
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        descriptors = [api.export_ipc_pointer(t.data_ptr(), t.nbytes) for t in source]
        connection.send(dict(descriptors=descriptors, torch_version=torch.__version__,
                             cuda_runtime=torch.version.cuda,
                             gpu_uuid=str(torch.cuda.get_device_properties(rank).uuid)))
        all_descriptors = connection.recv()
        bases, pointers = {}, {}
        for owner, owner_parts in enumerate(all_descriptors):
            if owner == rank:
                continue
            pointers[owner] = []
            for descriptor in owner_parts:
                key = (owner, descriptor['handle'])
                if key not in bases:
                    bases[key] = api.open_ipc_allocation(descriptor['handle'])
                pointers[owner].append(bases[key] + descriptor['offset'])
        connection.send(dict(ready=True, unique_imports=len(bases)))
        while True:
            case = connection.recv()
            if case == 'close':
                torch.cuda.synchronize()
                for base in bases.values():
                    api.close_ipc_allocation(base)
                connection.send(dict(closed=True))
                # Owners remain alive until ALL importers have closed.
                if connection.recv() != 'exit':
                    raise RuntimeError('Missing owner lifetime acknowledgement')
                return
            owners = case['owners'][rank]
            graph = None
            if owners:
                def copy_batch():
                    for layer, owner in enumerate(owners):
                        for part, size in enumerate(parts):
                            api.async_copy(slots[layer % 2][part].data_ptr(), pointers[owner][part],
                                           size, stream.cuda_stream)
                with torch.cuda.stream(stream):
                    copy_batch()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    copy_batch()
            barrier.wait(timeout=180)
            timings = []
            for repeat in range(warmup + repeats):
                barrier.wait(timeout=180)
                if owners:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    launch_ns = time.monotonic_ns()
                    with torch.cuda.stream(stream):
                        start.record(stream)
                        graph.replay()
                        end.record(stream)
                    end.synchronize()
                    finish_ns = time.monotonic_ns()
                    if repeat >= warmup:
                        timings.append(dict(cuda_ms=start.elapsed_time(end),
                                            host_launch_ns=launch_ns, host_finish_ns=finish_ns))
            # The last written layer in each slot determines its source value.
            if owners:
                for slot in range(min(2, len(owners))):
                    last = max(i for i in range(len(owners)) if i % 2 == slot)
                    for part, tensor in enumerate(slots[slot]):
                        if not torch.all(tensor == owners[last] * 7 + part + 1).item():
                            raise RuntimeError(f'Incorrect DMA bytes: rank={rank}, case={case["name"]}')
            connection.send(dict(rank=rank, timings=timings, correct=True))
            graph = None
    except BaseException:
        try:
            connection.send(dict(error=traceback.format_exc(), rank=rank))
            barrier.abort()
        finally:
            connection.close()


def receive(connection, timeout=240):
    if not connection.poll(timeout):
        raise TimeoutError('Probe worker did not respond')
    value = connection.recv()
    if 'error' in value:
        raise RuntimeError(value['error'])
    return value


def make_cases(world, layer_copies):
    cases = []
    def add(name, mapping, count=layer_copies):
        owners = [[mapping[rank]] * count if rank in mapping else [] for rank in range(world)]
        cases.append(dict(name=name, owners=owners))
    for owner in range(world):
        for receiver in range(world):
            if owner != receiver:
                add(f'isolated_{owner}_to_{receiver}', {receiver: owner})
    add('pair_0_to_1_one_layer', {1: 0}, 1)
    add('pair_0_to_1_eight_layers', {1: 0}, 8)
    add('pair_bidirectional', {0: 1, 1: 0})
    add('four_disjoint_pairs', {0: 1, 2: 3, 4: 5, 6: 7})
    add('ring8', {rank: (rank + 1) % world for rank in range(world)})
    add('fanout7_from_0', {rank: 0 for rank in range(1, world)})
    cases.append(dict(name='balanced_all_peers', owners=[
        [(rank + 1 + layer % (world - 1)) % world for layer in range(2 * (world - 1))]
        for rank in range(world)]))
    return cases


def summarize(case, rows, layer_bytes):
    active = [row for row in rows if row['timings']]
    members = []
    for row in active:
        size = len(case['owners'][row['rank']]) * layer_bytes
        times = [x['cuda_ms'] for x in row['timings']]
        members.append(dict(rank=row['rank'], bytes_per_replay=size,
                            cuda_ms_min=min(times), cuda_ms_p50=statistics.median(times),
                            cuda_ms_max=max(times),
                            payload_GBps_p50=size / (statistics.median(times) * 1e6),
                            payload_GBps_best=size / (min(times) * 1e6)))
    aggregate, skew = [], []
    total = sum(member['bytes_per_replay'] for member in members)
    for index in range(len(active[0]['timings'])):
        trial = [row['timings'][index] for row in active]
        window = max(x['host_finish_ns'] for x in trial) - min(x['host_launch_ns'] for x in trial)
        aggregate.append(total / window)  # bytes/ns == decimal GB/s
        skew.append((max(x['host_launch_ns'] for x in trial) - min(x['host_launch_ns'] for x in trial)) / 1e6)
    return dict(name=case['name'], owners_per_replay=case['owners'], members=members,
                aggregate_payload_GBps_host_window_p50=statistics.median(aggregate),
                host_launch_skew_ms_max=max(skew), correct=all(r['correct'] for r in rows),
                raw=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model-config', type=Path, default=Path('/data00/models/Qwen2.5-VL-32B-Instruct/config.json'))
    parser.add_argument('--backend', type=Path, default=Path('sglang/python/sglang/srt/layers/sidp/cuda_memcpy.py'))
    parser.add_argument('--layer-copies', type=int, default=16)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=9)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError('Use a fresh output file')
    if args.layer_copies < 2 or args.warmup < 1 or args.repeats < 3:
        raise ValueError('Need layer-copies>=2, warmup>=1, repeats>=3')
    before = snapshot()
    if len(before['devices']) != 8 or any(d['processes'] for d in before['devices']):
        raise RuntimeError('This isolated calibration requires eight idle GPUs; no services are stopped by the probe')
    model = json.loads(args.model_config.read_text())
    if (model['architectures'] != ['Qwen2_5_VLForConditionalGeneration']
            or model.get('torch_dtype') != 'bfloat16' or model.get('quantization_config') is not None):
        raise ValueError('This payload adapter requires unquantized Qwen2.5-VL BF16')
    parts = [2 * model['hidden_size'] * model['intermediate_size'] * 2,
             model['hidden_size'] * model['intermediate_size'] * 2]
    if any(d['free_bytes'] < 8 * sum(parts) for d in before['devices']):
        raise RuntimeError('Insufficient free memory for isolated probe')
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(8)
    processes, connections = [], []
    result = dict(schema_version=1, before=before, payload_component_bytes=parts,
                  layer_bytes=sum(parts), warmup=args.warmup, repeats=args.repeats,
                  layer_copies=args.layer_copies, no_model_compute=True,
                  implementation='one process/GPU; requester-context raw IPC; two DMA copies/FFN; two rolling slots; native CUDA Graph',
                  measurement='per-requester CUDA events; group payload divided by common host launch-to-completion window; payload counted once',
                  limits='isolated empirical reference, not a certified bandwidth upper bound or concurrent-compute throughput',
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__), args.backend, args.model_config)},
                  topology=subprocess.check_output(['nvidia-smi', 'topo', '-m'], text=True), cases=[])
    try:
        for rank in range(8):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(rank, child, barrier, parts, str(args.backend), args.warmup, args.repeats))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        published = [receive(c) for c in connections]
        for connection in connections:
            connection.send([p['descriptors'] for p in published])
        result['workers'] = [dict(**{k: v for k, v in p.items() if k != 'descriptors'}, **receive(c))
                             for p, c in zip(published, connections)]
        result['ready'] = snapshot()
        for case in make_cases(8, args.layer_copies):
            for connection in connections:
                connection.send(case)
            rows = [receive(c) for c in connections]
            summary = summarize(case, rows, sum(parts))
            result['cases'].append(summary)
            write(args.out, result)
            if not case['name'].startswith('isolated_') or len(result['cases']) % 8 == 0:
                print(case['name'], 'GB/s per receiver:', [round(m['payload_GBps_p50'], 2) for m in summary['members']], flush=True)
        result['completed'] = True
        for connection in connections:
            connection.send('close')
        for connection in connections:
            if not receive(connection)['closed']:
                raise RuntimeError('Import cleanup failed')
        for connection in connections:
            connection.send('exit')
        for process in processes:
            process.join(30)
            if process.exitcode != 0:
                raise RuntimeError(f'Worker exit code {process.exitcode}')
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(15)
        for connection in connections:
            connection.close()
        result['after'] = snapshot()
        write(args.out, result)
    if any(d['processes'] for d in result['after']['devices']):
        raise RuntimeError('GPU processes remain; inspect output before rerunning')
    print(f'Completed {len(result["cases"])} cases: {args.out}', flush=True)


if __name__ == '__main__':
    main()
