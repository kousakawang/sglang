#!/usr/bin/env python3
"""Check IPC storage/mapping and producer allocation before either process exits.

Uses the adjacent demo's read-only measurements and CUDA bindings; pass its path
explicitly so a remote wrapper also syncs that dependency.
"""
import argparse
import ctypes as C
import gc
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import weakref

import pynvml
import torch
from torch.multiprocessing.reductions import StorageWeakRef, reduce_tensor


def owner(connection, args):
    torch.cuda.set_device(args.src)
    source = torch.empty(args.mib * 2**20, dtype=torch.uint8, device=args.src)
    torch.cuda.synchronize(args.src)
    connection.send(reduce_tensor(source))
    if not connection.poll(90) or connection.recv() != 'release_source':
        raise RuntimeError('Consumer did not request release')
    before = dict(allocated_bytes=torch.cuda.memory_allocated(args.src),
                  reserved_bytes=torch.cuda.memory_reserved(args.src),
                  free_bytes=torch.cuda.mem_get_info(args.src)[0])
    del source
    gc.collect()
    torch.cuda.ipc_collect()
    torch.cuda.empty_cache()
    after = dict(allocated_bytes=torch.cuda.memory_allocated(args.src),
                 reserved_bytes=torch.cuda.memory_reserved(args.src),
                 free_bytes=torch.cuda.mem_get_info(args.src)[0])
    connection.send(dict(before=before, after=after,
                         device_free_increase_bytes=after['free_bytes']-before['free_bytes']))
    if not connection.poll(90):
        raise TimeoutError('Consumer did not finish')
    connection.recv()  # Stay alive while requester records the release result.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo-file', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--src', type=int, default=1)
    parser.add_argument('--dst', type=int, default=0)
    parser.add_argument('--mib', type=int, default=64)
    args = parser.parse_args()
    if args.out.exists() or args.src == args.dst or args.mib < 1:
        parser.error('Choose a fresh output, distinct GPU ordinals and positive MiB')
    spec = importlib.util.spec_from_file_location('copy_demo', args.demo_file)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    pynvml.nvmlInit()
    initial = demo.snapshot('before_probe')
    ctx = mp.get_context('spawn')
    local, remote = ctx.Pipe()
    producer = ctx.Process(target=owner, args=(remote, args))
    producer.start()
    remote.close()
    view = None
    try:
        if not local.poll(90):
            raise TimeoutError('Owner did not publish')
        rebuild, rebuild_args = local.recv()
        before_requester = demo.snapshot('before_requester_cuda')
        torch.cuda.set_device(args.dst)
        own_tensor = torch.empty(1, dtype=torch.uint8, device=args.dst)
        api = demo.CudaAPI()
        requester_ids = demo.pids(demo.snapshot('requester_ready'))-demo.pids(before_requester)
        if len(requester_ids) != 1:
            raise RuntimeError('Cannot identify requester GPU PID')
        requester_pid = requester_ids.pop()
        # Query attributes only; never dereference a pointer after storage dies.
        pointer_attribute = api.bind(api.driver, 'cuPointerGetAttribute',
                                     [C.c_void_p, C.c_int, C.c_uint64])
        with torch.cuda.device(args.src):
            view = rebuild(*rebuild_args)
        pointer = view.data_ptr()
        source_uuid = str(torch.cuda.get_device_properties(args.src).uuid)
        weak_tensor = weakref.ref(view)
        weak_storage = StorageWeakRef(view.untyped_storage())

        def observe(label):
            memory_type = C.c_int()
            rc = pointer_attribute(C.byref(memory_type), 2, pointer)  # MEMORY_TYPE
            snapshot = demo.snapshot(label)
            return dict(label=label, tensor_object_alive=weak_tensor() is not None,
                        storage_expired=weak_storage.expired(), pointer_query_rc=rc,
                        pointer_memory_type=memory_type.value if rc == 0 else None,
                        source_primary_context_active=api.primary_context_active(args.src),
                        requester_mib_on_source=demo.process_mib(snapshot, source_uuid, requester_pid))

        stages = [observe('imported')]
        view = None
        gc.collect()
        stages.append(observe('after_drop_and_gc'))
        with torch.cuda.device(args.src):
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()
        stages.append(observe('after_cache_cleanup'))
        local.send('release_source')
        if not local.poll(60):
            raise TimeoutError('Owner did not release source')
        owner_release = local.recv()
        result = dict(torch_version=torch.__version__, torch_git_version=torch.version.git_version,
                      allocation_bytes=args.mib*2**20, stages=stages,
                      owner_release=owner_release, owner_alive_at_observation=producer.is_alive())
        local.send('done')
        producer.join(15)
        if producer.exitcode != 0:
            raise RuntimeError(f'Owner failed: {producer.exitcode}')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2), flush=True)
    finally:
        view = None
        gc.collect()
        if producer.is_alive():
            producer.terminate()
            producer.join(10)
        local.close()


if __name__ == '__main__':
    main()
