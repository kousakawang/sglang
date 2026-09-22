#!/usr/bin/env python3
"""Two-process, two-GPU IPC copy demo. Requires Linux, torch and nvidia-ml-py.

Run: python cross_gpu_copy.py --out-dir check_logs/ipc_copy_demo_new
Read run_one() first: the two import paths are marked A and B.
This file is standalone: it does not import or modify SGLang.
"""
import argparse
import ctypes as C
import gc
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import weakref

import pynvml
import torch


def run_one(args):
    """Requester process: compute/copy on dst; owner is a separate process."""
    ctx = mp.get_context('spawn')  # Never fork a CUDA-initialized process.
    connection, owner_connection = ctx.Pipe()
    owner = ctx.Process(target=source_owner, args=(owner_connection, args))
    owner.start()
    owner_connection.close()
    remote_view, imported_base, api, dst = None, None, None, None
    try:
        if not connection.poll(90):
            raise TimeoutError('Owner did not publish its IPC handle')
        payload, source_uuid = connection.recv()
        trace = [snapshot('owner_ready')]
        torch.cuda.set_device(args.dst)
        dst = torch.zeros(args.mib * 2**20, dtype=torch.uint8, device=args.dst)
        torch.cuda.synchronize(args.dst)
        destination_uuid = str(torch.cuda.get_device_properties(args.dst).uuid)
        api = CudaAPI()

        def measure(label):
            stage = snapshot(label)
            # Read-only driver query: does not create a source primary context.
            stage['source_primary_context_active'] = api.primary_context_active(args.src)
            return stage

        trace.append(measure('requester_ready'))
        requester_pids = pids(trace[1]) - pids(trace[0])
        if len(requester_pids) != 1:
            raise RuntimeError(f'Cannot isolate requester host PID: {requester_pids}')
        requester_pid = requester_pids.pop()

        if args.mode == 'torch':
            # A: rebuild a PyTorch tensor ON THE SOURCE GPU, in this process.
            # The guard restores dst afterwards, but source context stays alive.
            rebuild, rebuild_args = payload
            with torch.cuda.device(args.src):
                remote_view = rebuild(*rebuild_args)
            source_pointer = remote_view.data_ptr()
            trace.append(measure('after_import'))
            api.enable_peer(args.src)  # Same explicit peer-enable as current SIDP.
            trace.append(measure('after_peer_enable'))
        else:
            # B: remain ON THE DESTINATION GPU. Map owner's allocation into this
            # context; no torch.cuda.device(src), no explicit all-peer enable.
            imported_base = api.open_ipc(payload['handle'])
            source_pointer = imported_base + payload['offset']
            trace.append(measure('after_import'))

        # Both paths execute exactly the same cross-GPU cudaMemcpyAsync.
        # Importing the handle only maps memory; THIS call actually copies it.
        stream = torch.cuda.current_stream(args.dst)
        api.copy(dst.data_ptr(), source_pointer, dst.nbytes, stream.cuda_stream)
        finished = torch.cuda.Event()
        finished.record(stream)
        finished.synchronize()  # Wait only for completion of this one-shot copy.
        trace.append(measure('after_copy'))

        # CPU comparison checks every byte, without launching a GPU check kernel.
        correct = torch.equal(dst.cpu(), pattern(dst.numel()))
        if not correct:
            raise RuntimeError('Copied bytes differ from owner data')

        # Does explicitly freeing the imported tensor remove the extra context?
        tensor_object_released = None
        source_allocator_after_cleanup = None
        if args.mode == 'torch':
            weak_view = weakref.ref(remote_view)
            remote_view = None
            gc.collect()
            tensor_object_released = weak_view() is None
            trace.append(measure('after_drop_view'))
            with torch.cuda.device(args.src):  # Only A: this context already exists.
                torch.cuda.ipc_collect()
                torch.cuda.empty_cache()
                source_allocator_after_cleanup = dict(
                    allocated_bytes=torch.cuda.memory_allocated(args.src),
                    reserved_bytes=torch.cuda.memory_reserved(args.src))
            trace.append(measure('after_empty_cache'))
        else:
            api.close_ipc(imported_base)
            imported_base = None
            trace.append(measure('after_close_ipc'))

        result = dict(mode=args.mode, copy_bytes=dst.nbytes, correct=correct,
                      source_cuda_device=args.src, destination_cuda_device=args.dst,
                      source_uuid=source_uuid, destination_uuid=destination_uuid,
                      requester_host_pid=requester_pid, torch_version=torch.__version__,
                      driver_version=pynvml.nvmlSystemGetDriverVersion(), trace=trace,
                      tensor_object_released=tensor_object_released,
                      source_allocator_after_cleanup=source_allocator_after_cleanup)
        for stage in trace:
            stage['requester_mib_on_source'] = process_mib(stage, source_uuid, requester_pid)
            stage['requester_mib_on_destination'] = process_mib(stage, destination_uuid, requester_pid)
        output = args.out_dir / f'{args.mode}.json'
        output.write_text(json.dumps(result, indent=2) + '\n')
        print(f'\n{args.mode}: owner cuda:{args.src} -> requester cuda:{args.dst}, '
              f'{args.mib} MiB, all bytes equal: {correct}', flush=True)
        print('  stage                 requester@dst MiB  requester@src MiB  source_ctx_active', flush=True)
        for stage in trace[1:]:
            print(f"  {stage['label']:<22} {stage['requester_mib_on_destination']:>17.3f}"
                  f" {stage['requester_mib_on_source']:>18.3f}"
                  f" {stage['source_primary_context_active']:>18}", flush=True)
        if args.mode == 'torch':
            print(f'  tensor object released: {tensor_object_released}; '
                  f'source torch allocator: {source_allocator_after_cleanup}', flush=True)
    finally:
        # Owner must keep its allocation alive until requester has finished and
        # closed its import. No device reset or changes to other GPU processes.
        try:
            if dst is not None:
                torch.cuda.synchronize(args.dst)
            if imported_base is not None:
                api.close_ipc(imported_base)  # Close allocation base, not offset pointer.
            remote_view = None
            gc.collect()
        finally:
            if owner.is_alive():
                try:
                    connection.send('imports_closed')
                except (BrokenPipeError, EOFError):
                    pass
            owner.join(15)
            if owner.is_alive():
                owner.terminate()  # Only this demo's child, never a model service.
                owner.join(10)
            connection.close()
    if owner.exitcode != 0:
        raise RuntimeError(f'Owner exited with {owner.exitcode}')


def pattern(nbytes):
    return torch.arange(nbytes, dtype=torch.int32).remainder_(251).to(torch.uint8)


def source_owner(connection, args):
    torch.cuda.set_device(args.src)
    source = pattern(args.mib * 2**20).to(device=args.src)
    torch.cuda.synchronize(args.src)  # Data ready before handle is sent.
    if args.mode == 'torch':
        from torch.multiprocessing.reductions import reduce_tensor
        payload = reduce_tensor(source)
    else:
        payload = CudaAPI().export_ipc(source.data_ptr(), source.nbytes)
    uuid = str(torch.cuda.get_device_properties(args.src).uuid)
    connection.send((payload, uuid))  # Sends metadata, not tensor contents.
    if not connection.poll(120):
        raise TimeoutError('Requester did not release its import')
    connection.recv()  # Keep source storage alive until requester is done.
    connection.close()


# Below: minimal ctypes bindings and read-only NVML measurements.
class IpcHandle(C.Structure):
    _fields_ = [('bytes', C.c_ubyte * 64)]


class CudaAPI:
    def __init__(self):
        # Use the same CUDA runtime already loaded by torch, not another toolkit.
        libraries = [line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                     if '/libcudart.so' in line and 'stubs' not in line]
        if not libraries:
            raise RuntimeError('Cannot find loaded libcudart in /proc/self/maps')
        self.runtime = C.CDLL(libraries[0])
        self.driver = C.CDLL('libcuda.so.1')
        ptr, size = C.c_uint64, C.c_size_t
        self.get_range = self.bind(self.driver, 'cuMemGetAddressRange_v2',
                                   [C.POINTER(ptr), C.POINTER(size), ptr])
        self.get_handle = self.bind(self.driver, 'cuIpcGetMemHandle', [C.POINTER(IpcHandle), ptr])
        self.open_handle = self.bind(self.driver, 'cuIpcOpenMemHandle_v2',
                                     [C.POINTER(ptr), IpcHandle, C.c_uint])
        self.close_handle = self.bind(self.driver, 'cuIpcCloseMemHandle', [ptr])
        self.get_device = self.bind(self.driver, 'cuDeviceGet', [C.POINTER(C.c_int), C.c_int])
        self.get_primary_state = self.bind(self.driver, 'cuDevicePrimaryCtxGetState',
                                          [C.c_int, C.POINTER(C.c_uint), C.POINTER(C.c_int)])
        self.memcpy = self.bind(self.runtime, 'cudaMemcpyAsync',
                               [C.c_void_p, C.c_void_p, size, C.c_int, C.c_void_p])
        self.peer = self.bind(self.runtime, 'cudaDeviceEnablePeerAccess', [C.c_int, C.c_uint])

    @staticmethod
    def bind(library, name, signature):
        fn = getattr(library, name)
        fn.argtypes, fn.restype = signature, C.c_int
        return fn

    @staticmethod
    def check(rc):
        if rc:
            raise RuntimeError(f'CUDA call failed: error code {rc}')

    def export_ipc(self, pointer, nbytes):
        # A torch tensor can be a slice of a larger CUDA allocation.
        base, size, handle = C.c_uint64(), C.c_size_t(), IpcHandle()
        self.check(self.get_range(C.byref(base), C.byref(size), pointer))
        offset = pointer - base.value
        if not 0 <= offset <= size.value - nbytes:
            raise RuntimeError('Tensor exceeds its CUDA allocation')
        self.check(self.get_handle(C.byref(handle), base.value))
        return dict(handle=bytes(handle.bytes), offset=offset)

    def open_ipc(self, handle_bytes):
        base = C.c_uint64()
        handle = IpcHandle.from_buffer_copy(handle_bytes)
        # 1 = CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS; maps in CURRENT context.
        self.check(self.open_handle(C.byref(base), handle, 1))
        return base.value

    def close_ipc(self, base):
        self.check(self.close_handle(base))

    def primary_context_active(self, ordinal):
        device, flags, active = C.c_int(), C.c_uint(), C.c_int()
        self.check(self.get_device(C.byref(device), ordinal))
        self.check(self.get_primary_state(device, C.byref(flags), C.byref(active)))
        return active.value

    def enable_peer(self, source_device):
        rc = self.peer(source_device, 0)
        if rc != 704:  # cudaErrorPeerAccessAlreadyEnabled
            self.check(rc)

    def copy(self, destination, source, nbytes, stream):
        self.check(self.memcpy(destination, source, nbytes, 4, stream))  # cudaMemcpyDefault


def snapshot(label):
    devices = []
    for index in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        devices.append(dict(nvml_index=index, uuid=pynvml.nvmlDeviceGetUUID(handle),
                            free_bytes=pynvml.nvmlDeviceGetMemoryInfo(handle).free,
                            processes=[dict(pid=p.pid, bytes=p.usedGpuMemory)
                                       for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]))
    return dict(label=label, devices=devices)


def pids(stage):
    return {p['pid'] for d in stage['devices'] for p in d['processes']}


def process_mib(stage, uuid, pid):
    # torch exposes the UUID without NVML's "GPU-" prefix on some versions.
    key = str(uuid).removeprefix('GPU-').lower()
    matches = [d for d in stage['devices'] if str(d['uuid']).removeprefix('GPU-').lower() == key]
    if len(matches) != 1:
        raise RuntimeError(f'Cannot match CUDA UUID {uuid!r} to NVML: '
                           f'{[d["uuid"] for d in stage["devices"]]}')
    device = matches[0]
    return sum(p['bytes'] for p in device['processes'] if p['pid'] == pid) / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['both', 'torch', 'raw'], default='both')
    parser.add_argument('--src', type=int, default=1, help='Owner CUDA ordinal')
    parser.add_argument('--dst', type=int, default=0, help='Requester CUDA ordinal')
    parser.add_argument('--mib', type=int, default=1, help='Payload size in MiB (default: 1)')
    parser.add_argument('--out-dir', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    if args.src == args.dst or min(args.src, args.dst) < 0 or args.mib < 1:
        parser.error('Use two different nonnegative GPU ordinals and a positive MiB size')
    if args.mode == 'both':
        args.out_dir.mkdir(parents=True, exist_ok=False)
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if (args.out_dir / f'{args.mode}.json').exists():
            parser.error('Output already exists; choose a new output directory')
    pynvml.nvmlInit()
    if args.mode != 'both':
        run_one(args)
        return

    # The parent never initializes CUDA. Run A/B in fresh processes so the
    # source context left by A cannot contaminate the measurement of B.
    before = snapshot('before_both')
    try:
        for mode in ['torch', 'raw']:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--mode', mode,
                            '--src', str(args.src), '--dst', str(args.dst), '--mib', str(args.mib),
                            '--out-dir', str(args.out_dir)], check=True, timeout=180)
    finally:
        after = snapshot('after_both')
        (args.out_dir / 'lifecycle.json').write_text(json.dumps(dict(before=before, after=after,
            new_gpu_pids=sorted(pids(after)-pids(before)),
            missing_original_gpu_pids=sorted(pids(before)-pids(after))), indent=2) + '\n')
    print(f'\nResults: {args.out_dir.resolve()}', flush=True)


if __name__ == '__main__':
    main()
