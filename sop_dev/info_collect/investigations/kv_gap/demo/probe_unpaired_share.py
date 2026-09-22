#!/usr/bin/env python3
"""Demonstrate _share_cuda_ export reference ownership with NO consumer.

The manual counter release below cancels this test's unconsumed export only.
Never apply it to an export that a real consumer is using or will consume.
"""
import argparse
import gc
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=1)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output file')
    torch.cuda.set_device(args.gpu)

    def measure(label):
        torch.cuda.synchronize()
        return dict(label=label, allocated_bytes=torch.cuda.memory_allocated(),
                    reserved_bytes=torch.cuda.memory_reserved(),
                    free_bytes=torch.cuda.mem_get_info()[0])

    data = torch.empty(64 * 2**20, dtype=torch.uint8, device=args.gpu)
    storage = data.untyped_storage()
    handle = storage._share_cuda_()
    trace = [measure('after_share_cuda')]
    del data, storage
    gc.collect()
    torch.cuda.ipc_collect()
    torch.cuda.empty_cache()
    trace.append(measure('after_delete_and_collect_without_consumer'))

    # No process was sent this metadata, and no IPC mapping was opened.
    # Cancel exactly the one outstanding export, so this isolated test cleans up.
    torch.UntypedStorage._release_ipc_counter_cuda(handle[4], handle[5])
    torch.cuda.ipc_collect()
    torch.cuda.empty_cache()
    trace.append(measure('after_cancel_unconsumed_export_and_collect'))
    result = dict(torch_version=torch.__version__, torch_git_version=torch.version.git_version,
                  consumer_created=False, trace=trace,
                  free_increase_after_cancel_bytes=trace[2]['free_bytes']-trace[1]['free_bytes'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
