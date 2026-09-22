"""Capacity-only forward hook for real, independent Qwen SIDP services.

Adapted from the Step1 probe. No frozen-state replay, no extra forward, no
cross-service synchronization. GPU events are collected asynchronously.
"""
import atexit
import collections
import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path


def install(config):
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    if getattr(ModelRunner, '_candidate_capacity_installed', False):
        raise RuntimeError('Capacity probe installed twice')
    ModelRunner._candidate_capacity_installed = True
    directory = Path(config['directory'])
    directory.mkdir(parents=True, exist_ok=True)
    stream = (directory / f'trace.{os.getpid()}.jsonl').open('a', buffering=1)
    atexit.register(stream.close)
    ctl, mtime, current = {}, None, {}
    occurrences = collections.Counter()
    pending = collections.deque()
    original_run, original_forward = Scheduler.run_batch, ModelRunner.forward
    original_retract = ScheduleBatch.retract_decode
    retracted_total, trial_retraction_start, active_trial = 0, 0, None
    manifest_written = False

    def retract_decode(self, *args, **kwargs):
        nonlocal retracted_total
        result = original_retract(self, *args, **kwargs)
        retracted_total += len(result[0])
        if ctl.get('phase') == 'capacity':
            emit(dict(kind='retraction', trial=ctl['trial'], count=len(result[0]),
                      retracted_total=retracted_total,
                      retracted_since_trial_start=retracted_total-trial_retraction_start))
        return result

    def emit(row):
        stream.write(json.dumps(row, default=str) + '\n')

    def run_batch(self, batch, *args, **kwargs):
        nonlocal ctl, mtime, current, trial_retraction_start, active_trial
        control_path = directory / 'control.json'
        if control_path.exists() and control_path.stat().st_mtime_ns != mtime:
            ctl = json.loads(control_path.read_text())
            mtime = control_path.stat().st_mtime_ns
        if ctl.get('phase') == 'capacity' and ctl.get('trial') != active_trial:
            active_trial = ctl['trial']
            trial_retraction_start = retracted_total
        current = {}
        if ctl.get('phase') == 'capacity' and batch.forward_mode.is_decode():
            trial = ctl['trial']
            occurrences[trial] += 1
            if occurrences[trial] % int(config.get('sample_every', 8)) == 0:
                current = dict(kind='decode', trial=trial, member_rank=config['rank'],
                    timestamp=time.time(), occurrence=occurrences[trial],
                    pool=dataclasses.asdict(self.pool_stats_observer.get_pool_stats()),
                    max_total_tokens=int(self.max_total_num_tokens),
                    max_running_requests=int(self.max_running_requests),
                    waiting=len(self.waiting_queue),
                    retracted_total=retracted_total,
                    retracted_since_trial_start=retracted_total-trial_retraction_start)
        return original_run(self, batch, *args, **kwargs)

    def forward(self, batch, *args, **kwargs):
        nonlocal manifest_written
        while pending and pending[0][1].query():
            start, end, row = pending.popleft()
            row['forward_ms'] = start.elapsed_time(end)
            emit(row)
        if not manifest_written:
            sa = self.server_args
            if ((sa.tp_size, sa.dp_size, sa.pp_size) != (1, 1, 1)
                    or type(self.model).__name__ != 'Qwen2_5_VLForConditionalGeneration'
                    or sa.speculative_algorithm or sa.enable_lora
                    or sa.enable_hierarchical_cache or sa.enable_hisparse
                    or sa.enable_two_batch_overlap or sa.enable_single_batch_overlap):
                raise RuntimeError('Capacity adapter requires plain Qwen2.5-VL TP1/DP1/PP1')
            if sa.sidp_size and (sa.sidp_prefetch_policy != 'compute' or sa.sidp_copy_backend != 'dma'
                                or sa.sidp_slot_sync != 'event' or sa.sidp_coord_mode):
                raise RuntimeError('Capacity adapter requires compute/DMA/Event/coord_none')
            emit(dict(kind='manifest', member_rank=config['rank'],
                server_args=dataclasses.asdict(sa), torch=torch.__version__,
                probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope='Real decode ModelRunner.forward; sampled CUDA events, no repeated forward'))
            manifest_written = True
        if not current or not batch.forward_mode.is_decode():
            return original_forward(self, batch, *args, **kwargs)
        if batch.seq_lens_cpu is None:
            raise RuntimeError('CPU sequence lengths required; no hidden GPU synchronization')
        row = dict(current, batch_size=int(batch.batch_size), seq_lens=batch.seq_lens_cpu.tolist())
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = original_forward(self, batch, *args, **kwargs)
        end.record()
        row['cuda_graph'] = bool(result.can_run_graph)
        row['executed_batch'] = int(self.decode_cuda_graph_runner.bs) if result.can_run_graph else row['batch_size']
        pending.append((start, end, row))
        return result

    Scheduler.run_batch, ModelRunner.forward = run_batch, forward
    ScheduleBatch.retract_decode = retract_decode
    return lambda module, args, output: None
