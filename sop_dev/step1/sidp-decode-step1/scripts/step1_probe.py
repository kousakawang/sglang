#!/usr/bin/env python3
"""Opt-in SGLang instrumentation and workload driver; no framework file edits.

Only the validated TP1/DP1 Qwen2.5-VL full-attention path supports frozen-state
replay. Measurements are forward-equivalent token/s, not generated tokens/s.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import signal
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def http(base, endpoint, method='GET'):
    request = urllib.request.Request(base.rstrip('/') + endpoint, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read()
        if not body:
            return None
        if 'application/json' in response.headers.get('Content-Type', ''):
            return json.loads(body)
        return body.decode()


def install(config):
    """Factory loaded by the existing --forward-hooks extension point."""
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.model_runner import ModelRunner

    if getattr(ModelRunner, '_step1_installed', False):
        raise RuntimeError('Step1 probe was installed twice')
    ModelRunner._step1_installed = True
    directory = Path(config['directory'])
    directory.mkdir(parents=True, exist_ok=True)
    stream = (directory / f'trace.{os.getpid()}.jsonl').open('a', buffering=1)
    pending = collections.deque()
    counts = collections.Counter()
    samples = collections.Counter()
    current = {}
    control = {}
    control_mtime = None
    manifest_written = False
    original_run = Scheduler.run_batch
    original_forward = ModelRunner.forward

    def emit(record):
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')

    def get_control():
        nonlocal control, control_mtime
        path = directory / 'control.json'
        if path.exists() and path.stat().st_mtime_ns != control_mtime:
            control = read_json(path)
            control_mtime = path.stat().st_mtime_ns
        return control

    def run_batch(self, batch, *args, **kwargs):
        nonlocal current
        ctl = get_control()
        current = {}
        if ctl.get('phase') in ('capacity', 'static'):
            pool = dataclasses.asdict(self.pool_stats_observer.get_pool_stats())
            current = {
                'trial': ctl['trial'], 'phase': ctl['phase'], 'timestamp': time.time(),
                'pool': pool, 'max_total_tokens': int(self.max_total_num_tokens),
                'max_running_requests': int(self.max_running_requests),
                'waiting': len(self.waiting_queue),
                'retracted_total': int(self.metrics_reporter.num_retracted_reqs),
                'request_ids': [req.rid for req in batch.reqs],
            }
        return original_run(self, batch, *args, **kwargs)

    def drain():
        while pending and pending[0][1].query():
            start, end, record = pending.popleft()
            record['forward_ms'] = start.elapsed_time(end)
            emit(record)

    def forward(self, batch, *args, **kwargs):
        nonlocal manifest_written
        drain()
        if not manifest_written:
            sa = self.server_args
            if (sa.tp_size, sa.dp_size, sa.pp_size) != (1, 1, 1):
                raise RuntimeError('Step1 v1 requires TP1/DP1/PP1')
            if type(self.model).__name__ != 'Qwen2_5_VLForConditionalGeneration':
                raise RuntimeError('Frozen-state replay is validated only for Qwen2.5-VL')
            if any((sa.sidp_size, sa.speculative_algorithm, sa.enable_lora,
                    sa.enable_hierarchical_cache, sa.enable_hisparse,
                    sa.enable_two_batch_overlap, sa.enable_single_batch_overlap)):
                raise RuntimeError('Unsupported stateful/parallel extension for Step1 replay')
            if self.model_config.is_hybrid_swa or self.model_config.is_encoder_decoder:
                raise RuntimeError('Step1 replay requires a plain full-attention decoder')
            sources = {}
            for cls in (ModelRunner, Scheduler):
                import inspect
                path = Path(inspect.getfile(cls))
                sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            emit({'kind': 'manifest', 'timestamp': time.time(),
                  'model_class': type(self.model).__name__, 'sources_sha256': sources,
                  'server_args': dataclasses.asdict(sa),
                  'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
                  'scope': 'ModelRunner.forward; includes graph input preparation and logits; excludes sampling'})
            manifest_written = True
        if not current or not batch.forward_mode.is_decode():
            return original_forward(self, batch, *args, **kwargs)
        ctl = control
        b = int(batch.batch_size)
        lens = batch.seq_lens_cpu
        if lens is None:
            raise RuntimeError('CPU sequence lengths required; refuse hidden GPU synchronization')
        record = dict(current, kind='decode', batch_size=b,
                      seq_lens=[int(x) for x in lens.tolist()])
        key = (ctl['trial'], b)
        counts[key] += 1
        record['batch_occurrence'] = counts[key]
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = original_forward(self, batch, *args, **kwargs)
        end.record()
        graph = bool(result.can_run_graph)
        record['cuda_graph'] = graph
        record['executed_batch'] = int(self.decode_cuda_graph_runner.bs) if graph else b
        if ctl['phase'] == 'capacity':
            # Defer event collection; no per-step host/device synchronization.
            pending.append((start, end, record))
            return result
        period = int(ctl.get('sample_every', 64))
        limit = int(ctl.get('windows_per_batch', 6))
        if counts[key] % period or samples[key] >= limit:
            return result
        if current['pool']['is_hybrid_swa'] or current['pool']['is_hybrid_ssm']:
            raise RuntimeError('Frozen-state replay must not mutate SWA/SSM state')
        # Reuse this real decode state at the same token position. Plain full
        # attention overwrites only its current KV slot; past KV/MRoPE are kept.
        # No sampling/scheduler step happens during the repetitions.
        reference = result.logits_output.next_token_logits.clone()
        for _ in range(int(ctl.get('warmup', 2))):
            result = original_forward(self, batch, *args, **kwargs)
        torch.cuda.current_stream().synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        repeats = int(ctl.get('replays', 12))
        wall_start = time.perf_counter()
        start.record()
        for _ in range(repeats):
            result = original_forward(self, batch, *args, **kwargs)
        end.record()
        end.synchronize()  # one collection boundary per measured window
        wall_ms = 1000 * (time.perf_counter() - wall_start)
        actual = result.logits_output.next_token_logits
        equal = bool(torch.allclose(reference, actual, rtol=1e-3, atol=1e-3))
        argmax_equal = bool(torch.equal(reference.argmax(-1), actual.argmax(-1)))
        max_diff = float((reference - actual).abs().max().item())
        elapsed = start.elapsed_time(end)
        emit(dict(record, kind='static_replay', replays=repeats,
                  elapsed_ms=elapsed, window_wall_ms=wall_ms,
                  forward_ms=elapsed/repeats,
                  forward_equivalent_tokens=b*repeats,
                  logits_allclose=equal, argmax_equal=argmax_equal,
                  max_abs_logit_diff=max_diff))
        samples[key] += 1
        if not (equal and argmax_equal):
            raise RuntimeError('Frozen-state replay changed logits; measurement invalid')
        return result

    Scheduler.run_batch = run_batch
    ModelRunner.forward = forward
    # The hook factory installs runner/scheduler wrappers after graph capture;
    # this harmless hook is unused on graph replay and changes no model output.
    return lambda module, args, output: None


def launch(args):
    directory = Path(args.directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if list(directory.glob('trace.*.jsonl')):
        raise SystemExit('Trace directory already exists: use a fresh run directory; do not mix service configurations')
    dump(directory / 'control.json', {'phase': 'idle'})
    spec = importlib.util.spec_from_file_location('step1_user_launcher', args.launcher)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.build_cmd
    hook = [{'name': 'sidp-step1', 'target_modules': [''],
             'hook_factory': 'step1_probe:install',
             'config': {'directory': str(directory)}}]

    def build(*pos, **kw):
        return original(*pos, **kw) + ['--forward-hooks', json.dumps(hook)]

    module.build_cmd = build
    os.environ['PYTHONPATH'] = str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get('PYTHONPATH', '')
    sys.argv = [str(args.launcher)] + args.launcher_args
    return module.main()


def trial(args):
    directory = Path(args.directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / args.trial
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.trial):
        raise SystemExit('Trial ID must use letters, digits, underscores or hyphens')
    if prefix.with_suffix('.trial.json').exists():
        raise SystemExit('Trial already exists; choose a fresh --trial')
    before = http(args.base_url, '/v1/loads')
    if any(x['num_running_reqs'] or x['num_waiting_reqs'] for x in before['loads']):
        raise SystemExit('Service is busy; wait for the previous workload to drain')
    if not list(directory.glob('trace.*.jsonl')):
        raise SystemExit('No trace file: restart using the probe launch command')
    if args.cold_cache:
        http(args.base_url, '/flush_cache')
    control = {'trial': args.trial, 'phase': args.phase, 'sample_every': args.sample_every,
               'windows_per_batch': args.windows_per_batch, 'replays': args.replays, 'warmup': 2}
    argv = [sys.executable, str(args.test_script), '--base-url', args.base_url,
            '--limit', str(args.limit), '--concurrency', str(args.concurrency),
            '--offset', str(args.offset), '--output', str(prefix.with_suffix('.results.jsonl'))]
    argv += args.test_args
    info = {'trial': args.trial, 'phase': args.phase, 'concurrency': args.concurrency,
            'limit': args.limit, 'offset': args.offset, 'cold_cache': args.cold_cache,
            'trial_timeout_s': args.trial_timeout,
            'control': control, 'argv': argv, 'started': time.time(),
            'server_info': http(args.base_url, '/get_server_info'), 'loads_before': before,
            'test_script_sha256': hashlib.sha256(args.test_script.read_bytes()).hexdigest(),
            'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dump(prefix.with_suffix('.trial.json'), info)
    process = None
    try:
        dump(directory / 'control.json', control)
        with prefix.with_suffix('.client.log').open('w') as output:
            process = subprocess.Popen(argv, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + args.trial_timeout
            next_status = time.monotonic() + 30
            loads = prefix.with_suffix('.loads.jsonl').open('w', buffering=1)
            with loads:
                while process.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Trial time budget exceeded; inspect client log and server state')
                    if time.monotonic() > next_status:
                        print(f"{args.trial}: workload running, elapsed={time.time()-info['started']:.0f}s", flush=True)
                        next_status = time.monotonic() + 30
                    try:
                        loads.write(json.dumps(http(args.base_url, '/v1/loads')) + '\n')
                    except Exception as e:
                        loads.write(json.dumps({'timestamp': time.time(), 'error': repr(e)}) + '\n')
                    time.sleep(1)
            info['returncode'] = process.returncode
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            info['returncode'] = process.returncode
        info['finished'] = time.time()
        dump(prefix.with_suffix('.trial.json'), info)
        dump(directory / 'control.json', {'phase': 'idle'})
    print(json.dumps({k:info[k] for k in ('trial','phase','concurrency','returncode')}, ensure_ascii=False))
    return info['returncode']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('launch', help='Wrap this workspace user launcher; -- precedes its arguments')
    a.add_argument('--launcher', type=Path, required=True)
    a.add_argument('--directory', required=True)
    a.add_argument('launcher_args', nargs=argparse.REMAINDER)
    a = sub.add_parser('trial', help='Run real workload with capacity or frozen-state sampling')
    a.add_argument('--test-script', type=Path, required=True)
    a.add_argument('--directory', required=True)
    a.add_argument('--trial', required=True)
    a.add_argument('--phase', choices=['capacity','static'], required=True)
    a.add_argument('--concurrency', type=int, required=True)
    a.add_argument('--limit', type=int, required=True)
    a.add_argument('--offset', type=int, default=0)
    a.add_argument('--base-url', default='http://127.0.0.1:8080')
    a.add_argument('--cold-cache', action='store_true')
    a.add_argument('--sample-every', type=int, default=64)
    a.add_argument('--windows-per-batch', type=int, default=6)
    a.add_argument('--replays', type=int, default=12)
    a.add_argument('--trial-timeout', type=int, default=1800)
    a.add_argument('test_args', nargs=argparse.REMAINDER)
    args = p.parse_args()
    for name in ('concurrency','limit','sample_every','windows_per_batch','replays','trial_timeout'):
        if hasattr(args, name) and getattr(args,name) < 1:
            p.error(name + ' must be positive')
    for name in ('launcher_args','test_args'):
        values = getattr(args, name, [])
        if values[:1] == ['--']:
            setattr(args, name, values[1:])
    if args.command == 'trial':
        reserved = {'--output','--limit','--concurrency','--offset','--base-url'}
        if any(x.split('=')[0] in reserved for x in args.test_args):
            p.error('Set pressure/output parameters on trial, not after --')
    return launch(args) if args.command == 'launch' else trial(args)


if __name__ == '__main__':
    sys.exit(main())
