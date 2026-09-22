#!/usr/bin/env python3
"""Compare frozen plans with native independent services using the real client.

No forward hook. Launch/stop reuse the adaptation runner's PID identity guards.
Run in the GPU environment; transport and file synchronization are external.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from business_core import read, write, sha, validate_plan, load_best3


def module_at(path):
    spec = importlib.util.spec_from_file_location('comparison_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu_snapshot():
    import pynvml
    pynvml.nvmlInit()
    try:
        rows = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            rows.append(dict(gpu=i, uuid=pynvml.nvmlDeviceGetUUID(h), name=pynvml.nvmlDeviceGetName(h),
                free_bytes=pynvml.nvmlDeviceGetMemoryInfo(h).free,
                processes=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]))
        return rows
    finally:
        pynvml.nvmlShutdown()


def load_config(path):
    import yaml
    c = yaml.safe_load(path.read_text())
    if c.get('task', {}).get('mode', 'measure') != 'measure':
        raise ValueError('This runner only measures; use build_report.py for report_only tasks')
    products = c.get('inputs', {}).get('distribution_products')
    if products:
        selected = load_best3(Path(products))
        selected_paths = {name: str(file) for name, file in selected.items()}
        if c['comparison'].get('plans') and c['comparison']['plans'] != selected_paths:
            raise ValueError('Explicit plans differ from distribution_opt best3')
        c['comparison']['plans'] = selected_paths
        if not c['comparison'].get('blocks'):
            repetitions = c['comparison'].get('candidate_repetitions', 2)
            c['comparison']['blocks'] = [dict(variant='baseline', repetitions=1)] + [dict(variant=name, repetitions=repetitions) for name in selected] + [dict(variant='baseline', repetitions=1)]
    if c['adapter'] != 'qwen2_5_vl_bf16_8x_tp1_pp1' or c['deployment']['gpu_groups'] != [[i] for i in range(8)]:
        raise ValueError('Only the existing Qwen BF16 8-service adapter is implemented')
    if c['sidp'] != dict(prefetch='compute', copy='dma', sync='event', coordination='none', graph='native'):
        raise ValueError('Unsupported execution combination')
    if c['workload']['mode'] != 'original' or c['workload']['output_validation'] != 'runtime_only':
        raise ValueError('Preserve the agreed real workload and validation scope')
    if c['measurement']['cache_policy'] != 'flush_each_trial_natural_prefix_hits' or c['lifecycle']['on_finish'] != 'stop_owned':
        raise ValueError('Unsupported lifecycle/cache policy')
    if not 8 <= c['measurement']['concurrency'] < c['measurement']['requests']:
        raise ValueError('Need sufficient pressure, and requests > concurrency')
    forbidden = {'--output', '--limit', '--concurrency', '--offset', '--base-url', '--model', '--input',
                 '--max-completion-tokens', '--ignore-eos', '--workload-mode'}
    if any(a.split('=')[0] in forbidden for a in c['workload']['extra_args']):
        raise ValueError('Do not override workload or generation in extra_args')
    if any(a.split('=')[0] in {'--forward-hooks', '--disable-cuda-graph', '--disable-radix-cache'} for a in c['service']['args']):
        raise ValueError('This comparison requires native Graph, radix cache, no forward probe')
    for block in c['comparison']['blocks']:
        if block['variant'] not in {'baseline', *c['comparison']['plans']} or block['repetitions'] < 1:
            raise ValueError('Invalid comparison block')
    return c


def prepare(args, c):
    run = args.run_dir
    if run.exists():
        raise RuntimeError('Use a fresh run directory; do not resubmit after a transport disconnect')
    gpus = gpu_snapshot()
    if len(gpus) != 8 or any(g['processes'] for g in gpus):
        raise RuntimeError('Need all eight GPUs idle; unrelated processes are never killed')
    plans = {}
    for name, path in c['comparison']['plans'].items():
        p = read(path)
        if p['meta']['num_layers'] != 64 or p['meta']['dp_size'] != 8:
            raise ValueError('Wrong frozen plan topology')
        validate_plan(p, 64, 8, p['meta']['fetch_count'])
        plans[name] = p
    model_path = Path(c['model']['path']) / 'config.json'
    model = read(model_path)
    if (model['architectures'] != ['Qwen2_5_VLForConditionalGeneration'] or model['num_hidden_layers'] != 64
            or model['torch_dtype'] != 'bfloat16' or model.get('quantization_config')):
        raise ValueError('Wrong model')
    w, m = c['workload'], c['measurement']
    selected = []
    with Path(w['input']).open('rb') as stream:
        for i, line in enumerate(stream):
            if w['offset'] <= i < w['offset'] + m['requests']:
                selected.append(line)
            if i + 1 >= w['offset'] + m['requests']:
                break
    if len(selected) != m['requests']:
        raise ValueError('Not enough requests')
    sources = [Path(__file__), Path(__file__).with_name('business_core.py'), args.runner,
        Path(w['test_script']), Path('run_jsonl_chat_batch.py'), model_path,
        *[Path('sglang/python/sglang/srt') / p for p in ['models/qwen2.py', 'models/qwen2_5_vl.py',
          'model_executor/model_runner.py', 'layers/sidp/sidp_manager.py', 'layers/sidp/weight_codec.py', 'layers/sidp/cuda_memcpy.py']]]
    hashes = {str(p): sha(p) for p in sources}
    run.mkdir(parents=True)
    write(run / 'config.json', c)
    (run / 'task_config.yaml').write_bytes(args.config.read_bytes())
    write(run / 'environment.json', dict(gpus=gpus, model=model, source_sha256=hashes,
        versions={p: importlib.metadata.version(p) for p in ['torch', 'sglang', 'sglang-router', 'transformers']},
        input=dict(path=w['input'], offset=w['offset'], count=len(selected),
                   sha256=hashlib.sha256(b''.join(selected)).hexdigest()),
        plan_sha256={name: sha(path) for name, path in c['comparison']['plans'].items()},
        forward_probe=False))
    for p in sources:
        if p.name in {'run_business.py', 'business_core.py', 'run_case.py', 'run_test.py', 'run_jsonl_chat_batch.py'}:
            dst = run / 'executed_tools' / p.name
            dst.parent.mkdir(exist_ok=True)
            dst.write_bytes(p.read_bytes())
    for name in plans:
        dst = run / 'plans' / f'{name}.json'
        dst.parent.mkdir(exist_ok=True)
        dst.write_bytes(Path(c['comparison']['plans'][name]).read_bytes())
    write(run / 'progress.json', dict(phase='prepared'))


def trial(c, adapter, directory, trial_id):
    w, m = c['workload'], c['measurement']
    for port in c['deployment']['service_ports']:
        loads = adapter.http(f'http://127.0.0.1:{port}', '/v1/loads')
        if any(x['num_running_reqs'] or x['num_waiting_reqs'] for x in loads['loads']):
            raise RuntimeError('Previous trial has not drained')
        adapter.http(f'http://127.0.0.1:{port}', '/flush_cache')
    offsets = [(directory / f'worker_{r}.log').stat().st_size for r in range(8)]
    output = directory / f'{trial_id}.results.jsonl'
    argv = [sys.executable, w['test_script'], '--model', c['model']['path'], '--base-url', c['deployment']['router']['base_url'],
        '--input', w['input'], '--workload-mode', 'original', '--offset', str(w['offset']), '--limit', str(m['requests']),
        '--concurrency', str(m['concurrency']), '--output', str(output), *w['extra_args']]
    t = dict(trial=trial_id, argv=argv, started=time.time(), log_offsets=offsets)
    write(directory / f'{trial_id}.trial.json', t)
    process = None
    try:
        with (directory / f'{trial_id}.client.log').open('w') as log:
            process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            identity = adapter.proc_identity(process.pid)
            write(directory / 'active_client.json', dict(pid=process.pid, start_ticks=identity['start_ticks'], argv=argv))
            deadline, last = time.monotonic() + m['trial_timeout_s'], 0
            while process.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError('Client trial timed out')
                if time.monotonic() - last >= 30:
                    print(f'{directory.parent.name}/{directory.name}/{trial_id}: elapsed={time.time()-t["started"]:.0f}s', flush=True)
                    last = time.monotonic()
                time.sleep(1)
        t['returncode'] = process.returncode
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        t['finished'] = time.time()
        t['client_process_wall_s'] = t['finished'] - t['started']
        write(directory / f'{trial_id}.trial.json', t)
    rows = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    summary_path = output.with_suffix('.summary.json')
    summary = read(summary_path) if summary_path.exists() else {}
    t['all_requests_succeeded'] = (t['returncode'] == 0 and len(rows) == m['requests']
        and {r.get('index') for r in rows} == set(range(w['offset'], w['offset'] + m['requests']))
        and all(r.get('ok') and r.get('response', {}).get('choices') for r in rows)
        and summary.get('successes') == m['requests'] and summary.get('failures') == 0)
    t['summary'] = summary
    t['members'] = []
    for rank in range(8):
        with (directory / f'worker_{rank}.log').open('rb') as stream:
            stream.seek(offsets[rank])
            log = stream.read().decode(errors='replace')
        pairs = [(int(a), int(b)) for a, b in re.findall(r'#new-token:\s*(\d+),\s*#cached-token:\s*(\d+)', log)]
        decode_lines = [line for line in log.splitlines() if 'Decode batch' in line]
        batches = [int(v) for line in decode_lines for v in re.findall(r'#running-req:\s*(\d+)', line)]
        t['members'].append(dict(rank=rank, retractions=sum(int(v) for v in re.findall(r'#retracted_reqs:\s*(\d+)', log)),
            fatal_lines=[line for line in log.splitlines() if re.search(r'CUDA out of memory|CUDA error|Traceback|illegal memory access', line)],
            decode_log_count=len(decode_lines), sampled_batch_counts=dict(collections.Counter(batches)),
            graph_true_lines=sum('cuda graph: True' in line for line in decode_lines),
            graph_false_lines=sum('cuda graph: False' in line for line in decode_lines),
            prefix_cache=dict(prefill_batches=len(pairs), nonzero_cached_batches=sum(b > 0 for a, b in pairs),
                              sum_new_tokens=sum(a for a, b in pairs), sum_cached_tokens=sum(b for a, b in pairs))))
    t['retractions'] = sum(r['retractions'] for r in t['members'])
    t['no_runtime_error'] = not any(r['fatal_lines'] for r in t['members'])
    t['raw_sha256'] = {p.name: sha(p) for p in [output, summary_path, directory / f'{trial_id}.client.log'] if p.exists()}
    write(directory / f'{trial_id}.trial.json', t)
    print(json.dumps(dict(variant=directory.name, trial=trial_id, success=t['all_requests_succeeded'],
        elapsed_s=summary.get('elapsed_s'), output_token_s=summary.get('usage', {}).get('output_tokens_per_second'),
        retractions=t['retractions'])), flush=True)
    return t


def run_block(args, c, index, spec):
    run, name = args.run_dir, spec['variant']
    root = run / 'blocks' / f'{index:02d}_{name}'
    directory = root / name
    if any(g['processes'] for g in gpu_snapshot()):
        raise RuntimeError('GPU occupied before block')
    root.mkdir(parents=True)
    if name != 'baseline':
        dst = root / 'plans' / f'{name}.json'
        dst.parent.mkdir()
        dst.write_bytes((run / 'plans' / f'{name}.json').read_bytes())
    adapter = module_at(args.runner)
    adapter.make_plans = lambda *_: None
    env = dict(c['service']['environment'], SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='false')
    rc = dict(deployment=c['deployment'], case_runtime=dict(environment=env, server_args=c['service']['args'],
        startup_timeout_s=c['service']['startup_timeout_s'], plan_specs={}), validation=dict(plan_limit=0))
    trials = []
    try:
        write(run / 'progress.json', dict(phase='launching', block=str(root.relative_to(run)), variant=name))
        adapter.launch(rc, dict(model=c['model']), root, name)
        resolved = []
        for rank in range(8):
            log = (directory / f'worker_{rank}.log').read_text()
            if name != 'baseline':
                layouts = [json.loads(m.group(1)) for m in re.finditer(r'resolved layout: (\{[^\n]+\})', log)]
                actual = sorted(l for row in layouts for l in row['fetch_layers'])
                if actual != read(run / 'plans' / f'{name}.json')['fetch_layers'][str(rank)]:
                    raise RuntimeError(f'Plan did not take effect: rank {rank}')
                if 'weight IPC=requester_context_raw' not in log or 'torch_peer_views=0' not in log:
                    raise RuntimeError('Raw CUDA IPC path required')
                resolved.append(dict(rank=rank, layouts=layouts))
        write(directory / 'resolved_layouts.json', resolved)
        for i in range(spec['repetitions']):
            write(run / 'progress.json', dict(phase='trial', block=str(root.relative_to(run)), variant=name, repetition=i+1))
            t = trial(c, adapter, directory, f'r{i+1}')
            trials.append(t)
            write(directory / 'result.json', dict(completed=False, variant=name, trials=trials))
            if not t['all_requests_succeeded'] or not t['no_runtime_error']:
                raise RuntimeError('Request/runtime failure; inspect before continuing')
        write(directory / 'result.json', dict(completed=True, variant=name, trials=trials))
    except BaseException as e:
        write(root / 'error.json', dict(error=repr(e), timestamp=time.time()))
        raise
    finally:
        adapter.stop(root)
        deadline = time.monotonic() + 60
        while True:
            gpus = gpu_snapshot()
            if not any(g['processes'] for g in gpus):
                break
            if time.monotonic() > deadline:
                raise RuntimeError('GPU cleanup incomplete')
            time.sleep(1)
        write(root / 'cleanup.json', dict(gpus=gpus, timestamp=time.time()))


def summarize(run):
    records = []
    for path in sorted(run.glob('blocks/*/*/result.json')):
        data = read(path)
        for t in data['trials']:
            s = t['summary']
            records.append(dict(variant=data['variant'], block=path.parent.parent.name, trial=t['trial'],
                evidence=str(path.parent.relative_to(run)), valid=t['all_requests_succeeded'] and t['no_runtime_error'],
                elapsed_s=s['elapsed_s'], output_tokens=s['usage']['output_tokens'],
                input_tokens=s['usage']['input_tokens'], output_token_s=s['usage']['output_tokens_per_second'],
                success=s['successes'], failures=s['failures'], retractions=t['retractions']))
    grouped = {}
    for name in dict.fromkeys(t['variant'] for t in records):
        rows = [t for t in records if t['variant'] == name]
        grouped[name] = dict(trials=rows, mean_elapsed_s=statistics.mean(t['elapsed_s'] for t in rows),
            pooled_output_token_s=sum(t['output_tokens'] for t in rows)/sum(t['elapsed_s'] for t in rows),
            mean_output_token_s=statistics.mean(t['output_token_s'] for t in rows),
            retractions=sum(t['retractions'] for t in rows), valid=all(t['valid'] for t in rows))
    write(run / 'comparison.json', dict(variants=grouped, trials=records))
    return dict(variants={k: {a:b for a,b in v.items() if a != 'trials'} for k,v in grouped.items()})


def status(run):
    progress = read(run / 'progress.json') if (run / 'progress.json').exists() else {'phase':'missing'}
    live = []
    if 'block' in progress:
        directory = run / progress['block'] / progress['variant']
        for p in sorted(directory.glob('worker_*.log')):
            live.append(dict(worker=p.name, tail=p.read_text(errors='replace').splitlines()[-1:]))
    return dict(progress=progress, workers=live,
        results=[dict(block=p.parent.parent.name, variant=read(p)['variant'], completed=read(p)['completed'],
            trials=[dict(trial=t['trial'], elapsed_s=t['summary']['elapsed_s'],
                output_token_s=t['summary']['usage']['output_tokens_per_second'], retractions=t['retractions'])
                for t in read(p)['trials']]) for p in sorted(run.glob('blocks/*/*/result.json'))],
        errors={str(p.relative_to(run)):read(p) for p in run.glob('blocks/*/error.json')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['preflight', 'run', 'status', 'report', 'stop'])
    p.add_argument('--config', type=Path)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--runner', type=Path)
    p.add_argument('--sync-files', nargs='*', default=[])
    args = p.parse_args()
    if args.command == 'preflight':
        print(json.dumps(dict(gpus=gpu_snapshot(), cwd=os.getcwd())), flush=True)
    elif args.command == 'status':
        print(json.dumps(status(args.run_dir), ensure_ascii=False), flush=True)
    elif args.command == 'report':
        print(json.dumps(summarize(args.run_dir)), flush=True)
    elif args.command == 'stop':
        adapter = module_at(args.runner)
        for root in sorted((args.run_dir / 'blocks').glob('*')):
            for path in root.glob('*/active_client.json'):
                r = read(path)
                if adapter.alive(r):
                    os.killpg(r['pid'], signal.SIGTERM)
            adapter.stop(root)
    else:
        c = load_config(args.config)
        prepare(args, c)
        try:
            for i, spec in enumerate(c['comparison']['blocks']):
                run_block(args, c, i, spec)
                summarize(args.run_dir)
            write(args.run_dir / 'progress.json', dict(phase='completed'))
        except BaseException as e:
            write(args.run_dir / 'failure.json', dict(error=repr(e), timestamp=time.time()))
            raise


if __name__ == '__main__':
    main()
