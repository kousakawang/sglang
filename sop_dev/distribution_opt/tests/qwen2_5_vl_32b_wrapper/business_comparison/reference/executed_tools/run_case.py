#!/usr/bin/env python3
"""Run an explicitly configured, independent-service SIDP adaptation case.

Commands run in the GPU environment. Use the configured transport outside this
script. Launch all members before waiting for readiness; stop only recorded
process groups whose /proc start time still matches this run.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def http(url, path='/health', timeout=10):
    with urllib.request.urlopen(url.rstrip('/') + path, timeout=timeout) as response:
        body = response.read()
        if not body:
            return {}
        try:
            return json.loads(body)
        except ValueError:
            return body.decode('utf-8', errors='replace')


def proc_identity(pid):
    try:
        # The command in parentheses may contain spaces.
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return {'start_ticks': stat[19], 'pgid': os.getpgid(pid), 'state': stat[0]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(record):
    current = proc_identity(record['pid'])
    return (current is not None and current['state'] != 'Z'
            and current['start_ticks'] == record['start_ticks']
            and current['pgid'] == record['pid'])


def spawn(argv, log, env):
    with Path(log).open('w') as stream:
        process = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
    identity = proc_identity(process.pid)
    if identity is None:
        raise RuntimeError(f'Process exited before registration: {argv}; see {log}')
    return dict(pid=process.pid, start_ticks=identity['start_ticks'],
                argv=argv, log=str(log))


def stop(run):
    state_path = run / 'active_processes.json'
    if not state_path.exists():
        return
    state = read_json(state_path)
    records = list(reversed(state['processes']))
    for record in records:
        if alive(record):
            os.killpg(record['pid'], signal.SIGTERM)
    deadline = time.monotonic() + 30
    while any(alive(r) for r in records) and time.monotonic() < deadline:
        time.sleep(1)
    for record in records:
        if alive(record):
            os.killpg(record['pid'], signal.SIGKILL)
    state['stopped_at'] = time.time()
    write_json(state_path, state)
    print('Stopped recorded service groups.', flush=True)


def read_config(path):
    config = yaml.safe_load(path.read_text())
    source_path = Path(config['source_task_config'])
    if not source_path.is_absolute():
        source_path = path.parent / source_path
    source = yaml.safe_load(source_path.read_text())
    groups = config['deployment']['gpu_groups']
    if len(groups) < 2 or len({len(g) for g in groups}) != 1:
        raise ValueError('Need at least two same-size service GPU groups')
    if config['sidp'] != dict(shared_weights='ffn', prefetch_policy='compute',
                              copy_backend='dma', slot_sync='event', coordination='none',
                              cuda_graph='native', fetch_plan=dict(mode='agent_generate',
                                  per_stage_fetch_multiple=2, owner_always_resident=True)):
        raise ValueError('This runner implements the agreed compute/DMA/Event case only')
    flat = [gpu for group in groups for gpu in group]
    if flat != list(range(len(flat))):
        raise ValueError('Current external/PP SIDP requires contiguous physical GPU mapping from 0')
    if len(config['deployment']['service_ports']) != len(groups):
        raise ValueError('One HTTP port is required per complete service')
    if config['validation']['request_count'] < len(groups):
        raise ValueError('Request set must cover the entire service group')
    if (config['validation']['repetitions'] != 1
            or config['validation']['generation_policy'] != 'preserve_source'
            or config['validation']['output_comparison'] != 'per_request_exact'):
        raise ValueError('This case runner uses one run per variant, original generation parameters and exact outputs')
    return config, source


def make_plans(config, source, run):
    world = len(config['deployment']['gpu_groups'])
    pp = len(config['deployment']['gpu_groups'][0])
    layers = json.loads((Path(source['model']['path']) / 'config.json').read_text())['num_hidden_layers']
    if layers % pp:
        raise ValueError('This case generator needs an equal PP layer partition')
    segment = layers // pp
    specs = config['case_runtime']['plan_specs']
    if len(specs) != config['validation']['plan_limit']:
        raise ValueError('plan_limit must match the explicit case plan set')
    for name, spec in specs.items():
        count = spec['fetch_per_stage']
        if count < 2 or count % 2:
            raise ValueError('Use positive even fetch counts for these release tests')
        fetch = {}
        for rank in range(world):
            row = []
            for stage in range(pp):
                offset = stage * segment
                eligible = [offset + lid for lid in range(segment) if lid % world != rank]
                if count > len(eligible):
                    raise ValueError(f'Not enough non-owner layers: {name}/{rank}/{stage}')
                if spec['layout'] == 'spread':
                    row += [eligible[j * len(eligible) // count] for j in range(count)]
                elif spec['layout'] == 'tail':
                    row += eligible[-count:]
                else:
                    raise ValueError('Unknown layout')
            fetch[str(rank)] = row
        plan = dict(meta=dict(dp_size=world, num_layers=layers,
                             topology=f'external_{world}xPP{pp}', note=name), fetch_layers=fetch)
        destination = run / 'plans' / f'{name}.json'
        if destination.exists() and read_json(destination) != plan:
            raise RuntimeError(f'Refusing to change an existing plan: {destination}')
        write_json(destination, plan)


def worker_command(config, source, run, variant, rank):
    groups = config['deployment']['gpu_groups']
    world, pp = len(groups), len(groups[0])
    argv = [sys.executable, '-m', 'sglang.launch_server', '--model-path', source['model']['path'],
            '--host', '127.0.0.1', '--port', str(config['deployment']['service_ports'][rank]),
            '--tensor-parallel-size', '1', '--data-parallel-size', '1',
            '--pipeline-parallel-size', str(pp), '--base-gpu-id', str(groups[rank][0]),
            *config['case_runtime']['server_args']]
    if variant != 'baseline':
        argv += ['--sidp-size', str(world), '--sidp-k', '1', '--sidp-cache-cycles', '2',
                 '--sidp-prefetch-policy', 'compute', '--sidp-copy-backend', 'dma',
                 '--sidp-slot-sync', 'event', '--sidp-rdzv-host', config['deployment']['rdzv_host'],
                 '--sidp-rdzv-port', str(config['deployment']['rdzv_port']),
                 '--sidp-fetch-plan', str(run / 'plans' / f'{variant}.json'),
                 '--sidp-enable-debug-logging']
        if pp == 1:
            argv += ['--sidp-external-mode', '--sidp-member-rank', str(rank),
                     '--sidp-world-size', str(world)]
        else:
            argv += ['--sidp-cross-pp', '--sidp-pp-group-id', str(rank),
                     '--sidp-num-pp-groups', str(world)]
    return argv


def snapshot(config, run, variant):
    out = []
    for rank, port in enumerate(config['deployment']['service_ports']):
        info = http(f'http://127.0.0.1:{port}', '/get_server_info')
        states = info.get('internal_states', [])
        keys = ('model_path', 'tp_size', 'dp_size', 'pp_size', 'base_gpu_id', 'mem_fraction_static',
                'kv_cache_dtype', 'sidp_size', 'sidp_member_rank', 'sidp_fetch_plan', 'sidp_slot_sync',
                'sidp_copy_backend', 'sidp_prefetch_policy', 'sidp_coord_mode',
                'cuda_graph_config', 'max_total_num_tokens')
        out.append(dict(member_rank=rank, configuration={k: info.get(k) for k in keys},
                        internal_states=[{k: s.get(k) for k in ('memory_usage', 'startup_time',
                                                               'max_total_num_tokens')}
                                         for s in states]))
    write_json(run / variant / 'server_info.json', out)
    return out


def launch(config, source, run, variant):
    directory = run / variant
    if (directory / 'launch.json').exists():
        raise RuntimeError('Variant already launched; use a new run directory for retries')
    state_path = run / 'active_processes.json'
    if state_path.exists() and any(alive(r) for r in read_json(state_path)['processes']):
        raise RuntimeError('Stop the recorded active group before launching another variant')
    make_plans(config, source, run)
    router = config['deployment']['router']
    from urllib.parse import urlsplit
    router_url = urlsplit(router['base_url'])
    pp = len(config['deployment']['gpu_groups'][0])
    ports = list(config['deployment']['service_ports']) + [router_url.port]
    if variant != 'baseline':
        ports += [config['deployment']['rdzv_port'] + i for i in range(pp)]
    if len(ports) != len(set(ports)):
        raise ValueError('Service/router/rendezvous ports overlap')
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1', port))  # occupied ports are never killed here
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **config['case_runtime']['environment'])
    processes = []
    state = dict(variant=variant, processes=processes, created_at=time.time())
    def save_state():
        write_json(state_path, state)
        write_json(directory / 'launch.json', state)
    try:
        for rank in range(len(config['deployment']['gpu_groups'])):
            command = worker_command(config, source, run, variant, rank)
            processes.append(spawn(command, directory / f'worker_{rank}.log', env))
            save_state()
        pending = set(range(len(processes)))
        deadline = time.monotonic() + config['case_runtime']['startup_timeout_s']
        next_status = 0
        while pending:
            if not all(alive(r) for r in processes):
                raise RuntimeError('Worker exited during startup; inspect worker logs')
            if time.monotonic() > deadline:
                raise TimeoutError(f'Worker startup timed out: {pending}')
            for rank in list(pending):
                try:
                    http(f"http://127.0.0.1:{config['deployment']['service_ports'][rank]}", timeout=1)
                    pending.remove(rank)
                except (OSError, ValueError):
                    pass
            if time.monotonic() > next_status:
                print(f'{variant}: waiting for members {sorted(pending)}', flush=True)
                next_status = time.monotonic() + 20
            if pending:
                time.sleep(2)
        urls = [f'http://127.0.0.1:{p}' for p in config['deployment']['service_ports']]
        router_cmd = [sys.executable, '-m', 'sglang_router.launch_router',
                      '--host', router_url.hostname, '--port', str(router_url.port),
                      '--policy', router['policy'], '--worker-urls', *urls]
        processes.append(spawn(router_cmd, directory / 'router.log', env))
        save_state()
        deadline = time.monotonic() + 180
        while True:
            if not alive(processes[-1]):
                raise RuntimeError('Router exited; inspect router.log')
            try:
                http(router['base_url'], timeout=2)
                break
            except (OSError, ValueError):
                if time.monotonic() > deadline:
                    raise TimeoutError('Router readiness timed out')
                time.sleep(2)
        snapshot(config, run, variant)
        state['ready_at'] = time.time()
        save_state()
        print(f'{variant}: all {len(urls)} services and router READY', flush=True)
    except BaseException:
        save_state()
        stop(run)
        raise


def trial(config, source, run, variant):
    directory = run / variant
    if (directory / 'trial.json').exists():
        raise RuntimeError('Trial already submitted; inspect it rather than submitting twice')
    state = read_json(run / 'active_processes.json')
    if state['variant'] != variant or not all(alive(p) for p in state['processes']):
        raise RuntimeError('The complete requested service group must be alive')
    for port in config['deployment']['service_ports']:
        http(f'http://127.0.0.1:{port}', '/flush_cache')
    validation = config['validation']
    total = validation['request_count']
    wave_size = config['case_runtime']['requests_per_wave']
    record = dict(variant=variant, started_at=time.time(), waves=[], completed=False)
    write_json(directory / 'trial.json', record)
    started = time.monotonic()
    for wave, start in enumerate(range(0, total, wave_size)):
        count = min(wave_size, total - start)
        output = directory / f'wave_{wave}.results.jsonl'
        command = [sys.executable, config['case_runtime']['test_script'],
                   '--model', source['model']['path'], '--base-url', config['deployment']['router']['base_url'],
                   '--limit', str(count), '--concurrency', str(min(count, validation['concurrency'])),
                   '--offset', str(validation['sample_offset'] + start), '--output', str(output),
                   *config['case_runtime']['test_args']]
        print(f'{variant} wave {wave}: {shlex.join(command)}', flush=True)
        with (directory / f'wave_{wave}.client.log').open('w') as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            remaining = validation['trial_timeout_s'] - (time.monotonic() - started)
            try:
                code = process.wait(timeout=max(1, remaining))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                record['error'] = 'trial_timeout'
                write_json(directory / 'trial.json', record)
                raise
        rows = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
        wave_record = dict(wave=wave, argv=command, returncode=code, count=len(rows),
                           successes=sum(bool(r.get('ok')) for r in rows))
        record['waves'].append(wave_record)
        write_json(directory / 'trial.json', record)
        if code or len(rows) != count or not all(r['ok'] for r in rows):
            raise RuntimeError(f'Client failed: {wave_record}')
    record.update(completed=True, finished_at=time.time(), wall_s=time.monotonic() - started)
    write_json(directory / 'trial.json', record)
    snapshot(config, run, variant)
    print(f'{variant}: completed {total} original multimodal requests in {record["wall_s"]:.2f}s', flush=True)


def report(config, source, run):
    variants = ['baseline', *config['case_runtime']['plan_specs']]
    records = {}
    errors = []
    world = len(config['deployment']['gpu_groups'])
    expected_indices = set(range(config['validation']['sample_offset'],
                                 config['validation']['sample_offset'] + config['validation']['request_count']))
    for variant in variants:
        directory = run / variant
        trial_data = read_json(directory / 'trial.json')
        rows = [json.loads(line) for p in sorted(directory.glob('wave_*.results.jsonl'))
                for line in p.read_text().splitlines()]
        by_index = {row['index']: row for row in rows}
        if not trial_data.get('completed') or set(by_index) != expected_indices or len(rows) != len(by_index):
            errors.append(f'{variant}: incomplete/duplicated request coverage')
        if not all(r.get('ok') and r.get('response', {}).get('choices') for r in rows):
            errors.append(f'{variant}: failed or empty response')
        members = read_json(directory / 'server_info.json')
        capacities, coverage, graph_replay, layouts, decode_batches = [], [], [], [], []
        if len(members) != world:
            errors.append(f'{variant}: incomplete member snapshots')
        plan = read_json(run / 'plans' / f'{variant}.json') if variant != 'baseline' else None
        for rank, member in enumerate(members):
            states = member['internal_states']
            capacities.append([s['memory_usage']['token_capacity'] for s in states])
            log = (directory / f'worker_{rank}.log').read_text(errors='replace')
            # Startup performs an HTTP warmup chat too; count only this trial.
            trial_log = log.rsplit('GET /flush_cache', 1)[-1]
            posts = len(re.findall(r'POST /v1/chat/completions HTTP/[^\n]*?200', trial_log))
            coverage.append(posts)
            graph_replay.append(bool(re.search(r'cuda graph:\s*True', trial_log, re.I)))
            decode_batches.append(sorted({int(x) for x in re.findall(r'Decode batch, #running-req:\s*(\d+)', trial_log)}))
            if not posts:
                errors.append(f'{variant}/member{rank}: no successful routed chat request in access log')
            if not graph_replay[-1]:
                errors.append(f'{variant}/member{rank}: no native CUDA Graph decode evidence')
            if re.search(r'Traceback \(most recent call last\)|CUDA out of memory|illegal memory access', log):
                errors.append(f'{variant}/member{rank}: runtime error in worker log')
            actual_layouts = [json.loads(m.group(1)) for m in re.finditer(r'resolved layout: (\{[^\n]+\})', log)]
            layouts.append(actual_layouts)
            if plan is not None:
                actual_fetch = sorted(lid for layout in actual_layouts for lid in layout['fetch_layers'])
                if actual_fetch != sorted(plan['fetch_layers'][str(rank)]):
                    errors.append(f'{variant}/member{rank}: runtime fetch layout differs from plan')
                for layout in actual_layouts:
                    if set(layout['owner_layers']) & set(layout['fetch_layers']):
                        errors.append(f'{variant}/member{rank}: owner fetched')
                effective = member['configuration']
                if (effective['sidp_prefetch_policy'], effective['sidp_copy_backend'], effective['sidp_slot_sync'],
                        effective['sidp_coord_mode']) != ('compute', 'dma', 'event', False):
                    errors.append(f'{variant}/member{rank}: wrong effective SIDP execution mode')
        records[variant] = dict(request_count=len(rows), successful_requests=sum(r.get('ok', False) for r in rows),
                                wall_s=trial_data.get('wall_s'), kv_tokens=capacities,
                                routed_requests_per_member=coverage, cuda_graph_decode=graph_replay,
                                observed_decode_batches=decode_batches, layouts=layouts, rows_by_index=by_index)
        latencies = sorted(row['latency_ms'] for row in rows)
        records[variant]['latency_ms_p50'] = latencies[(len(latencies) - 1) // 2] if latencies else None
        records[variant]['latency_ms_p95'] = latencies[min(len(latencies) - 1, int(len(latencies) * .95))] if latencies else None
        if plan is not None:
            pp = len(config['deployment']['gpu_groups'][0])
            segment = plan['meta']['num_layers'] // pp
            records[variant]['owner_fetch_counts_per_member_forward'] = {
                rank: dict(collections.Counter((lid % segment) % world for lid in fetch))
                for rank, fetch in plan['fetch_layers'].items()
            }
    baseline = records['baseline']
    def output(row):
        response = row.get('response') or {}
        return [{'message': choice.get('message'), 'finish_reason': choice.get('finish_reason')}
                for choice in response.get('choices', [])]
    for variant in variants[1:]:
        record = records[variant]
        mismatches = [index for index in expected_indices
                      if index not in baseline['rows_by_index'] or index not in record['rows_by_index']
                      or output(baseline['rows_by_index'][index]) != output(record['rows_by_index'][index])]
        record['output_mismatches'] = sorted(mismatches)
        record['outputs_equal'] = not mismatches
        record['elapsed_ratio_vs_baseline'] = record['wall_s'] / baseline['wall_s']
        record['kv_delta_tokens'] = [[value - base for value, base in zip(actual, reference)]
                                    for actual, reference in zip(record['kv_tokens'], baseline['kv_tokens'])]
        if mismatches:
            errors.append(f'{variant}: output differs for request indices {sorted(mismatches)}')
        if not all(delta > 0 for stage in record['kv_delta_tokens'] for delta in stage):
            errors.append(f'{variant}: no positive KV increase on every participating stage')
    # Validate the intended A/B/C contrast as well as each plan's own execution.
    if set(variants[1:]) == {'plan_a_spread8', 'plan_b_tail8', 'plan_c_spread16'}:
        plans = [read_json(run / 'plans' / f'{name}.json')['fetch_layers'] for name in variants[1:]]
        for rank in map(str, range(world)):
            if not (len(plans[0][rank]) == len(plans[1][rank]) < len(plans[2][rank])
                    and set(plans[0][rank]) != set(plans[1][rank])):
                errors.append(f'member{rank}: A/B/C do not implement the required plan contrasts')
        if not all(c > a for ac, cc in zip(records['plan_a_spread8']['kv_tokens'],
                                           records['plan_c_spread16']['kv_tokens'])
                   for a, c in zip(ac, cc)):
            errors.append('C does not increase KV capacity beyond A on every stage')
    for record in records.values():
        del record['rows_by_index']
    state = read_json(run / 'active_processes.json')
    result = dict(ready=not errors, errors=errors, model=source['model']['path'],
                  service_count=world, gpu_groups=config['deployment']['gpu_groups'],
                  scope='unquantized FFN; independent services; compute/DMA/Event; native decode Graph',
                  variants=records, predicts_sidp_throughput_gain=False,
                  final_service_variant=state['variant'], final_service_alive=all(alive(r) for r in state['processes']))
    write_json(run / 'evaluation_readiness.json', result)
    def token_range(values):
        flat = [value for stages in values for value in stages]
        low, high = min(flat), max(flat)
        return f'{low:,}' if low == high else f'{low:,}–{high:,}'

    lines = ['# Qwen2.5-VL-32B SIDP 适配实测', '',
             f'评测就绪：**{result["ready"]}**。{world} 个独立服务，通过相同 round_robin router 回放原始视频请求。',
             '原始 temperature=0、max_completion_tokens=2048、EOS 保留；按请求索引比较完整 message 与 finish_reason。',
             f'运行目录：`{run}`。FFN 使用模型原始精度；compute + DMA + Event、coord_none、原生 CUDA Graph。',
             '', '| 部署 | 成功请求 | 输出与 baseline | 总耗时 s | 耗时比 | 每卡 KV token | 每卡 KV 增量 |',
             '|---|---:|---|---:|---:|---|---|']
    for variant, record in records.items():
        lines.append(f'| {variant} | {record["successful_requests"]}/{record["request_count"]} | '
                     f'{record.get("outputs_equal", "参考")} | {record["wall_s"]:.3f} | '
                     f'{record.get("elapsed_ratio_vs_baseline", 1):.3f} | {token_range(record["kv_tokens"])} | '
                     f'{token_range(record["kv_delta_tokens"]) if "kv_delta_tokens" in record else "—"} |')
    lines += ['', '三类验收复用同一批端到端试验：A/B 同层数异分布，A/C 不同层数，所有方案与整组原生基线对比。',
              '表中容量为所有 member/stage 的最小值至最大值，没有将 PP stage 容量相加。',
              '逐卡容量、实际 owner/resident/fetch 清单及 Graph 证据见 [evaluation_readiness.json](evaluation_readiness.json)。',
              '', '| 部署 | 各 member 正式请求数 | 实际 decode batch 集合 | 请求延迟 p50 / p95 (ms) |',
              '|---|---|---|---:|']
    for variant, record in records.items():
        batches = sorted({batch for member in record['observed_decode_batches'] for batch in member})
        lines.append(f'| {variant} | {record["routed_requests_per_member"]} | {batches} | '
                     f'{record["latency_ms_p50"]:.1f} / {record["latency_ms_p95"]:.1f} |')
    lines += ['', '正式请求计数排除了启动 HTTP warmup。延迟分位数是本轮少量请求的描述值，未做重复实验或显著性检验。',
              '总耗时包含真实多模态 prefill、调度与排空，是适配验证指标，不是纯 decode 吞吐或最优分布收益。',
              '本案例 spread 仅表示接收侧按层位置分散，不保证源端均衡；每 member/forward 的 owner 计数已记录。',
              'A 的 rank 1–7 均从 owner 0 拉取 8 层，存在源端集中。耗时差异需结合该布局解释，不能直接归因为模型适配错误。',
              '', '## 异常与限制', '']
    lines += [f'- {error}' for error in errors] or ['- 本批请求未发现输出差异或运行错误。']
    lines += ['', '本次测量只覆盖配置声明的模型精度、拓扑、请求集合和三份 plan；PP 未实测时不作已通过声明。',
              'Graph capture 最大 batch 不代表该 batch 已执行真实请求；后续容量和分布搜索须验证新的实际工作点。',
              f'最后服务组：{state["variant"]}；当前仍存活：{result["final_service_alive"]}。',
              '原始证据保存在各 variant 目录，完整命令见 launch.json 与 trial.json。']
    (run / 'report.md').write_text('\n'.join(lines) + '\n')
    resolved = dict(config, resolved_run_id=run.name, resolved_runtime_directory=str(run),
                    source_model=source['model'], measurements=records)
    (run / 'task_config.resolved.yaml').write_text(yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False))
    print(json.dumps(dict(ready=result['ready'], errors=errors), ensure_ascii=False), flush=True)
    return result['ready']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['launch', 'trial', 'stop', 'snapshot', 'report'])
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--variant', default='baseline')
    parser.add_argument('--sync-files', nargs='*', default=[], help='Explicit files for wrapper transfer only')
    args = parser.parse_args()
    config, source = read_config(args.config)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if args.variant not in ['baseline', *config['case_runtime']['plan_specs']]:
        raise ValueError('Unknown variant')
    if not (run / 'task_config.input.yaml').exists():
        (run / 'task_config.input.yaml').write_text(args.config.read_text())
        write_json(run / 'environment.json', dict(python=sys.version, cwd=str(Path.cwd()),
                   source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                       Path('sglang/python/sglang/srt/models/qwen2.py'),
                       Path('sglang/python/sglang/srt/model_executor/model_runner.py'),
                       Path('sglang/python/sglang/srt/layers/sidp/sidp_manager.py'))}))
    if args.command == 'launch':
        launch(config, source, run, args.variant)
    elif args.command == 'trial':
        trial(config, source, run, args.variant)
    elif args.command == 'snapshot':
        snapshot(config, run, args.variant)
    elif args.command == 'report':
        if not report(config, source, run):
            raise SystemExit(1)
    else:
        stop(run)


if __name__ == '__main__':
    main()
