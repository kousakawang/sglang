#!/usr/bin/env python3
"""Agent tools for router-based capacity measurement and layer-count screening.

Execute in the GPU environment (direct or transported by the user's wrapper).
Commands: prepare, measure, status, report, stop, scan. Only registered process
groups are stopped. Model forward and the user's request script are unchanged.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import re
import signal
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from candidate_core import (read, write, sha, make_plan, summarize_member,
                            confirm_capacity, screening_point, scan_decisions, report)


def module_at(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu_snapshot():
    import pynvml
    pynvml.nvmlInit()
    rows=[]
    for i in range(pynvml.nvmlDeviceGetCount()):
        h=pynvml.nvmlDeviceGetHandleByIndex(i)
        rows.append(dict(gpu=i, uuid=pynvml.nvmlDeviceGetUUID(h), name=pynvml.nvmlDeviceGetName(h),
            free_bytes=pynvml.nvmlDeviceGetMemoryInfo(h).free,
            processes=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]))
    pynvml.nvmlShutdown()
    return rows


def load_config(path):
    import yaml
    c=yaml.safe_load(path.read_text())
    if c['schema_version'] != 1 or c['adapter'] != 'qwen2_5_vl_bf16_8x_tp1_pp1':
        raise ValueError('Implement/select an adapter for this model and topology')
    if c['deployment']['gpu_groups'] != [[i] for i in range(8)]:
        raise ValueError('Current runtime adapter requires eight independent TP1/PP1 services')
    if c['sidp'] != dict(prefetch='compute',copy='dma',sync='event',coordination='none',graph='native'):
        raise ValueError('Execution mode differs from validated adapter')
    counts=c['search']['fetch_counts']
    if counts != list(range(2,57,2)) or c['search']['consecutive_failures'] != 3:
        raise ValueError('Case uses the complete legal even sequence and agreed patience=3')
    if (c['search']['early_stop_requires_communication_dominated'] is not True
            or c['search']['bandwidth_reference'] != 'isolated_directed_pairs.receiver_bytes_per_second.max'
            or c['search']['seed_plan'] != 'balanced_owner_midpoint_v1'
            or c['lifecycle']['on_finish'] != 'stop_owned'):
        raise ValueError('Unsupported search/lifecycle policy; do not silently ignore config changes')
    if c['capacity'].get('max_batch_variation',0) not in (0,1):
        raise ValueError('Batch variation must be explicitly 0 or 1')
    if c['workload']['mode'] != 'original' or c['workload']['output_validation'] != 'runtime_only':
        raise ValueError('Preserve real multimodal inputs and generation settings')
    reserved={'--output','--limit','--concurrency','--offset','--base-url','--model',
              '--max-completion-tokens','--ignore-eos','--workload-mode'}
    if any(v.split('=')[0] in reserved for v in c['workload']['extra_args']):
        raise ValueError('Do not override pressure/model/generation in extra_args')
    return c


def prepare(args, c, run):
    if run.exists():
        raise RuntimeError('Use a fresh run directory, or status/measure to resume')
    gpus=gpu_snapshot()
    if len(gpus)!=8 or any(g['processes'] for g in gpus):
        raise RuntimeError('Need eight idle GPUs; occupied GPU processes are not killed')
    model=read(Path(c['model']['path'])/'config.json')
    if (model['architectures']!=['Qwen2_5_VLForConditionalGeneration'] or model['num_hidden_layers']!=64
            or model['hidden_size']!=5120 or model['intermediate_size']!=27648
            or model['torch_dtype']!='bfloat16' or model.get('quantization_config')):
        raise ValueError('Model does not match Qwen2.5-VL-32B BF16 adapter')
    bandwidth=read(args.bandwidth)
    payload=3*model['hidden_size']*model['intermediate_size']*2
    if bandwidth['payload']['layer_bytes']!=payload or bandwidth['scope']['model_compute_included']:
        raise ValueError('Bandwidth payload/path mismatch')
    recorded=bandwidth['provenance']['measured_source_sha256']
    for path in [str(Path(c['model']['path'])/'config.json'),'sglang/python/sglang/srt/layers/sidp/cuda_memcpy.py']:
        if sha(path)!=recorded[path]:
            raise ValueError(f'Bandwidth evidence is stale: {path}; return to info_collect')
    for actual, expected in zip(gpus,bandwidth['environment']['devices']):
        if actual['uuid'].removeprefix('GPU-')!=expected['gpu_uuid'].removeprefix('GPU-') or actual['name']!=expected['name']:
            raise ValueError('GPU mapping differs from the bandwidth evidence')
    import importlib.metadata
    versions={k:importlib.metadata.version(k) for k in ['torch','sglang','sglang-router','transformers']}
    if any(v['torch_version']!=versions['torch'] for v in bandwidth['environment']['devices']):
        raise ValueError('Torch version differs from bandwidth evidence')
    sources=[Path(__file__), Path(__file__).with_name('candidate_core.py'),args.probe,args.runner,
             Path(c['workload']['test_script']),Path('run_jsonl_chat_batch.py'),
             Path(c['model']['path'])/'config.json',
             *[Path('sglang/python/sglang/srt')/p for p in ['models/qwen2.py','models/qwen2_5_vl.py',
              'model_executor/model_runner.py','layers/sidp/sidp_manager.py','layers/sidp/weight_codec.py','layers/sidp/cuda_memcpy.py']]]
    selected=[]
    with Path(c['workload']['input']).open('rb') as f:
        for i,line in enumerate(f):
            if c['workload']['offset']<=i<c['workload']['offset']+c['pressure']['max_requests']:
                selected.append(line)
            if i+1>=c['workload']['offset']+c['pressure']['max_requests']:
                break
    if len(selected)!=c['pressure']['max_requests']:
        raise ValueError('Not enough real requests for the configured pressure range')
    import hashlib
    run.mkdir(parents=True)
    (run/'task_config.input.yaml').write_bytes(args.config.read_bytes())
    write(run/'task_config.resolved.json',c)
    write(run/'inputs/bandwidth.json',bandwidth)
    environment=dict(model_config=model,versions=versions,gpus=gpus,
        source_sha256={str(p):sha(p) for p in sources},bandwidth_input_sha256=sha(args.bandwidth),
        input=dict(path=c['workload']['input'],offset=c['workload']['offset'],count=len(selected),
                   sha256=hashlib.sha256(b''.join(selected)).hexdigest()),
        scope='Fresh group baseline and capacity measurements; old capacity golden is not reused')
    write(run/'environment.json',environment)
    if args.baseline_from:
        prior=args.baseline_from.resolve()
        old_config=read(prior/'task_config.resolved.json')
        for section in ('model','deployment','service','sidp','workload','pressure'):
            if c[section]!=old_config[section]:
                raise ValueError(f'Cannot reuse baseline: {section} changed')
        for key,value in c['capacity'].items():
            if key!='max_batch_variation' and old_config['capacity'].get(key)!=value:
                raise ValueError('Only the explicit analysis interval policy may change during baseline replay')
        old_env=read(prior/'environment.json')
        if old_env['versions']!=versions or old_env['input']!=environment['input']:
            raise ValueError('Baseline software or request input changed')
        for path,expected in old_env['source_sha256'].items():
            if Path(path).name not in ('candidate_run.py','candidate_core.py') and sha(path)!=expected:
                raise ValueError(f'Baseline measurement source changed: {path}')
        trials=sorted([read(p) for p in (prior/'baseline').glob('*.trial.json')],key=lambda t:t['started'])
        result=None
        for i in range(2,len(trials)+1):
            result=confirm_capacity(trials[:i],8,c['capacity'].get('max_batch_variation',0))
            if result['valid']:
                baseline_times(result,trials[i-2:i])
                break
        if not result or not result['valid']:
            raise ValueError('Archived baseline does not meet the configured analysis policy')
        shutil.copytree(prior/'baseline',run/'baseline')
        if (run/'baseline/capacity.json').exists():
            (run/'baseline/capacity.json').rename(run/'baseline/capacity.previous_analysis.json')
        result.update(fetch_count=0,all_trials=[t['trial'] for t in trials],replayed_measurements_from=str(prior))
        write(run/'baseline/capacity.json',result)
        write(run/'inputs/baseline_measurement_environment.json',old_env)
        write(run/'baseline_import.json',dict(source_run=str(prior),
            source_environment_sha256=sha(prior/'environment.json'),
            raw_evidence_sha256={str(p.relative_to(prior)):sha(p) for p in (prior/'baseline').rglob('*') if p.is_file()},
            reason='Replay actual earlier measurements with explicit interval analysis; no fabricated or repeated baseline'))
    write(run/'progress.json',dict(phase='prepared',next_count=0))
    print('Prepared fresh experiment; bandwidth/model/raw IPC/GPU mapping verified.',flush=True)


def runtime_config(c, probe, count, directory):
    world=len(c['deployment']['gpu_groups'])
    env=dict(c['service']['environment'])
    env['PYTHONPATH']=str(probe.resolve().parent)+os.pathsep+env.get('PYTHONPATH',os.environ.get('PYTHONPATH',''))
    env['SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION']='false'
    return dict(deployment=c['deployment'],case_runtime=dict(environment=env,
        server_args=c['service']['args'],startup_timeout_s=c['service']['startup_timeout_s'],plan_specs={}),
        validation=dict(plan_limit=0)),dict(model=c['model'])


def load_trace(directory, rank):
    rows=[]
    for path in (directory/f'probe_{rank}').glob('trace.*.jsonl'):
        for line in path.read_text().splitlines():
            rows.append(json.loads(line))
    return rows


def run_trial(c, adapter, directory, trial_id, concurrency, request_count):
    ports=c['deployment']['service_ports'];w=c['workload']
    for port in ports:
        loads=adapter.http(f'http://127.0.0.1:{port}','/v1/loads')
        if any(v['num_running_reqs'] or v['num_waiting_reqs'] for v in loads['loads']):
            raise RuntimeError('Previous workload has not drained; do not mix trials')
        adapter.http(f'http://127.0.0.1:{port}','/flush_cache')
    for rank in range(len(ports)):
        write(directory/f'probe_{rank}/control.json',dict(phase='capacity',trial=trial_id))
    output=directory/f'{trial_id}.results.jsonl'
    argv=[sys.executable,w['test_script'],'--model',c['model']['path'],
        '--base-url',c['deployment']['router']['base_url'],'--input',w['input'],'--workload-mode','original',
        '--offset',str(w['offset']),'--limit',str(request_count),'--concurrency',str(concurrency),
        '--output',str(output),*w['extra_args']]
    metadata=dict(trial=trial_id,concurrency=concurrency,request_count=request_count,argv=argv,started=time.time())
    write(directory/f'{trial_id}.trial.json',metadata)
    process=None
    try:
        with (directory/f'{trial_id}.client.log').open('w') as log:
            process=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+c['pressure']['trial_timeout_s'];last=0
            while process.poll() is None:
                if time.monotonic()>deadline:
                    raise TimeoutError('Trial timeout; not a throughput failure')
                if time.monotonic()-last>30:
                    print(f'{directory.name}/{trial_id}: C={concurrency}, requests={request_count}, elapsed={time.time()-metadata["started"]:.0f}s',flush=True)
                    last=time.monotonic()
                time.sleep(1)
        metadata['returncode']=process.returncode
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            metadata['returncode']=process.returncode
        metadata['finished']=time.time()
        for rank in range(len(ports)):
            write(directory/f'probe_{rank}/control.json',dict(phase='idle'))
        write(directory/f'{trial_id}.trial.json',metadata)
    rows=[json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    indices={r.get('index') for r in rows}
    metadata['all_requests_succeeded']=(len(rows)==request_count and indices==set(range(w['offset'],w['offset']+request_count))
        and all(r.get('ok') and r.get('response',{}).get('choices') for r in rows))
    metadata['members']=[summarize_member(load_trace(directory,rank),trial_id,c['capacity']) for rank in range(len(ports))]
    metadata['raw_evidence_sha256']={str(p.relative_to(directory)):sha(p)
        for p in [output, directory/f'{trial_id}.client.log'] if p.exists()}
    write(directory/f'{trial_id}.trial.json',metadata)
    print(f'{directory.name}/{trial_id}: boundaries={[m.get("batch") for m in metadata["members"]]}, valid={[m["valid"] for m in metadata["members"]]}',flush=True)
    return metadata


def measure(args,c,run,count):
    adapter=module_at(args.runner,'candidate_service_adapter')
    variant='baseline' if count==0 else f'n{count:02d}'
    directory=run/variant
    if (directory/'capacity.json').exists():
        return read(directory/'capacity.json')
    if directory.exists():
        raise RuntimeError(f'Incomplete {variant}; inspect evidence, use a fresh retry run (never overwrite)')
    directory.mkdir()
    for rank in range(8):write(directory/f'probe_{rank}/control.json',dict(phase='idle'))
    rc,source=runtime_config(c,args.probe,count,directory)
    if count:
        write(run/'plans'/f'{variant}.json',make_plan(64,8,count))
    adapter.make_plans=lambda *_:None
    original=adapter.worker_command
    def command(config,source,root,v,rank):
        hook=[dict(name='candidate-capacity',target_modules=[''],hook_factory='capacity_probe:install',
            config=dict(directory=str(directory/f'probe_{rank}'),rank=rank,sample_every=c['capacity']['sample_every']))]
        return original(config,source,root,v,rank)+['--forward-hooks',json.dumps(hook)]
    adapter.worker_command=command
    write(run/'progress.json',dict(phase='launching',fetch_count=count))
    trials=[]
    try:
        adapter.launch(rc,source,run,variant)
        if count:
            plan=read(run/'plans'/f'{variant}.json')
            for rank in range(8):
                log=(directory/f'worker_{rank}.log').read_text()
                layouts=[json.loads(m.group(1)) for m in re.finditer(r'resolved layout: (\{[^\n]+\})',log)]
                if sorted(l for row in layouts for l in row['fetch_layers'])!=plan['fetch_layers'][str(rank)]:
                    raise RuntimeError(f'Actual plan differs on rank {rank}')
                if 'weight IPC=requester_context_raw' not in log or 'torch_peer_views=0' not in log:
                    raise RuntimeError('Expected raw IPC weight path not active')
        base_b=max(read(run/'baseline/capacity.json')['batches']) if count else c['pressure']['initial_batch_hint']
        # Use the real final KV only to choose offered pressure, never as B(n).
        info=read(directory/'server_info.json')
        kv=[m['internal_states'][0]['memory_usage']['token_capacity'] for m in info]
        if count:
            baseline_kv=min(read(run/'baseline/capacity.json')['final_kv_tokens'])
            hint=max(base_b,math_ceil(base_b*max(kv)/baseline_kv))
        else:hint=base_b
        lower=8*(hint+c['pressure']['initial_extra_per_member'])
        upper_limit=c['pressure']['max_concurrency']
        pressures=[]
        for i in range(c['pressure']['max_trials_per_count']):
            pressure=min(upper_limit,lower+i*8*c['pressure']['increment_per_member'])
            if pressure not in pressures:pressures.append(pressure)
        requests=min(c['pressure']['max_requests'],max(c['pressure']['min_requests'],max(pressures)+8))
        for i,pressure in enumerate(pressures):
            write(run/'progress.json',dict(phase='trial',fetch_count=count,trial=i,concurrency=pressure,request_count=requests))
            trial=run_trial(c,adapter,directory,f'c{pressure}_r{i+1}',pressure,requests)
            trials.append(trial)
            if trial['returncode']!=0 or not trial['all_requests_succeeded']:
                raise RuntimeError('Real request trial failed; inspect logs before advancing')
            result=confirm_capacity(trials,8,c['capacity'].get('max_batch_variation',0))
            if result['valid']:
                if count==0:
                    baseline_times(result,trials[-2:])
                result.update(fetch_count=count,all_trials=[t['trial'] for t in trials],requests_per_trial=requests,
                              workload_offset=c['workload']['offset'])
                write(directory/'capacity.json',result)
                print(f'{variant}: CAPACITY CONFIRMED {result["batches"]}',flush=True)
                return result
        result.update(fetch_count=count,all_trials=[t['trial'] for t in trials],requests_per_trial=requests)
        write(directory/'capacity.json',result)
        print(f'{variant}: capacity unresolved: {result["reasons"]}',flush=True)
        return result
    except BaseException as e:
        write(directory/'error.json',dict(error=repr(e),time=time.time()))
        raise
    finally:
        adapter.stop(run)
        deadline=time.monotonic()+60
        while any(g['processes'] for g in gpu_snapshot()) and time.monotonic()<deadline:time.sleep(2)
        write(directory/'gpu_after_stop.json',gpu_snapshot())


def math_ceil(x):
    import math
    return math.ceil(x)


def baseline_times(result,trials):
    # T must be measured at the selected B, not the smaller endpoint's faster T.
    result['forward_ms']=[statistics.median([t['members'][r]['forward_ms_p50'] for t in trials
                        if t['members'][r]['batch']==result['batches'][r]]) for r in range(8)]


def analyze(c,run):
    baseline_path=run/'baseline/capacity.json'
    if not baseline_path.exists() or not read(baseline_path).get('valid'):
        write(run/'products/candidates.json',dict(points=[],retained_counts=[],
            decision=dict(stop=True,reason='baseline_not_confirmed',next_count=0)))
        (run/'products/report.md').write_text('# 待通信层数：原生容量尚未确认\n\n未筛选任何层数。请检查 baseline 的 trial/trace 与容量判据；不得把未完成测量计为吞吐失败。\n')
        return dict(stop=True,reason='baseline_not_confirmed',next_count=0)
    baseline=read(baseline_path);bw=read(run/'inputs/bandwidth.json')
    fast=bw['references']['isolated_directed_pairs']['receiver_bytes_per_second']['max']
    balanced=bw['references']['balanced_all_peers']['receiver_bytes_per_second']['median']
    points=[]
    for n in c['search']['fetch_counts']:
        path=run/f'n{n:02d}/capacity.json'
        if not path.exists():continue
        result=read(path)
        if result['valid']:
            point=screening_point(n,result['batches'],baseline,bw['payload']['layer_bytes'],fast,balanced)
            point.update(capacity_valid=True,capacity_evidence=f'n{n:02d}/capacity.json',
                         batch_intervals=result.get('batch_intervals'),
                         final_kv_tokens=result['final_kv_tokens'],evidence_trials=result['evidence_trials'])
            # Balanced owner construction gives exactly n layers/source/logical round.
            point['source_outgoing_bytes_per_logical_round']=[n*bw['payload']['layer_bytes']]*8
        else:
            point=dict(fetch_count=n,capacity_valid=False,reasons=result['reasons'],decision='unresolved')
        points.append(point)
    decision=scan_decisions(points,c['search']['fetch_counts'],c['search']['consecutive_failures'])
    report(run,c,baseline,points,decision)
    write(run/'progress.json',dict(phase='decision',**decision))
    return decision


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','measure','scan','status','report','stop'])
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--runner',type=Path,required=True)
    p.add_argument('--probe',type=Path,required=True)
    p.add_argument('--bandwidth',type=Path)
    p.add_argument('--baseline-from',type=Path,help='Reuse this experiment family’s raw baseline only after strict measurement-config/source checks')
    p.add_argument('--count',type=int)
    p.add_argument('--sync-files',nargs='*',default=[])
    args=p.parse_args();c=load_config(args.config);run=args.run_dir.resolve()
    if args.command=='prepare':prepare(args,c,run);return
    if not run.exists():raise ValueError('prepare first')
    if (run/'task_config.input.yaml').read_bytes()!=args.config.read_bytes():raise ValueError('Config changed: use a fresh run')
    if args.command=='stop':module_at(args.runner,'service_stop').stop(run);return
    if args.command in ('status','report'):print(json.dumps(analyze(c,run),ensure_ascii=False,indent=2));return
    # Reject stale tool/runtime sources before launching further candidates.
    for path,expected in read(run/'environment.json')['source_sha256'].items():
        if sha(path)!=expected:raise ValueError(f'Source changed during experiment: {path}')
    if args.command=='measure':
        if args.count not in [0,*c['search']['fetch_counts']]:raise ValueError('Invalid count')
        measure(args,c,run,args.count)
        print(json.dumps(analyze(c,run),ensure_ascii=False,indent=2));return
    if not (run/'baseline/capacity.json').exists():measure(args,c,run,0)
    while True:
        decision=analyze(c,run)
        if decision['stop']:
            print(json.dumps(decision,ensure_ascii=False,indent=2));break
        measure(args,c,run,decision['next_count'])


if __name__=='__main__':main()
