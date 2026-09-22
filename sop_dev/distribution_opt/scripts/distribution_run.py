#!/usr/bin/env python3
"""GPU-environment driver. Transport is supplied externally by the agent/config."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from distribution_core import (FAMILIES, read, write, sha, make_candidates, describe_plan,
                               gap_repair_settings, reduce_trial, report)


def module_at(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def gpu_snapshot():
    import pynvml
    pynvml.nvmlInit(); rows=[]
    for i in range(pynvml.nvmlDeviceGetCount()):
        h=pynvml.nvmlDeviceGetHandleByIndex(i)
        rows.append(dict(gpu=i,uuid=pynvml.nvmlDeviceGetUUID(h),name=pynvml.nvmlDeviceGetName(h),
            free_bytes=pynvml.nvmlDeviceGetMemoryInfo(h).free,
            processes=[p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]))
    pynvml.nvmlShutdown(); return rows


def load_config(path):
    import yaml
    c=yaml.safe_load(path.read_text())
    if c['schema_version']!=1 or c['adapter']!='qwen2_5_vl_bf16_8x_tp1_pp1':
        raise ValueError('Implement an adapter for this model/topology first')
    if c['deployment']['gpu_groups']!=[[i] for i in range(8)]: raise ValueError('Need 8 independent TP1/PP1 services')
    if c['sidp']!=dict(prefetch='compute',copy='dma',sync='event',coordination='none',graph='native'):
        raise ValueError('Unsupported SIDP execution combination')
    if c['search']['fetch_counts']!=[4,6] or c['search']['families']!=list(FAMILIES):
        raise ValueError('This case searches 4 and 6 with the four agreed generators')
    gap_repair_settings(c['search'].get('gap_repair'))
    if c['measurement']['repetitions']<2 or c['measurement']['requests']<=c['measurement']['concurrency']:
        raise ValueError('Need repeated trials and more requests than offered concurrency')
    if c['measurement']['cache_policy']!='flush_each_trial_natural_prefix_hits':
        raise ValueError('Cache policy not implemented')
    if c['lifecycle']['on_finish']!='stop_owned' or c['workload']['mode']!='original':
        raise ValueError('Preserve original workload and clean up owned services')
    if c['workload']['output_validation']!='runtime_only': raise ValueError('Other quality checks need an adapter')
    reserved={'--output','--limit','--concurrency','--offset','--base-url','--model','--input',
              '--max-completion-tokens','--ignore-eos','--workload-mode'}
    if any(a.split('=')[0] in reserved for a in c['workload']['extra_args']):
        raise ValueError('Do not override workload/generation through extra_args')
    return c


def prepare(args,c,run):
    if run.exists(): raise RuntimeError('Use a fresh run directory')
    gpus=gpu_snapshot()
    if len(gpus)!=8 or any(g['processes'] for g in gpus): raise RuntimeError('Need 8 idle GPUs; never kill unrelated work')
    model_path=Path(c['model']['path'])/'config.json'; model=read(model_path)
    if (model['architectures']!=['Qwen2_5_VLForConditionalGeneration'] or model['num_hidden_layers']!=64
        or model['hidden_size']!=5120 or model['intermediate_size']!=27648
        or model['torch_dtype']!='bfloat16' or model.get('quantization_config')):
        raise ValueError('Qwen2.5-VL-32B BF16 configuration required')
    bw=read(args.bandwidth); payload=3*5120*27648*2
    for path in [str(model_path),'sglang/python/sglang/srt/layers/sidp/cuda_memcpy.py']:
        if sha(path)!=bw['provenance']['measured_source_sha256'][path]: raise ValueError(f'Stale bandwidth evidence: {path}')
    if bw['payload']['layer_bytes']!=payload or bw['scope']['model_compute_included']: raise ValueError('Wrong DMA payload')
    versions={k:importlib.metadata.version(k) for k in ['torch','sglang','sglang-router','transformers']}
    for actual,old in zip(gpus,bw['environment']['devices']):
        if (actual['uuid'].removeprefix('GPU-')!=old['gpu_uuid'].removeprefix('GPU-')
            or actual['name']!=old['name'] or versions['torch']!=old['torch_version']):
            raise ValueError('GPU or torch differs from bandwidth measurement')
    selected=[]
    with Path(c['workload']['input']).open('rb') as f:
        for i,line in enumerate(f):
            if c['workload']['offset']<=i<c['workload']['offset']+c['measurement']['requests']: selected.append(line)
            if i+1>=c['workload']['offset']+c['measurement']['requests']: break
    if len(selected)!=c['measurement']['requests']: raise ValueError('Not enough real requests')
    sources=[Path(__file__),Path(__file__).with_name('distribution_core.py'),args.runner,args.probe,
        Path(c['workload']['test_script']),Path('run_jsonl_chat_batch.py'),model_path,
        *[Path('sglang/python/sglang/srt')/p for p in ['models/qwen2.py','models/qwen2_5_vl.py',
          'model_executor/model_runner.py','layers/sidp/sidp_manager.py','layers/sidp/weight_codec.py','layers/sidp/cuda_memcpy.py']]]
    # Validate every required source before creating a run directory.
    source_hashes={str(p):sha(p) for p in sources}
    run.mkdir(parents=True)
    (run/'task_config.input.yaml').write_bytes(args.config.read_bytes()); write(run/'task_config.resolved.json',c)
    write(run/'inputs/bandwidth.json',bw)
    write(run/'environment.json',dict(model_config=model,gpus=gpus,versions=versions,source_sha256=source_hashes,
        input=dict(path=c['workload']['input'],offset=c['workload']['offset'],count=len(selected),
                   sha256=hashlib.sha256(b''.join(selected)).hexdigest()),bandwidth_input_sha256=sha(args.bandwidth)))
    for path in sources:
        if path.name in ('distribution_core.py','distribution_run.py','capacity_probe.py','run_case.py'):
            dest=run/'executed_tools'/path.name; dest.parent.mkdir(exist_ok=True); dest.write_bytes(path.read_bytes())
    variants={}
    plans, checks = make_candidates(64,8,c['search']['fetch_counts'],c['search']['families'],
                                    c['search'].get('gap_repair'))
    write(run/'spacing_checks.json',checks)
    for name,plan in plans.items():
        write(run/'plans'/f'{name}.json',plan)
        variants[name]=describe_plan(plan,payload,c['search']['origin_forward_ms_reference'],
            bw['references']['balanced_all_peers']['receiver_bytes_per_second']['median'])
    hashes=[sha(run/'plans'/f'{name}.json') for name in variants]
    layouts=[json.dumps(read(run/'plans'/f'{name}.json')['fetch_layers'],sort_keys=True) for name in variants]
    if len(set(layouts))!=len(layouts): raise ValueError('Duplicate layouts')
    order=list(variants); random.Random(c['search']['order_seed']).shuffle(order)
    # Native at the start supplies a fresh reference; randomized plan order limits family/time confounding.
    write(run/'catalogue.json',dict(variants=variants,execution_order=['baseline',*order],
        plan_sha256=dict(zip(variants,hashes)),baseline_is_fresh=True,spacing_checks='spacing_checks.json'))
    write(run/'progress.json',dict(phase='prepared',execution_order=['baseline',*order]))
    print(json.dumps(dict(prepared=str(run),execution_order=['baseline',*order])),flush=True)


def trial(c,adapter,directory,trial_id):
    w=c['workload']; m=c['measurement']; ports=c['deployment']['service_ports']
    for port in ports:
        loads=adapter.http(f'http://127.0.0.1:{port}','/v1/loads')
        if any(x['num_running_reqs'] or x['num_waiting_reqs'] for x in loads['loads']):
            raise RuntimeError('Previous trial has not drained')
        adapter.http(f'http://127.0.0.1:{port}','/flush_cache')
    log_offsets={rank:(directory/f'worker_{rank}.log').stat().st_size for rank in range(8)}
    for rank in range(8): write(directory/f'probe_{rank}/control.json',dict(phase='capacity',trial=trial_id))
    output=directory/f'{trial_id}.results.jsonl'
    argv=[sys.executable,w['test_script'],'--model',c['model']['path'],'--base-url',c['deployment']['router']['base_url'],
        '--input',w['input'],'--workload-mode','original','--offset',str(w['offset']),
        '--limit',str(m['requests']),'--concurrency',str(m['concurrency']),'--output',str(output),*w['extra_args']]
    metadata=dict(trial=trial_id,argv=argv,started=time.time(),request_count=m['requests'],concurrency=m['concurrency'])
    write(directory/f'{trial_id}.trial.json',metadata); process=None
    try:
        with (directory/f'{trial_id}.client.log').open('w') as log:
            process=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            identity=adapter.proc_identity(process.pid)
            write(directory/'active_client.json',dict(pid=process.pid,start_ticks=identity['start_ticks'],argv=argv))
            deadline=time.monotonic()+m['trial_timeout_s']; last=0
            while process.poll() is None:
                if time.monotonic()>deadline: raise TimeoutError('Real request trial timed out')
                if time.monotonic()-last>=30:
                    print(f'{directory.name}/{trial_id}: elapsed={time.time()-metadata["started"]:.0f}s',flush=True); last=time.monotonic()
                time.sleep(1)
        metadata['returncode']=process.returncode
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL); process.wait()
        metadata['finished']=time.time(); metadata['wall_s']=metadata['finished']-metadata['started']
        for rank in range(8): write(directory/f'probe_{rank}/control.json',dict(phase='idle'))
        write(directory/f'{trial_id}.trial.json',metadata)
    rows=[json.loads(l) for l in output.read_text().splitlines()] if output.exists() else []
    metadata['all_requests_succeeded']=(len(rows)==m['requests'] and {r.get('index') for r in rows}==set(range(w['offset'],w['offset']+m['requests']))
        and all(r.get('ok') and r.get('response',{}).get('choices') for r in rows))
    metadata['output_tokens']=sum(r.get('response',{}).get('usage',{}).get('completion_tokens',0) for r in rows)
    metadata['end_to_end_output_token_s']=metadata['output_tokens']/metadata['wall_s']
    metadata['decode']=reduce_trial(directory,trial_id,c)
    cache=[]
    for rank in range(8):
        with (directory/f'worker_{rank}.log').open('rb') as f:
            f.seek(log_offsets[rank]); text=f.read().decode(errors='replace')
        pairs=[(int(a),int(b)) for a,b in re.findall(r'#new-token:\s*(\d+),\s*#cached-token:\s*(\d+)',text)]
        log_retract=sum(int(v) for v in re.findall(r'#retracted_reqs:\s*(\d+)',text))
        if log_retract!=metadata['decode']['members'][rank]['retractions']:
            raise RuntimeError(f'Retraction hook/log mismatch on rank {rank}')
        cache.append(dict(rank=rank,prefill_batches=len(pairs),sum_new_tokens=sum(a for a,b in pairs),
            sum_cached_tokens=sum(b for a,b in pairs),nonzero_cached_batches=sum(b>0 for a,b in pairs),
            cached_tokens_median=statistics.median([b for a,b in pairs if b>0]) if any(b>0 for a,b in pairs) else None))
    metadata['prefix_cache_evidence']=cache
    metadata['raw_sha256']={p.name:sha(p) for p in [output,directory/f'{trial_id}.client.log'] if p.exists()}
    write(directory/f'{trial_id}.trial.json',metadata)
    print(json.dumps(dict(variant=directory.name,trial=trial_id,valid=metadata['decode']['valid'],
        decode_token_s=metadata['decode']['group_decode_forward_tokens_per_second'],wall_s=metadata['wall_s'],
        retractions=[x['retractions'] for x in metadata['decode']['members']])),flush=True)
    return metadata


def measure(args,c,run,name):
    directory=run/name
    if (directory/'result.json').exists() and read(directory/'result.json').get('completed'): return
    if directory.exists(): raise RuntimeError(f'Incomplete {name}; inspect and use a fresh retry run, never overwrite')
    gpus=gpu_snapshot()
    if any(g['processes'] for g in gpus): raise RuntimeError('GPUs occupied before launch')
    directory.mkdir(); adapter=module_at(args.runner,'distribution_service_adapter'); adapter.make_plans=lambda *_:None
    env=dict(c['service']['environment']); env['PYTHONPATH']=str(args.probe.resolve().parent)+os.pathsep+os.environ.get('PYTHONPATH','')
    env['SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION']='false'
    config=dict(deployment=c['deployment'],case_runtime=dict(environment=env,server_args=c['service']['args'],
        startup_timeout_s=c['service']['startup_timeout_s'],plan_specs={}),validation=dict(plan_limit=0))
    original=adapter.worker_command
    for rank in range(8): write(directory/f'probe_{rank}/control.json',dict(phase='idle'))
    def command(rc,source,root,variant,rank):
        hook=[dict(name='distribution-measurement',target_modules=[''],hook_factory='capacity_probe:install',
            config=dict(directory=str(directory/f'probe_{rank}'),rank=rank,sample_every=c['measurement']['sample_every']))]
        return original(rc,source,root,variant,rank)+['--forward-hooks',json.dumps(hook)]
    adapter.worker_command=command; trials=[]
    try:
        write(run/'progress.json',dict(phase='launching',variant=name))
        adapter.launch(config,dict(model=c['model']),run,name)
        if name!='baseline':
            plan=read(run/'plans'/f'{name}.json')
            resolved=[]
            for rank in range(8):
                log=(directory/f'worker_{rank}.log').read_text()
                layouts=[json.loads(m.group(1)) for m in re.finditer(r'resolved layout: (\{[^\n]+\})',log)]
                actual=sorted(l for row in layouts for l in row['fetch_layers'])
                if actual!=plan['fetch_layers'][str(rank)]: raise RuntimeError(f'Plan did not take effect on rank {rank}')
                if 'weight IPC=requester_context_raw' not in log or 'torch_peer_views=0' not in log:
                    raise RuntimeError('Raw CUDA IPC weight path is not active')
                resolved.append(dict(rank=rank,layouts=layouts))
            write(directory/'resolved_layouts.json',resolved)
        for i in range(c['measurement']['repetitions']):
            write(run/'progress.json',dict(phase='trial',variant=name,repetition=i+1))
            t=trial(c,adapter,directory,f'r{i+1}'); trials.append(t)
            write(directory/'result.json',dict(completed=False,trials=trials))
            if t['returncode'] or not t['all_requests_succeeded']:
                raise RuntimeError('Request failure; inspect before continuing')
        write(directory/'result.json',dict(completed=True,trials=trials))
    except BaseException as e:
        write(directory/'error.json',dict(error=repr(e),timestamp=time.time())); raise
    finally:
        adapter.stop(run)
        deadline=time.monotonic()+60
        while True:
            after=gpu_snapshot()
            if not any(g['processes'] for g in after): break
            if time.monotonic()>deadline: raise RuntimeError('GPU cleanup not complete; do not advance')
            time.sleep(1)
        write(directory/'cleanup.json',dict(gpus=after,timestamp=time.time()))
    report(run)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','scan','measure','report','status','stop'])
    p.add_argument('--config',type=Path,required=True); p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--runner',type=Path,required=True); p.add_argument('--probe',type=Path,required=True)
    p.add_argument('--bandwidth',type=Path); p.add_argument('--variant'); p.add_argument('--sync-files',nargs='*',default=[])
    args=p.parse_args(); c=load_config(args.config); run=args.run_dir.resolve()
    if args.command=='prepare': prepare(args,c,run); return
    if args.command=='status': print(json.dumps(read(run/'progress.json'),ensure_ascii=False)); return
    if args.command=='stop':
        adapter=module_at(args.runner,'distribution_stop')
        # The test client also belongs to this run; check PID generation before signalling.
        for path in run.glob('*/active_client.json'):
            record=read(path)
            if adapter.alive(record): os.killpg(record['pid'],signal.SIGTERM)
        adapter.stop(run); return
    if args.command=='report': print(json.dumps(report(run),ensure_ascii=False)); return
    if (run/'task_config.input.yaml').read_bytes()!=args.config.read_bytes(): raise ValueError('Configuration changed')
    for path,expected in read(run/'environment.json')['source_sha256'].items():
        if sha(path)!=expected: raise ValueError(f'Source changed: {path}; use a fresh run')
    cat=read(run/'catalogue.json')
    for name,expected in cat['plan_sha256'].items():
        if sha(run/'plans'/f'{name}.json')!=expected: raise ValueError('Plan changed after prepare')
    if args.command=='measure':
        if args.variant not in cat['execution_order']: raise ValueError('Unknown variant')
        measure(args,c,run,args.variant); return
    for name in cat['execution_order']: measure(args,c,run,name)
    data=report(run); write(run/'progress.json',dict(phase='complete',top3=data['top3']))
    print(json.dumps(dict(complete=data['complete'],top3=data['top3'])),flush=True)


if __name__=='__main__': main()
