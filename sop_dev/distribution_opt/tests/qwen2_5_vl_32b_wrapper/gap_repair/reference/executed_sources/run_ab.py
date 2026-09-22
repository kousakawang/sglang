#!/usr/bin/env python3
"""Isolated ABBA experiment; use the frozen SOP measurement code without edits."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--experiment-dir', type=Path, required=True)
    p.add_argument('--distribution-run', type=Path, required=True)
    p.add_argument('--runner', type=Path, required=True)
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--sync-files', nargs='*', default=[])
    args = p.parse_args()
    c = read(args.config)
    root = args.experiment_dir.resolve()
    if (root / 'execution.json').exists():
        raise RuntimeError('Execution already exists; inspect status, never automatically rerun')
    sys.path.insert(0, str(args.distribution_run.resolve().parent))
    spec = importlib.util.spec_from_file_location('isolated_distribution', args.distribution_run)
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    # Only suppress the normal top3/baseline report in this process. The source
    # files, launching, runtime checks, Event sampling, and cleanup are unchanged.
    d.report = lambda _: None
    gpus = d.gpu_snapshot()
    if len(gpus) != 8 or any(g['processes'] for g in gpus):
        raise RuntimeError('Need eight idle GPUs; will not kill unrelated jobs')
    assert c['sidp'] == dict(prefetch='compute', copy='dma', sync='event', coordination='none', graph='native')
    assert c['measurement']['repetitions'] == 1
    order = c['comparison']['order']
    assert order == ['n06_multi_uniform', 'n06_multi_gap_repaired', 'n06_multi_gap_repaired', 'n06_multi_uniform']
    plans = {name: read(root / 'inputs' / (name + '.json')) for name in set(order)}
    old, new = [plans[name]['fetch_layers'] for name in order[:2]]
    for rank in range(8):
        a, b = old[str(rank)], new[str(rank)]
        assert len(a) == len(b) == 6
        assert a[0] == b[0] and a[-1] == b[-1]
        assert [x % 8 for x in a] == [x % 8 for x in b]
        assert all(x % 8 != rank for x in b)
        assert all(y - x >= 9 for x, y in zip(b, b[1:]))
    model_path = Path(c['model']['path']) / 'config.json'
    model = read(model_path)
    assert model['architectures'] == ['Qwen2_5_VLForConditionalGeneration']
    assert (model['num_hidden_layers'], model['hidden_size'], model['intermediate_size']) == (64, 5120, 27648)
    selected = []
    with Path(c['workload']['input']).open('rb') as f:
        for i, line in enumerate(f):
            if c['workload']['offset'] <= i < c['workload']['offset'] + c['measurement']['requests']:
                selected.append(line)
            if len(selected) == c['measurement']['requests']:
                break
    assert len(selected) == c['measurement']['requests']
    sources = [Path(__file__), args.config, args.distribution_run,
               args.distribution_run.with_name('distribution_core.py'), args.runner,
               args.probe, Path(c['workload']['test_script']), Path('run_jsonl_chat_batch.py'), model_path]
    sources += [Path('sglang/python/sglang/srt') / s for s in [
        'models/qwen2.py', 'models/qwen2_5_vl.py', 'model_executor/model_runner.py',
        'layers/sidp/sidp_manager.py', 'layers/sidp/weight_codec.py', 'layers/sidp/cuda_memcpy.py']]
    hashes = {str(path): sha(path) for path in sources}
    for name in plans:
        path = root / 'inputs' / (name + '.json')
        hashes[str(path)] = sha(path)
    write(root / 'environment.json', dict(
        gpus=gpus, model_config=model,
        versions={k: importlib.metadata.version(k) for k in ['torch', 'sglang', 'sglang-router', 'transformers']},
        source_sha256=hashes, input=dict(path=c['workload']['input'], offset=c['workload']['offset'],
        count=len(selected), sha256=hashlib.sha256(b''.join(selected)).hexdigest())))
    for path in sources:
        if path.suffix == '.py':
            dest = root / 'executed_sources' / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    state = dict(started=time.time(), phase='running', order=order, blocks=[])
    write(root / 'execution.json', state)
    try:
        for i, name in enumerate(order):
            for path, expected in hashes.items():
                if sha(path) != expected:
                    raise RuntimeError('Input changed during experiment: ' + path)
            block = f'{i:02d}_' + ('A' if name == order[0] else 'B')
            run = root / 'runs' / block
            (run / 'plans').mkdir(parents=True)
            shutil.copyfile(root / 'inputs' / (name + '.json'), run / 'plans' / (name + '.json'))
            state['active_block'] = block
            write(root / 'execution.json', state)
            print(json.dumps(dict(start_block=block, variant=name)), flush=True)
            d.measure(args, c, run, name)
            result = read(run / name / 'result.json')
            valid = (result['completed'] and all(t['returncode'] == 0 and t['all_requests_succeeded']
                     and t['decode']['valid'] for t in result['trials']))
            state['blocks'].append(dict(block=block, variant=name, valid=valid,
                result_path=str((run / name / 'result.json').relative_to(root))))
            write(root / 'execution.json', state)
            if not valid:
                raise RuntimeError('Trial invalid; stop for inspection')
        state['phase'] = 'complete'
    except BaseException as e:
        state.update(phase='failed', error=repr(e))
        raise
    finally:
        state['finished'] = time.time()
        write(root / 'execution.json', state)
        write(root / 'final_gpu_state.json', d.gpu_snapshot())
        print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
