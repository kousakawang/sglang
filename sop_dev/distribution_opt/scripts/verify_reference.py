#!/usr/bin/env python3
"""Read-only golden checks: hashes, plan legality, measured arithmetic and selection."""
import argparse
import math
from pathlib import Path
from distribution_core import read,sha,validate_plan,aggregate,matched_comparison,selection_scores


def equivalent(a,b):
    # Python 3.12 improved float sum; local 3.9 replay can differ in the last ULP.
    # Keep structure/discrete decisions exact and allow only rounding in floats.
    if isinstance(a,float) and isinstance(b,float):
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)
    elif isinstance(a,dict) and isinstance(b,dict):
        assert a.keys()==b.keys()
        for k in a: equivalent(a[k],b[k])
    elif isinstance(a,list) and isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): equivalent(x,y)
    else:
        assert a==b,(a,b)

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',required=True,type=Path)
a=p.parse_args();root=a.reference;archive=read(root/'archive.json')
for path,expected in archive['archived_files_sha256'].items():
    if sha(root/path)!=expected: raise AssertionError(f'Changed archived artifact: {path}')
c=read(root/'task_config.resolved.json'); cat=read(root/'catalogue.json'); ranking=read(root/'products/ranking.json')
environment=read(root/'environment.json')
for name in ('distribution_core.py','distribution_run.py','capacity_probe.py','run_case.py'):
    recorded=[v for p,v in environment['source_sha256'].items() if Path(p).name==name]
    assert recorded==[sha(root/'executed_tools'/name)], f'Measurement source provenance changed: {name}'
assert read(root/'products/evidence.json')['analysis_source_sha256']==sha(root/'executed_analysis/distribution_core.py')
if (root/'products_raw_v1').exists():
    assert read(root/'products_raw_v1/evidence.json')['analysis_source_sha256']==sha(root/'executed_tools/distribution_core.py')
results={name:read(root/name/'result.json') for name in cat['execution_order']}
for name,details in cat['variants'].items():
    plan=read(root/'plans'/f'{name}.json'); n=plan['meta']['fetch_count']; validate_plan(plan,64,8,n)
    resolved=read(root/name/'resolved_layouts.json')
    for r,row in enumerate(resolved):
        assert sorted(l for x in row['layouts'] for l in x['fetch_layers'])==plan['fetch_layers'][str(r)]
    if plan['meta']['family'].startswith('single'):
        assert details['receivers_per_owner']==[1]*8
    caps=[x['internal_states'][0]['memory_usage']['token_capacity'] for x in read(root/name/'server_info.json')]
    base=[x['internal_states'][0]['memory_usage']['token_capacity'] for x in read(root/'baseline/server_info.json')]
    assert all(x-y==(n-2)*3240 for x,y in zip(caps,base))
for name,result in results.items():
    assert result['completed'] and len(result['trials'])==c['measurement']['repetitions']
    for t in result['trials']:
        assert t['request_count']==c['measurement']['requests'] and t['concurrency']==c['measurement']['concurrency']
        assert t['all_requests_succeeded'] and not t['returncode']
        q=0
        for m in t['decode']['members']:
            q+=1000*sum(s['sum_batch'] for s in m['strata'])/sum(s['sum_forward_ms'] for s in m['strata'])
        assert math.isclose(q,t['decode']['group_decode_forward_tokens_per_second'],rel_tol=1e-12)
    assert aggregate(result)==ranking['scores'][name]
    assert all(not g['processes'] for g in read(root/name/'cleanup.json')['gpus'])
scores=ranking['scores']; selected=selection_scores(scores,ranking['matched'])
assert selected==ranking['selection_scores']
winners=sorted([n for n in selected if n!='baseline' and selected[n]['valid']],key=lambda n:(-selected[n]['mean'],n))[:3]
assert ranking['complete'] and ranking['selection_ready'] and winners==ranking['top3']
for i,name in enumerate(winners,1): assert read(root/'products/top3'/f'{i}_{name}.json')==read(root/'plans'/f'{name}.json')
for n in c['search']['fetch_counts']:
    matched=matched_comparison({name:r for name,r in results.items() if name.startswith(f'n{n:02d}_') and scores[name]['valid']},c['measurement'])
    equivalent(matched,ranking['matched'][str(n)])
equivalent(matched_comparison({'baseline':results['baseline']},c['measurement']),ranking['matched']['baseline'])
print('PASS: archive hashes, resolved plans, net KV gain, real-trial arithmetic, matched comparisons, top3 and cleanup')
