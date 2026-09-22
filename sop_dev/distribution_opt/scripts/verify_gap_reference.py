#!/usr/bin/env python3
"""CPU-only verification of the archived gap-repair ABBA evidence. Never launches services."""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics

from distribution_core import (read, sha, make_candidates, matched_comparison,
                               reduce_trial, validate_plan)


def equivalent(a, b):
    if isinstance(a, float) and isinstance(b, float):
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12), (a,b)
    elif isinstance(a, dict) and isinstance(b, dict):
        assert a.keys() == b.keys()
        for k in a: equivalent(a[k],b[k])
    elif isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b)
        for x,y in zip(a,b): equivalent(x,y)
    else:
        assert a == b, (a,b)


def verify(root, original):
    archive = read(root/'archive.json')
    for path, expected in archive['archived_files_sha256'].items():
        assert sha(root/path) == expected, f'Changed supplementary evidence: {path}'
    for path, expected in archive['retained_original_files_sha256'].items():
        assert sha(original/path) == expected, f'Original ranking/top3 changed: {path}'
    assert read(original/'products/ranking.json')['top3'] == archive['retained_top3']
    generated, checks = make_candidates(64,8,[4,6],gap_repair=dict(enabled=True,families=['multi_uniform']))
    assert len(generated) == 9
    assert checks['checks']['n06_multi_uniform']['before']['flagged_ranks'] == [2,3,5,6]
    names = ['n06_multi_uniform','n06_multi_gap_repaired']
    plans = {n:read(root/'inputs'/f'{n}.json') for n in names}
    for n, plan in plans.items():
        # Archive meta records the original experiment; compare executable layout.
        assert generated[n]['fetch_layers'] == plan['fetch_layers']
        validate_plan(plan,64,8,6)
    config = read(root/'inputs/config.json'); execution = read(root/'execution.json')
    assert execution['phase'] == 'complete' and execution['order'] == [names[0],names[1],names[1],names[0]]
    variants = {n:dict(trials=[]) for n in names}
    client = {n:[] for n in names}
    successes = 0
    for block in execution['blocks']:
        path = root/block['result_path']; directory = path.parent
        result = read(path)
        assert block['valid'] and result['completed'] and len(result['trials']) == 1
        t = copy.deepcopy(result['trials'][0]); trial_id = t['trial']
        assert t['returncode'] == 0 and t['all_requests_succeeded'] and t['decode']['valid']
        # Histogram keys are integers in memory, strings after JSON serialization.
        reduced = json.loads(json.dumps(reduce_trial(directory,trial_id,config)))
        equivalent(reduced,t['decode'])
        rows = [json.loads(line) for line in (directory/f'{trial_id}.results.jsonl').read_text().splitlines()]
        assert len(rows) == config['measurement']['requests'] == 96
        assert {r['index'] for r in rows} == set(range(config['workload']['offset'],config['workload']['offset']+96))
        assert all(r['ok'] and r['response']['choices'] for r in rows)
        summary = read(directory/f'{trial_id}.results.summary.json')
        assert summary['successes'] == 96 and summary['failures'] == 0
        tokens = sum(r['response']['usage']['completion_tokens'] for r in rows)
        assert tokens == t['output_tokens'] == summary['usage']['output_tokens']
        for filename, expected in t['raw_sha256'].items(): assert sha(directory/filename) == expected
        for member in read(directory/'resolved_layouts.json'):
            assert sorted(l for part in member['layouts'] for l in part['fetch_layers']) == plans[block['variant']]['fetch_layers'][str(member['rank'])]
        for member in t['decode']['members']:
            assert member['final_kv_tokens'] == 63187 and member['retractions'] == 0 and member['valid']
        assert not any(g['processes'] for g in read(directory/'cleanup.json')['gpus'])
        t['trial'] = block['block']; variants[block['variant']]['trials'].append(t)
        client[block['variant']].append((tokens,summary['elapsed_s']))
        successes += len(rows)
    assert successes == 384 and not any(g['processes'] for g in read(root/'final_gpu_state.json'))
    matched = matched_comparison(variants,config['measurement'])
    recorded = read(root/'products/summary.json')
    equivalent(matched,recorded['matched'])
    q = {n:statistics.mean(r['normalized_group_token_s'] for r in matched['results'][n]) for n in names}
    business = {n:sum(t for t,s in rows)/sum(s for t,s in rows) for n,rows in client.items()}
    decode_gain = 100*(q[names[1]]/q[names[0]]-1)
    client_gain = 100*(business[names[1]]/business[names[0]]-1)
    equivalent(decode_gain,recorded['decode_gain_percent'])
    equivalent(client_gain,recorded['client_gain_percent'])
    return dict(verified=True, gpu_execution=False, archived_files=len(archive['archived_files_sha256']),
        requests=successes, generated_candidates=len(generated), retained_top3=archive['retained_top3'],
        decode_gain_percent=decode_gain, client_gain_percent=client_gain,
        minimum_common_coverage=matched['minimum_coverage'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--original-reference',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.reference,args.original_reference),ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
