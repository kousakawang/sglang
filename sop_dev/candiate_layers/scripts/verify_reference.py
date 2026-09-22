#!/usr/bin/env python3
"""Verify an archived testcase's measurement summaries and screening arithmetic.

No GPUs, YAML, or network required. This checks the archived summaries, not raw
trace extraction or a new service run. Full raw traces remain in the source run.
"""
import argparse
import math
import statistics
from pathlib import Path

from candidate_core import (read, sha, make_plan, confirm_capacity,
                            screening_point, scan_decisions)


def equal(actual, expected, label):
    if isinstance(actual, float) and isinstance(expected, (float, int)):
        ok = math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    else:
        ok = actual == expected
    if not ok:
        raise ValueError(f'{label}: {actual!r} != {expected!r}')


def verify(root):
    manifest = read(root / 'archive.json')
    for name, expected in manifest['sha256'].items():
        equal(sha(root / name), expected, name)
    evidence = root / 'evidence'
    config = read(evidence / 'task_config.resolved.json')
    bandwidth = read(evidence / 'inputs/bandwidth.json')
    baseline = read(root / 'baseline.json')
    saved = read(root / 'candidates.json')
    world = len(config['deployment']['gpu_groups'])

    def capacity(directory, recorded):
        trials = [read(path) for path in directory.glob('*.trial.json')]
        if recorded['valid']:
            by_id = {trial['trial']: trial for trial in trials}
            selected = [by_id[name] for name in recorded['evidence_trials']]
        else:
            selected = sorted(trials, key=lambda trial: trial['started'])
        observed = confirm_capacity(selected, world, config['capacity'].get('max_batch_variation', 0))
        equal(observed['valid'], recorded['valid'], f'{directory.name} validity')
        for key in ('reasons', 'batches', 'batch_intervals', 'final_kv_tokens'):
            equal(observed.get(key), recorded.get(key), f'{directory.name} {key}')
        return selected

    selected = capacity(evidence / 'baseline', baseline)
    expected_times = [statistics.median([trial['members'][rank]['forward_ms_p50']
        for trial in selected if trial['members'][rank]['batch'] == baseline['batches'][rank]])
        for rank in range(world)]
    equal(expected_times, baseline['forward_ms'], 'baseline time paired with B')
    for point in saved['points']:
        count = point['fetch_count']
        directory = evidence / f'n{count:02d}'
        recorded = read(directory / 'capacity.json')
        capacity(directory, recorded)
        equal(read(evidence / 'plans' / f'n{count:02d}.json'), make_plan(64, world, count), 'seed plan')
        equal(point['capacity_valid'], recorded['valid'], f'n{count} capacity')
        if recorded['valid']:
            calculated = screening_point(count, recorded['batches'], baseline,
                bandwidth['payload']['layer_bytes'],
                bandwidth['references']['isolated_directed_pairs']['receiver_bytes_per_second']['max'],
                bandwidth['references']['balanced_all_peers']['receiver_bytes_per_second']['median'])
            for key, value in calculated.items():
                equal(point[key], value, f'n{count} {key}')
    equal(scan_decisions(saved['points'], config['search']['fetch_counts']), saved['decision'], 'stop rule')
    equal([point['fetch_count'] for point in saved['points'] if point.get('decision') == 'retain'],
          saved['retained_counts'], 'retained counts')
    return len(saved['points'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    count = verify(args.reference)
    print(f'PASS: archive hashes, native B/T pairing, {count} capacity summaries/plans, screening and stopping rule')
