#!/usr/bin/env python3
"""Read saved business evidence and best3 plans; never launch a service or client.

full verifies raw responses/logs; compact verifies a frozen evidence manifest
and its saved metrics. Both produce the same standardized performance/layout
fields, with explicitly different evidence levels. Python standard library only.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import statistics

from business_core import layout, load_best3, read, sha, write
from render_report import render


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_manifest(root):
    manifest = read(root / 'manifest.json')
    for name, digest in manifest.items():
        p = (root / name).resolve()
        require(p.is_relative_to(root.resolve()), 'Manifest path outside evidence directory')
        require(p.is_file() and sha(p) == digest, 'Evidence hash mismatch: ' + name)
    return manifest


def histogram_stats(histogram):
    h = {int(k): int(v) for k, v in histogram.items()}
    require(h and all(b > 0 and n > 0 for b, n in h.items()), 'Missing/invalid decode observations')
    count = sum(h.values())
    return dict(counts={str(b): h[b] for b in sorted(h)}, samples=count,
        min=min(h), max=max(h), modes=sorted(b for b, n in h.items() if n == max(h.values())),
        observation_weighted_mean=sum(b*n for b, n in h.items())/count)


def collect(root, products, level):
    c, env = read(root / 'config.json'), read(root / 'environment.json')
    require(c['adapter'] == 'qwen2_5_vl_bf16_8x_tp1_pp1', 'Needs an adapter for this model/deployment')
    require(c['deployment']['gpu_groups'] == [[r] for r in range(8)], 'Expected eight independent TP1 services')
    require(read(root / 'progress.json')['phase'] == 'completed', 'Business experiment is incomplete')
    require(not env['forward_probe'], 'Business timing must not contain a forward probe')
    selected = load_best3(products)
    require(set(selected) == set(c['comparison']['plans']) == set(env['plan_sha256']), 'Business candidates differ from best3')
    require(c['comparison']['blocks'][0]['variant'] == c['comparison']['blocks'][-1]['variant'] == 'baseline', 'Expected baseline at both ends')
    require({b['variant'] for b in c['comparison']['blocks']} == {'baseline', *selected}, 'Missing/extra comparison variant')
    manifest = check_manifest(root) if level == 'compact' else None
    used = set()

    def get(path):
        p = root / path
        if manifest is not None:
            require(str(path) in manifest, 'Input not covered by manifest: ' + str(path))
        used.add(str(path))
        return read(p)

    for p in ('config.json', 'environment.json', 'progress.json'):
        get(p)
    layouts = {}
    for name, path in selected.items():
        p = root / 'plans' / f'{name}.json'
        require(sha(path) == sha(p) == env['plan_sha256'][name], 'Selected/executed plan mismatch: ' + name)
        layouts[name] = layout(get(Path('plans') / f'{name}.json'))

    trials, members, kv = [], {}, {}
    raw_hashes = {}
    input_map = None
    for index, block in enumerate(c['comparison']['blocks']):
        variant = block['variant']
        block_name = f'{index:02d}_{variant}'
        base = Path('blocks') / block_name
        directory = base / variant
        cleanup = get(base / 'cleanup.json')
        require(len(cleanup['gpus']) == 8 and not any(g['processes'] for g in cleanup['gpus']), 'Incomplete cleanup')
        result = get(directory / 'result.json')
        require(result['completed'] and result['variant'] == variant and len(result['trials']) == block['repetitions'], 'Incomplete block')
        launch = get(directory / 'launch.json')
        require(not any('--forward-hooks' in p['argv'] for p in launch['processes']), 'Forward instrumentation present')
        infos = get(directory / 'server_info.json')
        require({info['member_rank'] for info in infos} == set(range(8)) and len(infos) == 8, 'Missing member server_info')
        for info in infos:
            rank, cfg = info['member_rank'], info['configuration']
            require(all(cfg[k] == 1 for k in ('tp_size', 'dp_size', 'pp_size')), 'Deployment mismatch')
            require(cfg['cuda_graph_config']['decode']['backend'] == 'full', 'Native decode Graph not enabled')
            if variant == 'baseline':
                require(cfg['sidp_size'] == 0, 'Baseline has SIDP enabled')
            else:
                require((cfg['sidp_size'], cfg['sidp_prefetch_policy'], cfg['sidp_copy_backend'], cfg['sidp_slot_sync'], cfg['sidp_coord_mode']) == (8, 'compute', 'dma', 'event', False), 'SIDP execution mismatch')
            capacities = [state['memory_usage']['token_capacity'] for state in info['internal_states']]
            require(len(capacities) == 1, 'Need explicit cache-pool adapter')
            kv.setdefault((variant, rank), []).extend(capacities)
        if variant != 'baseline':
            resolved = get(directory / 'resolved_layouts.json')
            require(len(resolved) == 8 and {r['rank'] for r in resolved} == set(range(8)), 'Missing resolved ranks')
            for row in resolved:
                rank = row['rank']
                require(len(row['layouts']) == 1, 'Need PP-stage layout adapter')
                actual = row['layouts'][0]
                expected = layouts[variant]['ranks'][rank]['fetch_layers']
                require(actual['member_rank'] == rank and actual['pp_stage'] == 0 and actual['layer_offset'] == 0, 'Unexpected resolved stage')
                require(actual['fetch_layers'] == expected, 'Resolved fetch plan mismatch')
                require(actual['owner_layers'] == list(range(rank, 64, 8)), 'Owner mapping mismatch')
                require(actual['resident_layers'] == sorted(set(range(64)) - set(expected)), 'Resident mapping mismatch')
        ordered = sorted(result['trials'], key=lambda t: t['started'])
        for index_in_block, original in enumerate(ordered):
            trial_id = original['trial']
            t = get(directory / f'{trial_id}.trial.json')
            require(t == original, 'result.json and trial.json disagree')
            s = get(directory / f'{trial_id}.results.summary.json')
            require(s == t['summary'], 'Saved summaries disagree')
            n, offset = c['measurement']['requests'], c['workload']['offset']
            require(t['all_requests_succeeded'] and t['no_runtime_error'] and t['returncode'] == 0, 'Request/runtime failure')
            require(s['successes'] == n and s['failures'] == 0 and s['selected_requests'] == n and s['offset'] == offset, 'Request count/index configuration mismatch')
            require(s['concurrency'] == c['measurement']['concurrency'], 'Client pressure differs')
            require(s['elapsed_s'] > 0 and abs(s['usage']['output_tokens']/s['elapsed_s'] - s['usage']['output_tokens_per_second']) < 0.01, 'Throughput arithmetic mismatch')
            require(len(t['members']) == 8 and {m['rank'] for m in t['members']} == set(range(8)), 'Missing member diagnostics')
            for member in t['members']:
                require(not member['fatal_lines'] and member['graph_false_lines'] == 0, 'Runtime/Graph diagnostics failed')
                hist = histogram_stats(member['sampled_batch_counts'])
                require(hist['samples'] == member['decode_log_count'] == member['graph_true_lines'], 'Decode histogram/log counts disagree')
                members.setdefault((variant, member['rank']), []).append(member)
            require(sum(m['retractions'] for m in t['members']) == t['retractions'], 'Retraction counts disagree')
            router_counts = None
            for filename, digest in t['raw_sha256'].items():
                relative = directory / filename
                require(Path(filename).name == filename, 'Unsafe raw evidence path')
                raw_hashes[str(relative)] = digest
                if level == 'full' or filename.endswith('.summary.json'):
                    require((root / relative).is_file() and sha(root / relative) == digest, 'Raw evidence changed: ' + str(relative))
            if level == 'full':
                raw = [json.loads(line) for line in (root / directory / f'{trial_id}.results.jsonl').read_text().splitlines()]
                require(len(raw) == n and {r['index'] for r in raw} == set(range(offset, offset+n)) and all(r['ok'] for r in raw), 'Missing/duplicate/failed requests')
                usage = {r['index']: r['response']['usage'] for r in raw}
                require(sum(u['completion_tokens'] for u in usage.values()) == s['usage']['output_tokens'], 'Output token sum differs')
                require(sum(u['prompt_tokens'] for u in usage.values()) == s['usage']['input_tokens'], 'Input token sum differs')
                current_map = {i: u['prompt_tokens'] for i, u in usage.items()}
                require(input_map is None or input_map == current_map, 'Per-request input tokens differ')
                input_map = current_map
                router_counts = []
                for rank in range(8):
                    log = (root / directory / f'worker_{rank}.log').read_bytes()
                    stop = ordered[index_in_block+1]['log_offsets'][rank] if index_in_block+1 < len(ordered) else len(log)
                    section = log[t['log_offsets'][rank]:stop].decode(errors='replace')
                    router_counts.append(section.count('POST /v1/chat/completions HTTP/1.1" 200 OK'))
                require(sum(router_counts) == n, 'Router/service HTTP counts differ from client successes')
            trials.append(dict(variant=variant, block=block_name, trial=trial_id,
                evidence=str(directory / f'{trial_id}.results.summary.json'), elapsed_s=s['elapsed_s'],
                client_process_wall_s=t['client_process_wall_s'], output_tokens=s['usage']['output_tokens'],
                input_tokens=s['usage']['input_tokens'], output_token_s=s['usage']['output_tokens_per_second'],
                success=s['successes'], failures=s['failures'], retractions=t['retractions'],
                request_latency_ms=s['latency_ms'], router_success_counts=router_counts))
    require(len({t['input_tokens'] for t in trials}) == 1, 'Tokenized input totals differ')
    variants = []
    for name in ['baseline', *selected]:
        ts = [t for t in trials if t['variant'] == name]
        per_rank, combined = [], Counter()
        for rank in range(8):
            ms = members[(name, rank)]
            hist = Counter()
            for m in ms:
                hist.update({int(k): v for k, v in m['sampled_batch_counts'].items()})
            combined.update(hist)
            per_rank.append(dict(rank=rank, kv_token_capacity_range=[min(kv[(name, rank)]), max(kv[(name, rank)])],
                decode_batch=histogram_stats(hist), graph_true_logs=sum(m['graph_true_lines'] for m in ms),
                graph_false_logs=sum(m['graph_false_lines'] for m in ms), retractions=sum(m['retractions'] for m in ms),
                prefix_hit_prefill_batches=sum(m['prefix_cache']['nonzero_cached_batches'] for m in ms)))
        variants.append(dict(name=name, trials=len(ts), mean_elapsed_s=statistics.mean(t['elapsed_s'] for t in ts),
            elapsed_range_s=[min(t['elapsed_s'] for t in ts), max(t['elapsed_s'] for t in ts)],
            pooled_output_token_s=sum(t['output_tokens'] for t in ts)/sum(t['elapsed_s'] for t in ts),
            output_rate_range=[min(t['output_token_s'] for t in ts), max(t['output_token_s'] for t in ts)],
            total_output_tokens=sum(t['output_tokens'] for t in ts), success=sum(t['success'] for t in ts),
            failures=sum(t['failures'] for t in ts), retractions=sum(t['retractions'] for t in ts),
            decode_batch=histogram_stats(combined), per_rank=per_rank))
    baseline = variants[0]
    for v in variants:
        v['gain_percent'] = 100*(v['pooled_output_token_s']/baseline['pooled_output_token_s']-1)
        v['elapsed_reduction_percent'] = 100*(1-v['mean_elapsed_s']/baseline['mean_elapsed_s'])
    ordered = sorted(variants[1:], key=lambda v: -v['pooled_output_token_s'])
    best = ordered[0]
    report = dict(schema_version=1, stage='test_and_summary', config=c,
        environment=env, input_ranking=list(selected), business_ranking=[v['name'] for v in ordered],
        best_measured_sidp=best['name'], recommended_variant=best['name'] if best['gain_percent'] > 0 else 'baseline',
        recommendation_scope='Observed pooled business throughput; retractions and validation limits must be reported',
        variants=[baseline, *ordered], trials=trials, layouts=layouts,
        total_requests=sum(t['success']+t['failures'] for t in trials),
        verification=dict(level=level, raw_requests_checked=level == 'full',
            raw_worker_logs_checked=level == 'full', frozen_manifest_checked=level == 'compact',
            plans_match_best3_and_runtime=True, all_blocks_completed_and_cleaned=True,
            source_directory_hashes={p: sha(root / p) for p in sorted(used)},
            raw_artifact_hashes=raw_hashes,
            distribution_ranking_sha256=sha(Path(products) / 'ranking.json'),
            note='Compact replay cannot recheck omitted response JSONL or full worker logs; it checks the frozen bundle and arithmetic.'))
    return report, used


def build(root, products, out, level='full'):
    root, products, out = Path(root), Path(products), Path(out)
    require(not out.exists(), 'Use a fresh output directory')
    report, used = collect(root, products, level)
    # Products carry a compact self-contained snapshot; original inputs remain read-only.
    evidence = out / 'evidence'
    for name in sorted(used):
        target = evidence / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    write(evidence / 'manifest.json', {name: sha(evidence / name) for name in sorted(used)})
    for name in report['input_ranking']:
        target = out / 'plans' / f'{name}.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / 'plans' / f'{name}.json', target)
    write(out / 'summary.json', report)
    write(out / 'layouts.json', report['layouts'])
    render(report, out)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence-dir', type=Path, required=True)
    p.add_argument('--distribution-products', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--evidence-level', choices=['full', 'compact'], default='full')
    args = p.parse_args()
    report = build(args.evidence_dir, args.distribution_products, args.out_dir, args.evidence_level)
    print(json.dumps(dict(report=str(args.out_dir / 'report.md'), recommended_variant=report['recommended_variant'],
        gains={v['name']: v['gain_percent'] for v in report['variants']}, verification=report['verification']['level']), ensure_ascii=False))


if __name__ == '__main__':
    main()
