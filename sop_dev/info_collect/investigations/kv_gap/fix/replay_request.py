#!/usr/bin/env python3
"""Diagnose one output mismatch on each member, preserving all repetitions."""
import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runner', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--sync-files', nargs='*', default=[])
    args = parser.parse_args()
    root = args.run_dir
    if root.exists():
        raise RuntimeError('Use a fresh diagnostic directory')
    root.mkdir(parents=True)
    records = []

    def runner(command, variant):
        subprocess.run([sys.executable, str(args.runner), command, '--config', str(args.config),
                        '--run-dir', str(root), '--variant', variant], check=True)

    def request(rank, variant, repetition):
        url = f'http://127.0.0.1:{8100 + rank}'
        with urllib.request.urlopen(url + '/flush_cache', timeout=20) as response:
            response.read()
        prefix = root / variant / f'replay_{repetition}_rank_{rank}'
        out = prefix.with_suffix('.jsonl')
        command = [sys.executable, 'run_test.py', '--model', '/data00/models/Qwen2.5-VL-32B-Instruct',
                   '--base-url', url, '--offset', '11', '--limit', '1', '--concurrency', '1',
                   '--output', str(out), '--input', 'tt_full_posts_en_40M_non_overlap_sample_10000_l1.cn.jsonl',
                   '--workload-mode', 'original', '--cache-dir', '/mnt/tt_data', '--timeout', '900']
        with prefix.with_suffix('.log').open('w') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=1000)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        if len(rows) != 1 or not rows[0]['ok']:
            raise RuntimeError(f'Incomplete diagnostic request: {out}')
        choices = [{k: c[k] for k in ('message', 'finish_reason')} for c in rows[0]['response']['choices']]
        fingerprint = hashlib.sha256(json.dumps(choices, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return dict(variant=variant, repetition=repetition, rank=rank,
                    completion_tokens=rows[0]['response']['usage']['completion_tokens'],
                    output_sha256=fingerprint, result_path=str(out), argv=command)

    try:
        for variant in ('baseline', 'plan_b_tail8'):
            runner('launch', variant)
            for repetition in range(2):
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    batch = list(pool.map(lambda rank: request(rank, variant, repetition), range(8)))
                records.extend(batch)
                (root / 'replays.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
                print(variant, repetition, [(r['rank'], r['completion_tokens'], r['output_sha256'][:12]) for r in batch], flush=True)
            runner('stop', variant)
    except BaseException:
        runner('stop', 'baseline')
        raise


if __name__ == '__main__':
    main()
