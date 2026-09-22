#!/usr/bin/env python3
"""Read-only progress inspection while a remote scan owns the run directory."""
import argparse
import collections
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run-dir',required=True,type=Path)
p.add_argument('--compact',action='store_true')
args=p.parse_args()
root=args.run_dir
progress=json.loads((root/'progress.json').read_text())
count=progress.get('fetch_count',0)
directory=root/('baseline' if count==0 else f'n{count:02d}')
members=[]
for rank in range(8):
    grouped=collections.defaultdict(list)
    for path in (directory/f'probe_{rank}').glob('trace.*.jsonl'):
        for line in path.read_text().splitlines():
            try:row=json.loads(line)
            except ValueError:continue  # writer may still be emitting the last line
            if row.get('kind')=='decode':grouped[row['trial']].append(row)
    members.append(dict(rank=rank,trials={name:dict(samples=len(rows),
        queued_samples=sum(r['waiting']>0 for r in rows),
        queued_batches=dict(collections.Counter(r['batch_size'] for r in rows if r['waiting']>0)),
        peak_kv=max(r['pool']['full_token_usage'] for r in rows)) for name,rows in grouped.items()}))
errors=[dict(path=str(path),data=json.loads(path.read_text())) for path in root.glob('*/error.json')]
summary=dict(progress=progress,members=members,errors=errors)
if args.compact:
    summary['members']=[dict(rank=member['rank'],trials={name:dict(samples=t['samples'],
        queued=t['queued_samples'],batches=t['queued_batches']) for name,t in member['trials'].items()})
        for member in members]
    path=root/'products/candidates.json'
    if path.exists():
        saved=json.loads(path.read_text())
        summary['completed']=[dict(n=point['fetch_count'],batches=point.get('batches'),
            gain=point.get('relative_gain'),decision=point.get('decision')) for point in saved['points']]
print(json.dumps(summary,ensure_ascii=False,indent=None if args.compact else 2))
