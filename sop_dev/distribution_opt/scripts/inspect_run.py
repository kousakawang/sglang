#!/usr/bin/env python3
"""Read-only live status; safe to invoke after a transport disconnect."""
import argparse
import collections
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run-dir',required=True,type=Path)
p.add_argument('--compact',action='store_true')
args=p.parse_args(); run=args.run_dir
read=lambda p:json.loads(p.read_text())
progress=read(run/'progress.json')
done=[]
for path in sorted(run.glob('*/result.json')):
    r=read(path)
    done.append(dict(variant=path.parent.name,completed=r['completed'],trials=[dict(
        trial=t['trial'],valid=t['decode']['valid'],decode_token_s=t['decode']['group_decode_forward_tokens_per_second'],
        retractions=[m['retractions'] for m in t['decode']['members']]) for t in r['trials']]))
variant=progress.get('variant'); live=[]
live_decode=[]
if variant:
    for path in sorted((run/variant).glob('worker_*.log')):
        live.append(dict(worker=path.name,tail=path.read_text(errors='replace').splitlines()[-2:]))
    for rank in range(8):
        rows=[]
        for path in (run/variant/f'probe_{rank}').glob('trace.*.jsonl'):
            for line in path.read_text().splitlines():
                try: row=json.loads(line)
                except ValueError: continue  # active writer may not have completed the last line
                if row.get('kind')=='decode' and row.get('trial')==f'r{progress.get("repetition",1)}': rows.append(row)
        if rows:
            live_decode.append(dict(rank=rank,samples=len(rows),kv_tokens=rows[0]['max_total_tokens'],
                batches=dict(collections.Counter(r['batch_size'] for r in rows)),
                retractions=max(r.get('retracted_since_trial_start',0) for r in rows)))
print(json.dumps(dict(progress=progress,completed=done,workers=[] if args.compact else live,
    live_decode=live_decode,
    errors={str(p.relative_to(run)):read(p) for p in run.glob('*/error.json')}),ensure_ascii=False))
