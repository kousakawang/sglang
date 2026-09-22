#!/usr/bin/env python3
"""Finalize the complete run with matched-input selection; no GPU execution."""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from distribution_core import read,write,sha,report

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run-dir',required=True,type=Path)
p.add_argument('--sync-files',nargs='*',default=[])
a=p.parse_args();run=a.run_dir.resolve()
old=read(run/'products/ranking.json')
if not old['complete']: raise RuntimeError('All configured measurements must finish first')
if 'analysis_revision' not in old:
    backup=run/'products_raw_v1'
    if backup.exists(): raise RuntimeError('Legacy backup already exists; inspect instead of overwriting')
    shutil.copytree(run/'products',backup)
    write(backup/'progress.json',read(run/'progress.json'))
data=report(run)
subprocess.run([sys.executable,str(Path(__file__).with_name('analyze_results.py')),'--run-dir',str(run)],check=True)
analysis=run/'executed_analysis'; analysis.mkdir(exist_ok=True)
for name in ('distribution_core.py','analyze_results.py','finalize_report.py'):
    shutil.copy2(Path(__file__).with_name(name),analysis/name)
write(run/'analysis_revision.json',dict(revision=data['analysis_revision'],timestamp=time.time(),
    raw_measurements_changed=False,selection_ready=data['selection_ready'],
    reason='Observed batch/context mixture confounded same-count raw rankings; compare placements under a common measured mixture',
    analysis_source_sha256={p.name:sha(p) for p in analysis.glob('*.py')},
    prior_products='products_raw_v1' if (run/'products_raw_v1').exists() else None))
write(run/'progress.json',dict(phase='complete',top3=data['top3'],analysis_revision=data['analysis_revision'],
                              selection_ready=data['selection_ready']))
print(dict(top3=data['top3'],selection_ready=data['selection_ready']))
