#!/usr/bin/env python3
"""Freeze compact actual evidence. Only use when user requested a golden reference."""
import argparse
import shutil
from pathlib import Path
from distribution_core import read,write,sha

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run-dir',required=True,type=Path)
p.add_argument('--destination',required=True,type=Path)
a=p.parse_args(); run=a.run_dir; dest=a.destination
if dest.exists(): raise RuntimeError('Reference already exists; never overwrite')
ranking=read(run/'products/ranking.json')
if not ranking['complete']: raise RuntimeError('Cannot freeze a partial run as completed golden')
dest.mkdir(parents=True)
shutil.copytree(run/'products',dest/'products')
if (run/'products_raw_v1').exists(): shutil.copytree(run/'products_raw_v1',dest/'products_raw_v1')
if (run/'executed_analysis').exists(): shutil.copytree(run/'executed_analysis',dest/'executed_analysis')
if (run/'analysis_revision.json').exists(): shutil.copy2(run/'analysis_revision.json',dest/'analysis_revision.json')
for name in ('executed_tools','plans','inputs'): shutil.copytree(run/name,dest/name)
for name in ('task_config.input.yaml','task_config.resolved.json','environment.json','catalogue.json','progress.json'):
    shutil.copy2(run/name,dest/name)
if (run/'spacing_checks.json').exists(): shutil.copy2(run/'spacing_checks.json',dest/'spacing_checks.json')
raw={}
for pth in run.rglob('*'):
    if pth.is_file(): raw[str(pth.relative_to(run))]=sha(pth)
for variant in read(run/'catalogue.json')['execution_order']:
    dst=dest/variant; dst.mkdir()
    for name in ('result.json','server_info.json','resolved_layouts.json','cleanup.json','launch.json'):
        src=run/variant/name
        if src.exists(): shutil.copy2(src,dst/name)
    for src in (run/variant).glob('*.trial.json'): shutil.copy2(src,dst/src.name)
files={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()}
write(dest/'archive.json',dict(source_run=str(run.resolve()),source_files_sha256=raw,
    archived_files_sha256=files,scope='Actual plans, summaries and compact sufficient statistics; full requests, traces and worker logs remain in source_run'))
print(dest)
