#!/usr/bin/env python3
"""Archive a completed run's compact evidence without overwriting a golden."""
import argparse
import shutil
from pathlib import Path

from candidate_core import read, sha, write


def archive(run, output):
    if output.exists():
        raise ValueError('Output already exists; do not overwrite reference evidence')
    candidates = read(run / 'products/candidates.json')
    if not candidates['decision']['stop'] or candidates['decision']['reason'] == 'baseline_not_confirmed':
        raise ValueError('Need a finished candidate scan with a confirmed baseline')
    state = read(run / 'active_processes.json')
    if not state.get('stopped_at'):
        raise ValueError('Recorded services have not been stopped')
    environment = read(run / 'environment.json')
    selected = [run / name for name in ('environment.json', 'task_config.input.yaml',
                'task_config.resolved.json', 'active_processes.json', 'progress.json')]
    selected += list((run / 'inputs').glob('*.json')) + list((run / 'plans').glob('*.json'))
    if (run / 'baseline_import.json').exists():
        selected.append(run / 'baseline_import.json')
    for name in ['baseline', *[f'n{p["fetch_count"]:02d}' for p in candidates['points']]]:
        directory = run / name
        selected += [p for p in directory.glob('*.json') if not p.name.endswith('.results.json')]
    output.mkdir(parents=True)
    for source in (run / 'products').iterdir():
        if source.is_file():
            shutil.copy2(source, output / source.name)
    for source in selected:
        destination = output / 'evidence' / source.relative_to(run)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    # Preserve the exact local source versions used for the measured run. Model
    # files and indirect remote dependencies remain fingerprinted in environment.
    for name in ('candidate_run.py', 'candidate_core.py', 'capacity_probe.py'):
        source = Path(__file__).with_name(name)
        matches = [value for path, value in environment['source_sha256'].items() if Path(path).name == name]
        if matches != [sha(source)]:
            raise ValueError(f'{name} changed since measurement; archive its executed version explicitly')
        destination = output / 'executed_tools' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    write(output / 'archive.json', dict(source_run=str(run.resolve()),
        scope='Measured summaries and products; full raw trace/HTTP/service logs remain in source_run',
        source_files_sha256={str(p.relative_to(run)):sha(p) for p in sorted(run.rglob('*')) if p.is_file()},
        sha256={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    archive(args.run_dir, args.output)
    print(f'Archived actual evidence at {args.output}')
