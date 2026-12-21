"""Input guard for 003-E long visits, outside the original plan and checkpoints.

python -B long_inputs.py capture all
python -B long_inputs.py check all
python -B long_inputs.py run confirm --workers 4

Capture is explicit and never overwrites an earlier identity. For legacy runs
it records what is present now, not proof of the inputs at the original start.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT/'recognize'/'results'/'long-inputs'
RUNTIME = dict(python=sys.version, numpy=version('numpy'), numba=version('numba'),
               llvmlite=version('llvmlite'))
ARCHIVES = ('body', 'minds', 'eyes', 'network', 'lamps', 'room')

# Simulation and continuation kernels, not every module imported by their
# historical scripts. Missing dependencies must fail even during capture.
DEPENDENCIES = {
    'window': 'common.py frames.py flowers.py visual_pages.py config.json',
    'response': 'motion.py forecast.py config.json',
    'relay': 'c_life.py continue_motion.py learning.py config.json',
    'table': 'room.py public_floor.py d_life.py config.json',
    'recognize': 'e_life.py visits.py cues.py long_life.py config.json LONG.md',
    'nightfall': 'life.py journal.py learner.py travel.py indexed.py study.py continue_life.py config.json',
    'echoes': 'echo.py compact.py pocket.py config.json',
    'origins': 'world.py recall.py config.json',
    'meadow': 'meadow.py habitat.py config.json',
    'tomorrow': 'garden.py',
    'days': 'daylife.py results/diet.npz results/half-future.npz',
    'continuity': 'life.py',
    'purpose': 'yard.py touch.py',
}


def inputs(seed, arm, root=ROOT):
    name = f'{arm}-{seed}.npz'
    for directory in ARCHIVES:
        yield root/'table'/'results'/directory/name
    for directory in ('events', 'raw'):
        yield root/'recognize'/'results'/directory/'guest'/name
    for directory, filenames in DEPENDENCIES.items():
        for filename in filenames.split():
            yield root/directory/filename


def identity(seed, arm, root=ROOT):
    files = {}
    for path in inputs(seed, arm, root):
        with path.open('rb') as stream:
            files[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, 'sha256').hexdigest()
    data = dict(seed=int(seed), arm=arm, files=files, runtime=RUNTIME.copy())
    payload = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
    return dict(**data, sha256=hashlib.sha256(payload).hexdigest())


def guard(jobs, *, capture=False, root=ROOT, records=RECORDS):
    """Validate the complete requested set before launching any simulation."""
    result = {}
    missing = []
    for seed, arm in jobs:
        path = records/f'{arm}-{seed}.json'
        if not path.exists() and not capture:
            raise FileNotFoundError(f'Missing input identity for {arm}-{seed}: {path}')
        current = identity(seed, arm, root)
        result[seed, arm] = current['sha256']
        if not path.exists():
            missing.append((path, current))
            continue
        recorded = json.loads(path.read_text(encoding='utf-8'))
        if recorded != current:
            old, new = recorded['files'], current['files']
            changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            if recorded.get('runtime') != current['runtime']:
                changed.append('Python / NumPy / Numba / llvmlite runtime')
            raise ValueError(f'Input identity changed for {arm}-{seed}: {changed or [path.name]}')
    for path, current in missing:
        records.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(current, stream, indent=2, sort_keys=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('capture', 'check', 'run'))
    parser.add_argument('stage', choices=('initial', 'confirm', 'all'))
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    from long_life import batches, LOCK, check_snapshot
    check_snapshot(LOCK)
    jobs = batches(args.stage)
    verified = guard(jobs, capture=args.operation == 'capture')
    print(args.operation, args.stage, len(verified), 'cohort identities', flush=True)
    if args.operation == 'run':
        command = [sys.executable, '-B', 'long_life.py', args.stage]
        if args.workers is not None:
            command.extend(['--workers', str(args.workers)])
        subprocess.run(command, cwd=ROOT/'recognize', check=True)
        guard(jobs)


if __name__ == '__main__':
    main()
