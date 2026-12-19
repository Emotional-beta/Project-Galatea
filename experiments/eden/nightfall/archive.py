"""Build the 002 data release locally. Run again with --check to verify it.

Use a complete checkout with restored raw data. Files under results/ are
partitioned by the continuation patterns below, audited against Git if present.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo

EDEN = Path(__file__).resolve().parents[1]
ROOT = EDEN.parents[1]
OUT = ROOT/'.scratch'/'eden-data-002i'
LIMIT = 80*1024**2
KEEP = {
    'tomorrow': ('fresh/end-*.npz', 'garden/end-*.npz'),
    'places': ('birth/end-*.npz', 'natural/end65-*.npz'),
    'horizon': ('birth/end65-*.npz', 'natural/end72-wide-*.npz'),
    'question': ('birth/end72-wide-*.npz', 'natural/end79-*.npz'),
    'leisure': ('birth/end79-*.npz', 'natural/end86-*.npz'),
    'meadow': ('birth/end86-*.npz', 'life/end114-*.npz'),
    'origins': ('birth/end114-*.npz', 'life/end226-*.npz', 'holdout/birth/end114-*.npz', 'holdout/life/end226-*.npz', 'people/*.npz'),
    'echoes': ('birth/end226-*.npz', 'compact/*.npz', 'daily/*.npz', 'people/*.npz', 'next/*.npz'),
    'nightfall': ('birth/end282-*.npz', 'body/end366-*.npz', 'minds/end366-*.npz',
                  'daily/*.npz', 'indexed/609.npz'),
}


def partition():
    repo, raw = set(), {}
    for stage, patterns in KEEP.items():
        folder = EDEN/stage
        results = folder/'results'
        retained = set()
        for pattern in patterns:
            files = list(results.glob(pattern))
            if not files:
                raise ValueError(f'Missing continuation: {stage}/{pattern}')
            retained.update(files)
        batch = []
        for path in sorted(folder.rglob('*')):
            if not path.is_file() or {'__pycache__', '.pytest_cache'} & set(path.parts):
                continue
            if path.name.lower() in {'desktop.ini', 'thumbs.db', '.ds_store'}:
                continue
            name = path.relative_to(ROOT).as_posix()
            if path.suffix == '.npz' and path not in retained:
                if not path.is_relative_to(results) or path.is_symlink():
                    raise ValueError(name)
                batch.append(name)
            else:
                repo.add(name)
        if not batch:
            raise ValueError(f'No raw data for {stage}')
        raw[stage] = batch
    release = {p for batch in raw.values() for p in batch}
    if (ROOT/'.git').exists():
        paths = sorted(repo | release)
        check = subprocess.run(['git','check-ignore','--no-index','-z','--stdin'], cwd=ROOT,
                               input=('\0'.join(paths)+'\0').encode(), stdout=subprocess.PIPE,
                               check=True)
        ignored = set(check.stdout.decode().rstrip('\0').split('\0'))
        if ignored != release:
            raise ValueError(f'Git rules disagree: {sorted(ignored ^ release)[:10]}')
    print('Git files', len(repo), 'bytes', sum((ROOT/p).stat().st_size for p in repo), flush=True)
    return raw


def chunks(paths):
    group, size = [], 22
    for name in paths:
        cost = (ROOT/name).stat().st_size + 76 + 2*len(name.encode())
        if group and size+cost > LIMIT:
            yield group
            group, size = [], 22
        group.append(name)
        size += cost
    yield group


def bundles(raw):
    return {f'{stage}-{i:02d}.zip': paths for stage, files in raw.items()
            for i, paths in enumerate(chunks(files), 1)}


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for piece in iter(lambda: f.read(1024*1024), b''):
            h.update(piece)
    return h.hexdigest()


def checksums(plan):
    return ''.join(f'{digest(OUT/name)}  {name}\n' for name in [*plan, 'inventory.csv'])


def build(plan):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/'inventory.csv').open('w', encoding='utf-8', newline='') as f:
        table = csv.writer(f)
        table.writerow(['path','bytes','bundle','sha256'])
        for bundle, names in plan.items():
            with ZipFile(OUT/bundle, 'w') as archive:
                for name in names:
                    data = (ROOT/name).read_bytes()
                    info = ZipInfo(name)
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    archive.writestr(info, data)
                    table.writerow([name, len(data), bundle, sha256(data).hexdigest()])
            print(bundle, len(names), (OUT/bundle).stat().st_size, flush=True)
    (OUT/'SHA256SUMS.txt').write_text(checksums(plan), encoding='ascii', newline='\n')


def verify(plan):
    expected = set(plan) | {'inventory.csv', 'SHA256SUMS.txt'}
    extra = {p.name for p in OUT.iterdir()} ^ expected
    if extra:
        raise ValueError(f'Unexpected or missing assets: {extra}')
    if (OUT/'SHA256SUMS.txt').read_text(encoding='ascii') != checksums(plan):
        raise ValueError('Asset checksums differ')
    count = total = 0
    with (OUT/'inventory.csv').open(encoding='utf-8', newline='') as f:
        rows = csv.DictReader(f)
        for bundle, names in plan.items():
            with ZipFile(OUT/bundle) as archive:
                if archive.namelist() != names:
                    raise ValueError(bundle)
                for name in names:
                    # ZipFile.read checks the member CRC as well.
                    data = archive.read(name)
                    h = sha256(data).hexdigest()
                    entry = dict(path=name, bytes=str(len(data)), bundle=bundle, sha256=h)
                    if next(rows, None) != entry or digest(ROOT/name) != h:
                        raise ValueError(name)
                    count += 1
                    total += len(data)
        if next(rows, None) is not None:
            raise ValueError('Unexpected inventory rows')
    print('Verified', len(plan), 'ZIPs,', count, 'files,', total, 'source bytes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify existing release only')
    args = parser.parse_args()
    plan = bundles(partition())
    if not args.check:
        build(plan)
    verify(plan)
