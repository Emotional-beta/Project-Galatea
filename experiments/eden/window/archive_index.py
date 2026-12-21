"""Index completed 003 output files. Read-only verification unless explicitly capturing."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np

EDEN = Path(__file__).resolve().parents[1]
DIRS = ('window','response','relay','table','recognize','afterwork','unmet')
A,B,C,D,E,F,G = [EDEN/d/'results' for d in DIRS]
STATE = ('body','minds','eyes','network','lamps','room','gesture')
INDEX = A/'inventory.csv'
LONG = E/'long'
EXTENDED = F/'extended'


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open('rb') as f:
        h = sha256()
        while chunk := f.read(1024*1024):
            h.update(chunk)
        return h.hexdigest()


def filename(r):
    return f"{r['arm']}-{r['seed']}.npz"


def inventory():
    for letter, name in zip('ABCDEFG', DIRS):
        root = EDEN/name/'results'
        for path in sorted(root.rglob('*')):
            if path == INDEX or path.suffix not in ('.npz','.npy','.csv','.json','.html','.sha256'):
                continue
            relative = path.relative_to(root)
            section = relative.parts[0] if len(relative.parts)>1 else 'summary'
            yield dict(stage='003-'+letter, section=section, path=path.relative_to(EDEN).as_posix(),
                       bytes=str(path.stat().st_size), sha256=digest(path))


def validate(data):
    checks = 0
    def verify(path, expected):
        nonlocal checks
        if data[path]['sha256'] != expected:
            raise ValueError(f'Archive differs from the recorded digest: {path}')
        checks += 1
    def code(path):
        return data[path]['sha256']
    locks = 0
    for path in data:
        if path.suffix=='.sha256' and 'before-' not in path.name:
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                h, name = line.split('  ',1)
                if digest(EDEN/name.replace(chr(92),'/')) != h:
                    raise ValueError(f'Plan input has changed: {name}')
                locks += 1
    for root in (A,B,D,E,F,G):
        for table in sorted(root.glob('life-*.csv')):
            for r in rows(table):
                name = filename(r)
                if root == A:
                    verify(A/'raw'/name, r['raw_sha256'])
                elif root == B:
                    verify(B/'raw'/r['mode']/name, r['digest'])
                elif root in (D,E):
                    verify(root/'raw'/r['mode']/name, r['archive'])
                    if root == E:
                        verify(root/'events'/r['mode']/name, r['event_hash'])
                else:
                    verify(root/'raw'/'main'/name, r['hash'])
                    verify(root/'bites'/name, r['bites'])
    for path in F.glob('time-*.csv'):
        for r in rows(path):
            verify(F/'time'/filename(r),r['receipt'])
    terminal = rows(A/'continuations.csv')
    assert len(terminal)==42 and all(int(r['tick'])==91008 for r in terminal)
    for r in terminal:
        for k in STATE:
            path = (A/r[k]).resolve()
            assert path == G/k/filename(r)
            verify(path, r[k+'_sha256'])
    names = {filename(r) for r in terminal if r['kind']=='paired'}
    assert len(names)==39
    longrows = rows(LONG/'life-all.csv')
    assert len(longrows)==39 and {filename(r) for r in longrows}==names
    for r in longrows:
        name = filename(r)
        parent = code(LONG/'LONG-plan.sha256')
        for part in range(1,7):
            folder = LONG/'checkpoints'/str(part)
            receipt = folder/'complete'/name
            with np.load(receipt) as f:
                assert f['parent'].item() == parent and f['tick'].item()==(464+56*part)*144
                for k in (*STATE,'raw','events'):
                    verify(folder/k/name, f[k].item())
            parent = code(receipt)
        verify(LONG/'events'/name, r['event_hash'])
    extension = rows(F/'extension-initial.csv') + rows(F/'extension-confirm.csv')
    assert len(extension)==78 and {(r['channel'],filename(r)) for r in extension} == {
           (channel,name) for name in names for channel in ('texture','pooled')}
    for r in extension:
        channel, name = r['channel'], filename(r)
        parents = [code(F/'F-extension.sha256'),code(LONG/'LONG-plan.sha256')]
        source = LONG/'checkpoints'/'6'
        for part in range(1,4):
            folder = EXTENDED/channel/str(part)
            keys = STATE if part==1 else (*STATE,'fork')
            stamp = parents + [code(source/k/name) for k in keys]
            receipt = folder/'receipt'/name
            with np.load(receipt) as f:
                assert f['stamp'].tolist()==stamp
                for k in (*STATE,'events','physical','fork'):
                    verify(folder/k/name, f[k].item())
            parents.append(code(receipt))
            source = folder
        verify(EXTENDED/'events'/channel/name, r['digest'])
    print(locks,'current plan inputs,',checks,'archived digest comparisons')
    print(len(terminal)*len(STATE),'terminal archives, 234 E and 234 F branch segments')


def main():
    parser = ArgumentParser()
    parser.add_argument('operation', choices=('capture','check'))
    args = parser.parse_args()
    current = list(inventory())
    data = {EDEN/r['path']:r for r in current}
    assert len(data) == len(current)
    validate(data)
    if args.operation == 'capture':
        with INDEX.open('x',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(current[0]))
            writer.writeheader()
            writer.writerows(current)
    else:
        saved = {EDEN/r['path']:r for r in rows(INDEX)}
        if saved != data:
            different = [p for p in saved.keys()|data.keys() if saved.get(p)!=data.get(p)]
            raise ValueError(f'{len(different)} differences: {different[:5]}')
    print(args.operation, len(current), 'files,', sum(int(r['bytes']) for r in current),'bytes')
    print(Counter(r['stage'] for r in current))


if __name__=='__main__':
    main()
