"""Predeclared paired summaries, including non-spanning samples."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent / 'results'


def read(file, method):
    groups=defaultdict(list)
    with (OUT/file).open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            groups[int(row['n']),row[method]].append(row)
    return groups


def col(records,k):
    return np.array([float(r[k]) for r in records])


def interval(values, n, count=5000):
    rng=np.random.default_rng([359134,n])
    diffs=values[rng.integers(len(values),size=(count,len(values)))].mean(axis=1)
    return tuple(np.percentile(diffs,[2.5,97.5]))


def summary():
    groups=read('sheets.csv','method')
    locked=read('locked.csv','layout')
    for n,total,start in [(8,128,21000),(16,256,11000),(32,128,31000)]:
        print('n',n,'N',total,'means over all sheets')
        for method in ['mixed','fast','slow','shuffle']:
            rows=groups[n,method]
            assert [int(r['seed']) for r in rows]==list(range(start,start+total))
            print(method,'  '.join(f'{k}={col(rows,k).mean():.6f}' for k in
                                 ['b','g','side','k','through','stiff','leak']),
                  'span/stiff',int(col(rows,'through').sum()),int(col(rows,'stiff').sum()))
        for k in ['g','through','k','leak']:
            d=col(groups[n,'slow'],k)-col(groups[n,'fast'],k)
            low,high=interval(d,n)
            print(f'slow-fast {k}: {d.mean():.6f} [{low:.6f}, {high:.6f}], higher {sum(d>1e-10)}, lower {sum(d < -1e-10)}')
        for layout in ['strip','rows','random']:
            rows=locked[n,layout]
            print(layout,'  '.join(f'{k}={col(rows,k).mean():.6f}' for k in
                                  ['braces','horizontal','vertical','g','k']))
        print('')


if __name__=='__main__':
    summary()
