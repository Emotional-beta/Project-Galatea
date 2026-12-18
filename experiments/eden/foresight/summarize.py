"""Identity-level paired intervals and counts."""
import csv
import numpy as np
from run import OUT, IDS, ARMS


def read(name):
    with (OUT/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def paired(rows,field,a,b,seed,h=0):
    def fetch(mode):
        data = {(int(r['id']),r['arm']):float(r[field]) for r in rows
                if int(r['seed'])==seed and int(r.get('h',0))==h and r['mode']==mode}
        return np.array([[data[i,arm] for arm in ARMS] for i in IDS])
    x,y = fetch(a),fetch(b)
    diff = (x-y).mean(axis=1)
    draws = np.random.default_rng(seed).choice(diff,(2000,len(IDS))).mean(axis=1)
    lo,hi = np.quantile(draws,[.025,.975])
    return dict(seed=seed,h=h,field=field,a=a,b=b,first=x.mean(),second=y.mean(),
                pp=100*diff.mean(),low=100*lo,high=100*hi)


if __name__=='__main__':
    x,y = read('prediction'),read('pursuit')
    rows = []
    for seed in (12301,12901):
        for h in (1,4):
            for b in ('recent','shuffled','count','blind','static'):
                rows.append(paired(x,'exact','memory',b,seed,h))
        for field in ('blocked','stop','repeat'):
            for b in ('random','habit','off','shuffle','child','novelty'):
                rows.append(paired(y,field,'free',b,seed))
            for b in ('task_off','task_shuffle'):
                rows.append(paired(y,field,'task_free',b,seed))
    with (OUT/'paired.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
