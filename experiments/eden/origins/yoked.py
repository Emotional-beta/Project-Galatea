"""002-G. Fixed-schedule replay with personal or matched peer seed delivery."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import recall

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/'config.json').read_text(encoding='utf-8'))
OUT = HERE/'results'
RAW = OUT/'life'
GROUPS = {'old': CFG['main'], 'replication': CFG['replication'], 'new': [CFG['new']]}
WINDOWS = [(0,recall.LAGS), (recall.LAGS,28), (28,56), (56,84), (84,112)]


def paired(ids, first):
    assert len(np.unique(ids)) == len(ids)
    donor = np.full(len(ids), -1)
    for side in np.unique(first):
        rows = np.flatnonzero(first == side)
        order = rows[np.argsort(ids[rows])]
        assert len(order) > 1
        donor[order] = np.roll(order, -1)
    np.testing.assert_array_equal(np.sort(donor), np.arange(len(ids)))
    assert (donor != np.arange(len(ids))).all()
    return donor


def load(seed, arm):
    token = f'{arm}-{seed}.npz'
    with np.load(RAW/f'end142-{token}') as start:
        ids, first = start['ids'], start['first']
        delay, release = start['delay'], start['release']
    fields = {k: [] for k in ('gust','sight','wild','visible','first_touch','forecast','drop','pick')}
    for b in range(1,5):
        with np.load(RAW/f'part{b}-{token}') as src:
            for k, v in [('ids',ids),('delay',delay),('release',release)]:
                np.testing.assert_array_equal(src[k], v)
            for k in fields:
                x = src[k]
                fields[k].append(x[...,1] if k in ('forecast','drop','pick') else x)
    return SimpleNamespace(ids=ids, donor=paired(ids, first), delay=delay, release=release,
                           **{k: np.concatenate(v, axis=1) for k,v in fields.items()})


def replay(x, donor, original):
    n, days, sites = x.gust.shape
    assert (days,sites) == (112,4)
    # Index the peer's act by the recipient's release switch.
    sent = x.first_touch[donor,:,:,x.release] >= 0
    wind = np.zeros_like(x.gust)
    delivered = np.zeros_like(sent)
    for d in CFG['delays']:
        rows = x.delay == d
        wind[rows,d:] = x.gust[rows,:-d]
        delivered[rows,d:] = sent[rows,:-d]
    wild = delivered | wind
    seen = x.sight >= 0
    visible = x.visible.copy()
    visible[...,2] = np.where(seen, wild, 2)
    if original:
        np.testing.assert_array_equal(wild, x.wild)
        np.testing.assert_array_equal(visible, x.visible)
    mind = SimpleNamespace()
    recall.init(mind,n)
    prob = np.zeros_like(x.forecast)
    drop = np.zeros_like(x.drop)
    pick = np.full_like(x.pick,-1)
    for t in range(days):
        r, j = np.nonzero(seen[:,t])
        if len(r):
            prob[r,t,j],drop[r,t,j],pick[r,t,j] = recall.read(mind,r,mind.recent[r,j],1)
        times = x.first_touch[:,t]
        record = np.concatenate((times >= 0,visible[:,t]),axis=2)
        recall.close_day(mind,seen[:,t],record,times)
    if original:
        for a,b in [(prob,x.forecast),(drop,x.drop),(pick,x.pick)]:
            np.testing.assert_array_equal(a[seen], b[seen])
    claimed = drop >= CFG['threshold']
    required = (delivered & ~wind) if original else np.zeros_like(wild)
    right = pick == ((x.delay.astype(int)-1)*4+x.release)[:,None,None]
    for lo,hi in WINDOWS:
        w = np.s_[:,lo:hi]
        obs = seen[w]
        bloom = obs & wild[w]
        negative = bloom & ~required[w]
        positive = bloom & required[w]
        attributed = bloom & claimed[w]
        yield (lo+CFG['day_zero']+1,hi+CFG['day_zero']), Counter(
            paths=n, garden_days=obs.size, seen=int(obs.sum()), blooms=int(bloom.sum()),
            paths_seen=int(obs.any((1,2)).sum()), paths_bloom=int(bloom.any((1,2)).sum()),
            negative=int(negative.sum()), false_self=int((attributed & negative).sum()),
            positive=int(positive.sum()), correct_self=int((attributed & positive & right[w]).sum()),
            claims=int(attributed.sum()), wind_blooms=int((bloom & wind[w]).sum()),
            wind_claims=int((attributed & wind[w]).sum()),
            squared_error=float(np.square(prob[w][obs]-wild[w][obs]).sum()))


def ratio(a,b):
    return round(a/b,9) if b else ''


def main():
    totals = defaultdict(Counter)
    for group,seeds in GROUPS.items():
        for seed in seeds:
            for arm in CFG['arms']:
                x = load(seed,arm)
                for mode, donor in [('self',np.arange(len(x.ids))), ('yoked',x.donor)]:
                    for window, stats in replay(x,donor,mode=='self'):
                        for cohort,child in [(group,'all'),(group,arm),(str(seed),'all')]:
                            totals[cohort,child,*window,mode].update(stats)
                print(seed,arm,len(x.ids),flush=True)
    with (OUT/'yoked.csv').open('w',encoding='utf-8',newline='') as f:
        writer = None
        for (group,arm,start,end,mode),c in totals.items():
            row = dict(group=group,arm=arm,start=start,end=end,mode=mode,**c,
                       coverage=ratio(c['seen'],c['garden_days']),
                       brier=ratio(c['squared_error'],c['seen']),
                       claim_rate=ratio(c['claims'],c['blooms']),
                       false_rate=ratio(c['false_self'],c['negative']),
                       wind_false_rate=ratio(c['wind_claims'],c['wind_blooms']),
                       hit_rate=ratio(c['correct_self'],c['positive']))
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == '__main__':
    main()
