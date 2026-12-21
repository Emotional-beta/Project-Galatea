"""004-A. Offline matched observation contrasts from results/young/people.csv."""
import csv
from itertools import product
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent / 'results' / 'young'
GROUPS = {'initial': (46501,), 'replication': (46502, 46503)}
SEEDS = GROUPS['initial'] + GROUPS['replication']
ARMS = ('stable', 'replay', 'change')
CONDITIONS = ('solo', 'fruit', 'motion', 'full')
LOCATIONS = ('old', 'moved')
BINARY = ('opportunity', 'exposed', 'near', 'offer', 'tried', 'correct', 'success',
          'ever', 'ate', 'left')
OPTIONAL = ('attempts_to_drop', 'minutes_to_drop', 'burn_to_drop', 'first_prob')
FIELDS = BINARY + OPTIONAL
METRICS = ('correct', 'success', 'near', 'tried', 'ever')
CONTRASTS = (('full', 'solo'), ('motion', 'fruit'), ('full', 'motion'), ('fruit', 'solo'))
DRAWS = 5000


def parse(rows):
    """Return matched blocks [seed][cluster, childhood history, location, condition, field]."""
    records, families, members = {}, {}, {}
    expected = {s:g for g,seeds in GROUPS.items() for s in seeds}
    for r in rows:
        s, i, a = int(r['seed']), int(r['id']), r['arm']
        cluster = r['cluster'].strip()
        key = (s, i, a, r['location'], r['condition'])
        if (key in records or not cluster or expected.get(s) != r['group'] or
                i not in range(128) or a not in ARMS or key[3] not in LOCATIONS or
                key[4] not in CONDITIONS):
            raise ValueError(f'Invalid or repeated history: {key}')
        if families.setdefault((s,i), cluster) != cluster:
            raise ValueError(f'Birth assigned to multiple clusters: {key}')
        members.setdefault(cluster, set()).add((s,i))
        flags = [int(r[k]) for k in BINARY]
        if any(v not in (0,1) for v in flags):
            raise ValueError(f'Invalid binary outcome: {key}')
        z = dict(zip(BINARY,flags))
        if (z['success'] > z['correct'] or z['correct'] > z['tried'] or
                z['success'] > z['ever'] or (key[4] == 'solo' and z['exposed'])):
            raise ValueError(f'Inconsistent outcomes: {key}')
        numbers = []
        for k in OPTIONAL:
            value = r[k].strip()
            if not value:
                numbers.append(np.nan)
            else:
                v = float(value)
                if not np.isfinite(v) or v < 0 or (k == 'first_prob' and v > 1):
                    raise ValueError(f'Invalid {k}: {key}')
                numbers.append(v)
        records[key] = flags + numbers
    if len(records) != len(SEEDS)*128*len(ARMS)*len(LOCATIONS)*len(CONDITIONS):
        raise ValueError(f'Incomplete panel of {len(records)} histories')
    for cluster, births in members.items():
        if len(births) != 4 or len({s for s,_ in births}) != 1:
            raise ValueError(f'Expected four children from one batch: {cluster}')
    blocks = {}
    for s in SEEDS:
        order = sorted(range(128), key=lambda i:(families[s,i], i))
        block = np.array([records[s,i,a,l,c] for i,a,l,c in
                          product(order,ARMS,LOCATIONS,CONDITIONS)]).reshape(
                              32,12,len(LOCATIONS),len(CONDITIONS),len(FIELDS))
        for field in ('opportunity','left'):
            x = block[...,FIELDS.index(field)]
            if not (x == x[:,:,:1,:1]).all():
                raise ValueError(f'Unmatched {field} in batch {s}')
        blocks[s] = block
    return blocks


def summary(group, location, condition, sample, data):
    if sample != 'all':
        data = data[data[:,FIELDS.index(sample)] == 1]
    n = len(data)
    out = dict(group=group, location=location, condition=condition, sample=sample, n=n)
    for j,k in enumerate(BINARY):
        out[k] = int(data[:,j].sum())
        out[k+'_rate'] = out[k]/n if n else ''
    for k in ('correct','success'):
        out[k+'_tried'] = out[k]/out['tried'] if out['tried'] else ''
    for k in OPTIONAL:
        x = data[:,FIELDS.index(k)]
        x = x[np.isfinite(x)]
        out[k+'_n'] = len(x)
        if k == 'first_prob':
            out[k+'_mean'] = x.mean() if len(x) else ''
        else:
            out[k+'_median'] = np.median(x) if len(x) else ''
    return out


def contrasts(group, location, sample, data, weights):
    # Same histories in both conditions. Only a shared pre-test opportunity
    # can restrict this sample. Never condition contrasts on observed attempts.
    eligible = np.ones(data.shape[:2],bool) if sample == 'all' else (
        data[:,:,0,FIELDS.index('opportunity')] == 1)
    n_cluster = eligible.sum(axis=1)
    n = int(n_cluster.sum())
    denom = weights @ n_cluster
    valid = denom > 0
    x = data[..., [FIELDS.index(k) for k in METRICS]]
    for a,b in CONTRASTS:
        delta = x[:,:,CONDITIONS.index(a)] - x[:,:,CONDITIONS.index(b)]
        totals = (delta * eligible[...,None]).sum(axis=1)
        if valid.any():
            draws = 100*(weights @ totals)[valid]/denom[valid,None]
            low,high = np.percentile(draws,(2.5,97.5),axis=0)
        for j,k in enumerate(METRICS):
            yield dict(group=group, location=location, sample=sample, contrast=a+'-'+b,
                       metric=k, n=n, clusters=int((n_cluster>0).sum()),
                       diff_pp=100*totals[:,j].sum()/n if n else '',
                       lo_pp=low[j] if valid.any() else '', hi_pp=high[j] if valid.any() else '',
                       valid_draws=int(valid.sum()))


def score(rows):
    blocks = parse(rows)
    rng = np.random.default_rng(404022)
    # Reuse each draw for every outcome and both locations. Sampling all
    # clusters before filtering retains variability of opportunity denominators.
    counts = {s:rng.multinomial(32,np.full(32,1/32),size=DRAWS) for s in SEEDS}
    summaries, estimates = [], []
    for group,seeds in {**GROUPS,'all':SEEDS}.items():
        panel = np.concatenate([blocks[s] for s in seeds])
        weights = np.concatenate([counts[s] for s in seeds],axis=1)
        for j,location in enumerate(LOCATIONS):
            data = panel[:,:,j]
            for k,c in enumerate(CONDITIONS):
                flat = data[:,:,k].reshape(-1,len(FIELDS))
                for sample in ('all','opportunity','exposed'):
                    summaries.append(summary(group,location,c,sample,flat))
            for sample in ('all','opportunity'):
                estimates.extend(contrasts(group,location,sample,data,weights))
    return summaries, estimates


def main():
    with (OUT/'people.csv').open(encoding='utf-8-sig',newline='') as f:
        summaries, estimates = score(csv.DictReader(f))
    for name,rows in (('summary',summaries),('contrasts',estimates)):
        with (OUT/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
