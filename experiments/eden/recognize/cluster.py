"""Clustered descriptive estimates for matched household and replay measurements."""
from e_life import np, GROUPS, ARMS, csvout


def aggregate(reports,grouping,draws,code):
    # Each independent quartet is resampled as one vector of all experimental contrasts.
    bundles = {}
    for (seed,arm),(ids,group,measures) in reports.items():
        names = tuple(measures)
        order = np.argsort(ids)
        if len(order)%4:
            raise ValueError('All four family members must be present')
        np.testing.assert_array_equal(group[order],np.repeat(ids[order][::4],4))
        values = np.column_stack(list(measures.values())).astype(float)[order]
        if seed not in bundles:
            bundles[seed] = [ids[order],names,[],[]]
        namecheck,columns,arms,blocks = bundles[seed]
        np.testing.assert_array_equal(namecheck,ids[order])
        if names!=columns or arm in arms:
            raise ValueError('Repeated arm or missing outcome')
        arms.append(arm)
        valid = np.isfinite(values)
        blocks.append(np.stack([np.where(valid,values,0),valid],2).reshape(-1,4,len(names)*2).sum(1))
    for seed,(_,columns,arms,_) in bundles.items():
        assert set(arms)==set(ARMS) and columns==names
    for sample,seeds in grouping.items():
        rng = np.random.default_rng(code)
        stats = np.zeros((draws+1,2*len(names)))
        quartets = 0
        for seed in seeds:
            blocks = np.sum(bundles[seed][3],axis=0)
            n = len(blocks)
            quartets += n
            stats[0] += blocks.sum(0)
            for start in range(1,len(stats),400):
                data = stats[start:start+400]
                data += rng.multinomial(n,np.full(n,1/n),size=len(data)) @ blocks
        for j,metric in enumerate(names):
            num,den = stats[:,2*j:2*j+2].T
            valid = den[1:]>0
            estimate = num[1:][valid]/den[1:][valid]
            lo,hi = np.percentile(estimate,[2.5,97.5]) if len(estimate) else ('','')
            yield dict(group=sample,quartets=quartets,metric=metric,total=num[0],n=int(den[0]),
                       mean=num[0]/den[0] if den[0] else '',lower=lo,upper=hi,valid_draws=len(estimate))


def output(reports,stage,folder,prefix,config,details=True):
    grouping = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    rows = aggregate(reports,grouping,config['resamples'],config['bootstrap_seed'])
    csvout(folder/f'{prefix}-summary-{stage}.csv',rows)
    if details:
        csvout(folder/f'{prefix}-people-{stage}.csv',
               (dict(seed=seed,arm=arm,identity=ids[i],quartet=group[i],
                     **{k:v[i] for k,v in x.items()}) for (seed,arm),(ids,group,x) in reports.items()
                for i in np.argsort(ids)))
