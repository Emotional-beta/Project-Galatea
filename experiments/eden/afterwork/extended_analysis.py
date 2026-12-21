"""Natural 168-day F extension. Run python -B extended_analysis.py initial|all."""
import argparse
from f_life import OUT, CFG, DAY, batches, token, readnp, csvout, np, GROUPS, ARMS
from cluster import output
from f_analysis import summary, quartet, sample

MID = (800+84)*DAY


def equal_exit(z, keep, collision):
    """Earliest m events per observer/depth/partner. Signed home minus guest."""
    n = len(z['ids'])
    i = z['i'].astype(int)
    key = 2*i + z['cue']//3
    groups = 2*key + z['condition']
    q = np.flatnonzero(keep)
    q = q[np.lexsort((z['tick'][q],groups[q]))]
    count = np.bincount(groups[q],minlength=4*n)
    m = count.reshape(n,2,2).min(2)
    rank = np.arange(len(q))-np.repeat(count.cumsum()-count,count)
    used = q[rank<m.ravel()[key[q]]]
    exits = np.bincount(groups[used[z['action'][used]==2]],minlength=4*n).reshape(n,2,2)
    diff = .5*(exits[:,:,0]-exits[:,:,1])/(6+m)
    diff[collision] = 0
    return diff, m


def direction(left,right):
    product = left*right
    return dict(product=product.mean(1),same=(product>0).mean(1),
                opposite=(product<0).mean(1),zero=(product==0).mean(1))


def histories(z, valid, collision):
    full,m = equal_exit(z,valid,collision)
    early, a = equal_exit(z,valid & (z['tick']<MID),collision)
    late, b = equal_exit(z,valid & (z['tick']>=MID),collision)
    values = dict(absolute=np.abs(full).mean(1), signed=full.mean(1), matched=m.sum(1),
                  any_match=m.any(1), both_depths=(m>0).all(1),
                  match_both_periods=((a>0)&(b>0)).any(1),
                  any_difference=(full!=0).any(1), early_absolute=np.abs(early).mean(1),
                  late_absolute=np.abs(late).mean(1), collision=collision)
    for name,x,y in [('repeat',early,late), ('transfer',early,late[:,::-1]),
                     ('depth',full,full[:,::-1])]:
        values.update({name+'_'+k:v for k,v in direction(x,y).items()})
    return values


def doorway(z, channel):
    n = len(z['ids'])
    i, t, visit = z['i'], z['tick'], z['visit']
    collision = z['marks'][z['home']]==z['marks'][z['guest']]
    assert np.isin(z['condition'],[0,1]).all() and np.isin(z['cue'],[0,2,3,5]).all()
    assert ((t>=800*DAY)&(t<968*DAY)).all()
    p, alt, action = z['p'], z['swapped'], z['action']
    np.testing.assert_array_equal(sample(p,z['u']),action)
    np.testing.assert_array_equal(action!=2,z['next_inside'])
    for dist in (p,alt):
        np.testing.assert_allclose(dist.sum(1),1,atol=1e-7)
        assert not dist[:,4].any()
    np.testing.assert_array_equal(p[collision[i]],alt[collision[i]])
    if channel=='pooled':
        np.testing.assert_array_equal(p,alt)
    valid = ~z['switched'].astype(bool)
    personal = histories(z,valid,collision)
    swapped = sample(alt,z['u'])
    table = (z['table_side'][i]>0).astype(int)
    stored = valid & z['stowed'].astype(bool)
    # The very first eligible opportunity is fixed before inspecting prior counts.
    eligible = stored & (visit>0)
    take = np.flatnonzero(eligible)
    ordered = take[np.lexsort((t[take],visit[take],i[take]))]
    first = np.zeros(len(i),bool)
    start = (np.diff(i[ordered].astype(int),prepend=-1)!=0) | (np.diff(visit[ordered].astype(int),prepend=-1)!=0)
    first[ordered[start]] = True
    known = (z['raw_counts'].sum(2)>0).all(1)
    outcomes = {}
    for label, mask in [('all',stored), ('first',first), ('all_known',stored&known),
                        ('first_known',first&known), ('first_distinct',first&known&~collision[i])]:
        subset = channel+'_'+label
        def count(value):
            return np.bincount(i[mask],weights=value[mask],minlength=n)
        den = np.bincount(i[mask],minlength=n)
        changed = count(action!=swapped)
        row = dict(n=den, changed=changed, known=count(known), same_mark=count(collision[i]),
                   carried=count(visit==0))
        for key, code in [('stay',2),('idle',5),('table',table),('aisle',1-table)]:
            idx = np.arange(len(i))
            actual, other = action==code, swapped==code
            before, after = p[idx,code], alt[idx,code]
            if key=='stay':
                actual,other = ~actual, ~other
                before,after = 1-before,1-after
            row[key+'_changed'] = count(actual!=other)
            row[key+'_actual'] = count(actual)
            row[key+'_swapped'] = count(other)
            row[key+'_diff'] = count(before-after)
            row[key+'_abs'] = count(abs(before-after))
            row[key+'_only_actual'] = count(actual & ~other)
            row[key+'_only_swapped'] = count(other & ~actual)
        outcomes[subset,'coverage','history'] = dict(n=np.ones(n,int),opportunities=den,
              any=den>0,zero=den==0,changed=changed>0,stay_changed=row['stay_changed']>0)
        outcomes[subset,'swap','question'] = row
        personal[label+'_n'] = den
        personal[label+'_covered'] = den>0
        personal[label+'_changed'] = changed>0
    return personal,outcomes


def compare(texture, pooled):
    for key in ('ids','group','home','guest','table_side','marks'):
        np.testing.assert_array_equal(texture[key],pooled[key])
    x,events = doorway(texture,'texture')
    y,other = doorway(pooled,'pooled')
    events.update(other)
    measures = {}
    for k in x:
        measures['texture_'+k] = x[k]
        measures['pooled_'+k] = y[k]
        measures['diff_'+k] = x[k].astype(float)-y[k]
    ids = texture['ids']
    keys,_,block = quartet(ids,texture['home'],events)
    return (ids,texture['group'],measures),keys,block


def main(stage):
    reports, blocks, arms = {}, {}, {}
    for seed,arm in batches(stage):
        data = [readnp(OUT/'extended'/'events'/channel/token(seed,arm))
                for channel in ('texture','pooled')]
        reports[seed,arm],keys,block = compare(*data)
        blocks.setdefault(seed,np.zeros_like(block))[:] += block
        arms.setdefault(seed,[]).append(arm)
    assert all(sorted(a)==sorted(ARMS) for a in arms.values())
    output(reports,stage,OUT,'f-extended',CFG)
    grouping = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    csvout(OUT/f'f-extended-doors-{stage}.csv',
           (row for group,seeds in grouping.items() for row in summary(group,
            [blocks[s] for s in seeds],keys,CFG['resamples'],CFG['bootstrap_seed'])))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['initial','all'])
    main(parser.parse_args().stage)
