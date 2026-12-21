"""Locked secondary diagnostic. Identity residual learned on the first batches only."""
import argparse
from long_analysis import (np,window,natural,START,DAY,ARMS,OUT,GROUPS,token,CFG,csvout)
from e_life import EA,readnp,check_snapshot,snapshot
import cues
FACTOR = .25
LOCK = OUT/'E-shrink-code.sha256'


def predictions(data,split):
    tick,mark,scene,y,cond = (data[k] for k in ('tick','mark','scene','y','condition'))
    a,b = [data['marks'][data[k]] for k in ('home','guest')]
    valid = (mark>=0)&(y>=0)
    expected = np.where(cond==0,a[:,None],b[:,None])
    np.testing.assert_array_equal(mark[valid],expected[valid])
    train = natural.first_equal(valid & (tick<split),cond)
    full = natural.first_equal(valid & (tick>=split),cond) & train.any(1)[:,None]
    strata = np.zeros_like(full)
    # Use a separate equally sized set within each depth, without altering training.
    for depth in (0,1):
        strata |= natural.first_equal(valid & (tick>=split) & (scene==depth),cond)
    strata &= train.any(1)[:,None]
    choose = full | strata
    log,state = cues.run(tick,mark,scene,y,learn=train)
    common,_ = cues.run(tick,np.where(mark>=0,0,-1),scene,y,learn=train)
    i,t = np.where(choose)
    alternate = np.where(cond==0,b[:,None],a[:,None])
    other = cues.predict(state,np.where(choose,alternate,-1),scene)[i,t].astype(float)
    personal = log['prob'][i,t].astype(float)
    pooled = common['prob'][i,t].astype(float)
    net = cues.MODELS.index('net')
    count = cues.MODELS.index('count')
    blend = cues.MODELS.index('blend')
    p,q = personal[:,net],other[:,net]
    mean = (p+q)/2
    residual = (p-q)/2
    forecast = mean+FACTOR*residual
    same = a[i]==b[i]
    np.testing.assert_array_equal(residual[same],0)
    np.testing.assert_array_equal(forecast[same],p[same])
    label = y[i,t]
    losses = {k:(x-label)**2 for k,x in dict(
        average=mean,shrink=forecast,actual=p,swapped=q,merged=pooled[:,net],
        pooled_count=pooled[:,count],scene=personal[:,cues.MODELS.index('scene')],
        blind=personal[:,cues.MODELS.index('blind')],blend=personal[:,blend],
        count=personal[:,count]).items()}
    for key in ('average','merged','pooled_count','scene','actual','swapped','blend'):
        losses[key+'_gain'] = losses[key]-losses['shrink']
    losses['swap_advantage'] = losses['swapped']-losses['actual']
    losses['uncalibrated_gain'] = losses['average']-losses['actual']
    losses['correlation_term'] = (label-mean)*residual
    losses['variance_term'] = residual**2
    np.testing.assert_allclose(losses['average_gain'],
        2*FACTOR*losses['correlation_term']-FACTOR**2*losses['variance_term'],atol=1e-13)
    return i,losses,dict(all=full[i,t],depth=strata[i,t],same=full[i,t]&same,
                          distinct=full[i,t]&~same)


def blocks(data):
    names,values = [],[]
    ids,group = data['ids'],data['group']
    order = np.argsort(ids)
    np.testing.assert_array_equal(group[order],np.repeat(ids[order][::4],4))
    for daily in (False,True):
        selection = window(data,336,daily)
        row,losses,subsets = predictions(selection,START+168*DAY)
        for subset,mask in subsets.items():
            totals = dict(n=np.bincount(row[mask],minlength=len(ids)))
            for key,x in losses.items():
                totals[key] = np.bincount(row[mask],weights=x[mask],minlength=len(ids))
            for weight in ('question','observer'):
                denom = 1 if weight=='question' else np.maximum(totals['n'],1)
                for key,numerator in totals.items():
                    names.append(('daily' if daily else 'full',subset,weight,key))
                    values.append(numerator/denom)
    grouped = np.column_stack(values)[order].reshape(-1,4,len(names)).sum(1)
    return names,grouped


def estimate(stage):
    batches = {}
    for seed in GROUPS[stage]:
        for arm in ARMS:
            data = readnp(OUT/'long'/'events'/token(seed,arm))
            keys,values = blocks(data)
            batches.setdefault(seed,np.zeros_like(values))[:] += values
    groups = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    rows = [row for sample,seeds in groups.items() for row in natural.summarize(
         sample,[batches[s] for s in seeds],keys,CFG['resamples'],CFG['bootstrap_seed'])]
    csvout(OUT/f'long-shrink-{stage}.csv',rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['plan','initial','all'])
    stage = parser.parse_args().stage
    check_snapshot(OUT/'E-shrink.sha256')
    if stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[EA/'e_shrink.py',EA/'SHRINK.md',EA/'long_analysis.py'])
    check_snapshot(LOCK)
    if stage!='plan':
        estimate(stage)
