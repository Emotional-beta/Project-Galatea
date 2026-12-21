"""003-G natural table observations. Run python -B g_natural.py initial|all."""
import argparse

from g_life import OUT, F, CFG, DAY, batches, np, readnp, token, GROUPS, ARMS, csvout
import cues
from e_analysis import summarize

FIELDS = ('ids','begin','mate','near','seen','remaining','stowed','act','free',
          'intent','won','shape','cue')
BLEND = cues.MODELS.index('blend')


def immediate(events, prior):
    """Re-ask after each answer, with no outcome for the inserted query."""
    args = [np.repeat(events[k],2,axis=1) for k in ('tick','mark','scene','y')]
    args[-1][:,1::2] = -1
    log, state = cues.run(*args, initial=prior)
    np.testing.assert_array_equal(log['prob'][:,::2], events['prob'])
    np.testing.assert_array_equal(log['learned'], (events['y']>=0).sum(1))
    return log['prob'][:,1::2], state


def first(mask):
    return mask & (mask.cumsum(1)==1)


def measure(raw, events, after, threshold):
    ids, mate, seen = raw['ids'],raw['mate'],raw['seen']
    np.testing.assert_array_equal(ids,events['ids'])
    np.testing.assert_array_equal(events['models'],cues.MODELS)
    near = raw['near'][mate]
    open_disc = raw['remaining']==0
    assert not (open_disc & raw['stowed']).any()
    ask = seen & near & open_disc
    r,t = np.nonzero(ask)
    i,j = np.nonzero(events['mark']>=0)
    np.testing.assert_array_equal(r,i)
    np.testing.assert_array_equal(events['tick'][i,j], t+raw['begin'])
    np.testing.assert_array_equal(events['mark'][i,j], raw['shape'][r,t])
    np.testing.assert_array_equal(events['scene'][i,j], raw['cue'][r,t]//3)
    partner = mate[r]
    y = events['y']
    np.testing.assert_array_equal(y>=0,events['mark']>=0)
    np.testing.assert_array_equal(y[i,j],raw['intent'][partner,t]==4)
    def packed(values):
        x = np.zeros(y.shape,bool)
        x[i,j] = values
        return x
    valid = y>=0
    hit, miss = y==1,y==0
    asleep = packed(raw['act'][partner,t]==13)
    can = packed(raw['free'][partner,t])
    self_free = packed(raw['free'][r,t])
    won = packed(raw['won'][partner,t])
    lost = hit & ~won
    assert not (hit & ~can).any()
    assert not (asleep & can).any()
    assert not (won & ~hit).any()
    assert raw['won'][r,t][lost[i,j]].all()
    outcomes = dict(hit=hit, miss=miss, won=won, lost_contest=lost,
                    miss_asleep=miss & asleep, miss_busy=miss & ~can & ~asleep,
                    miss_both_free=miss & can & self_free, miss_only_other_free=miss & can & ~self_free)
    np.testing.assert_array_equal(sum(x.astype(int) for k,x in outcomes.items()
                                      if k.startswith('miss_')), miss)
    outcomes['miss_other_free'] = miss & can
    p = events['prob'].astype(float)
    high = valid & (p[...,BLEND] > threshold)
    high_miss = high & miss
    records = {}
    # Mutually exclusive states of the observer's opportunity clock.
    clock = dict(unseen=~seen, visible_far=seen & ~near,
                 visible_stowed=seen & near & raw['stowed'],
                 visible_occupied=seen & near & ~open_disc & ~raw['stowed'], asked=ask)
    clock_counts = {k:v.sum(1) for k,v in clock.items()}
    np.testing.assert_array_equal(sum(clock_counts.values()),np.full(len(ids),seen.shape[1]))
    records['clock','tick'] = dict(n=np.full(len(ids),seen.shape[1]), **clock_counts,
                                  unseen_at_open_table=(~seen & near & open_disc).sum(1))
    records['coverage','history'] = dict(n=np.ones(len(ids),int), zero=~valid.any(1),
        any=valid.any(1), high=high.any(1), high_miss=high_miss.any(1),
        high_hit=(high & hit).any(1), miss_on_first_high=(first(high) & miss).any(1),
        missed=miss.any(1), lost_contest=lost.any(1))
    for name, mask in [('all',valid), ('high',high), ('first_high',first(high))]:
        row = dict(n=mask.sum(1), high=(mask & high).sum(1))
        for key, value in outcomes.items():
            row[key] = (mask & value).sum(1)
        for k, model in enumerate(cues.MODELS):
            row['brier_'+model] = np.where(mask,(p[...,k]-y)**2,0).sum(1)
        row['before_blend'] = np.where(mask,p[...,BLEND],0).sum(1)
        records[name,'question'] = row
    for name, mask in [('miss',miss), ('high_miss',high_miss),
                       ('first_high_miss',first(high_miss)), ('hit',hit), ('high_hit',high & hit),
                       ('high_miss_both_free',high & outcomes['miss_both_free'])]:
        row = dict(n=mask.sum(1))
        for k, model in enumerate(cues.MODELS):
            prior = np.where(mask,p[...,k],0)
            post = np.where(mask,after[...,k],0).astype(float)
            row['delta_'+model] = (post-prior).sum(1)
            if model=='blend':
                row.update(before_blend=prior.sum(1),after_blend=post.sum(1),
                           decreased=(post<prior).sum(1),unchanged=(mask & (post==prior)).sum(1),
                           increased=(post>prior).sum(1))
        records[name,'question'] = row
    return records


def group_rows(ids,mate,records):
    order = np.argsort(ids)
    assert len(ids)%4==0 and len(np.unique(ids))==len(ids)
    np.testing.assert_array_equal(mate[order],order.reshape(-1,2)[:,::-1].ravel())
    labels, vectors = [], []
    for (subset,weight), row in records.items():
        for key, x in row.items():
            labels.append(('main',subset,weight,key))
            vectors.append(x)
    sums = np.column_stack(vectors)[order].reshape(-1,4,len(labels)).sum(1)
    return labels,sums


def collect(seed,arm):
    name = token(seed,arm)
    with np.load(OUT/'raw'/'main'/name) as z:
        raw = {k:z[k] for k in FIELDS}
    events = readnp(OUT/'events'/'main'/name)
    prior = readnp(F/'gesture'/name)
    np.testing.assert_array_equal(prior['ids'],raw['ids'])
    assert prior['tick']==raw['begin']==CFG['start']*DAY
    assert raw['seen'].shape[1]==CFG['days']*DAY
    after, state = immediate(events,prior)
    final = readnp(OUT/'gesture'/name)
    np.testing.assert_array_equal(final['ids'],raw['ids'])
    for key, value in state.items():
        np.testing.assert_array_equal(value,final[key])
    records = measure(raw,events,after,CFG['min_p'])
    ids = raw['ids']
    labels,block = group_rows(ids,raw['mate'],records)
    rows = []
    for i in np.argsort(ids):
        row = dict(seed=seed,arm=arm,identity=ids[i],partner=ids[raw['mate'][i]])
        for (subset,_),record in records.items():
            for k,v in record.items():
                if k.startswith(('delta_','brier_')) and not k.endswith('_blend'):
                    continue
                row[subset+'_'+k] = v[i]
        rows.append(row)
    return labels,block,np.sort(ids),rows


def main(stage):
    data, ids, arms, people = {}, {}, {}, []
    for seed,arm in batches(stage):
        columns, block, current, rows = collect(seed,arm)
        np.testing.assert_array_equal(ids.setdefault(seed,current),current)
        arms.setdefault(seed,[]).append(arm)
        data.setdefault(seed,np.zeros_like(block))[:] += block
        people.extend(rows)
    assert all(sorted(values)==sorted(ARMS) for values in arms.values())
    groups = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    csvout(OUT/f'g-natural-observers-{stage}.csv',people)
    csvout(OUT/f'g-natural-{stage}.csv',(row for group,seeds in groups.items()
        for row in summarize(group,[data[s] for s in seeds],columns,CFG['resamples'],CFG['bootstrap_seed'])))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['initial','all'])
    main(parser.parse_args().stage)

