"""Cumulative 003-E visitor study, frozen at each window midpoint."""
import argparse

from e_life import OUT, DAY, CFG, GROUPS, ARMS, token, csvout, np
import e_analysis as natural
import e_specific as specific

WINDOWS = (56,112,224,336)
START = CFG['start']*DAY
EVENTS = ('tick','mark','scene','y','condition')
ROSTER = ('ids','group','marks','home','guest')


def window(data, days, daily=False):
    """Select first per observer, partner and day before either balancing step."""
    tick, cond = data['tick'], data['condition']
    valid = (data['mark']>=0) & (tick>=START) & (tick<START+days*DAY)
    if daily:
        selected = np.zeros_like(valid)
        for partner in (0,1):
            i,j = np.nonzero(valid & (cond==partner))
            date = tick[i,j]//DAY
            first = (np.diff(i,prepend=-1)!=0) | (np.diff(date,prepend=-1)!=0)
            selected[i[first],j[first]] = True
        valid = selected
    size = valid.sum(1)
    i,j = np.nonzero(valid)
    col = np.arange(len(i))-np.repeat(size.cumsum()-size,size)
    out = {k:data[k] for k in ROSTER}
    for key in EVENTS:
        x = np.full((len(size),size.max()),-1,data[key].dtype)
        x[i,col] = data[key][i,j]
        out[key] = x
    return out


def verify_start(data, previous):
    """Ignore only padding; event count and ordering must match for every observer."""
    first = window(data,WINDOWS[0])
    for key in ROSTER:
        np.testing.assert_array_equal(first[key], previous[key])
    old = previous['mark'] >= 0
    new = first['mark'] >= 0
    np.testing.assert_array_equal(new.sum(1), old.sum(1))
    for key in EVENTS:
        np.testing.assert_array_equal(first[key][new], previous[key][old])


def aggregate(data, split):
    ids, group = data['ids'], data['group']
    order = np.argsort(ids)
    np.testing.assert_array_equal(group[order],np.repeat(ids[order][::4],4))
    counts, scores = natural.score(data,split)
    collision, sums, _, flags = specific.score(data,split,'equal')
    np.testing.assert_array_equal(sums['n'],scores['equal'][:,0])
    for j, key in enumerate(natural.METRICS,1):
        if key in ('last_any','last','scene','exact','recalled','exact_recalled','positive'):
            sums[key] = scores['equal'][:,j]
        elif key in specific.MODELS:
            np.testing.assert_array_equal(sums[key+'_actual'], scores['equal'][:,j])
    # The six-segment aggregate exclusion count has no window-specific timestamp.
    counts.pop('excluded')
    counts['n'] = np.ones(len(ids),int)
    columns, values = [], []
    for subset, mask in [('all',np.ones(len(ids),bool)), ('same_mark',collision),
                         ('distinct',~collision), ('minimum_5_plus',counts['minimum_5_plus'])]:
        for weight, stats in [('history',counts), ('question',sums), ('observer',sums),
                              ('direction',flags)]:
            for key, x in stats.items():
                if weight=='observer':
                    x = x/np.maximum(1,sums['n'])
                columns.append(('coverage' if weight=='history' else 'equal',subset,weight,key))
                values.append(np.where(mask,x,0))
    return columns, np.column_stack(values)[order].reshape(-1,4,len(values)).sum(1)


def collect(seed, arm):
    name = token(seed,arm)
    with np.load(OUT/'long'/'events'/name) as z:
        data = {k:z[k] for k in (*ROSTER,*EVENTS)}
    with np.load(OUT/'events'/'guest'/name) as old:
        verify_start(data,old)
    assert np.all((data['mark']<0) | ((data['tick']>=START) &
                  (data['tick']<START+WINDOWS[-1]*DAY)))
    for partner in ('home','guest'):
        p = data[partner]
        np.testing.assert_array_equal(p[p],np.arange(len(p)))
        np.testing.assert_array_equal(data['group'][p],data['group'])
    assert (data['home']!=data['guest']).all()
    ids = data['ids']
    roster = np.column_stack([ids,data['group'],data['marks'],ids[data['home']],
                              ids[data['guest']]])[ids.argsort()]
    blocks = {}
    for days in WINDOWS:
        for sample in ('all','daily'):
            part = window(data,days,daily=sample=='daily')
            columns, blocks[days,sample] = aggregate(part, START+(days//2)*DAY)
    return roster, columns, blocks


def main(stage):
    batches = {}
    for seed in GROUPS[stage]:
        roster = None
        batches[seed] = {}
        for arm in ARMS:
            current, columns, blocks = collect(seed,arm)
            if roster is not None:
                np.testing.assert_array_equal(current,roster)
            roster = current
            for key, block in blocks.items():
                batches[seed].setdefault(key,np.zeros_like(block))[:] += block
    groups = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    rows = []
    for group,seeds in groups.items():
        for days,sample in blocks:
            matrices = [batches[s][days,sample] for s in seeds]
            for row in natural.summarize(group,matrices,columns,CFG['resamples'],CFG['bootstrap_seed']):
                half = (row['upper']-row['lower'])/2 if row['valid_draws'] else ''
                rows.append(dict(days=days,sample=sample,**row,half_width=half))
    csvout(OUT/f'long-coverage-{stage}.csv', (r for r in rows if r['mode']=='coverage'))
    csvout(OUT/f'long-summary-{stage}.csv', (r for r in rows if r['mode']=='equal'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['initial','all'])
    main(parser.parse_args().stage)
