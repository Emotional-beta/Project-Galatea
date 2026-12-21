"""003-F doorway survival diagnostic. Run python -B f_first.py initial|all."""
import argparse

from f_life import E, OUT, CFG, GROUPS, ARMS, DAY, np, csvout, batches, token
from f_analysis import EPS, quartet, sample, summary
from workshop import mix

FIELDS = ('ids','mate','enter','slot','free','seen','near','cue','shape','intent','stowed')


def first(rows, ticks, keys, valid):
    """One earliest eligible question per observer and visit (or day)."""
    chosen = np.zeros(len(rows), bool)
    e = np.flatnonzero(valid)
    ordered = e[np.lexsort((ticks[e], keys[e], rows[e]))]
    change = (np.diff(rows[ordered],prepend=-1)!=0) | (np.diff(keys[ordered],prepend=-1)!=0)
    chosen[ordered[change]] = True
    return chosen


def reconstruct(z, forks, pages, merge=False):
    """Door counts before each decision and before the latest witnessed entry."""
    i,j = forks['i'], forks['j']
    counts = np.zeros((len(i),6),'i4')
    previous = np.zeros_like(counts)
    entry = np.full(len(i), -1)
    cue = z['cue'][i,j]
    mark = z['shape'][i,j]
    assert (mark>=0).all()
    # At door slot 1 all four movements and idling are legal, turning never is.
    legal = np.ones((len(i),5), bool)
    legal[:,4] = False
    for r in np.unique(i):
        questions = np.flatnonzero(i==r)
        enters = np.flatnonzero(z['enter'][r])
        index = np.searchsorted(enters, j[questions], side='left')
        entry[questions] = np.r_[-1, enters][index]
        prior = pages[r]
        relevant = ((prior['slot']==1) & (prior['mark']>=0) &
                    (prior['action']>=22) & (prior['action']<=27))
        active = (z['slot'][r]==1) & z['seen'][r] & (z['intent'][r]>=0)
        for c in np.unique(cue[questions]):
            event = active & (z['cue'][r]==c)
            remembered = relevant & (prior['other_slot']==c)
            q = questions[cue[questions]==c]
            for m in ([None] if merge else np.unique(mark[q])):
                use = q if merge else q[mark[q]==m]
                old = remembered if merge else remembered & (prior['mark']==m)
                mask = event if merge else event & (z['shape'][r]==m)
                times = np.flatnonzero(mask)
                history = np.zeros((len(times)+1,6),'i4')
                history[0] = np.bincount(prior['action'][old]-22, minlength=6)
                history[np.arange(len(times))+1,z['intent'][r,times]] = 1
                history = history.cumsum(0)
                counts[use] = history[np.searchsorted(times,j[use])]
                previous[use] = history[np.searchsorted(times,entry[use])]
    return mix(forks['base'],legal,counts), mix(forks['base'],legal,previous), entry


def measure(z, forks, pages):
    i,j = forks['i'],forks['j']
    n = len(z['ids'])
    np.testing.assert_array_equal(z['ids'],forks['ids'])
    inside = z['slot']>=0
    np.testing.assert_array_equal(~inside[:,:-1] & inside[:,1:], z['enter'][:,:-1])
    ask = (z['slot']==1) & z['free'] & z['seen'] & z['near'][z['mate']]
    np.testing.assert_array_equal(np.sort(np.ravel_multi_index((i,j),ask.shape)), np.flatnonzero(ask))
    actual, prior, entry = reconstruct(z,forks,pages)
    np.testing.assert_array_equal(actual, forks['p'])
    np.testing.assert_array_equal(sample(actual,forks['u']), z['intent'][i,j])
    pooled, pooled_prior, _ = reconstruct(z,forks,pages,merge=True)
    np.testing.assert_array_equal(actual, pooled)
    np.testing.assert_array_equal(prior, pooled_prior)
    stored = z['stowed'][i,j]
    eligible = stored & (entry>=0)
    base, u = forks['base'], forks['u']
    control = sample(base,u)
    output = {}
    for subset, keep, prob in (
        ('stowed',stored,actual), ('witnessed',eligible,actual),
        ('first_visit',first(i,j,entry,eligible),actual),
        ('first_day',first(i,j,j//DAY,eligible),actual),
        ('prior_visits',eligible,prior),
    ):
        def total(v):
            return np.bincount(i[keep],weights=v[keep],minlength=n)
        den = np.bincount(i[keep],minlength=n)
        output[subset,'coverage','history'] = dict(
            n=np.ones(n,int), opportunities=den, zero=den==0, any=den>0,
            initial_indoor=inside[:,0], boundary_stowed=np.bincount(i[stored & ~eligible],minlength=n),
            boundary_all=np.bincount(i[entry<0],minlength=n))
        action = sample(prob,u)
        stay, other = action!=2, control!=2
        delta = (1-prob[:,2])-(1-base[:,2])
        output[subset,'new','question'] = dict(
            n=den, stay_p=total(1-prob[:,2]), new_p=total(1-base[:,2]),
            stay_p_diff=total(delta), stay_p_abs=total(abs(delta)),
            stay_p_up=total(delta>EPS), stay_p_down=total(delta < -EPS),
            stay_actual_diff=total(stay.astype(int)-other), stay_changed=total(stay!=other),
            stay_only_familiar=total(stay & ~other), stay_only_control=total(other & ~stay),
            changed=total(action!=control))
    return output


def collect(seed, arm):
    name = token(seed,arm)
    with np.load(OUT/'raw'/'main'/name) as file:
        z = {k:file[k] for k in FIELDS}
    with np.load(E/'room'/name) as prior, np.load(OUT/'forks'/name) as file:
        np.testing.assert_array_equal(prior['ids'],z['ids'])
        assert prior['tick']==CFG['start']*DAY
        out = measure(z,dict(file),prior['pages'])
    keys, _, block = quartet(z['ids'],z['mate'],out)
    return keys,block,np.sort(z['ids'])


def main(stage):
    data, ids, arms = {}, {}, {}
    for seed, arm in batches(stage):
        keys, block, current = collect(seed, arm)
        np.testing.assert_array_equal(ids.setdefault(seed,current),current)
        arms.setdefault(seed,[]).append(arm)
        data.setdefault(seed,np.zeros_like(block))[:] += block
    assert all(sorted(v)==sorted(ARMS) for v in arms.values())
    groups = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    csvout(OUT/f'f-first-{stage}.csv', (row for group,seeds in groups.items()
           for row in summary(group,[data[s] for s in seeds],keys,CFG['resamples'],CFG['bootstrap_seed'])))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['initial','all'])
    main(parser.parse_args().stage)
