"""Change old sensory inputs before action, stop at the first different choice."""
from collections import defaultdict
import csv
import argparse
from f_attribution import ROOT, OUT, LONG, np, snapshot, check_snapshot, token, readnp
from f_life import CFG, GROUPS, ARMS, batches, csvout
from f_analysis import quartet, summary
from workshop import mix, sample

LOCK = OUT/'F-history.sha256'
LEGAL = np.array([[True, True, True, True, False]])


def replay(z, times, old_a, old_b, today, expected):
    """Past action and states are reusable only up to the first differing action."""
    step = np.zeros((2, 6), dtype='i4')
    start = min(old_a, old_b)
    relevant = times[(times>=start) & (times<=today)]
    assert old_a != old_b and {old_a,old_b}.issubset(relevant)
    assert relevant[-1]==today and (np.diff(z['tick'][relevant])>0).all()
    assert z['condition'][old_a]==0 and z['condition'][old_b]==1
    assert np.all(z['cue'][relevant] == z['cue'][today])
    assert np.all(z['i'][relevant] == z['i'][today])
    assert not z['switched'][[old_a,old_b,today]].any()
    count = 0
    for k in relevant:
        here = int(z['condition'][k])
        edit = k in (old_a, old_b)
        seen = 1-here if edit else here
        count += int(edit)
        base, u = z['base'][k:k+1], z['u'][k:k+1]
        previous = z['raw_counts'][k]
        baseline = mix(base, LEGAL, previous[here:here+1])
        np.testing.assert_allclose(baseline[0], z['p'][k], atol=1e-12, rtol=0)
        assert sample(baseline, u)[0] == z['action'][k]
        counts = previous + step
        assert np.all(counts >= 0)
        after = mix(base, LEGAL, counts[seen:seen+1])
        if k == today:
            assert count == 2
            np.testing.assert_allclose(after[0], expected, atol=1e-12, rtol=0)
        new = sample(after, u)[0]
        if new != z['action'][k] or k == today:
            return dict(stop_tick=int(z['tick'][k]), edits=count, earlier=int(k!=today),
                        stop_original=int(z['action'][k]), stop_alternative=int(new),
                        old_stay=1.-baseline[0,2], new_stay=1.-after[0,2],
                        stop_at_edit=int(edit))
        if edit:
            step[here,new] -= 1
            step[seen,new] += 1
    raise AssertionError('Missing target event')


def score(seed, arm, z, records):
    from f_attribution import exchange
    index = {}
    contexts = defaultdict(list)
    for k,(i,t,cue) in enumerate(zip(z['i'],z['tick'],z['cue'])):
        assert (i,t) not in index
        index[i,t] = k
        contexts[i,cue].append(k)
    contexts = {key:np.array(v,dtype=int) for key,v in contexts.items()}
    n = len(z['ids'])
    results, examples = {}, []
    for label in ('last','penultimate','yesterday'):
        rows = [r for r in records if r['subset']==label]
        at = np.array([int(r['event']) for r in rows],dtype=int)
        who = z['i'][at]
        triples = np.array([[index[i,int(r[k])] for k in ('tick','home_tick','guest_tick')]
                            for i,r in zip(who,rows)],dtype=int).reshape(-1,3)
        np.testing.assert_array_equal(at, triples[:,0])
        _, counterfactual, original, swapped = exchange(z, triples)
        end = []
        for pos,(r,i,(j,a,b)) in enumerate(zip(rows,who,triples)):
            assert z['ids'][i] == int(r['identity'])
            assert z['marks'][z['home'][i]] != z['marks'][z['guest'][i]]
            assert original[pos]==int(r['actual']) and swapped[pos]==int(r['exchanged'])
            outcome = replay(z,contexts[i,z['cue'][j]],a,b,j,counterfactual[pos])
            if not outcome['earlier']:
                assert outcome['stop_alternative']==swapped[pos]
            end.append(outcome)
            examples.append(dict(seed=seed, arm=arm, identity=int(z['ids'][i]), subset=label,
                              event=j, tick=int(z['tick'][j]), home_tick=int(z['tick'][a]),
                              guest_tick=int(z['tick'][b]), **outcome))
        early = np.array([r['earlier'] for r in end], bool)
        at_edit = np.array([r['stop_at_edit'] for r in end], bool)
        prob = abs(z['p'][at,2] - counterfactual[:,2])>1e-12
        chosen = (original==2)!=(swapped==2)
        def total(x):
            return np.bincount(who,weights=x,minlength=n)
        den = total(None)
        both = total(~early & prob & chosen)
        results[label,'coverage','history'] = dict(n=np.ones(n,int),opportunities=den,
            any=den>0, prefix=total(~early)>0, both=both>0)
        results[label,'sensory','question'] = dict(n=den, early=total(early),
            early_at_edit=total(early&at_edit), earlier_elsewhere=total(early&~at_edit),
            prefix=total(~early), probability=total(~early&prob), chosen=total(~early&chosen),
            both=both, interval_only=total(~early&chosen&~prob),
            any_change=total(~early&(original!=swapped)), lost_match=total(early&chosen&prob))
    keys, _, block = quartet(z['ids'], z['home'], results)
    return keys, block, examples


def main(stage):
    if stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[ROOT/k for k in ('HISTORY.md','f_history.py','f_attribution.py',
                        'workshop.py','f_analysis.py','config.json')])
    check_snapshot(LOCK)
    if stage=='plan':
        return
    data = defaultdict(list)
    with (OUT/f'f-attribution-events-{stage}.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            data[int(row['seed']),row['arm']].append(row)
    blocks, arms, all_rows, keys = {},defaultdict(list),[],None
    for seed, arm in batches(stage):
        z = readnp(LONG/'events'/'texture'/token(seed,arm))
        labels, part, details = score(seed,arm,z,data[seed,arm])
        if keys is None:
            keys = labels
        assert keys == labels
        blocks.setdefault(seed,np.zeros_like(part))[:] += part
        arms[seed].append(arm)
        all_rows.extend(details)
    assert all(sorted(a)==sorted(ARMS) for a in arms.values())
    assert len(all_rows)==sum(map(len,data.values()))
    groups = GROUPS if stage=='all' else {stage:GROUPS[stage]}
    csvout(OUT/f'f-history-events-{stage}.csv',all_rows)
    csvout(OUT/f'f-history-summary-{stage}.csv',
           (row for g,seeds in groups.items() for row in summary(g,[blocks[s] for s in seeds],
                                       keys,CFG['resamples'],CFG['bootstrap_seed'])))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['plan','initial','all'])
    main(parser.parse_args().stage)
