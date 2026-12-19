"""Collect opportunity counts before pairing by birth identity. No model updates."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import (COHORTS, EXAMPLE, NEW, COURSE, ARMS, OUT, w, np, START,
                   DAY, BLOCK, ANSWERS, CFG)
from bench import key, stories
from learner import CUTOFF, LIMIT, K

MAIN = w.CFG['main']
OTHER = [s for s in COHORTS if s not in MAIN+[EXAMPLE,NEW]]
GROUPS = dict(main=MAIN,retest=OTHER,new=[NEW],all=MAIN+OTHER+[NEW])
A = {name:k for k,name in enumerate(ANSWERS)}
PAIRS = [('fade','online'),('uniform','today'),('fade','uniform'),('shrink','fade'),
         ('cap','fade'),('open','fade'),('full','open'),('full','last'),('counts','full'),
         ('capopen','open'),('fade','same'),('fade','lag'),('factor','fade'),
         ('full','fade'),('factor','same'),('uniform','online'),('full','capopen')]
TABLES = OUT/'tables'
PAIRS.extend([('capopen','cap'),('fade','blind'),('open','recent'),('recent','last96')])
METHODS = list(ANSWERS)
BOUNDS = [0,1,3,7,14,28,84]


def score(s,a,flip=False):
    token = w.key(s,a)
    with np.load(COURSE/f'run-{token}') as z:
        assert list(z['answers']) == METHODS
        ids = z['ids']
        pages, flags, pred = z['pages'], z['flags'], z['pred']
        offsets, refs = z['offsets'], z['refs']
        sizes, nights = z['size'], z['nights']
        grids, seen = z['grid'], z['seen']
        replay, onset, sleeps = z['draws'],z['onset'], z['sleeps']
    n = len(ids)
    counts = {}
    facts = {}

    def add(name, good, mask=None):
        """Counts per path by method. Time-series input uses individual offsets."""
        if good.ndim == 2:
            assert len(good)==len(pages)
            if mask is None:
                mask = np.ones(len(good),bool)
            den = np.add.reduceat(mask,offsets[:-1])
            hit = np.add.reduceat(good & mask[:,None],offsets[:-1],axis=0)
        else:
            good = good.reshape(n,-1,len(A))
            keep = np.ones(good.shape[:2],bool) if mask is None else np.broadcast_to(
                mask.reshape(-1,good.shape[1]), good.shape[:2])
            den = keep.sum(1)
            hit = (good & keep[:,:,None]).sum(1)
        counts[name] = np.column_stack([den,hit])

    x,y = pages['old'],pages['new']
    era = (pages['end'].astype('i8')-START)//BLOCK
    morning = (pages['end']%DAY)<72
    pinned = (flags==1)&morning
    changed = x!=y
    correct = pred==y[:,None]
    late = (era==2)&pinned
    for b in range(3):
        add('morning'+str(b+1),correct,pinned&(era==b))
    add('morning_stage',pred%6==y[:,None]%6,late)
    add('morning_water',pred//6==y[:,None]//6,late)
    add('morning_changed',correct,late&changed)
    add('morning_unchanged',correct,late&~changed)
    add('morning_0800',correct,late&(pages['end']%DAY==0))
    add('morning_intervened',correct,(era==2)&morning&(flags==2))
    add('morning_all',correct,(era==2)&morning&(flags>0))
    add('evening',correct,(era==2)&~morning&(flags>0))
    add('hand',correct,(era==2)&(flags==0))

    # Recover a unique dated page with the SAME old state and event as the cue.
    start = np.repeat(offsets[:-1],np.diff(offsets))
    ref = refs+start
    found = refs>=0
    age = pages['night'].astype('i4')-pages['night'][np.maximum(ref,0)].astype('i4')
    distance = np.arange(len(pages))-ref
    warm = found & (age<=CUTOFF)
    short = found & (distance<=LIMIT)
    assert (age[found]>=0).all() and (distance[found]>=1).all()
    for label,mask in [('first',~found),('live',warm),('dormant',found&~warm)]:
        add('morning_'+label,correct,late&mask)
    for label,mask in [('all',np.ones_like(late)),('late',era==2),('morning',late),
                       ('hand',(era==2)&(flags==0))]:
        keymask = mask&found
        v = np.column_stack([mask,keymask,warm&mask,short&mask,warm&short&mask])
        facts['fact_'+label] = np.add.reduceat(v,offsets[:-1],axis=0)
    for lo,hi in zip([-1]+BOUNDS[:-1],BOUNDS):
        mask = found & (age>lo) & (age<=hi) & (era==2)
        v = np.column_stack([mask,mask,warm&mask,short&mask,warm&short&mask])
        facts[f'age_{lo+1}_{hi}'] = np.add.reduceat(v,offsets[:-1],axis=0)

    # End-of-life frozen queries. Keep true changes separate from persistence.
    truth = key()
    expected = truth[None,:,:,None]
    altered = truth != np.arange(12)[:,None]
    for b in range(3):
        grid = grids[:,b]
        c = seen[:,b]
        fresh = (c==0)&(c.sum(1)[:,None,:]>0)&(c.sum(2)[:,:,None]>0)
        ok = grid==expected
        add('grid'+str(b+1),ok)
        add('new'+str(b+1),ok,fresh)
    add('seen',ok,c>0)
    add('new_changed',ok,fresh&altered)
    add('new_unchanged',ok,fresh&~altered)
    add('new_soil',ok,fresh&(np.arange(7)[None,:]<5))
    add('new_clock',ok,fresh&(np.arange(7)[None,:]>=5))
    for e in range(7):
        add(f'new_event{e}',ok,fresh&(np.arange(7)[None,:]==e))
    add('new_stage',grid%6==expected%6,fresh)
    add('new_water',grid//6==expected//6,fresh)

    # No outcome feedback during simulation; feed each branch its own predictions.
    trials = stories()
    old, op, steps, yes, no, necessary = trials.T
    rows = np.arange(n)[:,None,None]
    col = np.arange(len(A))[None,None,:]
    start = grid[:,old,op,:]
    control = np.broadcast_to(old[None,:,None],start.shape).copy()
    for k in range(3):
        continuation = (steps>k)[None,:,None]
        start = np.where(continuation,grid[rows,start,5,col],start)
        control = np.where(continuation,grid[rows,control,5,col],control)
    pair = (start==yes[None,:,None])&(control==no[None,:,None])
    have = (start%6==4)&(control%6!=4)
    add('pair',pair)
    add('pair_change',pair,yes!=no)
    add('pair_same',pair,yes==no)
    for h in (1,2,3):
        add('pair'+str(h),pair,steps==h)
    add('necessary_hit',have,necessary==1)
    add('false_alarm',have,necessary==0)
    add('true_negative',~have,necessary==0)

    if flip:
        with np.load(OUT/'probe'/f'flip-{token}') as q:
            np.testing.assert_array_equal(q['ids'],ids)
            np.testing.assert_array_equal(q['grid'][:,0],grid)
            np.testing.assert_array_equal(q['truth'],truth)
            assert list(q['answers'])==METHODS
            target = q['swapped']
            new_rule = truth!=target
            assert new_rule.sum()==12
            for r,g in enumerate(q['grid'].transpose(1,0,2,3,4)):
                got = g==target[None,:,:,None]
                add(f'flip{r}',got,new_rule)
                add(f'stable{r}',got,~new_rule)
            practice = q['pred']==q['lessons'][:,:,:,2,None]
            add('adaptation',practice)
            for r in range(4):
                add(f'practice{r+1}',practice[:,r],None)

    # Replay log, sizes of the dated file, hot set and physically bounded copy.
    sleepy_row = np.repeat(np.arange(n),np.diff(sleeps))
    number = np.arange(len(replay))-sleeps[sleepy_row]
    ix = np.maximum(replay+offsets[sleepy_row,None,None],0)
    ages = number[:,None,None]-pages['night'][ix]
    assert (ages[replay>=0]>=0).all()
    facts['volume'] = np.column_stack([sizes,nights[:,-1],
        np.add.reduceat(pages['night']+CUTOFF>=np.repeat(nights[:,-1],np.diff(offsets)),
                        offsets[:-1]),np.minimum(sizes[:,-1],LIMIT)])
    for k,label in enumerate(['today','uniform','fade','cap']):
        ages_k = ages[:,k]
        valid = replay[:,k]>=0
        summary = np.column_stack([valid.sum(1),(valid*ages_k).sum(1),
                                   (valid&(ages_k>0)).sum(1),(valid&(ages_k>14)).sum(1)])
        facts['sleep_'+label] = np.add.reduceat(summary,sleeps[:-1],axis=0)
    return ids,counts,facts


def consolidate(flip):
    header = None
    all_data = []
    for s in GROUPS['all']:
        for arm in ARMS:
            ids,counts,facts = score(s,arm,flip)
            if header is None:
                header = list(counts), list(facts)
            assert (list(counts),list(facts)) == header
            all_data.append((np.full(len(ids),s),ids,np.full(len(ids),ARMS.index(arm)),
                             np.stack(list(counts.values()),1),
                             np.concatenate(list(facts.values()),1)))
    seeds, ids, arms, count, stats = [np.concatenate(v) for v in zip(*all_data)]
    labels = []
    for label in header[1]:
        if label=='volume':
            fields = ['day310','day338','day366','onsets','warm','short']
        elif label.startswith('sleep_'):
            fields = ['draws','sum_age','prior','old']
        else:
            fields = ['opportunities','matched','warm','short','both']
        labels.extend([label+'.'+f for f in fields])
    assert stats.shape[1]==len(labels)
    assert len(ids)==5088 and np.unique(np.column_stack((seeds,ids,arms)),axis=0).shape[0]==5088
    TABLES.mkdir(exist_ok=True)
    np.savez_compressed(TABLES/'individual.npz',seeds=seeds,ids=ids,arms=arms,
                        count=count,stats=stats,labels=labels,questions=header[0],methods=METHODS)
    return seeds,ids,arms,count,stats,labels,header[0]


if __name__=='__main__':
    consolidate('--flip' in sys.argv)
