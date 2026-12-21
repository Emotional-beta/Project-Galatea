"""Equal-duration observation histories. All interventions are separate from Daily."""
import argparse
from numba import njit
from e_life import (EA, OUT, CFG, DAY, STEPS, batches, token, np, readnp, save,
                    snapshot, check_snapshot, cues, indices)
from room import BASE, D, choose_room
from cluster import output

LOCK = OUT/'E-assay.sha256'
N = CFG['assay_days']
assert N == 12
M = cues.MODELS.index('blend')
NET = cues.MODELS.index('net')


def appointments(free,asleep):
    """Take two distinct free 20 min intervals daily. No fabricated wake-up."""
    n = len(free)
    t = np.zeros((n,N*2),'i4')
    test = np.zeros(n,'i4')
    for i in range(n):
        for day in range(N):
            start = day*DAY
            a = free[i,start:start+DAY]
            avail = np.flatnonzero(a[:-1] & a[1:])
            assert len(avail)>=6
            t[i,2*day:2*day+2] = start + avail[[len(avail)//3,2*len(avail)//3]]
        slept = np.flatnonzero(asleep[i,t[i,-1]+2:])
        assert len(slept)>0
        start = max(N*DAY,t[i,-1]+3+slept[0])
        test[i] = start + np.flatnonzero(free[i,start:])[0]
    assert (np.diff(t)>1).all()
    assert free[np.arange(n)[:,None],t+1].all()
    return t,test


def order(seed,ids,home,guest,marks):
    rnd = np.array([np.random.default_rng([CFG['order_seed'],seed,int(i)]).integers(2,size=4)
                    for i in ids], 'i1')
    partners = np.stack([home,guest],1)[np.arange(len(ids))[:,None],rnd[:,:1]^np.arange(2)]
    textures = marks[partners]
    d = np.arange(24)//2
    first = ((np.arange(24)%2) ^ (d%2) ^ rnd[:,1:2]).astype('i1')
    swap = first ^ (d<10)
    role = np.stack([first,swap],1)
    y = np.where(d==11,0,np.where(d==10,1,(first==0)^np.isin(d,[2,7]))).astype('i1')
    scene = (rnd[:,2:3]^((d//2)%2)).astype('i1')
    site = 2 + rnd[:,3]
    for h in range(2):
        for k in range(2):
            match = role[:,h]==k
            assert (match.sum(1)==12).all()
            assert (np.sum(match*y,1)==(9 if k==h else 3)).all()
            assert (match[:,::2].sum(1)==6).all()
    assert np.array_equal(role[:,0,-4:],role[:,1,-4:])
    return partners,textures,role,y,scene,site


def histories(tick,textures,role,y,scene):
    n = len(tick)
    histories = []
    for h in range(2):
        mark = textures[np.arange(n)[:,None],role[:,h]]
        log,state = cues.run(tick,mark,scene,y)
        np.testing.assert_array_equal(log['learned'],np.full(n,N*2))
        histories.append((mark,state))
    return histories


def old_choice(z,test,site,u,mark):
    """This is the unmodified D motor kernel. Its argument is a position, not a texture."""
    n = len(test)
    r = np.arange(n)
    i,j = np.where((z['intent']>=0) & (np.arange(z['intent'].shape[1])<test[:,None]))
    habit = z['habit0'].copy()
    np.add.at(habit,(i,z['slot'][i,j],z['cue'][i,j],z['intent'][i,j]),1)
    slot = z['table_side']+1
    cue = np.where(mark>=0,slot+3*(site%2),6)
    here = BASE+slot.astype(int)
    legal = np.column_stack((D[here]!=here[:,None],np.ones(n,bool)))
    return choose_room(legal,z['bias'][r,test],habit[r,slot,cue],u)


def query(state,textures,site):
    return cues.predict(state,textures,np.broadcast_to(site[:,None],textures.shape))


@njit
def replay_weights(times,appearance,scene,y):
    n = len(times)
    weights = np.zeros((n,21))
    for i in range(n):
        for k in times[i]:
            if k<0:
                break
            a = 1+appearance[i,k]
            b = 17+scene[i,k]
            w = weights[i]
            prediction = 1/(1+np.exp(-(w[0]+w[a]+w[b])))
            inc = .1*(y[i,k]-prediction)
            w[0] += inc
            w[a] += inc
            w[b] += inc
    return weights


def sleep_orders(seed,ids,visits,test,asleep):
    """Merge episodes and extras at actual onsets, without rewriting book pages."""
    n = len(ids)
    sequences,when = [],[]
    for i,identity in enumerate(ids):
        rng = np.random.default_rng([CFG['appearance_seed'],seed,int(identity)])
        s = asleep[i,:test[i]]
        onset = np.flatnonzero(s & ~np.r_[False,s[:-1]])
        recent,spread,clock = [],[],[]
        start = 0
        for nap in onset:
            seen = int(np.searchsorted(visits[i],nap))
            recent.extend(range(start,seen))
            spread.extend(range(start,seen))
            clock.extend(visits[i,start:seen])
            start = seen
            if seen:
                count = min(4,seen)
                recent.extend(range(seen-count,seen))
                spread.extend(np.sort(rng.choice(seen,count,replace=False)))
                clock.extend([nap]*count)
        assert start==len(visits[i])
        sequences.append((recent,spread))
        when.append(clock)
    width = max(map(len,when))
    indices = np.full((n,2,width),-1,'i2')
    times = np.full((n,width),-1,'i4')
    for i,clock in enumerate(when):
        indices[i,:,:len(clock)] = sequences[i]
        times[i,:len(clock)] = clock
    return indices,times


def effect(pred):
    """Each row has two histories and two fixed present appearances."""
    return ((pred[:,0,0]-pred[:,0,1])-(pred[:,1,0]-pred[:,1,1]))/2


def recency(mark,y,textures,limit):
    means = []
    for viewed in mark:
        hits = viewed[:,None,::-1] == textures[:,:,None]
        keep = hits & (hits.cumsum(2)<=limit)
        means.append((1+(keep*y[:,None,::-1]).sum(2))/(2+keep.sum(2)))
    return np.stack(means,1)


def assay(seed,z,e):
    ids = z['ids']
    indices(seed,ids,e['ids'])
    n = len(ids)
    begin = int(z['begin'])
    assert begin==CFG['start']*DAY
    asleep = z['specific']==13
    visits,test = appointments(z['free'],asleep)
    partners,textures,role,y,scene,site = order(seed,ids,e['home'],e['guest'],z['marks'])
    absolute = visits+begin
    collision = textures[:,0]==textures[:,1]
    distinguish = textures.copy()
    distinguish[collision,1] = (distinguish[collision,1]+1)%16
    histories0 = histories(absolute,textures,role,y,scene)
    marks,states = zip(*histories0)
    pred = np.stack([query(state,textures,site) for state in states],1)
    current = np.stack([query(state,textures[:,::-1],site) for state in states],1)
    np.testing.assert_array_equal(current,pred[:,:,::-1])
    distinct = np.stack([query(s,distinguish,site) for _,s in
                         histories(absolute,distinguish,role,y,scene)],1)
    hybrid = []
    for fields in (('pages','head'),('weights',)):
        mixed = [{**s,**{k:states[1-h][k] for k in fields}} for h,s in enumerate(states)]
        hybrid.append(np.stack([query(s,textures,site)[:,:,M] for s in mixed],1))
    # Conditioning on this first notice is frozen before revealing any outcome.
    post = np.zeros((n,2,2,2),float)
    for h,s in enumerate(states):
        for k in (0,1):
            for label in (0,1):
                q,after = cues.run((begin+test)[:,None],textures[:,k:k+1],site[:,None],
                                   np.full((n,1),label,'i1'),s)
                np.testing.assert_array_equal(q['prob'][:,0],pred[:,h,k])
                post[:,h,k,label] = query(after,textures,site)[:,k,M]
    schedules,clock = sleep_orders(seed,ids,visits,test,asleep)
    replay = []
    for j in (0,1):
        repeated = []
        for mark,s in histories0:
            fresh = replay_weights(schedules[:,j],mark,scene,y)
            repeated.append(query({**s,'weights':fresh},textures,site)[:,:,NET])
        replay.append(np.stack(repeated,1))
    u = np.array([np.random.default_rng([CFG['appearance_seed'],seed,int(i),1]).random() for i in ids])
    a,pr = old_choice(z,test,site,u,textures[:,0])
    b,alt = old_choice(z,test,site,u,textures[:,1])
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(pr,alt)
    score = {key:effect(pred[...,j]) for j,key in enumerate(cues.MODELS)}
    assert not score['blend'][collision].any()
    assert not score['last'].any() and not score['exact'].any()
    score.update(collision=collision,distinct_only=np.where(collision,np.nan,score['blend']),
                 same_mark=np.where(collision,score['blend'],np.nan),new_mark=effect(distinct[...,M]),
                 today_exchanged=effect(current[...,M]),book_exchanged=effect(hybrid[0]),
                 network_exchanged=effect(hybrid[1]),test_early=pred[:,0,0,M],test_late=pred[:,0,1,M],
                 test_early_H1=pred[:,1,0,M],test_late_H1=pred[:,1,1,M],
                 step_changed=(a!=b),old_turn=pr,
                 after_early=(post[...,1]-pred[...,M]).mean((1,2)),
                 after_late=(post[...,0]-pred[...,M]).mean((1,2)),
                 net_recent=effect(replay[0]),net_random=effect(replay[1]),
                 sleep_updates=(clock>=0).sum(1)-24,day=(test//DAY+1+begin//DAY))
    for limit in (1,2,4,8,12):
        score[f'last_{limit}'] = effect(recency(marks,y,textures,limit))
    result = dict(ids=ids,group=e['group'],partners=ids[partners],textures=textures,role=role,
                  y=y,scene=scene,site=site,marks=np.stack(marks,1),tick=absolute,
                  resolved=absolute+1-y,test=test+begin,prob=pred,post=post,hybrid=np.stack(hybrid,1),
                  replay=np.stack(replay,1),rehearsal=schedules,clock=np.where(clock>=0,clock+begin,-1),
                  draw=u,action=a,p_turn=pr,models=np.array(cues.MODELS),
                  **{f'h{h}_{key}':v for h,s in enumerate(states) for key,v in s.items()})
    return result,score


def process(seed,arm):
    name = token(seed,arm)
    with np.load(OUT/'raw'/'main'/name) as file:
        z = {k:file[k] for k in ('ids','begin','specific','free','marks','intent','slot','cue',
                                   'habit0','table_side','bias')}
    e = readnp(OUT/'events'/'main'/name)
    result,score = assay(seed,z,e)
    save(OUT/'assay'/name,**result)
    return z['ids'],e['group'],score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['plan','initial','all'])
    stage = p.parse_args().stage
    if stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[EA/k for k in ('e_assay.py','ASSAY.md','cluster.py','e_analysis.py',
                                      'cues.py','PROTOCOL.md','config.json')])
    check_snapshot(LOCK)
    if stage!='plan':
        reports = {job:process(*job) for job in batches(stage)}
        output(reports,stage,OUT,'e-assay',CFG)


if __name__=='__main__':
    main()
