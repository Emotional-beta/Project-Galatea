"""Supplement. Test two one-bit traces on exactly the same first-person encounters."""
from concurrent.futures import ProcessPoolExecutor

from echo import OUT, RAW, T, DAY, CFG, np, w, mem
from witness import AUDIT
from outcomes import GROUPS, PEOPLE, interval, pack

H = mem.H
MODES = ('phase','feedback','phase_clock','phase_latest','feedback_latest')


def phase_change(run, note):
    """Compare visible local colour immediately before and after a contact."""
    state = run['state']
    r,t = np.where(note[:,:,3]>=0)
    j = note[r,t,0]
    old = state[r,np.maximum(0,t-1),j,0].copy()
    early = t==0
    old[early] = run['estate'][r[early],j[early],0]
    # Correct for changes at the start of a step, before she touches anything.
    for u in np.unique(t[t%72==0]):
        rows = t==u
        clock = (CFG['start']-86)*DAY+int(u)
        local = np.zeros((rows.sum(),4,4),'i2')
        local[:,0,0] = old[rows]
        w.habitat.advance(local,clock,w.habitat.weather_at(clock))
        old[rows] = local[:,0,0]
    flag = np.zeros(note.shape[:2],bool)
    flag[r,t] = old%10 != state[r,t,j,0]%10
    return flag


def marks(film, tick, row, event):
    tag,slot = film[:,:,0],film[:,:,1]
    u = (tick[:,None]//DAY-(tag>>4).astype(int))*DAY+slot
    known = (tag!=mem.EMPTY)&(u>=0)
    assert (u[known]<np.broadcast_to(tick[:,None],u.shape)[known]).all()
    # One bit per actual record. Discard the log before reading out the memory.
    return np.packbits(known&event[row[:,None],u.clip(0,T-1)],axis=1)


def predict(table, observations, ages, usable):
    """The 14 counters in table have not yet seen this outcome."""
    a = table[:,1:].astype(int)
    b = table[:,0:1].astype(int)-a
    delta = (1.+a[:,:,1])/(2.+a.sum(2)) - (1.+b[:,:,1])/(2.+b.sum(2))
    local = delta[np.arange(len(table))[:,None],ages.clip(1,H)-1]
    active = np.where(usable,local,0.)
    return active*(2.*observations[:,None]-1.), np.abs(active)


def decisions(r,t,j,film,bits,obs,n):
    """Process one first sighting at a time per person, parallel over identities."""
    tag = film[:,:,0]
    a = tag>>4
    change = np.unpackbits(bits,axis=1).astype(bool)
    useful = change & (((tag>>2)&3)==j[:,None]) & (a>0) & (a<=H)
    tally = np.zeros((n,7,2),'u1')
    assert bits.shape[1] == 2 and tally.nbytes == 14*n
    rows = np.argsort(r,kind='stable')
    start = np.cumsum(np.r_[0,np.bincount(r,minlength=n)])
    width = np.diff(start)
    out = np.full((3,len(r)),-1,'i1')
    for v in range(width.max()):
        person = np.flatnonzero(width>v)
        m = rows[start[person]+v]
        assert np.array_equal(r[m],person)
        if v:
            assert (t[m]>t[rows[start[person]+v-1]]).all()
        visible = obs[m]
        real,clock = predict(tally[person],visible,a[m],useful[m])
        for output, score in zip(out,(real,clock,useful[m].astype(float))):
            winner = np.where(score.max(1)>=CFG['threshold'],score.argmax(1),-1)
            output[m] = winner
        tally[person,0,visible] += 1
        u,k = np.where(useful[m])
        # Count an age once per sighting even when two contacts carry the flag.
        which = np.unique(u*7+a[m[u],k])
        tally[person[which//7],which%7,visible[which//7]] += 1
    assert np.array_equal(tally[:,0].sum(1),width)
    assert (tally[:,1:]<=tally[:,0:1]).all()
    return out,tally


def one(job):
    seed,arm = job
    token = w.key(seed,arm)
    with np.load(RAW/f'views-{token}') as z:
        r,t,j = [z[k].astype(int) for k in ('r','t','site')]
        film = z['film']
        obs = mem.BITS[z['seen'],5]
    with np.load(RAW/f'run-{token}') as run:
        ids,note = run['ids'],run['note']
        stage = phase_change(run,note)
        phase = marks(film,t,r,stage)
        feedback = marks(film,t,r,note[:,:,4]==1)
    ranks,counts = decisions(r,t,j,film,phase,obs,len(ids))
    other,base = decisions(r,t,j,film,feedback,obs,len(ids))
    use = t>=H*DAY
    opens = use & (obs==1)
    truth = np.zeros((len(t),H,4),bool)
    with np.load(AUDIT/f'bed-{token}') as z:
        for name,col in [('r',r),('t',t),('j',j)]:
            assert np.array_equal(z[name],col[opens])
        truth[opens,:,:2] = z['need']
    result = dict(t=t[use],site=j[use],row=r[use],id=ids[r[use]],seed=np.full(use.sum(),seed),
                  bed=obs[use].astype(bool),needed=truth[use].any((1,2)))
    for name,win in zip(MODES,(ranks[0],other[0],ranks[1],ranks[2],other[2])):
        good = win>=0
        code = film[np.arange(len(r)),win,0]
        correct = good & truth[np.arange(len(r)),((code>>4).astype(int)-1).clip(0,H-1),code&3]
        assert (~good | ((code>>4>=1)&(code>>4<=H)&((code>>2&3)==j))).all()
        result[name] = win[use]
        result[name+'_ok'] = correct[use]
    np.savez_compressed(AUDIT/f'bit-{token}',phase_counts=counts,feedback_counts=base,
                        phase_flags=phase[use],feedback_flags=feedback[use],**result)
    return result


def report(group,x):
    for period,mask in [('all',x['t']>=0),('early',x['t']<31*DAY),('late',x['t']>=31*DAY)]:
        need = x['needed'] & mask
        missing = ~x['bed'] & mask
        independent = x['bed'] & ~x['needed'] & mask
        for mode in MODES:
            active = x[mode]>=0
            hit = x[mode+'_ok']
            yield dict(group=group,period=period,mode=mode,necessary=need.sum(),
                exact=(hit&need).sum(),rate=(hit&need).sum()/need.sum(),
                wrong=(need&active&~hit).sum(),quiet=(need&~active).sum(),
                not_open=missing.sum(),not_open_active=(missing&active).sum(),
                opened_no_need=independent.sum(),no_need_active=(independent&active).sum())


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        data=list(pool.map(one,[(s,a) for s in PEOPLE for a in w.CFG['arms']]))
    rows, paired = [],[]
    for g,seeds in GROUPS.items():
        x=pack([item for item in data if item['seed'][0] in seeds])
        rows.extend(report(g,x))
        if g in ('main','all',str(CFG['new'])):
            denom = x['needed']
            items = {'phase': (x['phase_ok'],denom)}
            for mode in MODES[1:]:
                items['gain_over_'+mode] = (x['phase_ok'].astype(int)-x[mode+'_ok'],denom)
            paired.extend(dict(group=g,**r) for r in interval(x['seed']*100000+x['id'],items))
    w.write_csv(OUT/'bit.csv',rows)
    w.write_csv(OUT/'bit_paired.csv',paired)
    for row in rows:
        if row['group']=='main' and row['period']=='all':
            print(row)


if __name__=='__main__':
    main()
