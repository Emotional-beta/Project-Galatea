"""Rebuild the witnesses from dated action logs. Never imported by the agent."""
import sys
from concurrent.futures import ProcessPoolExecutor

from echo import CFG, DAY, OUT, RAW, SEEDS, T, initial, mem, np, w

AUDIT = OUT/'audit'
DAYS = T//DAY
NONE = mem.EMPTY
DEPTH = mem.H
SIZES = CFG['capacities']


def evidence(note, hand):
    """After-touch histories reconstructed independently of the online buffer."""
    n = len(note)
    row, tick = np.where(note[:,:,3]>=0)
    j, k, effect = note[row,tick,0], note[row,tick,3], note[row,tick,4]
    id4 = row*16 + j*4 + k
    order = np.argsort(id4,kind='stable')
    series = id4[order]
    at = np.arange(len(series))
    base = np.maximum.accumulate(np.where(np.r_[True,np.diff(series)!=0],at,0))
    idx = at[:,None]-np.arange(3,-1,-1)
    history = hand.reshape(-1,4)[series[:,None],(4+idx-base[:,None]).clip(0,3)]
    actual = np.where(idx>=base[:,None], 2*effect[order][idx.clip(min=0)]-1,history)
    encoded = ((actual+1)*np.array([1,3,9,27])).sum(1)
    tactile = np.full((n,T),NONE,'u1')
    tactile[row[order],tick[order]] = encoded
    count = np.zeros((n,DAYS,4,4),'u1')
    first = np.full_like(count,NONE)
    key = row,tick//DAY,j,k
    np.add.at(count,key,1)
    np.minimum.at(first,key,tick%DAY)
    return first, count, tactile


def rebuild(first, tactile, rows, ticks, capacity):
    """At the instant before a view, reconstruct the latest distinct contacts."""
    days, now = np.divmod(ticks,DAY)
    age = np.arange(DEPTH+1)
    when = days[:,None]-age
    slots = first[rows[:,None],when].reshape(len(rows),DEPTH+1,16).copy()
    slots[:,0] = np.where(slots[:,0]<now[:,None],slots[:,0],NONE)
    slots = slots.reshape(len(rows),-1)
    stamps = (when*DAY).repeat(16,1)+slots
    rid = np.arange(len(rows))[:,None]
    order = np.argsort(np.where(slots==NONE,T,-stamps),axis=1)[:,:capacity]
    slot = slots[rid,order]
    feel = tactile[rows[:,None],stamps[rid,order].clip(0,T-1)]
    film = np.stack((order,slot,feel),axis=2).astype('u1')
    film[slot==NONE] = NONE
    return film


def lottery(seed, arm, first, tactile, rows, ticks):
    """Same number of slots. Drop an old slot uniformly when full."""
    size = CFG['capacity']
    out = np.full((len(rows),size,3),NONE,'u1')
    old = initial(seed,arm)
    for i, identity in enumerate(old.ids):
        rng = np.random.default_rng([CFG['random'],seed,int(identity)])
        # Absolute tick, site and kind, tactile code.
        box = [(-(int(tag)//16+1)*DAY+int(slot),int(tag)%16,int(h))
               for tag,slot,h in old.film[i] if tag!=NONE]
        d,j,k = np.where(first[i]!=NONE)
        index = d*DAY+first[i,d,j,k]
        sequence = index.argsort()
        cur = 0
        for m in np.flatnonzero(rows==i):
            tick = int(ticks[m])
            while cur<len(index) and index[sequence[cur]] < tick:
                v = sequence[cur]
                t = int(index[v])
                box = [e for e in box if t//DAY-e[0]//DAY<=DEPTH]
                if len(box)==size:
                    box.pop(int(rng.integers(size)))
                box.insert(0,(t,4*j[v]+k[v],tactile[i,t]))
                cur += 1
            box = [e for e in box if tick//DAY-e[0]//DAY<=DEPTH]
            for b,(u,tag,h) in enumerate(box):
                out[m,b] = 16*(tick//DAY-u//DAY)+tag,u%DAY,h
    return out


def choose(film, winner):
    decision = np.full((len(winner),3),NONE,'u1')
    yes = winner>=0
    decision[yes] = film[np.where(yes)[0],winner[yes]]
    return decision


def retrieve(film, site, strength, threshold=None):
    win, _ = mem.compete(film,site,strength,CFG['threshold'] if threshold is None else threshold)
    return choose(film,win)


def shift_dates(film):
    """Rotate all previous dates by one day, preserving the empty code and today."""
    shifted = film.copy()
    tag = shifted[:,:,0]
    a = tag>>4
    ok = (a>0)&(a<=DEPTH)
    tag[ok] = (a[ok]%DEPTH+1)*16 + tag[ok]%16
    return shifted


def validate_path(run, obs, first, count):
    # Independently locate awake encounters using the state BEFORE movement.
    from echo import LOOK
    trace = run['trace']
    where = np.column_stack([run['start'],trace[:,:-1,0].astype(int)])
    sight = np.full((len(first),DAYS,4),NONE,'u1')
    r,t = np.where((LOOK[where]>=0)&(trace[:,:,5]!=13))
    j = LOOK[where[r,t]]
    np.minimum.at(sight,(r,t//DAY,j),t%DAY)
    assert (sight!=NONE).sum() == len(obs['r'])
    r,t,j = obs['r'],obs['t'],obs['site']
    d = t//DAY
    assert (sight[r,d,j]==t%DAY).all()
    assert len(set(zip(r,d,j)))==len(t)
    assert (np.where(first!=NONE,first>=sight[:,:,:,None],True)).all()
    assert (mem.BITS[obs['seen'],4]==run['gust'][r,d,j]).all()
    assert (mem.BITS[obs['seen'],6]==run['wild'][r,d,j]).all()
    # Cross-check the entire causal truth table, including unseen gardens.
    for lag in (3,4):
        a = np.where(run['delay']==lag)[0]
        acted = count[a,np.arange(DAYS-lag)[:,None],:,run['release'][a]]>0
        assert np.array_equal(run['wild'][a,lag:], run['gust'][a,:-lag] | acted.transpose(1,0,2))


def analyze(job):
    seed, arm = job
    token = w.key(seed,arm)
    with np.load(RAW/f'views-{token}') as data:
        raw = dict(data)
    with np.load(RAW/f'run-{token}') as run:
        ids = run['ids']
        first,count,tactile = evidence(run['note'],run['hand'])
        validate_path(run,raw,first,count)
        gust, delay, release = run['gust'],run['delay'],run['release']
    post = raw['t'] >= DEPTH*DAY
    peak0 = raw['win'][~post]>=0
    win0 = choose(raw['film'][~post],raw['win'][~post])
    warm = np.array([len(peak0),peak0.sum(),(win0[:,2]!=NONE).sum(),
                     (mem.BITS[raw['seen'][~post],6]==1).sum()])
    data = {k:v[post] for k,v in raw.items()}
    t,r,j = (data[k].astype(int) for k in ('t','r','site'))
    d = t//DAY
    film = data['film']
    full = rebuild(first,tactile,r,t,max(SIZES))
    np.testing.assert_array_equal(full[:,:CFG['capacity']],film)
    view = mem.BITS[data['seen'],5:7]
    past = data['past']
    # Validate every prior action flag in the local context using the motor log.
    for a in range(1,DEPTH+1):
        assert (mem.BITS[past[:,a],:4] == (count[r,d-a,j]>0)).all()
    channels = mem.associates(data['wire'],past,view)
    strength = channels.max(1)
    winner, peak = mem.compete(film,j,strength,CFG['threshold'])
    np.testing.assert_array_equal(winner,data['win'])
    np.testing.assert_array_equal(peak,data['peak'])
    # The generator's hidden labels below are only used by the experimenter.
    lag, k = delay[r].astype(int), release[r].astype(int)
    key = r,d-lag,j,k
    slot = first[key]
    freq = count[key]
    wind = gust[r,d-lag,j]
    wild = view[:,1].astype(bool)
    assert np.array_equal(wild,(freq>0)|wind)
    target = np.stack((16*lag+4*j+k, slot, tactile[r,(d-lag)*DAY+slot]),1).astype('u1')
    target[slot==NONE] = NONE
    present = (film[:,:,0]==target[:,0,None]).any(1) & (freq>0)
    age = full[:,:,0]>>4
    similar = ((full[:,:,0]&15)==(j*4+k)[:,None]) & (age>=1) & (age<=DEPTH)
    near = ((full[:,:,0]//4%4)==j[:,None]) & (age>=1) & (age<=DEPTH)
    newer = (similar & (age<lag[:,None])).any(1)
    both = (similar[:,:film.shape[1]] & (age[:,:film.shape[1]]<lag[:,None])).any(1) & present
    res = dict(id=ids[r],r=r,t=t,j=j,lag=lag,kind=k,bed=view[:,0],wild=wild,
               wind=wind,n=freq,present=present,newer=newer,both=both,
               similar=similar.sum(1),target=target,hit=choose(film,winner),
               no_wild=retrieve(film,j,channels[:,0]), no_bed=retrieve(film,j,channels[:,1]),
               # Expected influence, ignoring the current state of BOTH flowers.
               calendar=retrieve(film,j,np.abs(channels).max(1)),
               latest=choose(full,np.where(near.any(1),near.argmax(1),-1)),
               same=choose(full,np.where(similar.any(1),similar.argmax(1),-1)),
               low=retrieve(film,j,strength,.20), high=retrieve(film,j,strength,.50))
    for cap in SIZES:
        res['slots'+str(cap)] = retrieve(full[:,:cap],j,strength)
    shifted = past.copy()
    shifted[:,1:] = np.roll(past[:,1:],1,axis=1)
    res['rotate'] = retrieve(shift_dates(film),j,mem.associates(data['wire'],shifted,view).max(1))
    # Keep the gist (what/day/site) while scrambling ONLY item-specific details.
    alt = film.copy()
    occupied = (film[:,:,0]!=NONE).sum(1)
    index = (np.arange(film.shape[1])+1)%np.maximum(occupied[:,None],1)
    alt[:,:,1:] = film[np.arange(len(r))[:,None],index,1:]
    res['details'] = choose(alt,winner)
    partner = np.full(len(ids),-1)
    learned = initial(seed,arm).wire[:,1,0]
    for rule in np.unique(learned):
        group = np.flatnonzero(learned==rule)
        if len(group)>1:
            partner[group] = np.roll(group,-1)
    res['paired'] = partner[r]>=0
    res['other'] = retrieve(rebuild(first,tactile,partner[r].clip(min=0),t,CFG['capacity']),j,strength)
    res['other'][~res['paired']] = NONE
    res['lottery'] = retrieve(lottery(seed,arm,first,tactile,r,t),j,strength)
    assert (res['hit']==res['slots16']).all()
    np.savez_compressed(AUDIT/f'check-{token}',warm=warm,**res)
    print(token,len(t),int((wild&~wind).sum()),int((res['hit'][:,0]!=NONE).sum()),flush=True)


if __name__ == '__main__':
    AUDIT.mkdir(parents=True,exist_ok=True)
    seeds = list(map(int,sys.argv[1:])) or SEEDS
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(analyze,[(s,a) for s in seeds for a in w.CFG['arms']]))
