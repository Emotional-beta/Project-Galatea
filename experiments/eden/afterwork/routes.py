"""Two physical routes. The input 'p' always refers to a timely second movement."""
from workshop import CFG,np
from e_life import DAY

JITTER = CFG['food_jitter']
K = CFG['prior_moves']
W = CFG['habit_weight']
H = CFG['horizon']


def value(meal,k):
    return meal*.93**k-.010*k


def wins(a,b,outside=None):
    """Analytic Pr(a+u > b+v and a+u > outside), u,v iid centered uniforms."""
    x = np.clip((a-b)/JITTER,-1.,1.)
    low = 0 if outside is None else np.clip(.5+(outside-a)/JITTER,0,1)
    def integral(t):
        return .5*np.clip(t,0,1)**2+np.maximum(0,t-1)
    return np.clip(integral(x+1.)-integral(x+low),0,1)


def route(p,meal,mode,threshold=None):
    if mode=='work':
        a = p*value(meal,1)+(1-p)*value(meal,3)
        b = value(meal,2)
    elif mode=='solo' or mode=='done':
        a = b = value(meal,2)
    elif mode=='long':
        a,b = value(meal,3),value(meal,2)
    elif mode=='free':
        a = b = np.zeros_like(p,dtype=float)
    else:
        raise ValueError(mode)
    a,b = np.broadcast_arrays(a,b,np.asarray(p))[:2]
    return wins(a,b,threshold),wins(b,a,threshold)


def motor(prior,left,counts):
    """A learned frequency of moving left or right in response to a visible pattern."""
    c = np.where(left,counts[...,0],counts[...,1])
    total = counts.sum(-1)
    return np.where(total>0,(1-W)*prior + W*(K*prior+c)/(K+total),prior)


def choose(q,left,draw):
    # Coupling is always by the same two physical directions.
    return (draw<np.where(left,q,1-q))==left


def paths(side,y):
    # Both movements needed on the same tick for the short route.
    return np.where(side,np.where(y==1,1,3),2)


def settle(energy,calories,actual,pressure,k):
    """A single bite, its two pending digestive slots and six matched time points."""
    shape = np.broadcast_shapes(np.shape(k),np.shape(actual),np.shape(energy))
    out = np.zeros((*shape,H+1))
    sleep = np.zeros_like(out)
    spill = np.zeros(shape)
    assert np.all((k>=0)&(k<=H-2))
    for step in range(H+1):
        gain = calories[...,step] if step<2 else np.where(k+2==step,actual,0)
        unclipped = energy+gain-.5
        spill += np.maximum(unclipped-96,0)
        energy = np.clip(unclipped,0,96)
        pressure = 1-(1-pressure)*np.exp(-1/96)
        out[...,step],sleep[...,step] = energy,pressure
    assert (out>0).all()
    return out,sleep,spill


def appointments(bites,z):
    """Select chronological days with a bite. The held-out fork follows a new sleep."""
    n = len(bites['ids'])
    select = np.empty((n,25),int)
    free = np.full(n,-1,'i4')
    for i in range(n):
        col = np.flatnonzero(bites['tick'][i]>=0)
        if len(col)<25:
            raise ValueError('Insufficient opportunities')
        select[i,:24] = col[:24]
        prev = col[23]
        latest = int(bites['tick'][i,prev]-z['begin'])
        sleep = np.flatnonzero(z['specific'][i,latest+1:]==13)
        assert len(sleep)
        after = max(latest+2+sleep[0],(prev+1)*DAY)
        select[i,24] = col[bites['tick'][i,col]>=z['begin']+after][0]
        free[i] = after+np.flatnonzero(z['free'][i,after:])[0]+z['begin']
    data = {k:v[np.arange(n)[:,None],select] for k,v in bites.items() if k!='ids'}
    data['free_tick'] = free
    data['day_col'] = select
    assert (data['sleep'][:,24]>data['sleep'][:,23]).all()
    return data


def build_draws(seed,ids):
    return np.array([np.random.default_rng([CFG['choice_seed'],seed,int(i)]).random(21)
                     for i in ids])


def practice(prob,meal,side,marks,y,uniform):
    """Twenty first moves. Visible outcomes arrive only after the paired draw."""
    n,total = prob.shape
    assert total==CFG['study_visits']
    r = np.arange(n)
    memory = np.zeros((n,16,2),'i2')
    base,_ = route(prob,meal,'work')
    chances = np.zeros_like(base)
    desk = np.zeros_like(prob,bool)
    for t in range(total):
        key = marks[:,t]
        chances[:,t] = motor(base[:,t],side,memory[r,key])
        option = choose(chances[:,t],side,uniform[:,t])
        desk[:,t] = option
        memory[r,key,(option!=side).astype(int)] += 1
    return dict(base=base,probs=chances,desk=desk,delay=paths(desk,y),memory=memory)


def waiting(q,meal,mode,side,memory,draw,threshold=None):
    """The outside option is decided before applying conditional direction repetition."""
    a,b = route(q,meal,mode,threshold)
    go = np.clip(a+b,0,1)
    conditional = np.divide(a,go,out=np.full_like(a,.5),where=go>0)
    if memory is not None:
        conditional = motor(conditional,side,memory)
    selected = choose(conditional,side,np.divide(draw,go,out=np.ones_like(go),where=go>0))
    return dict(p=conditional*go,alt=(1-conditional)*go,miss=1-go,
                picked=(draw<go)&selected,abstain=draw>=go)
