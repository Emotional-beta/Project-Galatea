"""Bridge the pre-existing value network to an imagined future sensation."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from concurrent.futures import ProcessPoolExecutor
from wish import *
from model import region
from run import D
from analyze import write,episodes,WINDOW

BATCHES = (12908,15311,12307)
PRICES = (3,1,10)


def estimate(m,v,history):
    h = np.tanh(history @ m[:4]+m[4])
    return np.where(history[...,3]!=0,1/(1+np.exp(-(h @ v[:8]+v[8])))-.5,0.)


def learn(y,r,s,a):
    """K1 active gesture update, including hand-specific memory, as in Yard.step."""
    hand = 1 if s[1]<0 else 2 if s[2]<0 else 0
    end = D[s[0]][a-5] if 5<=a<=8 else D[s[0]][a] if a<4 else s[0]
    area = region(end,y.bin[r].tolist())
    hist = y.memory[r,hand,area]
    event = bool(np.any(y.obj[r]!=s[1:]))
    m,u,v = y.m[r],y.u[r],y.v[r]
    h = np.tanh(hist@m[:4]+m[4])
    known = hist[3]!=0
    val = 1/(1+np.exp(-(h@v[:8]+v[8]))) if known else .5
    pred = 1/(1+np.exp(-(h@u[:8]+u[8])))
    grad = .12*(event-pred)*known
    delta = grad*(1-h**2)*u[:8]
    m[:4] += hist[:,None]*delta
    m[4] += delta
    u[:8] += grad*h
    u[8] += grad
    neutral = .12*(.5-val)
    v[:8] += neutral*h
    v[8] += neutral
    hist[:3] = hist[1:]
    hist[3] = 1 if event else -1
    y.hist[r,:5] = y.memory[r,hand]


class Neural(Wish):
    def appraisal(self,r,hand,area):
        y = self.y
        return float(estimate(y.m[r],y.v[r],y.memory[r,hand,area]))

    def select(self,rows):
        p = super().select(rows)
        p.__class__ = type(self)
        return p

    def propose(self,r,u,note):
        s = self.state(r)
        allowed = self.frequency[r]>0
        allowed[[s[1],25+s[2]]] = False
        choices = np.flatnonzero(allowed)
        if not len(choices):
            return
        g = int(choices[int(u[1]*len(choices))])
        j,q = unpack(g)
        y = self.y
        area = region(q,y.bin[r].tolist())
        value = self.appraisal(r,j,area)
        note[r,2] = g
        note[r,5] = value
        # No route can cost less than one thought and one action.
        if value<=2*self.price/1000:
            return
        route = search(self.predict(r),s,j,q,False)
        cost = len(route)+1 if route else 0
        note[r,3] = cost
        if not route or value<=cost*self.price/1000:
            return
        self.times[r] += 1
        self.target[r] = g
        self.left[r] = LIMIT-1
        self.set_route(r,route)
        note[r,:2] = START,g

    def pursue(self,r,draw,note):
        s = self.state(r)
        a = super().pursue(r,draw,note)
        if a!=10:
            learn(self.y,r,s,a)
        return a


def simulate(case):
    arm,seed,price = case
    key = f'{arm}-{seed}.npz'
    p = Neural.load(OUT/f'entry-{key}')
    p.price = price
    x,m = p.record(WEEK)
    np.savez_compressed(OUT/f'net{price}-{key}',ids=p.ids,trace=x,notes=m)
    if price==3:
        p.save(OUT/f'next-{key}')
    print(key,price,int(p.times.sum()),flush=True)


def probe(seed):
    pair = [Neural.load(OUT/f'entry-{arm}-{seed}.npz') for arm in ARMS[:2]]
    np.testing.assert_array_equal(pair[0].ids,pair[1].ids)
    rows = []
    for r,idx in enumerate(pair[0].ids):
        h = np.concatenate([p.y.memory[r,1:].reshape(-1,4) for p in pair])
        v = [estimate(p.y.m[r],p.y.v[r],h) for p in pair]
        for price in PRICES:
            a,b = [(z>6*price/1000).mean() for z in v]
            rows.append(dict(seed=seed,id=idx,price=price,stable=a,replay=b))
    return rows


def assess(seed,arm,price):
    key = f'{arm}-{seed}.npz'
    with np.load(OUT/f'net{price}-{key}') as z:
        x,m,ids = z['trace'],z['notes'],z['ids']
    with np.load(NAT/f'log-{key}') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        orig = z['trace'][:,WEEK:]
    paths = []
    for i,idx in enumerate(ids):
        ep = list(episodes(x[i],m[i].astype(int)))
        started = (m[i,:,0]==START)
        t = ep[0]['t'] if ep else WEEK
        np.testing.assert_array_equal(x[i,:t],orig[i,:t])
        test = int(t+WINDOW<=WEEK)
        hit = plain = 0
        if test:
            j,q = unpack(m[i,t,1])
            hit = int(np.any(x[i,t:t+WINDOW,j]==q))
            plain = int(np.any(orig[i,t:t+WINDOW,j]==q))
        paths.append(dict(seed=seed,arm=arm,price=price,id=idx,n=1,any=int(bool(ep)),starts=len(ep),
                 hit=sum(e['hit'] for e in ep),test=test,chosen=hit,natural=plain,
                 early=int(started[:DAY*3].any()),late=int(started[-DAY*3:].any()),
                 busy=int((m[i,:,0]>0).sum()),free=int((x[i,:,5]<=10).sum()),alive=int(x[i,-1,15])))
    return paths


def report():
    paths,totals,stats,probes = [],[],[],[]
    for seed in BATCHES:
        probes.extend(probe(seed))
        take = np.random.default_rng([138,seed]).integers(256,size=(5000,256))
        for price in PRICES:
            groups = [assess(seed,arm,price) for arm in ARMS]
            for arm,g in zip(ARMS,groups):
                paths.extend(g)
                totals.append(dict(seed=seed,arm=arm,price=price,**{
                    k:sum(r[k] for r in g) for k in list(g[0])[4:]}))
            assert all(a['id']==b['id'] for a,b in zip(*groups[:2]))
            diff = np.array([a['any']-b['any'] for a,b in zip(*groups[:2])])
            shared = np.array([[r['stable'],r['replay']] for r in probes
                               if r['seed']==seed and r['price']==price])
            for name,d in [('start',diff),('shared',shared[:,0]-shared[:,1])]:
                lo,hi = np.percentile(d[take].mean(1)*100,[2.5,97.5])
                stats.append(dict(seed=seed,price=price,measure=name,pp=d.mean()*100,lo=lo,hi=hi,
                                  same_input_stable=shared[:,0].mean(),same_input_replay=shared[:,1].mean()))
    for name,rows in [('paths',paths),('summary',totals),('intervals',stats),('probe',probes)]:
        write('net-'+name,rows)


def prepare(arm):
    seed = 12307
    sys.path.insert(0,str(ROOT/'natural'))
    from simulate import simulate as baseline
    if not (NAT/f'log-{arm}-{seed}.npz').exists():
        baseline((arm,seed))
    from run_wishes import run
    run((arm,seed,'warm'))


if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(prepare,ARMS))
        list(pool.map(simulate,[(a,s,c) for c in PRICES for s in BATCHES for a in ARMS]))
    report()
