"""Predict from personal sensor histories still attached to active pages, with no rule or success input."""
from meeting import np,DAY
from episodes_b import LIMIT
from device import CFG
from follow import Continue

H = 12
# One row per candidate complete path. Time is world time. Source ticks mark the end of its past pages.
FORECAST = np.dtype([("id","i4"),("tick","i4"),("depth","i1"),("size","i1"),
    ("acts","i1",LIMIT),("action","i1"),("nsrc","i1"),("source","i4",16),("weight","f4",16),
    ("curve","f4",(H,2)),("cost","f8"),("best","?"),("paired","?")])
offs = np.arange(1,H+1)
scale = np.array([1/18,2,1/18,1/18])


def bodily_cost(curve,local):
    # Only the two state terms of days/tomorrow.py, with steady's original phase.
    e,s = curve[...,0],curve[...,1]
    phase = np.cos((((local+offs-12)/6+8)%24-15)*np.pi/12)
    deficit = (np.maximum(0.,34-e)/18)**2+(np.maximum(0.,e-84)/18)**2
    pressure = 4*np.maximum(0.,s-.42-.125*phase)**2
    return (deficit+pressure).sum(axis=-1)


def adjusted(q,cost):
    if cost[0]==cost[1]:
        return q.copy()
    # Hold fixed the old propensity to use the apparatus and the entire exploration component.
    eps = CFG["explore"]/6
    w = q[:2]-eps
    v = w*np.exp(np.min(cost)-np.array(cost))
    out = q.copy()
    out[:2] = eps+w.sum()*v/v.sum()
    return out


def estimate(samples,now,local):
    # Samples have the state before a decision followed by H experienced post-decision states.
    dist = ((samples[:,0]-now)*scale)**2
    w = 1/(1+dist.sum(axis=1))
    w /= w.sum()
    changes = samples[:,1:,:2]-samples[:,:1,:2]
    curves = np.clip(now[:2]+changes,[0.,0.],[96.,1.])
    return np.einsum("i,ijk->jk",w,curves),float(w@bodily_cost(curves,local)),w


class Tape:
    """Only current personal pages can identify reads. At checkpoints discard detached samples."""
    def __init__(self,p,begin,end):
        self.begin = begin
        self.sensor = np.full((len(p.ids),end-begin+1,4),np.nan)
        self.sensor[:,0,:2] = np.column_stack((p.y.energy,p.s))
        self.rows = []

    def forecast(self,i,tick,local,prefix,history,personal,gains):
        d = len(prefix)
        now = self.sensor[i,tick-self.begin]
        top = [0.,0.]
        options = {}
        for path,(a,b) in history.items():
            if len(path)<=d or path[:d]!=prefix:
                continue
            val = a*gains[0]+b*gains[1]
            top[path[d]] = max(top[path[d]],val)
            options[path] = val
        if not options:
            return None
        matches = {}
        for r in personal:
            size = int(r["size"])
            if size<=d:
                continue
            start = int(r["tick"])+1-size
            if start<self.begin or start+d+H>tick:
                continue
            path = tuple(r["acts"][:size])
            if path in options:
                matches.setdefault(path,[]).append(start)
        costs = [[],[]]
        records = []
        for path,starts in matches.items():
            size = len(path)
            action = path[d]
            idx = np.array(starts)+d-self.begin
            samples = self.sensor[i,idx[:,None]+np.arange(H+1)]
            assert np.isfinite(samples[:,0]).all() and np.isfinite(samples[:,:,0:2]).all()
            curve,cost,w = estimate(samples,now,local)
            best = options[path]==top[action]
            if best:
                costs[action].append(cost)
            rec = np.zeros((),FORECAST)
            rec["id"],rec["tick"],rec["depth"],rec["size"] = i,tick,d,size
            rec["acts"][:] = -1
            rec["acts"][:size] = path
            rec["action"],rec["nsrc"] = action,len(starts)
            rec["source"][:len(starts)] = np.array(starts)+size-1
            rec["weight"][:len(starts)] = w
            rec["curve"],rec["cost"],rec["best"] = curve,cost,best
            records.append(rec)
        both = all(costs)
        for rec in records:
            rec["paired"] = both
            self.rows.append(rec[()])
        return np.array([np.mean(x) for x in costs]) if both else None

    def retain(self,m,end):
        # Include unfinished sensory tails, including the open contact segment.
        starts = np.full((len(m.own),m.own.shape[1]+1),-1,"i4")
        parts = np.full((*starts.shape,H+LIMIT,4),np.nan)
        for i in range(len(starts)):
            for j,r in enumerate([*m.own[i],m.opened[i]]):
                a = int(r["tick"])-int(r["size"])+1
                if r["size"]<=0 or a<self.begin:
                    continue
                n = min(H+int(r["size"]),end+1-a)
                starts[i,j] = a
                parts[i,j,:n] = self.sensor[i,a-self.begin:a-self.begin+n]
        return dict(sensory_start=starts,sensory=parts)


class Feeling(Continue):
    def __init__(self,p,t,m,tape,active):
        super().__init__(p,t,m)
        self.tape,self.active = tape,active
        self.base = np.zeros_like(self.prob)
        self.cost = np.full_like(self.gains,np.nan)
        self.next = 0

    def sync(self,j):
        start = self.begin-self.tape.begin
        if j>self.next:
            part = self.tape.sensor[:,start+self.next+1:start+j+1,:2]
            part[:,:,0] = self.trace[:,self.next:j,6]
            part[:,:,1] = self.trace[:,self.next:j,7]/100.
            self.next = j

    def choose(self,p,mask):
        j = self.j
        self.sync(j)
        now = self.tape.sensor[:,self.begin+j-self.tape.begin]
        now[:,2:] = p.expected
        super().choose(p,mask)
        self.base[:,j] = self.prob[:,j]
        for i in np.flatnonzero(self.phase[:,j]>=0):
            cost = self.tape.forecast(i,self.begin+j,p.tick,self.m.prefix[i],self.m.paths[i],
                                      self.m.own[i],self.gains[i,j])
            if cost is None:
                continue
            self.cost[i,j] = cost
            if self.active:
                q = adjusted(self.base[i,j],cost)
                self.prob[i,j] = q
                action = int((self.draw[i,j]>=q[:2].cumsum()).sum())
                self.op[i,j] = action if action<2 else -1
        return self.op[:,j]>=0

    def verify(self,p,stock,last,basket):
        self.sync(DAY)
        super().verify(p,stock,last,basket)
        np.testing.assert_allclose(self.prob.sum(2),self.base.sum(2),atol=1e-14)
        np.testing.assert_array_equal(self.prob[:,:,2],self.base[:,:,2])
        if not self.active:
            np.testing.assert_array_equal(self.prob,self.base)
        same = ~np.isfinite(self.cost[:,:,0])
        np.testing.assert_array_equal(self.prob[same],self.base[same])
        ready = self.phase>=0
        np.testing.assert_array_equal(self.op>=0,ready & (self.draw<self.base[:,:,:2].sum(2)))
        assert (self.prob>=0).all()
