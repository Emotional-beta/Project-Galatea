"""Optional recall of action effects on top of the intact P day cycle."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
NAT = ROOT/'natural'/'results'
sys.path[:0] = [str(ROOT.parent/x) for x in ('days','foresight')]
from daylife import Days, DAY, ARMS, OUT as P
from return_probe import Model, search, actual

WEEK = 7*DAY
BEGIN = 37*DAY
LIMIT = 16
# Frame tags. Non-play and unplanned play both have zero tag.
LIFE, START, ACT, THINK, HIT, FAIL = range(6)
POLICIES = ('own','flat','incidental','barrier','foil')
# Diagnostics are separate from the saved organism.
FIELDS = 'tag target proposal cost alternative draw retained'.split()


def unpack(g):
    item,cell = divmod(int(g),25)
    return item+1,cell


class Wish(Days):
    def select(self,rows):
        p = super().select(rows)
        p.__class__ = Wish
        return p

    @classmethod
    def attach(cls,arm,seed):
        p = cls.load(P/f'end-bothPause-b0500-{arm}-{seed}.npz')
        assert p.tick==30*DAY and p.burn==.5 and p.schedule=='bothPause'
        p.policy = 'own'
        n = len(p.ids)
        p.frequency = np.zeros((n,50),np.int32)
        p.origin = p.y.obj.copy()
        p.history = np.zeros((n,256,7),np.int8)
        p.head = np.zeros(n,int)
        p.target = np.full(n,-1)
        p.times = np.zeros(n,int)
        p.length = np.zeros(n,int)
        p.route = np.zeros((n,12),np.int8)
        p.left = np.zeros(n,int)
        p.last = np.full(n,-1)
        return p

    def random_thought(self):
        # Draws are independent of the K1 and physiological streams. Derive
        # each day's stream from birth identity, not position in the batch.
        day,slot = divmod(self.tick,DAY)
        if self._qday!=day:
            self._qstream = np.stack([np.random.default_rng([22841,self.seed,int(i),day])
                                      .random((DAY,4)) for i in self.ids],axis=1)
            self._qday = day
        return self._qstream[slot]

    def predict(self,r):
        end = int(self.head[r])
        ix = np.arange(max(0,end-256),end)%256
        rows = self.history[r,ix].tolist()
        return Model([(tuple(x[:3]),x[3],tuple(x[4:])) for x in rows],'count')

    def state(self,r):
        return (int(self.y.pos[r]),*self.y.obj[r].tolist())

    def remember(self,mask,before,actions,controlled):
        rows = np.flatnonzero(mask)
        # A pickup retains its source until release. A push records a new
        # source immediately. Never infer the origin of a pre-existing hold.
        after = self.y.obj
        r,j = np.nonzero(mask[:,None] & (after>=0) & (after!=before[:,1:]))
        q = after[r,j]
        prev = self.origin[r,j]
        keep = (prev>=0)&(q!=prev)
        if self.policy=='incidental':
            keep &= ~controlled[r]
        self.frequency[r[keep],25*j[keep]+q[keep]] += 1
        self.origin[r,j] = q
        self.history[rows,self.head[rows]%256] = np.column_stack((
            before[rows],np.where(actions[rows]==9,4,actions[rows]),
            self.y.pos[rows],after[rows]))
        self.head[rows] += 1

    def set_route(self,r,route):
        self.length[r] = len(route)
        self.route[r,:len(route)] = route
        self.last[r] = self.tick

    def propose(self,r,u,note):
        state = self.state(r)
        counts = self.frequency[r].copy()
        counts[[state[1],25+state[2]]] = 0
        if self.policy=='flat':
            counts = counts>0
        cdf = counts.cumsum()
        if not cdf[-1]:
            return
        g = int(np.searchsorted(cdf,u[1]*cdf[-1],side='right'))
        j,q = unpack(g)
        m = self.predict(r)
        route = search(m,state,j,q,False)
        cost = 1+len(route) if route else 0
        note[r,2:4] = g,cost
        note[r,5] = u[2]
        if not route or u[2]>=np.exp(-.10*cost):
            return
        note[r,6] = u[2]<np.exp(-.20*cost)
        if self.times[r]==0:
            # Find an experienced alternative with exactly the same forecast
            # cost for the specificity test. This does not alter the main draw.
            matches = []
            for dest in np.flatnonzero(counts[(j-1)*25:j*25]).tolist():
                if q==dest:
                    continue
                alt = search(m,state,j,dest,False)
                if len(alt)==len(route):
                    matches.append((25*(j-1)+dest,alt))
            if matches:
                other,alt = matches[int(u[3]*len(matches))]
                note[r,4] = other
                if self.policy=='foil':
                    g,route = other,alt
            if self.policy=='barrier':
                route = search(m,state,j,q,True)
        self.times[r] += 1
        self.target[r] = g
        self.left[r] = LIMIT-1
        self.set_route(r,route)
        note[r,:2] = START,g

    def pursue(self,r,draw,note):
        g = self.target[r]
        j,q = unpack(g)
        s = self.state(r)
        barrier = self.policy=='barrier' and self.times[r]==1
        note[r,1] = g
        self.left[r] -= 1
        a = 10
        if self.last[r]+1!=self.tick or not self.length[r]:
            route = search(self.predict(r),s,j,q,barrier)
            self.set_route(r,route)
            note[r,0] = THINK
            if not route:
                self.left[r] = 0
        else:
            a = int(self.route[r,0])
            self.route[r,:-1] = self.route[r,1:]
            self.length[r] -= 1
            self.last[r] = self.tick
            t = actual(s,a,tie=1 if draw[r,2]>=.5 else 2)
            if barrier and t[0]==q and t[0]!=s[0]:
                t = s
            if t==s or (a>=4 and s[j]==t[j]):
                self.length[r] = 0
            self.y.pos[r],self.y.obj[r] = t[0],t[1:]
            if a==4 and -1 not in s:
                a = 9
            note[r,0] = ACT
        if self.y.obj[r,j-1]==q:
            note[r,0] = HIT
            self.target[r] = -1
        elif not self.left[r]:
            note[r,0] = FAIL
            self.target[r] = -1
        return a

    def play(self,mask,draw):
        before = np.column_stack((self.y.pos,self.y.obj))
        actions = np.full(len(mask),10,int)
        active = mask & (self.target>=0)
        if self.tick>=BEGIN:
            u = self.random_thought()
            free = mask & ~active & (before[:,1:]>=0).all(1)
            for r in np.flatnonzero(free & (u[:,0]<.06)):
                self.propose(r,u[r],self._note)
            for r in np.flatnonzero(active):
                actions[r] = self.pursue(r,draw,self._note)
        ordinary = mask & ~active & (self.target<0)
        if ordinary.any():
            actions[ordinary] = super().play(ordinary,draw)
        self.remember(mask,before,actions,mask & ~ordinary)
        return actions[mask]

    def record(self,steps):
        # Transient logs and random caches never enter a checkpoint.
        meta = np.full((len(self.ids),steps,len(FIELDS)),-1,np.float32)
        meta[:,:,0] = 0
        self._qday = None
        self._qstream = None
        self._journal = iter(meta.transpose(1,0,2))
        try:
            trace = super().run(steps)
        finally:
            for key in ('_qday','_qstream','_note','_journal'):
                vars(self).pop(key,None)
        return trace,meta

    def step(self):
        if not hasattr(self,'_journal'):
            return self.record(1)[0][:,0]
        self._note = next(self._journal)
        return super().step()

    def run(self,steps):
        return self.record(steps)[0]
