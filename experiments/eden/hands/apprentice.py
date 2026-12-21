"""004-A. An independent Days body. Social evidence cannot write any motor history."""
from sight import XX, YY, np, recall
from device import empty, predicted, policy, mechanism, independent_draws, DAY
from daylife import Days


def lookup(pages,other):
    """First-hand estimates take precedence per combination, including empty outcomes."""
    n = len(pages)
    own = predicted(pages)
    known = np.zeros((n,2,2),bool)
    i,j = np.nonzero(pages["tick"]>=0)
    known[i,pages["first"][i,j],pages["second"][i,j]] = True
    return np.where(known[...,None],own,other)


def distance(pos,site):
    return abs(XX[pos]-XX[site])+abs(YY[pos]-YY[site])


class Child(Days):
    def orient(self):
        d,knows,available = super().orient()
        b = self.instrument
        take = b.loaded & b.close
        # Tree stock includes the basket; prevent a remote bite from an empty tree.
        knows[self.y.r,b.kind] &= self.stock[self.y.r,b.kind] > b.loaded.astype(int)
        i = np.flatnonzero(take)
        d[i,b.kind[i]] = 0
        knows[i,b.kind[i]] = True
        return d,knows,available

    def play(self,mask,draw):
        b = self.instrument
        used = b.choose(self,mask)
        if not used.any():
            return super().play(mask,draw)
        idle = mask & ~used
        action = np.full(len(mask),10,int)
        if idle.any():
            action[idle] = super().play(idle,draw)
        self.routine[used,0] += .012*(.5-self.routine[used,0])
        return action[mask]


class Test:
    def __init__(self,p,site,kind,rule,eyes):
        n = len(p.ids)
        self.site,self.kind,self.rule = site,kind,rule
        self.pages = empty(n)
        self.head = np.zeros(n,"i1")
        self.last = np.full(n,-1,"i1")
        self.loaded = np.zeros(n,bool)
        self.other,self.counts = recall(eyes)
        self.freq = self.other.copy()
        self.draw = independent_draws(p,DAY)
        self.op = np.full((n,DAY),-1,"i1")
        self.phase = self.op.copy()
        self.d = self.op.copy()
        self.drop = np.zeros((n,DAY),bool)
        self.eat = self.drop.copy()
        self.full = self.drop.copy()
        self.holding = self.drop.copy()
        self.prob = np.zeros((n,DAY,3))
        self.need = np.zeros((n,DAY))
        self.pos = self.op.copy()
        self.trace = np.empty((n,DAY,16),"f4")

    def choose(self,p,mask):
        j = self.j
        ready = self.close & mask & ~self.loaded & ~self.holding[:,j]
        r = np.flatnonzero(ready & (p.stock[p.y.r,self.kind]>0))
        if len(r):
            self.phase[r,j] = self.last[r]>=0
            e,expected = p.y.energy[r],p.expected[r].sum(1)
            self.need[r,j] = np.maximum(0.,64-e-expected)
            q = policy(self.freq[r],self.last[r],e,expected,p.belief[r])
            self.prob[r,j] = q
            code = (self.draw[r,j,None]>=q[:,:2].cumsum(1)).sum(1)
            self.op[r[code<2],j] = code[code<2]
        return self.op[:,j]>=0

    def run(self,p):
        assert type(p) is Days
        start_stock = p.stock.copy()
        start_tick = p.tick
        p.__class__ = Child
        p.instrument = self
        try:
            for j in range(DAY):
                self.j = j
                self.pos[:,j] = p.y.pos
                self.holding[:,j] = (p.y.obj<0).any(1)
                self.d[:,j] = distance(p.y.pos,self.site)
                self.close = self.d[:,j]<=1
                self.full[:,j] = self.loaded
                self.trace[:,j] = z = p.step()
                self.eat[:,j] = self.close & self.loaded & (z[:,5]==11+self.kind)
                self.loaded[self.eat[:,j]] = False
                op = self.op[:,j]
                i = np.flatnonzero((op>=0)&(self.last>=0))
                if len(i):
                    released = mechanism(self.rule[i],self.last[i],op[i])
                    self.loaded[i] = released
                    self.drop[i,j] = released
                    # First-hand memory only receives the two contacts and visible tray.
                    fruit = np.where(self.loaded[i],self.kind[i],-1)
                    self.pages[i,self.head[i]] = np.rec.fromarrays(
                        [np.full(len(i),p.tick-1),self.last[i],op[i],fruit],dtype=self.pages.dtype)
                    self.head[i] = (self.head[i]+1)%self.pages.shape[1]
                    self.freq[i] = lookup(self.pages[i],self.other[i])
                self.last[:] = np.where(self.last<0,op,-1)
        finally:
            del p.instrument
            p.__class__ = Days
        self.verify(p,start_stock,start_tick)
        return self

    def verify(self,p,start_stock,start_tick):
        eq = np.testing.assert_array_equal
        eq(p.y.at,96000+p.tick*600)
        assert p.tick == start_tick+DAY and p.alive.all()
        np.testing.assert_allclose(p.y.energy,p.startE+p.totalgain-p.spill-p.spent)
        start = (self.op>=0)&(self.phase==0)
        continuation = np.column_stack((np.zeros(len(p.ids),bool),start[:,:-1]))
        use = self.op>=0
        z = self.trace
        assert (z[...,5][use]==10).all() and (z[...,0][use]==self.pos[use]).all()
        assert not (use & (self.holding|self.full|(self.d>1))).any()
        eq(self.phase==1, continuation&(self.phase>=0))
        eq(self.drop,continuation & (np.roll(self.op,1,axis=1)==self.rule[:,None]) &
           (self.op==1-self.rule[:,None]))
        eq(self.full[:,1:],((self.full & ~self.eat)|self.drop)[:,:-1])
        eq(self.loaded.astype(int),self.drop.sum(1)-self.eat.sum(1))
        stock = z[:,:,8:10]
        prev = np.concatenate((start_stock[:,None,:],stock[:,:-1]),axis=1)
        before = np.minimum(3,prev+((np.arange(start_tick,p.tick)-p.shift)%24==0)[None,:,None])
        eq(stock,before-(z[:,:,5,None]==[11,12]))
        assert (self.full<=before[p.y.r,:,self.kind]).all()
        eats = z[...,5]==11+self.kind[:,None]
        assert not (eats & ~self.eat & (self.pos!=p.tree[p.y.r,self.kind,None])).any()
        i,j = np.nonzero(self.eat[:,:-2])
        eq(z[i,j+2,12],np.where(self.kind[i]==p.fertile()[i],28,4))
        eq(self.freq,lookup(self.pages,self.other))

    def state(self):
        return {k:getattr(self,k) for k in ("site","rule","kind","loaded","last","pages","head")}

    def raw(self):
        return {k:getattr(self,k) for k in ("op","phase","drop","eat","trace","draw","prob",
            "need","holding","full","d","pos","other","counts")}
