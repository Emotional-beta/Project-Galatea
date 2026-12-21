"""Same-state, first-bout resampling. The lived day never receives a fork result."""
from timefork import (np, W, KEYS, Window, select, sliced_memory, sliced_tape,
                      Feeling, DAY, Y, eq)


class Attempt(Window):
    def __init__(self,parent,p,ix,redraw):
        self.begin = p.tick+Y["days_start"]
        self.m = sliced_memory(parent.m,ix)
        self.tape = sliced_tape(parent,ix,self.begin)
        self.next,self.active,self.delay = 0,True,0
        for k in ("site","kind","rule","last","loaded"):
            setattr(self,k,getattr(parent,k)[ix].copy())
        assert not self.loaded.any() and (self.last<0).all()
        assert all(not a for a in self.m.prefix)
        self.draw = parent.draw[ix,parent.j:parent.j+W].copy()
        self.extra = None
        if redraw:
            self.extra = np.stack([np.random.default_rng([404081,int(p.seed),int(i),
                                                           self.begin]).random(4) for i in p.ids])
            # Condition only on engagement, before consulting the first action.
            mass = parent.prob[ix,parent.j,:2].sum(1)
            assert (mass>0).all()
            self.draw[:,0] = np.minimum(self.extra[:,0]*mass,np.nextafter(mass,0.))
            self.live = np.ones(len(ix),bool)
        for k in ("op","phase","d","drop","eat","full","holding","prob","need","gains",
                  "pos","trace","base","cost"):
            v = getattr(parent,k)
            fill = -1 if k in ("op","phase","d","pos") else (np.nan if k=="cost" else 0)
            setattr(self,k,np.full((len(ix),W,*v.shape[2:]),fill,dtype=v.dtype))

    def choose(self,p,mask):
        j = self.j
        if self.extra is not None and 0<j<4:
            self.live &= (self.op[:,j-1]>=0)&~self.drop[:,j-1]
            self.draw[self.live,j] = self.extra[self.live,j]
        return super().choose(p,mask)


def verify(z,m):
    data,op,full,eat = (z[k] for k in ("trace","op","full","eat"))
    act = data[:,:,5]
    meals = act[:,:,None]==[11,12]
    eq(data[:,:,8:10]+meals.cumsum(1),np.repeat(m["stock"][:,None,:],W,1))
    assert (data[:,:,10:12]==m["tree"][:,None,:]).all()
    i,kind = np.arange(len(full)),m["kind"]
    assert not full[:,0].any() and (op[:,0]>=0).all()
    assert (full<=data[i,:,8+kind]+eat).all()
    eq(full[:,1:],((full&~eat)|z["drop"])[:,:-1])
    assert not ((op>=0)&(full|z["holding"]|(z["d"]>1)|(act!=10))).any()
    food = act==11+kind[:,None]
    eq(eat,food&full&(z["d"]<=1))
    for k in (0,1):
        assert not (meals[:,:,k]&~eat&(z["pos"]!=m["tree"][:,k,None])).any()
    assert (data[:,:,8:10]>=0).all() and (data[:,:,15]==1).all()
    eq(data[:,:2,12],m["due"])
    due = np.where(meals.any(2),np.where(act==11+m["fertile"][:,None],28.,4.),0.)
    eq(data[:,2:,12],due[:,:-2])
    prev = np.column_stack((m["energy"],data[:,:-1,6]))
    eq(data[:,:,6],np.minimum(96.,prev-.5+data[:,:,12]))
    code = (z["draw"][:,:,None]>=z["prob"][:,:,:2].cumsum(2)).sum(2)
    eq(op,np.where((z["phase"]>=0)&(code<2),code,-1))


class Natural(Feeling):
    def __init__(self,p,t,m,tape,prior):
        super().__init__(p,t,m,tape,True)
        self.body,self.prior = p,prior
        self.pending_forks = []
        self.source = np.zeros_like(self.drop)
        self.eligible = np.zeros_like(self.drop)

    @property
    def close(self):
        return self._near

    @close.setter
    def close(self,value):
        self._near = value
        self.before = self.body.stock.copy()

    def choose(self,p,mask):
        used = super().choose(p,mask)
        j = self.j
        prev = self.op[:,j-1] if j else self.prior
        self.source[:,j] = used & (prev<0)
        if p.tick%24>24-W:
            return used
        ix = np.flatnonzero(self.source[:,j])
        if not len(ix):
            return used
        assert (self.phase[ix,j]==0).all() and j+W<=DAY and p.shift==0 and p.burn==.5
        self.eligible[ix,j] = True
        meta = dict(id=p.ids[ix],tick=np.full(len(ix),self.begin+j),energy=p.y.energy[ix],
                    expected=p.expected[ix],due=p.calories[ix],kind=self.kind[ix],
                    fertile=p.fertile()[ix],belief=p.belief[ix],stock=p.stock[ix],
                    tree=p.tree[ix],pressure=p.s[ix],pos=p.y.pos[ix],age=p.y.at[ix])
        eq(meta["due"]>0,meta["expected"]>0)
        # Days.step has provisioned but has not executed the sampled action.
        # Restore pre-step stock so both copies apply that provision exactly once.
        q = select(p,ix)
        q.stock[:] = self.before[ix]
        copy = q.select(np.arange(len(ix)))
        control = Attempt(self,copy,ix,False).run_window(copy)
        alt = Attempt(self,q,ix,True).run_window(q)
        self.pending_forks.append((j,ix,meta,alt,control))
        return used

    def finish(self):
        for j,ix,meta,alt,control in self.pending_forks:
            natural = {k:getattr(self,k)[ix,j:j+W] for k in KEYS}
            for k in KEYS:
                eq(natural[k],control[k],err_msg=k)
            for z in (natural,alt):
                verify(z,meta)
            eq(natural["prob"][:,0],alt["prob"][:,0])
            eq(natural["trace"][:,:2,6],alt["trace"][:,:2,6])
            live = np.ones(len(ix),bool)
            for t in range(1,W):
                live &= (alt["op"][:,t-1]>=0)&~alt["drop"][:,t-1]&(t<4)
                eq(natural["draw"][~live,t],alt["draw"][~live,t])
            yield dict(**meta,**{"main_"+k:v for k,v in natural.items()},
                       **{"alt_"+k:v for k,v in alt.items()})
