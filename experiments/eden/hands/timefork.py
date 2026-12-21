"""A transient physical pause on the same tray, never a change to the policy."""
from lag import np,Feeling,LagTape,Days,Y,DAY,eq
from yard_b import Yard,Child,distance,mechanism,Memory
from copy import copy

W = 12
FREE = 2
KEYS = ("op","drop","eat","trace","pos","full","d","holding","phase","prob","draw")


def select(p,ix):
    # Days.select would deepcopy the observer too. The cloned observer has its own pages below.
    observer = p.instrument
    del p.instrument
    try:
        q = p.select(ix)
    finally:
        p.instrument = observer
    assert type(q) is Days and p.tick==q.tick
    for left,right in ((p,q),(p.y,q.y)):
        for k,v in vars(left).items():
            if isinstance(v,np.ndarray) and k not in ("_random","r"):
                other = getattr(right,k)
                assert not np.shares_memory(v,other)
    return q


def sliced_memory(m,ix):
    q = copy(m)
    for key in ("own","head","hide","opened","observed"):
        setattr(q,key,getattr(m,key)[ix].copy())
    # Read-only dictionaries are replaced, never updated in place by Memory.update.
    for key in ("social","paths","prefix"):
        setattr(q,key,[getattr(m,key)[i] for i in ix])
    return q


def sliced_tape(parent,ix,start):
    tape = copy(parent.tape)
    u = start-tape.begin
    tape.sensor = np.full((len(ix),u+W+1,4),np.nan)
    tape.sensor[:,:u+1] = parent.tape.sensor[ix,:u+1]
    tape.records,tape.rows = [],[]
    return tape


class Window(Feeling):
    def __init__(self,parent,p,ix,delay):
        # Short runs need arbitrary start times. The body and action rules remain those of 004-B.
        self.begin = p.tick+Y["days_start"]
        self.m = sliced_memory(parent.m,ix)
        self.tape = sliced_tape(parent,ix,self.begin)
        self.next,self.active,self.delay = 0,True,delay
        for k in ("site","kind","rule","last","loaded"):
            setattr(self,k,getattr(parent,k)[ix].copy())
        assert self.loaded.all() and (self.last<0).all()
        self.draw = parent.draw[ix,parent.j:parent.j+W].copy()
        for k in ("op","phase","d","drop","eat","full","holding","prob","need","gains",
                  "pos","trace","base","cost"):
            v = getattr(parent,k)
            fill = -1 if k in ("op","phase","d","pos") else (np.nan if k=="cost" else 0)
            setattr(self,k,np.full((len(ix),W,*v.shape[2:]),fill,dtype=v.dtype))

    def run_window(self,p):
        assert type(p) is Days and p.tick%DAY+W<=DAY
        p.__class__ = Child
        p.instrument = self
        try:
            for j in range(W):
                assert j==0 or not p.provision()
                self.j = j
                self.pos[:,j] = p.y.pos
                self.holding[:,j] = (p.y.obj<0).any(1)
                self.d[:,j] = distance(p.y.pos,self.site)
                self.full[:,j] = self.loaded
                # A covered tray is still occupied. Tree stock excludes its one fruit in Child.orient.
                self.close = (self.d[:,j]<=1)&~(self.loaded & (j<self.delay))
                self.trace[:,j] = z = p.step()
                self.eat[:,j] = self.close & self.loaded & (z[:,5]==11+self.kind)
                self.loaded[self.eat[:,j]] = False
                op = self.op[:,j]
                i = np.flatnonzero((op>=0)&(self.last>=0))
                self.drop[i,j] = mechanism(self.rule[i],self.last[i],op[i])
                self.loaded[i] = self.drop[i,j]
                for k in np.flatnonzero((op>=0)|(self.m.opened["tick"]>=0)):
                    self.m.update(k,self.begin+j,op[k],self.kind[k] if self.loaded[k] else -1)
                self.last[:] = np.where(self.last<0,op,-1)
        finally:
            del p.instrument
            p.__class__ = Days
        assert p.alive.all() and p.tick+Y["days_start"]==self.begin+W
        assert not self.eat[:,:self.delay].any()
        assert self.full[:,:self.delay].all()
        return {k:getattr(self,k) for k in KEYS}


def check_window(z,meta,delay):
    data = z["trace"]
    act = data[:,:,5]
    meals = act[:,:,None]==[11,12]
    # At all times: remaining plus eaten equals the common amount after any tick-zero provision.
    inv = data[:,:,8:10]+np.cumsum(meals,1)
    assert (inv==meta["stock"][:,None,:]).all()
    assert (data[:,:,10:12]==meta["tree"][:,None,:]).all()
    full = z["full"]
    i = np.arange(len(full))
    kind = meta["kind"]
    assert full[:,0].all()
    assert (full<=data[i,:,8+kind]+z["eat"]).all()
    eq(full[:,1:],((full&~z["eat"])|z["drop"])[:,:-1])
    assert not (full & (z["op"]>=0)).any()
    food = act==11+kind[:,None]
    eq(z["eat"],food&full&(z["d"]<=1)&(np.arange(W)>=delay))
    assert not (food&~z["eat"]&(z["pos"]!=meta["tree"][i,kind,None])).any()
    assert not (data[:,:,8:10]<0).any()
    assert (data[:,:,15]==1).all()
    eq(data[:,:2,12],meta["due"])
    due = np.where(meals.any(2),np.where(act==11+meta["fertile"][:,None],28.,4.),0.)
    eq(data[:,2:,12],due[:,:-2])
    prev = np.column_stack((meta["energy"],data[:,:-1,6]))
    eq(data[:,:,6],np.minimum(96.,prev-.5+data[:,:,12]))


class Natural(Feeling):
    # Yard.run sets close just before Days.step, before any food or tool choice is made.
    def __init__(self,p,t,m,tape,prior,validate_clone=False):
        super().__init__(p,t,m,tape,True)
        self.body = p
        self.prior = prior
        self.verify_clone = validate_clone
        self.pending_forks = []
        self.source = np.zeros_like(self.op)
        self.eligible = np.zeros_like(self.drop)

    @property
    def close(self):
        return self._near

    @close.setter
    def close(self,value):
        self._near = value
        p,j = self.body,self.j
        previous_drop = self.drop[:,j-1] if j else self.prior["drop"]
        was_outside = self.d[:,j-1]>1 if j else self.prior["outside"]
        assert (previous_drop<=self.loaded).all()
        self.source[:,j] = np.where(value&self.loaded,np.where(previous_drop,1,
                                            np.where(was_outside,2,0)),0)
        if (p.tick-p.shift)%24>24-W:
            return
        assert j+W<=DAY and p.shift==0 and p.burn==.5
        ix = np.flatnonzero(self.source[:,j])
        if not len(ix):
            return
        self.eligible[ix,j] = True
        self.sync(j)
        stock = np.minimum(3,p.stock[ix]+int(p.provision()))
        meta = dict(id=p.ids[ix],tick=np.full(len(ix),self.begin+j),source=self.source[ix,j],
                    energy=p.y.energy[ix],expected=p.expected[ix],due=p.calories[ix],
                    kind=self.kind[ix],fertile=p.fertile()[ix],belief=p.belief[ix],
                    stock=stock,tree=p.tree[ix],pressure=p.s[ix],pos=p.y.pos[ix],
                    age=p.y.at[ix],held=self.holding[ix,j])
        assert (meta["due"]>0).tolist()==(meta["expected"]>0).tolist()
        q = select(p,ix)
        alt = Window(self,q,ix,FREE).run_window(q)
        # At least one independent unchanged re-execution per day and batch.
        control = None
        if self.verify_clone or not self.pending_forks:
            q = select(p,ix)
            control = Window(self,q,ix,0).run_window(q)
        self.pending_forks.append((j,ix,meta,alt,control))

    def finish(self):
        for j,ix,meta,alt,control in self.pending_forks:
            natural = {k:getattr(self,k)[ix,j:j+W] for k in KEYS}
            if control is not None:
                for k in KEYS:
                    eq(natural[k],control[k],err_msg=k)
            check_window(natural,meta,0)
            check_window(alt,meta,FREE)
            eq(natural["trace"][:,:2,6],alt["trace"][:,:2,6])
            eq(natural["draw"],alt["draw"])
            yield dict(**meta,**{"early_"+k:v for k,v in natural.items()},
                       **{"late_"+k:v for k,v in alt.items()})
