"""004-B. World clock, playback, body, private apparatus and physical accounting."""
from meeting import np,T3,DAY,Y
from sight import FRAME, XX, YY, W, column, points
from apprentice import Days, Child, distance
from episodes_b import Memory, pack, policy
from device import independent_draws, CFG, mechanism

TEST = T3+DAY
eq = np.testing.assert_array_equal
CONDITIONS = ("linked","short","split")


def projection(rows,condition):
    early = {"linked":[6,7],"short":[],"split":[3,4]}[condition]
    x = np.zeros((len(rows),W),FRAME)
    x["tick"] = T3+np.arange(W)
    x["site"] = column(rows,"site")[:,None]
    x["wheel_x"] = column(rows,"wheel_x")[:,None]
    x["before"] = x["after"] = -1
    for i,r in enumerate(rows):
        if not r["pattern"]:
            continue
        w = int(r["wheel_x"])
        for u in range(0,W,12):
            x["after"][i,u+9:u+12] = int(r["kind"])
            x["before"][i,u+10:u+12] = int(r["kind"])
            for j,op in zip(early+[8,9],r["pattern"] if early else r["pattern"][2:]):
                c = w if op=="0" else -w
                x["contact"][i,u+j] = c
                x["travel_left" if c<0 else "travel_right"][i,u+j] = 1 if op=="0" else -1
    return x


def watch(past,film,t):
    window = (abs(YY[t.pos[:,:W]]-2)<=1) & (t.trace[:,:W,5]!=13)
    side = abs(XX[t.pos[:,:W]]-2)>1
    eyes = film.copy()
    eyes["travel_left"][side] = eyes["travel_right"][side] = -9
    eyes[~window] = np.full((),-9,FRAME)
    out = np.full(past.shape,-9,FRAME)
    for i in range(len(out)):
        row = np.concatenate((past[i],eyes[i]))
        row = row[row["tick"]>=0][-out.shape[1]:]
        out[i,:len(row)] = row
    return eyes,out,window


class Yard:
    def __init__(self,p,state,memory):
        self.m = memory
        for k in ("site","kind","rule","last","loaded"):
            setattr(self,k,state[k].copy())
        self.begin = p.tick+Y["days_start"]
        self.draw = independent_draws(p,DAY)
        self.trace = np.empty((*self.draw.shape,16),"f4")
        self.prob = np.zeros((*self.draw.shape,3))
        self.need = np.zeros_like(self.draw)
        self.gains = np.zeros((*self.draw.shape,2))
        for f in ("op","pos","d","phase"):
            setattr(self,f,np.full(self.draw.shape,-1,"i1"))
        for f in ("full","holding","eat","drop"):
            setattr(self,f,np.zeros(self.draw.shape,bool))
        # Carry a pending personal touch from the previous evening. No inferred earlier sequence.
        for i in np.flatnonzero(self.last>=0):
            self.m.update(i,self.begin-1,self.last[i],-1)

    def choose(self,p,mask):
        j = self.j
        if self.begin==T3 and j>0:
            return self.op[:,j]>=0
        ready = mask & self.close & ~self.loaded & ~self.holding[:,j]
        for i in np.flatnonzero(ready & (p.stock[p.y.r,self.kind]>0)):
            self.phase[i,j] = self.last[i]>=0
            self.need[i,j] = max(0., CFG["reserve"]-p.y.energy[i]-p.expected[i].sum())
            self.gains[i,j] = np.minimum(self.need[i,j],p.belief[i])
            q = policy(self.m.paths[i],self.m.prefix[i],self.gains[i,j])
            self.prob[i,j] = q
            code = int((self.draw[i,j]>=q[:2].cumsum()).sum())
            if code<2:
                self.op[i,j] = code
        return self.op[:,j]>=0

    def run(self,p):
        start = p.stock.copy(),self.last.copy(),self.loaded.copy()
        assert type(p) is Days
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
                self.drop[i,j] = mechanism(self.rule[i],self.last[i],op[i])
                self.loaded[i] = self.drop[i,j]
                for k in np.flatnonzero((op>=0)|(self.m.opened["tick"]>=0)):
                    self.m.update(k,self.begin+j,op[k],self.kind[k] if self.loaded[k] else -1)
                self.last[:] = np.where(self.last<0,op,-1)
        finally:
            del p.instrument
            p.__class__ = Days
        self.verify(p,*start)
        return self

    def verify(self,p,stock,last,basket):
        assert p.tick+Y["days_start"]==self.begin+DAY and p.alive.all()
        eq(p.y.at,96000+p.tick*600)
        np.testing.assert_allclose(p.y.energy,p.startE+p.totalgain-p.spill-p.spent)
        z = self.trace
        use = self.op>=0
        assert not (use & (self.holding|self.full|(self.d>1)|(z[:,:,5]!=10))).any()
        eq(z[:,:,0][use],self.pos[use])
        eq(self.full[:,0],basket)
        eq(self.full[:,1:],((self.full & ~self.eat)|self.drop)[:,:-1])
        eq(self.loaded.astype(int),basket.astype(int)+self.drop.sum(1)-self.eat.sum(1))
        start = use & (self.phase==0)
        cont = np.column_stack((last>=0,start[:,:-1]))
        eq(self.phase==1,cont & (self.phase>=0))
        prev = np.column_stack((last,self.op[:,:-1]))
        eq(self.drop,cont & (prev==self.rule[:,None]) & (self.op==1-self.rule[:,None]))
        eq(self.last,np.where(start[:,-1],self.op[:,-1],-1))
        before = np.concatenate((stock[:,None,:],z[:,:-1,8:10]),axis=1)
        before = np.minimum(3,before+((np.arange(p.tick-DAY,p.tick)-p.shift)%24==0)[None,:,None])
        eq(z[:,:,8:10],before-(z[:,:,5,None]==[11,12]))
        assert ((self.full|use)<=before[p.y.r,:,self.kind]).all()
        meals = z[:,:,5]==11+self.kind[:,None]
        assert not (meals & ~self.eat & (self.pos!=p.tree[p.y.r,self.kind,None])).any()
        i,j = np.nonzero(self.eat[:,:-2])
        eq(z[i,j+2,12],np.where(self.kind[i]==p.fertile()[i],28,4))
        if self.begin==T3:
            assert not use[:,1:].any() and (self.last<0).all() and (self.m.opened["tick"]<0).all()

    def state(self):
        return dict(own=self.m.own,head=self.m.head,opened=self.m.opened,
                    **{k:getattr(self,k) for k in ("site","rule","kind","last","loaded")})

    def raw(self):
        return {k:getattr(self,k) for k in ("op","phase","drop","eat","trace","draw","prob",
                "need","gains","holding","full","d","pos","begin")}
