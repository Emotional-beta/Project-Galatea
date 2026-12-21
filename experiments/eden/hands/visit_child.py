"""004-E. Continue one child cohort one world tick at a time."""
from visit_base import (OLD, BEGIN, DAY, SPAN, OPEN, BLOCKS, CONDITIONS, folder,
                        np, eq, token, digest, readnp, save)
from neighbor_life import COMMON, Y, Days, restore, LagTape, Feeling, checkpoint, ROW, H
from yard_b import Child, distance, mechanism
from daylife import D
from motion import scalar_draws
from visit_kernel import CENTER, WIDTH, child_turn


class Visitor(Child):
    def play(self,mask,draw):
        # K1 has already applied the hand, sensory and habit effects of this move.
        act = super().play(mask,draw)
        moving = np.flatnonzero(act < 4)
        if len(moving):
            rows = np.flatnonzero(mask)[moving]
            act[moving] = self.visit.turn(rows,act[moving].astype("i1"))
        return act


class Children:
    def __init__(self,seed,arm,condition,block,ids=None):
        assert condition in CONDITIONS and 0 <= block < BLOCKS
        self.condition,self.block = condition,block
        self.begin = BEGIN+block*SPAN
        self.end = self.begin+SPAN
        self.reduced = ids is not None
        name = self.name = token(seed,arm)
        src = self.source = "linked" if condition in ("blind","replay") else condition
        # A new visitor has lived through all prior periods with the window closed.
        prior = folder("blind" if self.reduced else condition,block-1) if block else (
            OLD/"natural"/"children"/src)
        p = Days.load(prior/"body"/name)
        t = readnp(prior/"tool"/name)
        self.previous_tool = digest(prior/"tool"/name)
        self.sight_hash = digest(COMMON/src/name)
        eyes = readnp(COMMON/src/name)
        assert t["body_hash"]==digest(prior/"body"/name)
        assert t["observation_hash"]==self.sight_hash and (t["hide"]<0).all()
        assert p.seed==seed and p.arm==arm and p.tick+Y["days_start"]==self.begin
        assert p.mode=="steady" and p.alive.all() and p.shift==0 and p.burn==.5
        eq(p.ids,np.arange(len(p.ids)))
        eq(p.y.at,14438400+600*(self.begin-BEGIN))
        if self.reduced:
            ids = np.asarray(ids,dtype=int)
            p = p.select(ids)
            t,eyes = ({k:v[ids] if v.ndim else v for k,v in data.items()}
                      for data in (t,eyes))
        self.p,self.t,self.eyes = p,t,eyes
        self.m = restore(p,t,eyes,src)
        self.tape = LagTape(p,t,self.begin,self.end)
        self.logs = []
        n = len(p.ids)
        self.h0 = np.zeros((n,9,4),"i4")
        if block and not self.reduced:
            with np.load(prior/"window"/name) as past:
                eq(past["ids"],p.ids)
                assert past["begin"]+SPAN==self.begin
                self.h0[:] = past["h"]
        self.h = self.h0.copy()
        self.key = np.full((n,SPAN),9,"i1")
        self.raw_dir = np.full((n,SPAN),-1,"i1")
        self.mask = np.zeros((n,SPAN),"u1")
        self.chance = np.zeros((n,SPAN,4),"f4")
        self.u = scalar_draws(seed,p.ids,p.tick,SPAN)

    def turn(self,rows,raw):
        j = self.j
        pos = self.day.pos[rows,self.day.j]
        key = self.key[rows,j]
        action,mask,prob = child_turn(pos,self.p.y.bin[rows],raw,self.u[rows,j],
                                      key,self.h[rows])
        self.raw_dir[rows,j] = raw
        self.mask[rows,j] = mask
        self.chance[rows,j] = prob
        self.p.y.pos[rows] = D[pos,action]
        learn = (key<9) & (WIDTH[mask]>=2)
        self.h[rows[learn],key[learn],action[learn]] += 1
        return action

    def step(self,j,sky):
        """Split Yard.run at the tick boundary while retaining its daily checks."""
        p = self.p
        assert 0<=j<SPAN and p.tick+Y["days_start"]==self.begin+j
        self.j = j
        k = j%DAY
        if k==0:
            self.day = Feeling(p,self.t,self.m,self.tape,True)
            self.start = p.stock.copy(),self.day.last.copy(),self.day.loaded.copy()
        b = self.day
        b.j = k
        b.pos[:,k] = p.y.pos
        b.holding[:,k] = (p.y.obj<0).any(1)
        b.d[:,k] = distance(p.y.pos,b.site)
        b.close = b.d[:,k]<=1
        b.full[:,k] = b.loaded
        if j<OPEN and (self.reduced or self.condition!="blind"):
            self.key[:,j] = np.where(CENTER[p.y.pos],sky,9)
        assert type(p) is Days
        p.__class__ = Visitor
        p.instrument,p.visit = b,self
        try:
            b.trace[:,k] = z = p.step()
        finally:
            del p.instrument,p.visit
            p.__class__ = Days
        # Sleepers bypass play, so no direction read has occurred for them.
        self.key[z[:,5]==13,j] = 9
        b.eat[:,k] = b.close & b.loaded & (z[:,5]==11+b.kind)
        b.loaded[b.eat[:,k]] = False
        op = b.op[:,k]
        i = np.flatnonzero((op>=0)&(b.last>=0))
        b.drop[i,k] = mechanism(b.rule[i],b.last[i],op[i])
        b.loaded[i] = b.drop[i,k]
        for r in np.flatnonzero((op>=0)|(self.m.opened["tick"]>=0)):
            self.m.update(r,self.begin+j,op[r],b.kind[r] if b.loaded[r] else -1)
        b.last[:] = np.where(b.last<0,op,-1)
        if k==DAY-1:
            b.verify(p,*self.start)
            self.t = b.state()
            self.logs.append(dict(b.raw(),base=b.base,cost=b.cost))

    def window(self):
        return dict(key=self.key,raw_dir=self.raw_dir,mask=self.mask,chance=self.chance,
                    u=self.u,h0=self.h0,h=self.h)

    def results(self):
        assert self.p.tick+Y["days_start"]==self.end and self.p.alive.all()
        z = {k:np.concatenate([d[k] for d in self.logs],axis=1)
             for k in self.logs[0] if k!="begin"}
        return dict(ids=self.p.ids,begin=self.begin,**z,**self.window())

    def finish(self,folder):
        assert not self.reduced
        p,m,t,end,name = self.p,self.m,self.t,self.end,self.name
        eq(p.y.at,14438400+600*(end-BEGIN))
        z = self.results()
        window = {k:z.pop(k) for k in self.window()}
        rows = np.array(self.tape.records,dtype=ROW)
        if len(rows):
            assert rows["tick"].min()>=self.begin and rows["tick"].max()<end
            used = np.arange(rows["source"].shape[1])<rows["nsrc"][:,None]
            assert (rows["nsrc"]>0).all()
            assert ((rows["source"]+1-rows["size"][:,None]+rows["depth"][:,None]+H
                     <=rows["tick"][:,None])|~used).all()
            np.testing.assert_allclose(rows["weight"].sum(1),1.,atol=2e-7)
        body_hash = checkpoint(p,folder/"body"/name)
        retained = self.tape.retain(m,end)
        save(folder/"tool"/name,ids=p.ids,tick=end,local_tick=p.tick,body_hash=body_hash,
             observation_hash=self.sight_hash,hide=m.hide,**t,**retained)
        save(folder/"raw"/name,**z)
        save(folder/"predict"/name,ids=p.ids,begin=self.begin,rows=rows)
        save(folder/"window"/name,ids=p.ids,begin=self.begin,**window)
        saved = readnp(folder/"tool"/name)
        body = Days.load(folder/"body"/name)
        m2 = restore(body,saved,self.eyes,self.source)
        assert m2.prefix==m.prefix and m2.paths==m.paths
        LagTape(body,saved,end,end)
        for k,v in (t|retained).items():
            eq(saved[k],v)
        return dict(file=name,condition=self.condition,block=self.block,seed=int(p.seed),
                    arm=p.arm,source=self.source,n=len(p.ids),tick=end,age=int(p.y.at[0]),
                    minimum=float(z["trace"][:,:,6].min()),loaded=int(t["loaded"].sum()),
                    unfinished=int((t["last"]>=0).sum()),open_memory=int((m.opened["tick"]>=0).sum()),
                    paths=len(rows),body_hash=body_hash,tool_hash=digest(folder/"tool"/name),
                    raw_hash=digest(folder/"raw"/name),predict_hash=digest(folder/"predict"/name),
                    window_hash=digest(folder/"window"/name),sight_hash=self.sight_hash,
                    previous_tool=self.previous_tool)
