"""004-G. Synchronous peers, separate bodies; check and save each 24-day continuation."""
import json
from canopy_base import *
from canopy_sense import Senses
from canopy_choice import Resident
from visit_child import Children
from neighbor_life import restore, LagTape, Feeling
from yard_b import distance, mechanism
from motion import scalar_draws
from visit_baseline import CHILD_FILES
from canopy_elders import advance,verify_files

KID_FILES = (*CHILD_FILES,"net","light")


class Day(Feeling):
    def verify(self,p,stock,last,basket):
        # Feeling's static-tree checks expressed against the current physical sites.
        self.sync(DAY)
        eq(p.tick+Y["days_start"],self.begin+DAY)
        eq(p.y.at,96000+p.tick*600)
        assert p.alive.all() and (self.trace[...,6]>0).all()
        np.testing.assert_allclose(p.y.energy,p.startE+p.totalgain-p.spill-p.spent)
        use = self.op>=0
        t = self.trace
        assert not (use&(self.holding|self.full|(self.d>1)|(t[...,5]!=10))).any()
        eq(t[...,0][use],self.pos[use])
        eq(self.full[:,0],basket)
        eq(self.full[:,1:],((self.full&~self.eat)|self.drop)[:,:-1])
        eq(self.loaded.astype(int),basket.astype(int)+self.drop.sum(1)-self.eat.sum(1))
        start = use&(self.phase==0)
        cont = np.column_stack((last>=0,start[:,:-1]))
        eq(self.phase==1,cont&(self.phase>=0))
        before_op = np.column_stack((last,self.op[:,:-1]))
        eq(self.drop,cont&(before_op==self.rule[:,None])&(self.op==1-self.rule[:,None]))
        eq(self.last,np.where(start[:,-1],self.op[:,-1],-1))
        before = np.concatenate((stock[:,None,:],t[:,:-1,8:10]),axis=1)
        before = np.minimum(3,before+((np.arange(p.tick-DAY,p.tick)-p.shift)%24==0)[None,:,None])
        taken = t[...,5,None]==[11,12]
        eq(t[...,8:10],before-taken)
        assert (t[...,8:10]>=0).all()
        assert ((self.full|use)<=before[p.y.r,:,self.kind]).all()
        assert not (taken&~self.eat[...,None]&(self.pos[...,None]!=t[...,10:12])).any()
        eq(self.eat,self.full&(self.d<=1)&(t[...,5]==11+self.kind[:,None]))
        eq(t[:,:2,12],self.pre_calories)
        due = np.where(taken.any(2),np.where(t[...,5]==11+self.food_today[:,None],28,4),0)
        eq(t[:,2:,12],due[:,:-2])
        eq(p.calories,due[:,-2:])
        eq(p.tree,t[:,-1,10:12])
        np.testing.assert_allclose(self.prob.sum(2),self.base.sum(2),atol=1e-14)
        np.testing.assert_array_equal(self.prob[:,:,2],self.base[:,:,2])
        same = ~np.isfinite(self.cost[:,:,0])
        np.testing.assert_array_equal(self.prob[same],self.base[same])
        eq(use,(self.phase>=0)&(self.draw<self.base[:,:,:2].sum(2)))
        assert (self.prob>=0).all()


class Garden(Children,Senses):
    def __init__(self,seed,arm,b,c,meta):
        self.condition,self.block = c,b
        self.begin = BEGIN+b*SPAN
        self.end = self.begin+SPAN
        self.reduced = False
        self.name = name = token(seed,arm)
        self.source = src = c if c in NATURAL else "linked"
        root = previous(c,b)
        self.p = p = Days.load(root/"body"/name)
        self.t = t = readnp(root/"tool"/name)
        self.previous_tool = digest(root/"tool"/name)
        self.sight_hash = digest(COMMON/src/name)
        self.eyes = eyes = readnp(COMMON/src/name)
        assert t["body_hash"]==digest(root/"body"/name)
        assert t["observation_hash"]==self.sight_hash and (t["hide"]<0).all()
        assert p.seed==seed and p.arm==arm and p.tick+Y["days_start"]==self.begin
        assert p.mode=="steady" and p.alive.all() and p.shift==0 and p.burn==.5
        assert p.stride==8 and (p.seen>0).all()
        eq(p.ids,np.arange(len(p.ids)))
        eq(t["ids"],p.ids)
        eq(p.y.at,31027200+600*(self.begin-BEGIN))
        with np.load(root/"window"/name) as past:
            eq(past["ids"],p.ids)
            assert past["begin"]+SPAN==self.begin
            h = past["h"]
        self.m = restore(p,t,eyes,src)
        self.tape = LagTape(p,t,self.begin,self.end)
        self.logs = []
        n = len(p.ids)
        self.h0,self.h = h,h.copy()
        self.key = np.full((n,SPAN),9,"i1")
        self.raw_dir = np.full((n,SPAN),-1,"i1")
        self.mask = np.zeros((n,SPAN),"u1")
        self.chance = np.zeros((n,SPAN,4),"f4")
        self.u = scalar_draws(seed,p.ids,p.tick,SPAN)
        assert meta["begin"]==self.begin
        Senses.__init__(self,p,c,b,name,meta)

    def step(self,j):
        p = self.p
        assert 0<=j<SPAN and p.tick+Y["days_start"]==self.begin+j
        self.j = j
        k = j%DAY
        if k==0:
            self.day = Day(p,self.t,self.m,self.tape,True)
            self.start = p.stock.copy(),self.day.last.copy(),self.day.loaded.copy()
        d = self.day
        d.j = k
        d.pos[:,k] = p.y.pos
        d.holding[:,k] = (p.y.obj<0).any(1)
        d.d[:,k] = distance(p.y.pos,d.site)
        d.close = d.d[:,k]<=1
        d.full[:,k] = d.loaded
        self.sense(p,j,d)
        assert type(p) is Days
        p.__class__ = Resident
        p.instrument,p.visit = d,self
        try:
            d.trace[:,k] = z = p.step()
        finally:
            del p.instrument,p.visit
            p.__class__ = Days
        d.eat[:,k] = d.close&d.loaded&(z[:,5]==11+d.kind)
        d.loaded[d.eat[:,k]] = False
        op = d.op[:,k]
        i = np.flatnonzero((op>=0)&(d.last>=0))
        d.drop[i,k] = mechanism(d.rule[i],d.last[i],op[i])
        d.loaded[i] = d.drop[i,k]
        for r in np.flatnonzero((op>=0)|(self.m.opened["tick"]>=0)):
            self.m.update(r,self.begin+j,op[r],d.kind[r] if d.loaded[r] else -1)
        d.last[:] = np.where(d.last<0,op,-1)
        if k==DAY-1:
            d.verify(p,*self.start)
            self.t = d.state()
            self.logs.append(dict(d.raw(),base=d.base,cost=d.cost))

    def commit(self,dest):
        eq(self.h,self.h0)
        row = self.finish(dest)
        self.store(dest,self.name,self.p,self.begin,self.end)
        prev = previous(self.c,self.b)
        row.update(previous_body=digest(prev/"body"/self.name),
                   previous_social=digest(prev/"social"/self.name),
                   previous_net=digest(prev/"net"/self.name) if self.b else "",
                   code=digest(CODE))
        for key in ("net","light","view","social"):
            row[key+"_hash"] = digest(dest/key/self.name)
        return row


def check_kid(row):
    dest = folder(row["condition"],int(row["block"]))
    assert row["code"]==digest(CODE)
    for key in KID_FILES:
        assert digest(dest/key/row["file"])==row[key+"_hash"],(row["file"],key)


def child(job):
    seed,arm,b,c = job
    name = token(seed,arm)
    dest = folder(c,b)
    flag = dest/"done"/(name+".json")
    if flag.exists():
        row = json.loads(flag.read_text(encoding="utf8"))
        check_kid(row)
        return row
    if b:
        prev = json.loads((previous(c,b)/"done"/(name+".json")).read_text(encoding="utf8"))
        check_kid(prev)
    else:
        old, = [r for r in read(R.OUT/"archives.csv") if
                r["file"]==name and r["condition"]==(c if c in NATURAL else "linked")]
        check_young(old)
    v = Garden(seed,arm,b,c,readnp(file_plan(seed,b)))
    for j in range(SPAN):
        v.step(j)
    row = v.commit(dest)
    flag.parent.mkdir(parents=True,exist_ok=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(row),encoding="utf8")
    tmp.replace(flag)
    print(c,name,"period",b+1,"tick",row["tick"],flush=True)
    return row


def job(args):
    return advance(args) if len(args)==3 else child(args)


def lives(workers):
    for f in (PLAN,CODE):
        check_snapshot(f)
    if LIVED.exists():
        check_snapshot(LIVED)
        return
    adults,kids = [],[]
    for b in range(BLOCKS):
        check_snapshot(CODE)
        if b:
            check_snapshot(period(b-1)/"complete.sha256")
        anchor = period(b)/"complete.sha256"
        if anchor.exists():
            check_snapshot(anchor)
        # Start the heavier batches first. Each child batch contains all of its own neighbors.
        cj = [(*s,b,c) for c in CONDS for s in JOBS]
        aj = [(*s,b) for s in batches("all",True)]
        data = run_jobs(job,cj+aj,workers)
        k,a = data[:len(cj)],data[len(cj):]
        assert len(a)==42 and sum(int(x["n"]) for x in a)==5091
        assert len(k)==45 and all(int(x["tick"])==BEGIN+(b+1)*SPAN for x in k+a)
        for r in a:
            verify_files(r)
        for r in k:
            check_kid(r)
        adults += a
        kids += k
        if not anchor.exists():
            csvout(period(b)/"elders.csv",a)
            csvout(period(b)/"children.csv",k)
            snapshot(anchor,[CODE,period(b)/"elders.csv",period(b)/"children.csv"])
        check_snapshot(anchor)
        print("Completed",b+1,BEGIN+(b+1)*SPAN,flush=True)
    csvout(OUT/"elder_periods.csv",adults)
    csvout(OUT/"child_periods.csv",kids)
    csvout(OUT/"elders.csv",adults[-42:])
    csvout(OUT/"archives.csv",kids[-45:])
    snapshot(LIVED,[PLAN,CODE,OUT/"elder_periods.csv",OUT/"child_periods.csv",OUT/"elders.csv",
                    OUT/"archives.csv",*(period(b)/"complete.sha256" for b in range(BLOCKS))])
    check_snapshot(LIVED)
