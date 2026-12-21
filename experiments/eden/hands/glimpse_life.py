"""004-H. Same bodies, motor policy, learning and social memory. Change only the orchard."""
import json
from glimpse_base import *
from canopy_life import Garden as OriginalGarden, KID_FILES, check_kid as check_previous
from canopy_sense import observe,no_trail,MASK,accumulate,net
from neighbor_eye import visible,following,fit
from neighbor_life import restore,LagTape
from motion import scalar_draws
from glimpse_elders import advance,verify_files


def opening(dark,raised,slot,planned,near):
    if slot<QUERY:
        return (~dark)|planned|near
    return (~dark)|near|(slot>=SHADE)|(raised&(slot!=QUERY))


class Garden(OriginalGarden):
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
        eq(p.y.at,96000+600*p.tick)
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
        self.inherit(p,c,b,name,meta)

    def inherit(self,p,c,b,name,meta):
        self.c,self.b = c,b
        src = readnp(previous(c,b)/"net"/name)
        eq(src["ids"],p.ids)
        assert src["tick"]==self.begin
        self.state = {k:src[k] for k in ("w","v","trace","count")}
        self.rank = src["rank"]
        self.nobs = np.zeros_like(self.state["count"])
        self.prior = self.state["count"].copy()
        n = len(p.ids)
        self.loss = np.zeros((n,net.G))
        self.penalty = np.zeros((n,net.G,net.H))
        self.lesion = np.zeros((n,net.G,net.G))
        self.meta = meta
        self.dark = meta["dark"]
        self.partner = meta["partner"].repeat(DAY,axis=1)
        self.truth,self.schedule = layout(meta,c)
        self.near = np.zeros((n,SPAN),bool)
        self.open = np.zeros(n,bool)
        self.offered = np.zeros(n,bool)
        self.awake = np.zeros((n,SPAN),bool)
        self.dim,self.first = self.awake.copy(),self.awake.copy()
        self.actor = np.full((n,SPAN),-1,"i1")
        self.mark = self.actor.copy()
        self.opts = np.full((n,SPAN,6),-2,"i1")
        self.output = np.full((n,SPAN,3),.5)
        self.peer_prediction = np.zeros((n,SPAN,2))
        self.preference = np.zeros((n,SPAN),"f4")

    def sense(self,p,j,day):
        slot = j%CYCLE
        pos = p.y.pos
        awake = ~p.asleep
        self.awake[:,j] = awake
        # A rearrangement does not restock either feeder or release anything held.
        if slot<=QUERY:
            p.tree[:] = SITES[self.truth[:,j,None]^np.arange(2)]
        if slot==0 or slot==QUERY:
            self.offered[:] = False
        stock = np.minimum(p.stock+int(p.provision()),3)
        stock[p.y.r,day.kind] -= day.loaded
        near = self.near[:,j] = (pos==5)|(pos==19)|(stock<=0).any(1)
        # In the first part only, a close look reveals fruit for that tick.
        # The final placement resets the cover. Subsequent visits hold it up.
        self.open = opening(self.dark,self.open,slot,self.schedule[:,j],near)
        self.dim[:,j] = ~self.open
        who = self.partner[:,j]
        there = pos[who]
        look = awake&visible(pos)&visible(there)
        a = self.actor[:,j]
        m = self.mark[:,j]
        a[look] = there[look]
        m[look] = self.meta["marks"][who[look]]
        color = np.where(self.open&awake,self.truth[:,j],-1)
        x,seen = observe(pos,p.y.energy,p.s,p.y.obj,p.tick,awake,a,m,color)
        before = no_trail(self.state["w"],self.state["v"],self.state["trace"],x)
        y,masked,parts,removed = net.step(self.state,x,seen,awake,MASK,self.rank)
        self.peer_prediction[:,j] = y[:,4]
        accumulate(seen,x,y,parts,removed,self.nobs,self.loss,self.penalty,self.lesion)
        # Both colors are physically complementary. Neither the sensory input nor
        # the actuator imposes the relationship on the network's learned weights.
        if not (y[:,6,0]==-y[:,6,1]).all():
            raise AssertionError("Color predictions not complementary")
        left = self.output[:,j]
        left[awake] = np.clip(.5+.5*np.column_stack(
            (y[:,6,0],masked[:,6,0],before))[awake],0.,1.)
        self.prob,self.blind,self.now = [np.column_stack((v,1.-v)) for v in left.T]

    def store(self,folder,name,p,begin,end):
        eq(self.prior+self.nobs,self.state["count"])
        assert all(np.isfinite(v).all() for v in (*self.state.values(),self.output,self.penalty,self.lesion))
        rank = self.rank
        save(folder/"net"/name,ids=p.ids,tick=end,**self.state,rank=rank,nobs=self.nobs,
             loss=self.loss,penalty=self.penalty,lesion=self.lesion)
        save(folder/"light"/name,ids=p.ids,begin=begin,dark=self.dark,mirror=self.meta["mirror"],
             first=self.first,awake=self.awake,dim=self.dim,actor=self.actor,mark=self.mark,
             prob=self.output[...,0],blind=self.output[...,1],now=self.output[...,2],
             opts=self.opts,preference=self.preference,fertile=p.fertile(),truth=self.truth,
             partner=self.partner,near=self.near,peer_prediction=self.peer_prediction)
        # The old observers still see movement. The frosted glass hides tree removal
        # as well as fruit color. Do not create fictitious off-camera meals.
        past = readnp(previous(self.c,self.b)/"social"/name)
        assert past["tick"]==begin
        for k in ("ids","pairs","phase","marks"):
            eq(past[k],self.meta[k])
        same = np.arange(SPAN)%DAY!=DAY-1
        both = (self.actor>=0)&(following(self.actor,-1)>=0)&same[None,:]
        eq(self.partner[both],following(self.partner,-1)[both])
        move = np.where(both&(self.actor//5==2),following(self.actor)!=self.actor,-1).astype("i1")
        scene = np.broadcast_to(((np.arange(SPAN)%DAY)//36).astype("i1"),self.actor.shape)
        view = dict(mark=self.mark,actor=self.actor,scene=scene,move=move,
                    fruit=np.full_like(move,-1),both=both)
        log,memory,forecast = fit(view,begin,past)
        assert not forecast
        for k,v in memory.items():
            if k.startswith("fruit_"):
                eq(v,past[k])
        save(folder/"view"/name,ids=p.ids,begin=begin,**view,**log)
        save(folder/"social"/name,ids=p.ids,tick=end,pairs=past["pairs"],phase=past["phase"],
             marks=past["marks"],**memory)

    def commit(self,dest):
        eq(self.h,self.h0)
        row = self.finish(dest)
        self.store(dest,self.name,self.p,self.begin,self.end)
        prev = previous(self.c,self.b)
        row.update(previous_body=digest(prev/"body"/self.name),
                   previous_social=digest(prev/"social"/self.name),
                   previous_net=digest(prev/"net"/self.name),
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
        old, = [r for r in read(G.OUT/"archives.csv") if
                r["file"]==name and r["condition"]==(c if c in NATURAL else "linked")]
        check_previous(old)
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
