"""004-E. Simultaneous two-way visits, and an elder facing a prerecorded child."""
from collections import defaultdict
from copy import deepcopy
import json

from visit_base import *
from visit_child import Children
from visit_kernel import KID_KEY, projection
from common import appearance
from motion import view_key
from elder import Orchard, read_world, validate, archive
from elders_neighbors import FILES, SOURCE


def for_house(seed,arm,block):
    return [r for r in roster() if r["elder_seed"]==seed and r["arm"]==arm and r["block"]==block]


def columns(records):
    groups = defaultdict(list)
    for ix,r in enumerate(records):
        groups[r["seed"]].append((ix,r["id"]))
    for seed,pairs in groups.items():
        ix,ids = np.array(pairs).T
        yield seed,ix,ids


def blind_movie(records,arm,block):
    # A single matched child's own life without this visit. No current decision input.
    movie = np.empty((len(records),SPAN),"i1")
    manifest = read(OUT/"baseline.csv")
    for seed,ix,ids in columns(records):
        name = token(seed,arm)
        folder0 = folder("blind",block)
        r, = [r for r in manifest if r["file"]==name and r["condition"]=="blind" and
              int(r["block"])==block]
        for k in ("body","tool","window","raw"):
            assert digest(folder0/k/name)==r[k+"_hash"]
        with np.load(folder0/"raw"/name,allow_pickle=False) as z:
            eq(z["ids"][ids],ids)
            assert int(z["begin"])==BEGIN+SPAN*block
            movie[ix] = z["pos"][ids]
    return movie


class Meeting(Orchard):
    def __init__(self,p,eyes,room,device,records,block,movie=None):
        super().__init__(p,SPAN,eyes,room,device)
        idx = {int(x):i for i,x in enumerate(p.ids)}
        self.hosts = np.array([idx[r["elder_id"]] for r in records],int)
        self.partners = self.mate[self.hosts]
        assert len(set(np.r_[self.hosts,self.partners]))==len(records)*2
        assert (self.partners>=0).all()
        self.movie = movie
        self.children = []
        n = len(records)
        self.badge = np.full(len(p.ids),-1,"i1")
        for seed,ix,ids in columns(records):
            self.badge[self.hosts[ix]] = appearance(seed,ids)
            if movie is None:
                self.children.append((ix,Children(seed,p.arm,"blind",block,ids)))
        self.sky = np.full((n,SPAN),9,"i1")
        self.gaze = np.full((len(p.ids),SPAN),9,"i1")
        self.kid = np.full((n,SPAN),-1,"i1")
        self.occupied = np.zeros((n,SPAN),bool)
        assert self.begin==BEGIN+block*SPAN

    def before(self,p,act):
        super().before(p,act)
        j = p.tick-self.begin
        a,b = self.hosts,self.partners
        # Freeze the two views before either position changes. Only the old partner
        # can operate the old lamp, whose perception tape is kept separately.
        if j<OPEN:
            sky = projection(p.y.pos[a],p.y.pos[b],self.side[a],self.side[b])
            self.sky[:,j] = sky
            self.occupied[:,j] = self.view[a,j,2]>=0
        if self.movie is None:
            for ix,group in self.children:
                self.kid[ix,j] = group.p.y.pos
        else:
            self.kid[:,j] = self.movie[:,j]
        if j<OPEN:
            key = np.where((self.sky[:,j]<9)&(act[a]!=13),KID_KEY[self.kid[:,j]],9)
            self.gaze[a,j] = key
            assert not ((key<9) & self.occupied[:,j]).any()
        for ix,group in self.children:
            group.step(j,self.sky[ix,j])

    def turn(self,p,r,old):
        # Pass the projection through the original 003-B routine. Restore the
        # partner-only tape before any old partner or lamp learning takes place.
        j = p.tick-self.begin
        ix = r[self.gaze[r,j]<9]
        if not len(ix):
            return super().turn(p,r,old)
        previous = self.view[ix,j].copy()
        key = self.gaze[ix,j]
        assert (previous[:,2]<0).all() and (previous[:,1]>=0).all()
        self.view[ix,j,2] = self.badge[ix]
        self.view[ix,j,3] = key%3-1-previous[:,0]
        self.view[ix,j,4] = key//3+1+previous[:,1]
        try:
            assert (view_key(self.view[ix,j])==key).all()
            return super().turn(p,r,old)
        finally:
            self.view[ix,j] = previous

    def testimony(self):
        a,b = self.hosts,self.partners
        old = view_key(self.view[a])
        key = np.where(old<9,old,self.gaze[a])
        assert not ((old<9) & (self.gaze[a]<9)).any()
        assert (self.sky[:,OPEN:]==9).all() and (self.gaze[a,OPEN:]==9).all()
        return dict(pos=self.before_position[a],partner_pos=self.before_position[b],
                    trace=self.trace[a],partner_trace=self.trace[b],specific_op=self.op[a],
                    free=self.free[a],raw_dir=self.raw_dir[a],u=self.unif[a],p=self.probs[a],
                    key=key,old=old,gaze=self.gaze[a],sky=self.sky,kid=self.kid,h0=self.h0[a],
                    h=self.h[a],side=self.side[a],partner_side=self.side[b],partner=self.ids[b],
                    badge=self.badge[a])

    def recorded_children(self):
        n = len(self.hosts)
        out = {}
        for ix,group in self.children:
            z = group.results()
            for k in ("pos","trace","op","phase","drop","eat","holding","full","draw","prob",
                      "key","raw_dir","mask","u","chance","h0","h"):
                val = z[k]
                if k not in out:
                    out[k] = np.empty((n,)+val.shape[1:],dtype=val.dtype)
                out[k][ix] = val
        eq(out["pos"],self.kid)
        return out


def previous(seed,arm,block):
    name = token(seed,arm)
    if block:
        root = seniors(block-1)
        rec = json.loads((root/"done"/(name+".json")).read_text(encoding="utf8"))
    else:
        root = ELDERS
        rec, = [r for r in read(OLD/"elders.csv") if r["file"]==name]
    assert int(rec["tick"])==BEGIN+block*SPAN
    for k in SOURCE:
        assert digest(root/k/name)==rec[k]
    world = read_world(seed,arm,root)
    assert world[0].tick==BEGIN+block*SPAN
    return world,rec


def trial(p,t,dest,name):
    save(dest/"trial"/name,ids=p.ids,begin=t.begin,rule=t.rule,kind=t.kind,site=t.site,
         op=t.op,loaded=t.loaded,drop=t.drop,eat=t.eat,close=t.in_reach,phase=t.phase,
         pos=t.before_position,energy=t.trace[...,6],p0=t.p0,p1=t.p1,draw=t.random_tool)


def verify_files(row):
    dest = seniors(int(row["block"]))
    assert row["code"]==digest(CODE)
    for k in FILES:
        assert digest(dest/k/row["file"])==row[k]
    if int(row["visitors"]):
        assert digest(visitor_file(int(row["seed"]),row["arm"],int(row["block"])))==row["window"]


def advance(seed,arm,block):
    name = token(seed,arm)
    dest = seniors(block)
    flag = dest/"done"/(name+".json")
    if flag.exists():
        row = json.loads(flag.read_text(encoding="utf8"))
        verify_files(row)
        return row
    world,rec = previous(seed,arm,block)
    p,m,eyes,net,lamps,room,gest,dev = world
    start = p.y.at.copy()
    visits = for_house(seed,arm,block)
    path = visitor_file(seed,arm,block)
    window = ""
    if visits:
        # This copy resets at each visit. Both adult and original partner start
        # exactly where the continuous lives reached at this block boundary.
        movie = blind_movie(visits,arm,block)
        other = deepcopy(p)
        b = Meeting(other,eyes,room,dev,visits,block,movie).advance(other)
        validate(other,b,room,dev)
        alt = b.testimony()
        eq(alt["kid"],movie)
        draws = b.random_tool.copy()
        del b,other
        t = Meeting(p,eyes,room,dev,visits,block).advance(p)
        eq(t.random_tool,draws)
        live = t.testimony()
        kid = t.recorded_children()
        t.children.clear()
        for k in ("h0","side","partner","partner_side","badge"):
            eq(live[k],alt[k])
        eq(live["pos"][:,0],alt["pos"][:,0])
        eq(alt["kid"][:,0],live["kid"][:,0])
        assert p.tick==BEGIN+(block+1)*SPAN
        arrays = {pre+"_"+k:v for pre,values in (("live",live),("fixed",alt),("child",kid))
                  for k,v in values.items()}
        save(path,begin=t.begin,ids=p.ids[t.hosts],seed=[r["seed"] for r in visits],
             child=[r["id"] for r in visits],**arrays)
        window = digest(path)
    else:
        t = Orchard(p,SPAN,eyes,room,dev).advance(p)
    validate(p,t,room,dev)
    archive(world,t,dest,name)
    trial(p,t,dest,name)
    new = read_world(seed,arm,dest)
    eq(new[0].ids,p.ids)
    assert p.tick==new[0].tick==BEGIN+(block+1)*SPAN
    eq(new[0].y.at,start+600*SPAN)
    eq(new[2]["mate"],eyes["mate"])
    eq(new[2]["h"],t.h)
    for k,v in t.state_tool().items():
        eq(new[-1][k],v)
    row = dict(seed=seed,arm=arm,file=name,block=block,n=len(p.ids),tick=p.tick,
               lowest=float(t.trace[...,6].min()),unfinished=int((t.last>=0).sum()),
               loaded=int(t.basket.sum()),previous_body=rec["body"],code=digest(CODE),
               visitors=len(visits),window=window)
    row.update({k:digest(dest/k/name) for k in FILES})
    flag.parent.mkdir(parents=True,exist_ok=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(row),encoding="utf8")
    tmp.replace(flag)
    print(name,block+1,p.tick,"visits",len(visits),flush=True)
    return row


def household(job):
    return [advance(*job,b) for b in range(BLOCKS)]


def run(workers):
    for f in (PLAN,CODE,BASELINE):
        check_snapshot(f)
    if ADULT.exists():
        check_snapshot(ADULT)
        return
    rows = [r for part in run_jobs(household,batches("all",True),workers) for r in part]
    assert len(rows)==42*BLOCKS and sum(r["visitors"] for r in rows)==1152
    assert sum(r["n"] for r in rows)==5091*BLOCKS
    csvout(OUT/"elder_periods.csv",rows)
    csvout(OUT/"elders.csv",[r for r in rows if r["block"]==BLOCKS-1])
    snapshot(ADULT,[CODE,BASELINE,OUT/"elder_periods.csv",OUT/"elders.csv",
                    *(visitor_file(r["seed"],r["arm"],r["block"]) for r in rows if r["visitors"])])
    check_snapshot(ADULT)
