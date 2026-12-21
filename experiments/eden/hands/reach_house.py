"""004-F. Simultaneous two-generation table. No reference to the recipient's goals."""
import json
from reach_base import *
from reach_child import Children
from reach_plate import Plate, SLOT, AWAY, choose_shape
from visit_world import Meeting, columns, trial
from elder import Orchard, read_world, validate, archive
from device import Resident
from room import PORTAL
from elders_neighbors import FILES, SOURCE

ARM_SHAPE = (6,7,4,2)


def records_for(seed,arm,b):
    return [r for r in roster() if (r["elder_seed"],r["arm"],r["block"])==(seed,arm,b)]


class Host(Resident):
    def play(self,mask,draw):
        t = self.observer
        used = t.hand(self,mask)
        if not used.any():
            return super().play(mask,draw)
        other = mask & ~used
        chosen = np.full(len(mask),10,int)
        if other.any():
            chosen[other] = super().play(other,draw)
        self.routine[used,0] += .012*(.5-self.routine[used,0])
        return chosen[mask]


class Table(Meeting):
    Actor = Host

    def __init__(self,p,eyes,room,device,records,b,counts):
        # The array is populated from the live children's positions at the
        # beginning of each tick. The old Meeting creates no 004-E visitors.
        n = len(records)
        # Meeting's calendar is anchored at 004-E. Supply its absolute period
        # index for the constructor only. All new world times are checked below.
        super().__init__(p,eyes,room,device,records,b+E.BLOCKS,np.full((n,SPAN),-1,"i1"))
        assert self.begin==BEGIN+b*SPAN
        self.records = records
        self.wheel0 = counts.copy()
        self.wheel = counts.copy()
        assert self.wheel.shape==(len(p.ids),*ARM_SHAPE)
        self.contact = np.zeros((len(p.ids),SPAN),bool)
        self.groups = []
        self.pic = np.empty((n,TRIES),"i1")
        for seed,ix,ids in columns(records):
            child = Children(seed,p.arm,"linked",b,ids)
            dish = Plate(child,np.ones(len(ix),bool))
            self.groups.append((ix,child,dish))
            self.pic[ix] = dish.picture
        self.offered = np.zeros((n,TRIES),bool)
        self.allowed = np.zeros((n,TRIES),bool)
        self.seat = np.full((n,TRIES),-1,"i1")
        self.other = self.seat.copy()
        self.pre = np.zeros((n,TRIES,6),"i4")
        self.alone = self.pre.copy()
        self.level = np.zeros((n,TRIES))
        self.roll = turns(p.seed,p.ids[self.hosts],b)
        self.chosen = self.allowed.copy()
        self.control = self.allowed.copy()
        self.q = np.zeros((n,TRIES,4))
        self.hide = self.q.copy()
        self.base = np.zeros((n,TRIES))
        self.empty = np.zeros((n,TRIES),bool)

    def before(self,p,act):
        j = p.tick-self.begin
        h = self.hosts
        for ix,child,dish in self.groups:
            self.movie[ix,j] = child.p.y.pos
        super().before(p,act)
        if j<OPEN and j%CYCLE==0:
            self.empty[:,j//CYCLE] = (p.y.obj[h]>=0).all(1)
        for ix,child,dish in self.groups:
            # On a loading tick no command can be delivered yet. The actual
            # turn is committed only once both people have made their choices.
            cmd = self.chosen[ix,j//CYCLE] if j<OPEN else None
            dish.step(child,j,self.sky[ix,j],cmd)
            if j<OPEN and j%CYCLE==0:
                self.offered[ix,j//CYCLE] = dish.loaded[:,j]

    def hand(self,p,mask):
        j = p.tick-self.begin
        used = np.zeros_like(mask)
        if j>=OPEN or j%CYCLE:
            return used
        h = self.hosts
        k = j//CYCLE
        # Private tool opportunities, pre-existing levers and door entries
        # retain priority. Eligibility does not depend on alignment or a child.
        private = self.close[h] & ~self.basket[h] & (self.stock_at[h,j]>0)
        lever = self.flick[h,j]
        door = self.gate[h,j] & (PORTAL[p.y.pos[h]]>=0)
        ix = np.flatnonzero(self.offered[:,k] & mask[h] & self.empty[:,k] &
                            (self.sky[:,j]<6) & ~private & ~lever & ~door)
        if not len(ix):
            return used
        r = h[ix]
        a = SLOT[self.sky[ix,j]]
        c = np.minimum(self.gaze[r,j],AWAY)
        habit = self.habit[r,a,c]
        absent = self.habit[r,a,AWAY]
        rate = p.routine[r,0]
        base,q = choose_shape(habit,rate,self.wheel[r,a,c])
        _,hidden = choose_shape(absent,rate,self.wheel[r,a,AWAY])
        self.allowed[ix,k] = True
        self.seat[ix,k],self.other[ix,k] = a,c
        self.pre[ix,k],self.alone[ix,k] = habit,absent
        self.level[ix,k] = rate
        self.q[ix,k],self.hide[ix,k],self.base[ix,k] = q,hidden,base
        pic = self.pic[ix,k]
        chance = q[np.arange(len(ix)),pic]
        nonspatial = np.where(c<AWAY,q.mean(1),chance)
        u = self.roll[ix,k]
        action = u<chance
        self.chosen[ix,k] = action
        self.control[ix,k] = u<nonspatial
        self.wheel[r,a,c,pic,action.astype(int)] += 1
        self.contact[r,j] = action
        used[r] = action
        return used

    def room_data(self):
        return dict(super().room_data(),table_turn=self.contact)

    def bundle(self):
        a = self.hosts
        n = len(a)
        c = {}
        for ix,group,dish in self.groups:
            z = group.results()
            for prefix,data in (("kid",z),("dish",dish.data())):
                for key,v in data.items():
                    if key in ("begin","ids","need","gains","base","cost","d"):
                        continue
                    name = prefix+"_"+key
                    if name not in c:
                        c[name] = np.empty((n,)+v.shape[1:],v.dtype)
                    c[name][ix] = v
        eq(c["kid_pos"],self.kid)
        eq(c["dish_picture"],self.pic)
        eq(c["dish_loaded"][:,:OPEN:CYCLE],self.offered)
        assert not ((self.control^self.chosen) & (self.other==AWAY)).any()
        eq(self.wheel.sum((1,2,3,4))[a]-self.wheel0.sum((1,2,3,4))[a],self.allowed.sum(1))
        eq(self.trace[...,5][self.contact],10)
        assert not ((self.op>=0) & self.contact).any()
        assert not (self.contact & (self.hit|self.enter|(self.intent>=0))).any()
        elder = {"elder_"+k:v for k,v in self.testimony().items()}
        return dict(**elder,**c,ids=self.ids[a],begin=self.begin,
              seed=np.array([x["seed"] for x in self.records]),child=np.array([x["id"] for x in self.records]),
              allowed=self.allowed,seat=self.seat,other=self.other,pre=self.pre,alone=self.alone,
              level=self.level,roll=self.roll,chosen=self.chosen,control=self.control,q=self.q,
              hide=self.hide,base=self.base,empty=self.empty,wheel0=self.wheel0[a],wheel=self.wheel[a])


def previous(seed,arm,b):
    name = token(seed,arm)
    old = prior_adult(b)
    if b:
        r = json.loads((old/"done"/(name+".json")).read_text(encoding="utf8"))
        assert r["counter"]==digest(old/"counter"/name)
        held = readnp(old/"counter"/name)
    else:
        r, = [x for x in read(E.OUT/"elders.csv") if x["file"]==name]
    assert int(r["tick"])==BEGIN+b*SPAN
    for key in SOURCE:
        assert r[key]==digest(old/key/name)
    world = read_world(seed,arm,old)
    p = world[0]
    assert p.tick==BEGIN+b*SPAN
    if b:
        eq(held["ids"],p.ids)
        assert held["tick"]==p.tick and held["body_hash"]==r["body"]
        table = held["wheel"]
    else:
        table = np.zeros((len(p.ids),*ARM_SHAPE),"i4")
    return world,r,table


def verify_files(r):
    name,b = r["file"],int(r["block"])
    assert r["code"]==digest(CODE)
    for key in [*FILES,"counter"]:
        assert r[key]==digest(seniors(b)/key/name)
    if int(r["visitors"]):
        assert r["window"]==digest(window(int(r["seed"]),r["arm"],b))


def advance(job):
    seed,arm,b = job
    name = token(seed,arm)
    dest = seniors(b)
    flag = dest/"done"/(name+".json")
    if flag.exists():
        r = json.loads(flag.read_text(encoding="utf8"))
        verify_files(r)
        return r
    world,prev,table = previous(*job)
    p,m,eyes,net,lamps,room,gest,device = world
    start = p.y.at.copy()
    records = records_for(*job)
    win = ""
    if records:
        t = Table(p,eyes,room,device,records,b,table).advance(p)
        save(window(*job),**t.bundle())
        win = digest(window(*job))
        t.groups.clear()
        table = t.wheel
    else:
        t = Orchard(p,SPAN,eyes,room,device).advance(p)
    assert p.tick==BEGIN+(b+1)*SPAN
    validate(p,t,room,device)
    archive(world,t,dest,name)
    trial(p,t,dest,name)
    new = read_world(seed,arm,dest)
    eq(new[0].ids,p.ids)
    eq(new[0].y.at,start+SPAN*600)
    eq(new[2]["h"],t.h)
    eq(new[2]["mate"],eyes["mate"])
    for key,v in t.state_tool().items():
        eq(new[-1][key],v)
    parts = {k:digest(dest/k/name) for k in FILES}
    save(dest/"counter"/name,ids=p.ids,tick=p.tick,body_hash=parts["body"],wheel=table)
    row = dict(seed=seed,arm=arm,block=b,file=name,tick=p.tick,n=len(p.ids),visitors=len(records),
               lowest=float(t.trace[...,6].min()),unfinished=int((t.last>=0).sum()),
               loaded=int(t.basket.sum()),code=digest(CODE),previous_body=prev["body"],
               counter=digest(dest/"counter"/name),window=win,**parts)
    flag.parent.mkdir(exist_ok=True,parents=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(row),encoding="utf8")
    tmp.replace(flag)
    print("elder",name,b+1,p.tick,"visits",len(records),flush=True)
    return row
