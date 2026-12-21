"""python -B replay.py --pilot | python -B replay.py [seed ...]"""
import csv
import os
import sys
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"eden"/"meadow"))
from meadow import BASE, CFG, DAY, G, LENGTH, RAW, Meadow, habitat, np
import audit

OLD = (12908,15311,12307)
NEW = (38127,38157,38183,38201)
CACHE = HERE/"cache"
equal = np.testing.assert_array_equal
assert DAY == 144 and LENGTH == 2016
sky = np.array(list(habitat._SKY), int)
ticks = np.arange(2*LENGTH+1)
WEATHER = sky[(ticks//24+ticks//(7*DAY)) % 42]

# Independent reach table by Manhattan distance and physical slot order.
objects = (np.array(CFG["centers"])[:,None]+CFG["offsets"]).reshape(-1,2)
cell, item = np.where(abs(G.X[:,None]-objects[:,0])+abs(G.Y[:,None]-objects[:,1])<=1)
SITE = np.full(len(G.X),-1)
SITE[cell] = item//4
equal(SITE[cell],item//4)
SLOTS = np.full((len(G.X),2),-1)
SLOTS[cell, np.r_[False,cell[1:]==cell[:-1]].astype(int)] = item%4


class Observed(Meadow):
    def play(self,mask,draw):
        y = self.y
        t = self.tick-self.record_start
        r = np.flatnonzero(mask & (SITE[y.pos]>=0) & (y.obj>=0).all(1))
        if len(r):
            here = y.pos[r,None]
            obstacles = np.column_stack((y.obj[r],y.bin[r]))
            clear = (abs(G.X[here]-G.X[obstacles])+abs(G.Y[here]-G.Y[obstacles])>1).all(1)
            r = r[clear]
        if not len(r):
            action = super().play(mask,draw)
            assert (self.log[:,t] == -1).all()
            return action

        site = SITE[y.pos[r]]
        slots = SLOTS[y.pos[r]]
        both = slots[:,1]>=0
        a,b = self.layout[r[:,None],slots].T
        b = np.where(both,b,-1)

        def mass(h):
            hidden = np.tanh(np.einsum("ni,nij->nj",h,y.m[r,:4])+y.m[r,4])
            score = (hidden*y.v[r,:8]).sum(1)+y.v[r,8]
            # sigmoid(s)-.5 = tanh(s/2)/2
            return np.where(h[:,3]==0,1.,np.exp(np.tanh(score/2)*2.5/.48))

        w = mass(y.memory[r,0,4])
        wa = mass(self.finger[r,site,a])
        wb = np.where(both,mass(self.finger[r,site,b]),0.)
        total = 4*w+wa+wb
        count = 5+both
        explore = .06/count
        pm = .94*w/total+explore
        pa = .94*wa/total+explore
        pb = np.where(both,.94*wb/total+explore,0.)
        assert (abs(4*pm+pa+pb-1)<1e-14).all()
        # Compare the first original draw to the inverse-logit threshold.
        cutoff = .05+.9*total/(count+total)
        active = draw[r,0] < 1/(1+(1-cutoff)/cutoff*np.exp(-4.15*self.routine[r,0]))
        u = draw[r,1]
        move = active & (u<=4*pm)
        pick = active & ~move
        chosen = np.where(pick,np.where(both & (u>1-pb),b,a),-1)
        expected = np.where(move,np.ceil(u/pm).astype(int).clip(1,4)-1,10)
        record = both & pick
        self.prob[r[record],t] = (pa/(pa+pb))[record]
        action = super().play(mask,draw)
        log = self.log[:,t]
        assert np.count_nonzero(log[:,0]>=0)==len(r)
        assert (log[r,:4]==np.column_stack((site,a,b,chosen))).all()
        assert (action[np.searchsorted(np.flatnonzero(mask),r)]==expected).all()
        return action


def source(seed):
    if seed in OLD:
        return RAW
    assert seed in NEW
    folder = HERE.parent/"round2"/"generated"/str(seed)
    with (folder/"verified.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["stream"]=="original"]
    assert sorted(r["arm"] for r in rows)==sorted(CFG["arms"])
    assert all(int(r["seed"])==seed and r["alive"]==r["n"]=="256"
               and int(r["tick"])==100*DAY for r in rows)
    return folder/"original"


def replay(seed,arm,pilot,identity):
    token = f"{arm}-{seed}.npz"
    p = Observed.load(source(seed)/("end100-"+token))
    assert (p.seed,p.arm,p.mode,p.tick,p.width,p.burn)==(seed,arm,"steady",100*DAY,53,.5)
    assert len(np.unique(p.ids))==len(p.ids)==256 and p.alive.all()
    if pilot:
        p = p.select(np.arange(8))
    p.expand(61)
    p.layout = np.roll(p.layout,2,axis=1)
    assert (np.sort(p.layout)==np.arange(4)).all()
    if identity is not None:
        equal(p.ids,identity[0])
        equal(p.layout,identity[1])
    n = len(p.ids)
    q = p.select(np.arange(n))
    q.record_start = q.tick
    q.log = np.full((n,LENGTH,5),-1,"i1")
    q.scene = np.empty((n,LENGTH,4,4),"u1")
    q.prob = np.full((n,LENGTH),np.nan,dtype=np.float64)
    z = q.run(LENGTH)
    assert q.tick==114*DAY and q.alive.all() and (q.death==-1).all()
    act,prev = audit.body(p,q,z)
    r,t = audit.choices(p,z,q.log,act,prev)
    audit.courtyard(p,q,q.scene,q.log,r,t,WEATHER)
    wanted = (q.log[:,:,3]>=0)&(q.log[:,:,2]>=0)
    equal(np.isnan(q.prob),~wanted)
    assert ((q.prob[wanted]>0)&(q.prob[wanted]<1)).all()
    if seed in OLD:
        with np.load(RAW/("swap-"+token)) as f:
            equal(f["first"],p.tick-BASE)
            for k,v in (("ids",p.ids),("layout",p.layout),("start",p.y.pos),
                        ("trace",z),("note",q.log),("state",q.scene)):
                equal(f[k][:n],v)
        saved = Meadow.load(RAW/("swap114-"+token))
        equal(saved.finger[:n],q.finger)
        for k in ("m","u","v","memory"):
            equal(getattr(saved.y,k)[:n],getattr(q.y,k))
    if not pilot:
        CACHE.mkdir(exist_ok=True)
        final = CACHE/("swap-"+token)
        temp = final.with_suffix(".tmp.npz")
        np.savez_compressed(temp,ids=p.ids,note=q.log,prob=q.prob,
                            start_finger=p.finger,end_finger=q.finger)
        temp.replace(final)
    return p.ids,p.layout


if __name__=="__main__":
    assert __debug__
    pilot = sys.argv[1:]==["--pilot"]
    start = perf_counter()
    for seed in ((OLD[0],) if pilot else tuple(map(int,sys.argv[1:])) or OLD+NEW):
        ident = None
        for arm in (CFG["arms"][:1] if pilot else CFG["arms"]):
            ident = replay(seed,arm,pilot,ident)
            print(seed,arm,len(ident[0]),round(perf_counter()-start,2),"s cumulative",flush=True)
