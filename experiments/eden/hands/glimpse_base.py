"""004-H. Four prior views of a layout and one fresh placement, with constant provisions."""
from collections import defaultdict
import canopy_base as G
from canopy_base import (np,eq,readnp,read,save,csvout,digest,check_snapshot,snapshot,run_jobs,
                         ROOT,DAY,JOBS,token,batches,SPAN,BLOCKS,NATURAL,COMMON,Days,Y,CYCLE,
                         SHADE,SITES,CYCLES)

OUT = ROOT/"results"/"glimpse"
BEGIN = G.END
END = BEGIN+BLOCKS*SPAN
CONDS = NATURAL+("reverse","mixed")
STUDY = ("linked","reverse","mixed")
QUERY = 9
RHYTHMS = np.array([[0,1,7,8],[0,3,5,8]])
Q = .75
RULE_SEED = 404601
SCHEDULE_SEED = 404602
PLAN,CODE,LIVED,SCORED,AUDITED = [OUT/(key+".sha256") for key in
                                  ("design","implementation","observations","scores","end")]
ROSTER = OUT/"roster.csv"
PRIOR = OUT/"prior"/"record.sha256"
assert (BEGIN,END,SPAN,BLOCKS)==(159696,173520,3456,4)
assert Y["days_start"]==94320 and BEGIN-Y["days_start"]==65376
assert CYCLE==24 and CYCLES==144 and END==1205*DAY
assert np.all(RHYTHMS[:,0]==0) and np.all(RHYTHMS[:,-1]+1==QUERY)
assert np.all(RHYTHMS.sum(1)==16)


def period(b):
    assert 0<=b<BLOCKS
    return OUT/f"period-{b+1}"


def folder(c,b):
    assert c in CONDS
    return (period(b)/"natural"/"children"/c if c in NATURAL else period(b)/"diagnostic"/c)


def seniors(b):
    return period(b)/"natural"/"elders"


def previous(c,b):
    return folder(c,b-1) if b else G.folder(c if c in NATURAL else "linked",G.BLOCKS-1)


def file_plan(seed,b):
    return OUT/"calendar"/f"{seed}-{b}.npz"


def mappings(seed):
    # Block the new assignment on both old randomized factors. Two of every four
    # neighbors were screened in G; the correspondence is stable within the yard.
    members = [r for r in G.roster() if r["seed"]==seed and r["arm"]==JOBS[0][1]]
    by_house = defaultdict(list)
    for r in members:
        by_house[r["cluster"]].append(r)
    records = G.peers(seed)[0]
    strata = defaultdict(list)
    for group in by_house.values():
        assert len(group)==4 and sum(r["dark"] for r in group)==2
        ix = sorted(r["id"] for r in group)
        sides = {int(records[r["id"]]["site"]) for r in group if r["dark"]}
        assert len(sides)==1
        strata[group[0]["mirror"],next(iter(sides))].append(ix)
    flip = np.full(128,-1,"i1")
    rng = np.random.default_rng([RULE_SEED,seed])
    assert len(strata)==4
    for key in sorted(strata):
        houses = sorted(strata[key])
        assert len(houses)==8
        for bit,ids in zip(rng.permutation(np.arange(8)%2),houses):
            flip[ids] = bit
    assert (flip>=0).all() and flip.sum()==64
    return flip


def assign():
    rule = {int(s):mappings(s) for s in sorted({s for s,_ in JOBS})}
    return [dict(r,flip=int(rule[r["seed"]][r["id"]])) for r in G.roster()]


def roster():
    return [{k:v if k in ("group","arm","cluster") else int(v) for k,v in r.items()}
            for r in read(ROSTER)]


def calendar(seed,b):
    """All exposures have the same four potential placements, direction bias and final draw."""
    # Retain the old daily attendance, side, texture and facing direction only.
    fields = ("ids","begin","pairs","phase","marks","partner","dark","mirror")
    old = G.calendar(seed,G.BLOCKS+b)
    meta = {k:old[k] for k in fields}
    assert meta["begin"]==BEGIN+b*SPAN
    flip = mappings(seed)
    dark,mirror = meta["dark"],meta["mirror"]
    partner = meta["partner"].repeat(DAY//CYCLE,axis=1)
    eq(flip[partner],np.broadcast_to(flip[:,None],partner.shape))
    t = np.arange(CYCLES)
    draws = np.full((128,CYCLES,5),-1,"i1")
    rhythm,dominant,mixed = [np.full((128,CYCLES),-1,"i1") for _ in range(3)]
    for i in np.flatnonzero(dark):
        other = partner[i]
        streams = [np.random.default_rng([SCHEDULE_SEED,seed,int(i),b,h]) for h in range(4)]
        rhythm[i],dominant[i],mixed[i] = (s.integers(2,size=CYCLES,dtype="i1") for s in streams[:3])
        draws[i] = dominant[i,:,None] ^ (streams[3].random((CYCLES,5))>=Q)
        rhythm[other,t] = rhythm[i]
        mixed[other,t] = mixed[i]
        dominant[other,t] = dominant[i]^mirror[i]
        draws[other,t] = draws[i]^mirror[i]
    for a in (draws,rhythm,dominant,mixed):
        assert np.isin(a,[0,1]).all()
    eq(draws[partner,t],draws^mirror[:,None,None])
    return dict(meta,flip=flip,draws=draws,rhythm=rhythm,dominant=dominant,mixed=mixed)


def source(meta,c):
    """Only physical placement reads this. No source flag becomes a sensation."""
    assert c in CONDS
    return (meta["mixed"] if c=="mixed" else
            meta["rhythm"] ^ meta["flip"][:,None] ^ int(c=="reverse")).astype(bool)


def layout(meta,c):
    """Compute both yards' orientations and the four moments at which fruit is exposed."""
    renewal = source(meta,c)
    v = meta["draws"]
    times = RHYTHMS[meta["rhythm"]]
    truth = np.broadcast_to(v[:,:,4,None],(*renewal.shape,CYCLE)).copy()
    sight = np.zeros_like(truth,dtype=bool)
    for j in range(QUERY):
        k = (times<=j).sum(2)-1
        truth[:,:,j] = np.take_along_axis(v,(k*renewal)[...,None],axis=2)[...,0]
        sight[:,:,j] = (times==j).any(2)
    eq(sight.sum(2),4)
    return truth.reshape(len(v),-1),sight.reshape(len(v),-1)


def verify_entry():
    from canopy_seal import verify
    verify(archives=True)
    kids = [r for r in read(G.OUT/"archives.csv") if r["condition"] in NATURAL]
    assert len(kids)==27
    for r in kids:
        c,name = r["condition"],r["file"]
        assert r["sight_hash"]==digest(COMMON/c/name)
        start = previous(c,0)
        p = Days.load(start/"body"/name)
        assert p.tick==65376 and p.alive.all() and p.stride==8 and p.mode=="steady"
        eq(p.y.at,39321600)
        assert p.shift==0 and p.burn==.5 and (p.seen>0).all()
        state = readnp(start/"net"/name)
        assert state["tick"]==BEGIN and state["w"].shape==(128,24,29)
        assert state["v"].shape==(128,14,25) and (state["count"]>0).all()
        with np.load(start/"light"/name) as last:
            eq(p.tree,SITES[last["truth"][:,-1,None]^np.arange(2)])
        prior_map = readnp(G.file_plan(p.seed,3))
        with np.load(start/"social"/name) as s:
            assert s["tick"]==BEGIN
            for k in ("ids","pairs","phase","marks"):
                eq(s[k],prior_map[k])
    print("Previous lives verified: day 1109, tick",BEGIN,flush=True)


def design():
    from canopy_seal import LOCK as origin
    check_snapshot(PRIOR)
    keys = [(s,b) for s in sorted({s for s,_ in JOBS}) for b in range(BLOCKS)]
    if not PLAN.exists():
        verify_entry()
        csvout(ROSTER,assign())
        for seed,b in keys:
            save(file_plan(seed,b),**calendar(seed,b))
        snapshot(PLAN,[PRIOR,origin,G.PLAN,G.CODE,G.LIVED,G.AUDITED,G.ROSTER,
                      G.OUT/"archives.csv",G.OUT/"elders.csv",ROSTER,
                      ROOT/"GLIMPSE.md",ROOT/"glimpse_base.py",*(file_plan(*job) for job in keys)])
    check_snapshot(PLAN)
    assert roster()==assign()
    for key in keys:
        old = readnp(file_plan(*key))
        for k,v in calendar(*key).items():
            eq(v,old[k])
    print("Plan",len(roster()),BEGIN,END,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    design()
