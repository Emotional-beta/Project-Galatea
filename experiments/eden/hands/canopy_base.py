"""004-G. Independent gardens, the same pre-existing paired windows."""
from collections import defaultdict
import reach_base as R
from reach_base import (np, eq, readnp, save, read, digest, check_snapshot, snapshot, csvout,
                       ROOT, DAY, token, run_jobs, JOBS, batches, SPAN, BLOCKS, NATURAL)
from neighbor_eye import roster as peers, timetable
from neighbor_life import COMMON, Y, Days
from reach_house import verify_files as check_old
from reach_life import check_kid as check_young

OUT = ROOT/"results"/"canopy"
BEGIN = R.END
END = BEGIN+BLOCKS*SPAN
PLAN, CODE, LIVED, SCORED, AUDITED = [OUT/(key+".sha256") for key in
                                      ("design","implementation","observations","scores","end")]
CONDS = NATURAL+("separate","screen")
ROSTER = OUT/"roster.csv"
CYCLE = 24
SHADE = 20
SITES = np.array([5,19])
CYCLES = SPAN//CYCLE
assert BEGIN == 145872 and END == 1109*144 and SPAN == 24*DAY and BLOCKS == 4
assert Y["days_start"] == 94320 and BEGIN-Y["days_start"] == 51552


def period(b):
    assert 0 <= b < BLOCKS
    return OUT/("period-"+str(b+1))


def folder(c,b):
    assert c in CONDS
    return period(b)/"natural"/"children"/c if c in NATURAL else period(b)/"diagnostic"/c


def seniors(b):
    return period(b)/"natural"/"elders"


def previous(c,b):
    return folder(c,b-1) if b else R.folder(c if c in NATURAL else "linked",R.BLOCKS-1)


def file_plan(seed,b):
    return OUT/"calendar"/f"{seed}-{b}.npz"


def calendar(seed,b):
    """Two old neighbors per side. Randomize the shaded side and physical correspondence."""
    records,pairs,phase,marks = peers(seed)
    n = len(records)
    clusters = defaultdict(list)
    for i,r in enumerate(records):
        clusters[r["cluster"]].append(i)
    assert n == 128 and len(clusters) == 32
    rng = np.random.default_rng([404501,seed])
    groups = sorted(clusters.values(),key=min)
    # Eight clusters in each combination, with no information about food preferences.
    order = rng.permutation(np.arange(32)%4)
    dark = np.zeros(n,bool)
    mirror = np.zeros(n,bool)
    for a,ix in zip(order,groups):
        dark[ix] = [int(records[i]["site"]) == (11 if a%2==0 else 13) for i in ix]
        mirror[ix] = a//2
    for pair in pairs:
        eq(dark,~dark[pair])
        eq(mirror,mirror[pair])
    slot = timetable(phase,SPAN,True)[:,::DAY]
    partner = pairs[slot,np.arange(n)[:,None]]
    eq(partner[partner,np.arange(SPAN//DAY)],np.broadcast_to(np.arange(n)[:,None],partner.shape))
    # Each shaded individual's own fresh assignments also determine the paired clear
    # garden, possibly in reverse order. The independent branch changes the clear
    # garden only. At no point is a hidden bit a component of the network's input.
    alloc = np.empty((n,CYCLES),np.int8)
    separate = np.empty_like(alloc)
    for r in np.flatnonzero(dark):
        u = np.arange(CYCLES)
        who = partner[r,u//(DAY//CYCLE)]
        own = np.random.default_rng([404502,seed,int(r),b]).integers(2,size=CYCLES,dtype="i1")
        alt = np.random.default_rng([404503,seed,int(r),b]).integers(2,size=CYCLES,dtype="i1")
        alloc[r] = separate[r] = own
        alloc[who,u] = own ^ mirror[r]
        separate[who,u] = alt
    eq(alloc[dark],separate[dark])
    eq(alloc[partner.repeat(DAY//CYCLE,axis=1),np.arange(CYCLES)],alloc^mirror[:,None])
    assert np.isin(alloc,[0,1]).all() and np.isin(separate,[0,1]).all()
    return dict(ids=np.arange(n),begin=BEGIN+b*SPAN,pairs=pairs,phase=phase,marks=marks,
                dark=dark,mirror=mirror,partner=partner,alloc=alloc,separate=separate)


def assign():
    rows = []
    for seed,arm in JOBS:
        pop = calendar(seed,0)
        prev = sorted((r for r in R.roster() if r["seed"]==seed and r["arm"]==arm),key=lambda r:r["id"])
        assert len(prev)==128
        for i,r in enumerate(prev):
            assert r["id"]==i
            rows.append(dict(group=r["group"],seed=seed,arm=arm,id=i,cluster=r["cluster"],
                             elder_seed=r["elder_seed"],elder_id=r["elder_id"],
                             original=r["original"],dark=int(pop["dark"][i]),mirror=int(pop["mirror"][i]),
                             peer0=int(pop["pairs"][0,i]),peer1=int(pop["pairs"][1,i]),
                             texture=int(pop["marks"][i])))
    assert len(rows)==1152 and sum(r["dark"] for r in rows)==576
    return rows


def roster():
    return [{k:v if k in ("group","arm","cluster") else int(v) for k,v in r.items()}
            for r in read(ROSTER)]


def verify_entry():
    for k in ("design","implementation","observations","scores","end","supplement"):
        check_snapshot(R.OUT/(k+".sha256"))
    elders = read(R.OUT/"elders.csv")
    assert len(elders)==42 and sum(int(r["n"]) for r in elders)==5091
    for r in elders:
        check_old(r)
        assert int(r["tick"])==BEGIN
    kids = [r for r in read(R.OUT/"archives.csv") if r["condition"] in NATURAL]
    assert len(kids)==27
    for r in kids:
        check_young(r)
        c,name = r["condition"],r["file"]
        assert int(r["tick"])==BEGIN and int(r["age"])==31027200 and int(r["n"])==128
        assert digest(COMMON/c/name)==r["sight_hash"]
        root = previous(c,0)
        p = Days.load(root/"body"/name)
        assert p.tick+Y["days_start"]==BEGIN and p.alive.all() and p.stride==8
        assert (p.seen>0).all() and p.mode=="steady" and p.burn==.5 and p.shift==0
        eq(p.y.at,31027200)
        eq(p.tree,np.broadcast_to(SITES,p.tree.shape))
        meta = calendar(p.seed,0)
        social = readnp(root/"social"/name)
        for k in ("ids","pairs","phase","marks"):
            eq(social[k],meta[k])
        assert social["tick"]==BEGIN
    print("Day 1013 verified:",len(elders),len(kids),BEGIN,flush=True)


def design():
    calendars = [(s,b) for s,_ in JOBS[::3] for b in range(BLOCKS)]
    if not PLAN.exists():
        verify_entry()
        csvout(ROSTER,assign())
        for s,b in calendars:
            save(file_plan(s,b),**calendar(s,b))
        files = [ROOT/k for k in ("CANOPY.md","canopy_base.py","reach_base.py","reach_life.py",
             "reach_house.py","visit_child.py","visit_kernel.py","neighbor_eye.py","neighbor_life.py",
             "apprentice.py","yard_b.py","sensation.py","pending.py","follow.py","device.py","elder.py",
             "elder.json","young.json","meeting.py","episodes_b.py","visit_health.py","../days/daylife.py",
             "../days/results/diet.npz","../days/results/future.npz","../days/results/half-future.npz",
             "../window/common.py","../purpose/yard.py","../purpose/touch.py","../recognize/cues.py")]
        snapshot(PLAN,[ROSTER,*(file_plan(*job) for job in calendars),R.ROSTER,
                       R.OUT/"archives.csv",R.OUT/"elders.csv",R.OUT/"end.sha256",
                       R.OUT/"supplement.sha256",*files])
    check_snapshot(PLAN)
    assert roster()==assign()
    for s,b in calendars:
        v=readnp(file_plan(s,b))
        for k,a in calendar(s,b).items():
            eq(v[k],a)
    print("Plan",len(roster()),BEGIN,END,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    design()
