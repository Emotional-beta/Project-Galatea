"""004-F. The same four children per household, each visiting once again."""
from collections import defaultdict
import visit_base as E
from visit_base import (np, eq, readnp, save, read, digest, check_snapshot, snapshot, csvout,
                        ROOT, DAY, token, run_jobs, JOBS, batches, SPAN, OPEN, BLOCKS, NATURAL)
from visit_world import verify_files as check_old
from visit_baseline import check_files as check_young
from neighbor_life import COMMON

BEGIN = E.END
END = BEGIN+BLOCKS*SPAN
OUT = ROOT/"results"/"reach"
PLAN = OUT/"design.sha256"
CODE = OUT/"implementation.sha256"
LIVED = OUT/"observations.sha256"
SCORED = OUT/"scores.sha256"
CONDITIONS = NATURAL+("loose","neutral")
STAND = np.isin(np.arange(25),[6,7,8,11,12,13])
ROSTER = OUT/"roster.csv"
CYCLE = 4
TRIES = OPEN//CYCLE
assert (BEGIN,END)==(132048,145872) and SPAN==3456 and TRIES==720


def period(b):
    assert 0<=b<BLOCKS
    return OUT/("period-"+str(b+1))


def seniors(b):
    return period(b)/"natural"/"elders"


def folder(c,b):
    assert c in CONDITIONS
    return period(b)/"natural"/"children"/c if c in NATURAL else period(b)/"diagnostic"/c


def prior_kid(c,b):
    return folder(c,b-1) if b else E.folder(c if c in NATURAL else "linked",BLOCKS-1)


def prior_adult(b):
    return seniors(b-1) if b else E.seniors(BLOCKS-1)


def window(seed,arm,b):
    return period(b)/"windows"/token(seed,arm)


def assign():
    grouped = defaultdict(list)
    for r in E.roster():
        grouped[r["cluster"]].append(r)
    assert len(grouped)==96
    rows = []
    for cluster,group in grouped.items():
        assert len(group)==12
        ids = sorted({r["id"] for r in group})
        assert len(ids)==4
        seed = group[0]["seed"]
        order = np.random.default_rng([404401,seed,ids[0]]).permutation(4)
        for v in group:
            b = int(order[ids.index(v["id"])])
            start = BEGIN+b*SPAN
            rows.append(dict(v,previous_block=v["block"],block=b,begin=start,shut=start+OPEN,end=start+SPAN))
    assert len(rows)==len({(r["seed"],r["arm"],r["id"]) for r in rows})==1152
    assert len({(r["elder_seed"],r["arm"],r["elder_id"],r["block"]) for r in rows})==1152
    assert sum(r["original"] for r in rows)==384
    return sorted(rows,key=lambda x:(x["seed"],x["arm"],x["id"]))


def roster():
    return [{k:v if k in ("group","arm","cluster","elder_arm","previous_arm") else int(v)
             for k,v in r.items()} for r in read(ROSTER)]


def load_origin():
    for k in ("design","implementation","baseline","visitors","observations","scores","end","supplement"):
        check_snapshot(E.OUT/(k+".sha256"))
    adults = read(E.OUT/"elders.csv")
    assert len(adults)==42 and sum(int(r["n"]) for r in adults)==5091
    for row in adults:
        check_old(row)
        assert int(row["tick"])==BEGIN
    kids = [r for r in read(E.OUT/"archives.csv") if r["condition"] in NATURAL]
    assert len(kids)==27 and all(int(r["n"])==128 for r in kids)
    for row in kids:
        check_young(row)
        assert int(row["tick"])==BEGIN and int(row["age"])==22732800
        assert digest(COMMON/row["condition"]/row["file"])==row["sight_hash"]
    return assign()


def layouts(seed,ids,b):
    # Low-order bit is the starting side of the dish. The other bit is the aperture.
    # Matching across childhoods. Never read the recipient's internal state.
    return np.stack([np.random.default_rng([404411,seed,int(i),b]).integers(
                     0,4,size=TRIES,dtype="i1") for i in ids])


def turns(seed,ids,b):
    return np.stack([np.random.default_rng([404413,seed,int(i),b]).random(TRIES) for i in ids])


def protocol():
    if not PLAN.exists():
        rows = load_origin()
        csvout(ROSTER,rows)
        files = [ROOT/k for k in ("REACH.md","reach_base.py","reach_child.py","reach_health.py",
                 "reach_plate.py","../days/daylife.py","../table/room.py","../afterwork/workshop.py",
                 "../table/config.json","../afterwork/config.json","visit_world.py","visit_base.py",
                 "visit_child.py","visit_kernel.py","visit_stats.py","visit_health.py",
                 "visit_peers.py","neighbor_eye.py","neighbor_life.py","apprentice.py","yard_b.py",
                 "sensation.py","pending.py","device.py","elder.py","../response/motion.py",
                 "../purpose/yard.py","../window/common.py","../recognize/cues.py")]
        snapshot(PLAN,[ROSTER,E.OUT/"end.sha256",E.OUT/"supplement.sha256",
                       E.OUT/"archives.csv",E.OUT/"elders.csv",E.ROSTER,*files])
    check_snapshot(PLAN)
    assert roster()==assign()
    print("Plan",len(roster()),BEGIN,END)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    protocol()
