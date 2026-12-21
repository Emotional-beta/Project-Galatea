"""004-E. Fixed calendar and one visitor per household at a time."""
from collections import defaultdict
from neighbor_life import (np, eq, END as BEGIN, OUT as OLD, ROOT, DAY, read, readnp,
                           save, digest, csvout, token, run_jobs, check_snapshot, JOBS)
from meeting import snapshot, batches

OUT = ROOT/"results"/"visits"
OPEN = 20*DAY
SPAN = 24*DAY
BLOCKS = 4
END = BEGIN + SPAN*BLOCKS
CLOSE = SPAN-OPEN
PLAN = OUT/"design.sha256"
CODE = OUT/"implementation.sha256"
BASELINE = OUT/"baseline.sha256"
ADULT = OUT/"visitors.sha256"
RECORDED = OUT/"observations.sha256"
SCORED = OUT/"scores.sha256"
NATURAL = ("linked","short","split")
CONDITIONS = NATURAL+("blind","replay")
ROSTER = OUT/"roster.csv"
ELDERS = OLD/"natural"/"elders"
assert BEGIN==821*DAY and END==917*DAY and SPAN%DAY==0


def period(block):
    assert 0<=block<BLOCKS
    return OUT/("period-"+str(block+1))


def folder(condition,block):
    if condition in NATURAL:
        return period(block)/"natural"/"children"/condition
    if condition in ("blind","replay"):
        return period(block)/"diagnostic"/condition
    raise ValueError(condition)


def seniors(block):
    return period(block)/"natural"/"elders"


def visitor_file(seed,arm,block):
    return period(block)/"windows"/token(seed,arm)


def assign():
    houses = defaultdict(list)
    for row in read(OLD/"roster.csv"):
        houses[row["cluster"]].append(row)
    assert len(houses)==96
    a = []
    for group,rows in sorted(houses.items()):
        assert len(rows)==4
        rows.sort(key=lambda r:int(r["id"]))
        seed = int(rows[0]["seed"])
        assert len({(r["seed"],r["elder_seed"],r["elder_id"],r["elder_arm"]) for r in rows})==1
        blocks = np.random.default_rng([404301,seed,int(rows[0]["id"])]).permutation(BLOCKS)
        for r,b in zip(rows,blocks):
            for s,arm in JOBS:
                if s!=seed:
                    continue
                start = BEGIN+int(b)*SPAN
                a.append(dict(group=r["group"],seed=s,arm=arm,id=int(r["id"]),cluster=group,
                              elder_seed=int(r["elder_seed"]),elder_id=int(r["elder_id"]),
                              elder_arm=arm,previous_arm=r["elder_arm"],original=int(arm==r["elder_arm"]),
                              block=int(b),begin=start,shut=start+OPEN,end=start+SPAN))
    assert len(a)==1152 and len({(r["seed"],r["arm"],r["id"]) for r in a})==1152
    assert len({(r["elder_seed"],r["elder_arm"],r["elder_id"],r["block"]) for r in a})==1152
    assert sum(r["original"] for r in a)==384
    return sorted(a,key=lambda r:(r["seed"],r["arm"],r["id"]))


def roster():
    return [{k:(v if k in ("group","arm","cluster","elder_arm","previous_arm") else int(v))
             for k,v in r.items()} for r in read(ROSTER)]


def check_in():
    for label in ("design","implementation","frozen","observations","scores","end","supplement"):
        check_snapshot(OLD/(label+".sha256"))
    kids = read(OLD/"archives.csv")
    assert len(kids)==45
    for r in kids:
        c = r["condition"]
        if c not in NATURAL:
            continue
        assert int(r["tick"])==BEGIN and int(r["age"])==14438400
        for k in ("body","tool","raw","predict","view","social"):
            assert digest(OLD/"natural"/"children"/c/k/r["file"])==r[k+"_hash"]
    adults = read(OLD/"elders.csv")
    assert len(adults)==42 and sum(int(r["n"]) for r in adults)==5091
    records = assign()
    for r in adults:
        assert int(r["tick"])==BEGIN
        eyes = readnp(ELDERS/"eyes"/r["file"])
        ids = eyes["ids"]
        z = [v for v in records if v["elder_seed"]==int(r["seed"]) and v["elder_arm"]==r["arm"]]
        for x in z:
            i, = np.flatnonzero(ids==x["elder_id"])
            assert x["cluster"]==str(r["seed"])+"-"+str(min(ids[i],ids[eyes["mate"][i]]))
    return records
