"""004-A: continue elders on the original clock. One-way lines of sight."""
from device import ROOT, Orchard, DAY, np
from elder import checked, read_world, validate, archive, OUT as OLD
from g_life import (batches,token,save,csvout,digest,run_jobs,snapshot,check_snapshot)
from entry import PARTS
from pathlib import Path
from collections import defaultdict
import argparse
import json
import csv

Y = json.loads((ROOT/"young.json").read_text(encoding="utf8"))
OUT = ROOT/"results"/"young"
MAIN = OUT/"natural"/"elders"
ASSIGN = OUT/"assignment.csv"
LOCK = OUT/"design.sha256"
T0,T1,T2,T3 = (Y[k] for k in ("elder_begin","watch_begin","test_begin","end"))
assert (T0,T1,T2,T3) == tuple(d*DAY for d in (653,658,659,660))
assert Y["birth"]+160 == Y["days_start"] == T1-3*DAY
assert T3-T0==7*DAY


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def assign():
    pool = defaultdict(list)
    for r in read(OLD/"people-all.csv"):
        if r["branch"]=="main" and r["master"]=="1" and r["group"] in ("initial","replication"):
            key = (int(r["seed"]),min(int(r["id"]),int(r["mate"])))
            pool[key].append(r)
    rng = np.random.default_rng(Y["layout_seed"])
    available = set(pool)
    for seed in Y["seeds"]:
        group = "initial" if seed==Y["seeds"][0] else "replication"
        ids = iter(rng.permutation(Y["n"]))
        for rule in (0,1):
            options = [k for k in sorted(available) if any(
                int(r["rule"])==rule and r["group"]==group for r in pool[k])]
            for idx in rng.choice(len(options),16,replace=False):
                key = options[idx]
                available.remove(key)
                matches = [r for r in pool[key] if int(r["rule"])==rule]
                elder = matches[rng.integers(len(matches))]
                for site in (11,13):
                    for layout in (-1,1):
                        yield dict(group=group,seed=seed,id=next(ids),cluster="%d-%d"%key,
                                   elder_seed=elder["seed"],elder_arm=elder["arm"],
                                   elder_id=elder["id"],kind=elder["kind"],rule=rule,
                                   site=site,wheel_x=layout)


def plan():
    if not LOCK.exists():
        rows = list(assign())
        assert len(set(r["cluster"] for r in rows))==96
        assert len(set((r["seed"],r["id"]) for r in rows))==384
        csvout(ASSIGN,rows)
        files = [ROOT/f for f in ("YOUNG.md","young.json","birth.py","meeting.py",
                                   "results/elder/plan.sha256")]
        files += [ROOT.parent/f for f in ("origin/rebuild.py","childhood/grow.py","continuity/life.py",
                  "days/balance.py","days/daylife.py","days/results/diet.npz","days/results/half-future.npz")]
        snapshot(LOCK,files+[ASSIGN, OLD/"people-all.csv",OLD/"life-all.csv"])
    checked()
    check_snapshot(LOCK)


def advance(job):
    seed,arm = job
    name = token(seed,arm)
    check_snapshot(LOCK)
    src, = [r for r in read(OLD/"life-all.csv") if r["branch"]=="main" and r["file"]==name]
    for part in PARTS+["tool"]:
        assert digest(OLD/"main"/part/name) == src[part+"_sha256"]
    folder = MAIN
    flag = folder/"done"/(name+".json")
    if flag.exists():
        row = json.loads(flag.read_text())
        for key in PARTS+["tool","trial","raw/main"]:
            assert row[key]==digest(folder/key/name)
        return row
    world = read_world(seed,arm,OLD/"main")
    p,_,eyes,_,_,room,_,dev = world
    assert p.tick==T0
    t = Orchard(p,T3-T0,eyes,room,dev).advance(p)
    validate(p,t,room,dev)
    # No fixed-age terminal question for continuing lives: keep the physical events.
    archive(world,t,folder,name)
    save(folder/"trial"/name,ids=p.ids,begin=T0,rule=t.rule,kind=t.kind,site=t.site,
         op=t.op,loaded=t.loaded,drop=t.drop,eat=t.eat,close=t.in_reach,phase=t.phase,
         pos=t.before_position,energy=t.trace[...,6],p0=t.p0,p1=t.p1,draw=t.random_tool)
    new = read_world(seed,arm,folder)
    assert new[0].tick==T3
    np.testing.assert_array_equal(new[0].y.at,p.y.at)
    np.testing.assert_array_equal(new[2]["mate"],eyes["mate"])
    for k,v in t.state_tool().items():
        np.testing.assert_array_equal(new[-1][k],v)
    row = dict(seed=seed,arm=arm,file=name,n=len(p.ids),tick=p.tick,
               lowest=float(t.trace[...,6].min()),unfinished=int((t.last>=0).sum()),
               loaded=int(t.basket.sum()))
    for k in PARTS+["tool","trial","raw/main"]:
        row[k]=digest(folder/k/name)
    flag.parent.mkdir(parents=True,exist_ok=True)
    flag.write_text(json.dumps(row),encoding="utf8")
    print(name,p.tick,flush=True)
    return row


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=["plan","continue"])
    a.add_argument("--workers",type=int,default=6)
    args=a.parse_args()
    if args.stage=="plan":
        plan()
    else:
        check_snapshot(LOCK)
        checked()
        csvout(OUT/"elders.csv",run_jobs(advance,batches("all",True),args.workers))
