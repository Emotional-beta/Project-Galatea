"""004-B. Separating pending effects in previously learned personal trajectories."""
from elders_lag import BEGIN,END,DAYS,B,OUT,LOCK,ROOT,DAY,np,read,check_snapshot,digest,save,csvout,run_jobs,token
from follow import (COMMON,Y,JOBS,readnp,checkpoint,snapshot,branch,restore,
                    Days,eq)
from sensation import Feeling,H
from pending import LagTape,ROW
from feel import CODE as PREVIOUS
import argparse,json

CODE = OUT/"implementation.sha256"
CONDS = ("linked","previous","blind","short","split")
WEEK = END-7*DAY


def plan():
    for lock in (LOCK,PREVIOUS,B/"end.sha256"):
        check_snapshot(lock)
    if not CODE.exists():
        snapshot(CODE,[LOCK,PREVIOUS]+[ROOT/f for f in ("lag.py","pending.py","lag_score.py","feel.py","sensation.py","feel_score.py",
                  "test_lag.py","follow.py","follow_score.py","yard_b.py","episodes_b.py",
                  "device.py","apprentice.py","sight.py","young.py","../days/daylife.py")])
    check_snapshot(CODE)


def target(c):
    return OUT/("diagnostic" if c in ("blind","previous") else "test")/c


def start(name,c):
    src = "linked" if c in ("blind","previous") else c
    folder = branch(B,src)
    rec, = [r for r in read(B/"archives.csv") if r["file"]==name and r["condition"]==src]
    for k in ("body","tool","raw"):
        assert digest(folder/k/name)==rec[k+"_hash"]
    ef = COMMON/src/name
    assert digest(ef)==rec["sight_hash"]
    p = Days.load(folder/"body"/name)
    t = readnp(folder/"tool"/name)
    assert t["body_hash"]==rec["body_hash"] and t["observation_hash"]==rec["sight_hash"]
    assert p.tick==7056 and t["tick"]==BEGIN and p.mode=="steady" and (t["hide"]<0).all()
    eq(p.y.at,4329600)
    eyes = readnp(ef)
    m = restore(p,t,eyes,src)
    return p,t,m,eyes,rec


def life(name,c):
    dest = target(c)
    flag = dest/"done"/(name+".json")
    if flag.exists():
        r = json.loads(flag.read_text())
        assert r["code"]==digest(CODE)
        for k in ("body","tool","raw","predict"):
            assert digest(dest/k/name)==r[k+"_hash"]
        return r,readnp(dest/"raw"/name)
    p,t,m,eyes,prev = start(name,c)
    tape = LagTape(p,t,BEGIN,END,c=="previous")
    logs = []
    for day in range(DAYS):
        y = Feeling(p,t,m,tape,c!="blind").run(p)
        t = y.state()
        logs.append(dict(y.raw(),base=y.base,cost=y.cost))
    z = {k:np.concatenate([d[k] for d in logs],axis=1) for k in logs[0] if k!="begin"}
    assert p.tick+Y["days_start"]==END and p.alive.all()
    eq(p.y.at,4329600+600*DAY*DAYS)
    h = checkpoint(p,dest/"body"/name)
    save(dest/"tool"/name,ids=p.ids,tick=END,local_tick=p.tick,body_hash=h,
         observation_hash=prev["sight_hash"],hide=m.hide,**t,**tape.retain(m,END))
    save(dest/"raw"/name,ids=p.ids,begin=BEGIN,**z)
    rows = np.array(tape.records,dtype=ROW)
    save(dest/"predict"/name,ids=p.ids,begin=BEGIN,rows=rows)
    if len(rows):
        assert (rows["tick"]>=BEGIN).all()
        assert (rows["tick"]<END).all()
        assert (rows["source"].max(1)-rows["size"]+1+rows["depth"]+H<=rows["tick"]).all()
        eq(rows["oldcurve"][:,:,1],rows["curve"][:,:,1])
        forecast = rows["energy"]
        for j in (0,1):
            forecast = np.clip(forecast+rows["delta"]+rows["incoming"][:,j],0,96)
            np.testing.assert_allclose(rows["curve"][:,j,0],forecast,rtol=0,atol=1e-5)
        np.testing.assert_allclose(rows["weight"].sum(1),1.,atol=2e-7)
    saved = readnp(dest/"tool"/name)
    m2 = restore(Days.load(dest/"body"/name),saved,eyes,c)
    assert m2.prefix==m.prefix and m2.paths==m.paths
    for k,v in t.items():
        eq(saved[k],v)
    arch = dict(file=name,condition=c,seed=int(p.seed),arm=p.arm,source=prev["condition"],
        n=len(p.ids),tick=END,age=int(p.y.at[0]),minimum=float(z["trace"][:,:,6].min()),
        loaded=int(y.loaded.sum()),unfinished=int((y.last>=0).sum()),
        open_memory=int((m.opened["tick"]>=0).sum()),paths=len(rows),body_hash=h,
        tool_hash=digest(dest/"tool"/name),raw_hash=digest(dest/"raw"/name),
        predict_hash=digest(dest/"predict"/name),sight_hash=prev["sight_hash"],
        previous_tool=prev["tool_hash"],code=digest(CODE))
    flag.parent.mkdir(parents=True,exist_ok=True)
    flag.write_text(json.dumps(arch),encoding="utf8")
    print(name,c,END,flush=True)
    return arch,z


def run(job):
    name = token(*job)
    records = []
    for c in CONDS:
        arch,z = life(name,c)
        if c=="linked":
            main = z
        elif c in ("blind","previous"):
            eq(main["draw"],z["draw"])
            different = main["op"]!=z["op"]
            before = np.cumsum(different,axis=1)==0
            including = np.column_stack((np.ones(len(before),bool),before[:,:-1]))
            for k in ("base","phase","gains","need","pos","full"):
                eq(main[k][including],z[k][including])
            eq(main["trace"][before],z["trace"][before])
            first = different & including
            assert np.isfinite(main["cost"][first]).all()
            eq(z["op"][first]>=0,True)
            eq(main["op"][first]>=0,True)
        records.append(arch)
    return records


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","run"))
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    if args.stage=="plan":
        plan()
    else:
        check_snapshot(CODE)
        check_snapshot(LOCK)
        csvout(OUT/"archives.csv",[r for items in run_jobs(run,JOBS,args.workers) for r in items])
