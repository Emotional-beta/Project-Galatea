"""Four continuous calendar blocks and two isolated mechanical comparisons."""
from collections import defaultdict
import json
from reach_base import *
from reach_child import Children
from reach_plate import Plate
from reach_house import advance,verify_files
from reach_peers import update_peers
from visit_baseline import CHILD_FILES

KID_FILES = (*CHILD_FILES,"plate")
SNAP = ("pos","trace","op","phase","drop","eat","holding","full","draw","prob",
        "key","raw_dir","mask","u","chance","h0","h","table_eat")
DISH = ("scheduled","picture","loaded","access","open_read","closed_read","kind","fertile")


def scenes(seed,arm,b,keys=None):
    records = [r for r in roster() if (r["seed"],r["arm"],r["block"])==(seed,arm,b)]
    assert len(records)==32
    by_seed = defaultdict(list)
    for i,x in enumerate(records):
        by_seed[x["elder_seed"]].append((i,x["elder_id"],x["id"]))
    out = {}
    for es,items in by_seed.items():
        with np.load(window(es,arm,b),allow_pickle=False) as z:
            assert int(z["begin"])==BEGIN+b*SPAN
            put,wanted,ids = np.array(items).T
            ranks = {int(e):i for i,e in enumerate(z["ids"])}
            take = [ranks[e] for e in wanted]
            eq(z["child"][take],ids)
            eq(z["seed"][take],seed)
            for key in (keys if keys is not None else z.files):
                if key=="begin":
                    continue
                v = z[key][take]
                if key not in out:
                    out[key] = np.empty((32,)+v.shape[1:],v.dtype)
                out[key][put] = v
    return records,out


def check_kid(r):
    assert r["code"]==digest(CODE)
    dest = folder(r["condition"],int(r["block"]))
    for part in KID_FILES:
        assert r[part+"_hash"]==digest(dest/part/r["file"])


def continue_child(job):
    seed,arm,b,c = job
    name = token(seed,arm)
    root = folder(c,b)
    flag = root/"done"/(name+".json")
    if flag.exists():
        row = json.loads(flag.read_text(encoding="utf8"))
        check_kid(row)
        return row
    active = np.zeros(128,bool)
    sky = np.full((128,SPAN),9,"i1")
    cmd = np.zeros((128,TRIES),bool)
    if c in ("linked","loose","neutral"):
        keys = ["elder_sky","chosen","control"]
        if c=="linked":
            keys += ["kid_"+k for k in SNAP]+["dish_"+k for k in DISH]
        use,z = scenes(seed,arm,b,keys)
        ids = np.array([x["id"] for x in use])
        active[ids] = True
        sky[ids] = z["elder_sky"]
        if c=="linked":
            cmd[ids] = z["chosen"]
        elif c=="neutral":
            cmd[ids] = z["control"]
    group = Children(seed,arm,c,b)
    plate = Plate(group,active)
    for j in range(SPAN):
        plate.step(group,j,sky[:,j],cmd[:,j//CYCLE] if j<OPEN else None)
    if c=="linked":
        result = group.results()
        for k in SNAP:
            eq(result[k][ids],z["kid_"+k],err_msg=str((job,k)))
        for k,v in plate.data().items():
            eq(v[ids],z["dish_"+k],err_msg=str((job,k)))
        del result
    row = group.finish(root)
    save(root/"plate"/name,ids=group.p.ids,begin=group.begin,command=cmd,**plate.data())
    row = dict(update_peers(row),code=digest(CODE),plate_hash=digest(root/"plate"/name))
    flag.parent.mkdir(exist_ok=True,parents=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(row),encoding="utf8")
    tmp.replace(flag)
    print(c,name,b+1,row["tick"],flush=True)
    return row


def job_first(args):
    return advance(args) if len(args)==3 else continue_child(args)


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
        if (period(b)/"complete.sha256").exists():
            check_snapshot(period(b)/"complete.sha256")
        jobs = [(*job,b) for job in batches("all",True)]
        # Passive comparison branches have no visitors and can run at once.
        first = run_jobs(job_first,jobs+[(*job,b,c) for c in ("short","split") for job in JOBS],workers)
        a,k = first[:len(jobs)],first[len(jobs):]
        assert len(a)==42 and sum(int(r["visitors"]) for r in a)==288
        assert sum(int(r["n"]) for r in a)==5091
        for r in a:
            verify_files(r)
        k += run_jobs(continue_child,[(*job,b,c) for c in ("linked","neutral","loose") for job in JOBS],workers)
        assert len(k)==45 and all(int(r["tick"])==BEGIN+(b+1)*SPAN for r in a+k)
        for r in k:
            check_kid(r)
        adults += a
        kids += k
        anchor = period(b)/"complete.sha256"
        if not anchor.exists():
            csvout(period(b)/"elders.csv",a)
            csvout(period(b)/"children.csv",k)
            snapshot(anchor,[CODE,period(b)/"elders.csv",period(b)/"children.csv",
                           *(window(r["seed"],r["arm"],b) for r in a if r["visitors"])])
        check_snapshot(anchor)
        print("Completed period",b+1,BEGIN+(b+1)*SPAN,flush=True)
    csvout(OUT/"elder_periods.csv",adults)
    csvout(OUT/"child_periods.csv",kids)
    csvout(OUT/"elders.csv",[r for r in adults if r["block"]==BLOCKS-1])
    csvout(OUT/"archives.csv",[r for r in kids if r["block"]==BLOCKS-1])
    snapshot(LIVED,[PLAN,CODE,OUT/"elder_periods.csv",OUT/"child_periods.csv",OUT/"elders.csv",
                    OUT/"archives.csv",*(period(b)/"complete.sha256" for b in range(BLOCKS))])
    check_snapshot(LIVED)
