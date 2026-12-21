"""004-C. A change of layout and external access controls on *old* tool pages."""
import argparse
import json

from elders_transfer import (BEGIN, END, DAYS, B, OUT, LOCK, ROOT, DAY, np, read, check_snapshot,
                             digest, save, csvout, run_jobs, token)
from follow import COMMON, Y, JOBS, readnp, checkpoint, snapshot, restore, Days, eq
from episodes_b import frequencies, Memory
from pending import LagTape, ROW, H
from sensation import Feeling

NATURAL = ("linked","short","split")
CONTEXTS = ("old_none","panel","trees")
READS = ("","_none","_own","_seen")
TESTS = tuple(prefix+suffix for prefix in ("new","reverse") for suffix in READS)
CONDS = NATURAL+CONTEXTS+TESTS
CODE = OUT/"implementation.sha256"
START = B/"natural"/"children"
SPAN = END-BEGIN


def plan():
    for path in (LOCK,B/"end.sha256",B/"implementation.sha256",B/"trace.sha256"):
        check_snapshot(path)
    if not CODE.exists():
        files = [ROOT/name for name in (
            "transfer_c.py","transfer_score.py","transfer_stats.py","test_transfer_c.py",
            "episodes_b.py","sight.py","yard_b.py","sensation.py","pending.py",
            "apprentice.py","follow.py","device.py","young.py","meeting.py",
            "../days/daylife.py","../days/results/diet.npz","../days/results/half-future.npz",
            "../purpose/touch.py","../window/common.py")]
        snapshot(CODE,[LOCK,B/"implementation.sha256",*files])
    check_snapshot(CODE)


def target(c):
    if c not in CONDS:
        raise ValueError(c)
    return (OUT/"natural"/"children" if c in NATURAL else OUT/"diagnostic")/c


def source(c):
    return c if c in NATURAL else "linked"


def masks(c,eligible):
    own = eligible & c.endswith(("_none","_seen"))
    seen = eligible & c.endswith(("_none","_own"))
    return own,seen


class ReadControl(Memory):
    """Keep original pages and the ring pointer. Filter only retrieval, including future rebuilds."""
    def __init__(self,m,block_own,block_seen):
        self.__dict__.update(vars(m))
        self.block_own = block_own
        self.block_seen = block_seen
        self.paths = [self.read(i) for i in range(len(m.own))]

    def read(self,i):
        social = {} if self.block_seen[i] else self.social[i]
        records = self.own[i]
        if self.block_own[i]:
            records = records[records["tick"]>=BEGIN]
        return social | frequencies(records,self.hide[i])


class ReadTape(LagTape):
    def forecast(self,i,tick,local,prefix,history,personal,gains):
        if self.block_own[i]:
            personal = personal[personal["tick"]>=BEGIN]
        return super().forecast(i,tick,local,prefix,history,personal,gains)


def setup(p,t,eyes,c,eligible,end):
    m = restore(p,t,eyes,source(c))
    old,seen = masks(c,eligible)
    if old.any() or seen.any():
        m = ReadControl(m,old,seen)
    if old.any():
        tape = ReadTape(p,t,int(t["tick"]),end)
        tape.block_own = old
    else:
        tape = LagTape(p,t,int(t["tick"]),end)
    return m,tape


def relocate(p,t,c,use):
    # There is no change to the personal body coordinates, basket contents or food stock.
    if c=="panel" or c in TESTS:
        assert np.isin(t["site"],(11,13)).all()
        t["site"][use] = np.where(t["site"][use]==11,2,22)
    if c=="trees" or c in TESTS:
        assert (p.tree==[5,19]).all()
        p.tree[use] = [9,15]
    if c.startswith("reverse"):
        t["rule"][use] = 1-t["rule"][use]


def start(name,c):
    src = source(c)
    folder = START/src
    rec, = [r for r in read(B/"archives.csv") if r["file"]==name and r["condition"]==src]
    for k in ("body","tool","raw","predict"):
        assert digest(folder/k/name)==rec[k+"_hash"]
    ef = COMMON/src/name
    assert digest(ef)==rec["sight_hash"]
    p = Days.load(folder/"body"/name)
    t = readnp(folder/"tool"/name)
    assert t["body_hash"]==rec["body_hash"] and t["observation_hash"]==rec["sight_hash"]
    assert p.tick==16128 and t["tick"]==BEGIN and p.mode=="steady" and (t["hide"]<0).all()
    assert p.alive.all() and p.shift==0 and p.burn==.5
    eq(p.y.at,9772800)
    eq(p.ids,np.arange(len(p.ids)))
    eligible = (t["opened"]["tick"]<0)&(t["last"]<0)
    eyes = readnp(ef)
    m,tape = setup(p,t,eyes,c,eligible,END)
    relocate(p,t,c,eligible)
    return p,t,m,tape,eyes,eligible,rec


def verify_reads(rows,blocked):
    if not len(rows):
        return
    assert rows["tick"].min()>=BEGIN and rows["tick"].max()<END
    used = np.arange(16)<rows["nsrc"][:,None]
    assert (rows["nsrc"]>0).all()
    assert ((rows["source"]+1-rows["size"][:,None]+rows["depth"][:,None]+H
             <=rows["tick"][:,None])|~used).all()
    assert not (blocked[rows["id"],None]&used&(rows["source"]<BEGIN)).any()
    np.testing.assert_allclose(rows["weight"].sum(1),1.,atol=2e-7)


def life(name,c):
    dest = target(c)
    flag = dest/"done"/(name+".json")
    if flag.exists():
        r = json.loads(flag.read_text(encoding="utf8"))
        assert r["code"]==digest(CODE) and r["tick"]==END
        for k in ("body","tool","raw","predict"):
            assert digest(dest/k/name)==r[k+"_hash"]
        return r
    p,t,m,tape,eyes,use,prev = start(name,c)
    logs = []
    for day in range(DAYS):
        observer = Feeling(p,t,m,tape,True).run(p)
        t = observer.state()
        logs.append(dict(observer.raw(),base=observer.base,cost=observer.cost))
    assert p.tick+Y["days_start"]==END and p.alive.all()
    eq(p.y.at,9772800+600*SPAN)
    z = {k:np.concatenate([d[k] for d in logs],axis=1) for k in logs[0] if k!="begin"}
    rows = np.array(tape.records,dtype=ROW)
    verify_reads(rows,masks(c,use)[0])
    h = checkpoint(p,dest/"body"/name)
    save(dest/"tool"/name,ids=p.ids,tick=END,local_tick=p.tick,body_hash=h,
         observation_hash=prev["sight_hash"],hide=m.hide,**t,**tape.retain(m,END))
    save(dest/"raw"/name,ids=p.ids,begin=BEGIN,eligible=use,**z)
    save(dest/"predict"/name,ids=p.ids,begin=BEGIN,rows=rows)
    saved = readnp(dest/"tool"/name)
    m2,_ = setup(Days.load(dest/"body"/name),saved,eyes,c,use,END)
    assert m2.prefix==m.prefix and m2.paths==m.paths
    for k,v in t.items():
        eq(saved[k],v)
    arch = dict(file=name,condition=c,seed=int(p.seed),arm=p.arm,source=prev["condition"],
                n=len(p.ids),eligible=int(use.sum()),tick=END,age=int(p.y.at[0]),
                minimum=float(z["trace"][:,:,6].min()),loaded=int(t["loaded"].sum()),
                unfinished=int((t["last"]>=0).sum()),open_memory=int((m.opened["tick"]>=0).sum()),
                paths=len(rows),body_hash=h,tool_hash=digest(dest/"tool"/name),
                raw_hash=digest(dest/"raw"/name),predict_hash=digest(dest/"predict"/name),
                sight_hash=prev["sight_hash"],previous_tool=prev["tool_hash"],code=digest(CODE))
    flag.parent.mkdir(parents=True,exist_ok=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(arch),encoding="utf8")
    tmp.replace(flag)
    print(name,c,END,flush=True)
    return arch


def run(job):
    return [life(token(*job),c) for c in CONDS]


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
