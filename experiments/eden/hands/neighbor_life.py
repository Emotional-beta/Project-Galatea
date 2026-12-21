"""004-D. Continue each child's body, tool and personal sensory history."""
import json

from elders_neighbors import (BEGIN, END, B, OUT, ROOT, LOCK, DAY, np, read,
                              check_snapshot, digest, save, csvout, run_jobs, token)
from follow import COMMON, Y, JOBS, readnp, checkpoint, Days, restore, eq
from pending import LagTape, ROW, H
from sensation import Feeling

CODE = OUT/"implementation.sha256"
CUT = BEGIN+24*DAY
NATURAL = ("linked","short","split")
LAYOUTS = ("mirror_x","mirror_y")
FILES = ("body","tool","raw","predict")


def target(c,part):
    if part=="learn" and c in NATURAL:
        return OUT/"learning"/c
    if part=="test":
        if c in NATURAL:
            return OUT/"natural"/"children"/c
        if c in LAYOUTS:
            return OUT/"diagnostic"/c
    raise ValueError((c,part))


def verify_files(folder,name,rec):
    for k in FILES:
        assert digest(folder/k/name)==rec[k+"_hash"]


def start(name,c,part):
    target(c,part)
    src = "linked" if c in LAYOUTS else c
    if part=="learn":
        folder,manifest = B/"natural"/"children"/src,B/"archives.csv"
        begin,end = BEGIN,CUT
    else:
        folder,manifest = target(src,"learn"),OUT/"learning.csv"
        begin,end = CUT,END
    rec, = [r for r in read(manifest) if r["file"]==name and r["condition"]==src]
    assert int(rec["tick"])==begin and int(rec["age"])==10982400+600*(begin-BEGIN)
    verify_files(folder,name,rec)
    ef = COMMON/src/name
    assert digest(ef)==rec["sight_hash"]
    p = Days.load(folder/"body"/name)
    t = readnp(folder/"tool"/name)
    assert t["body_hash"]==rec["body_hash"] and t["observation_hash"]==rec["sight_hash"]
    assert p.tick==18144+begin-BEGIN and t["tick"]==begin and (t["hide"]<0).all()
    assert p.mode=="steady" and p.alive.all() and p.shift==0 and p.burn==.5
    eq(p.y.at,int(rec["age"]))
    eq(p.ids,np.arange(int(rec["n"])))
    eyes = readnp(ef)
    m = restore(p,t,eyes,src)
    tape = LagTape(p,t,begin,end)
    assert (p.tree==[5,19]).all()
    if c in LAYOUTS:
        p.tree[:] = [9,15] if c=="mirror_x" else [15,9]
    return p,t,m,tape,eyes,rec


def life(name,c,part):
    dest = target(c,part)
    begin,end = (BEGIN,CUT) if part=="learn" else (CUT,END)
    flag = dest/"done"/(name+".json")
    if flag.exists():
        r = json.loads(flag.read_text(encoding="utf8"))
        assert r["file"]==name and r["condition"]==c
        assert r["code"]==digest(CODE) and r["tick"]==end
        verify_files(dest,name,r)
        return r
    p,t,m,tape,eyes,prev = start(name,c,part)
    logs = []
    for tick in range(begin,end,DAY):
        observer = Feeling(p,t,m,tape,True).run(p)
        assert observer.begin==tick
        t = observer.state()
        logs.append(dict(observer.raw(),base=observer.base,cost=observer.cost))
    assert p.tick+Y["days_start"]==end and p.alive.all()
    eq(p.y.at,10982400+600*(end-BEGIN))
    z = {k:np.concatenate([d[k] for d in logs],axis=1) for k in logs[0] if k!="begin"}
    rows = np.array(tape.records,dtype=ROW)
    if len(rows):
        assert rows["tick"].min()>=begin and rows["tick"].max()<end
        used = np.arange(rows["source"].shape[1])<rows["nsrc"][:,None]
        assert (rows["nsrc"]>0).all()
        assert ((rows["source"]+1-rows["size"][:,None]+rows["depth"][:,None]+H
                 <=rows["tick"][:,None])|~used).all()
        np.testing.assert_allclose(rows["weight"].sum(1),1.,atol=2e-7)
    h = checkpoint(p,dest/"body"/name)
    retained = tape.retain(m,end)
    save(dest/"tool"/name,ids=p.ids,tick=end,local_tick=p.tick,body_hash=h,
         observation_hash=prev["sight_hash"],hide=m.hide,**t,**retained)
    save(dest/"raw"/name,ids=p.ids,begin=begin,**z)
    save(dest/"predict"/name,ids=p.ids,begin=begin,rows=rows)
    saved = readnp(dest/"tool"/name)
    body = Days.load(dest/"body"/name)
    m2 = restore(body,saved,eyes,prev["condition"])
    assert m2.prefix==m.prefix and m2.paths==m.paths
    LagTape(body,saved,end,end)
    for k,v in (t|retained).items():
        eq(saved[k],v)
    arch = dict(file=name,condition=c,seed=int(p.seed),arm=p.arm,source=prev["condition"],
                n=len(p.ids),tick=end,age=int(p.y.at[0]),
                minimum=float(z["trace"][:,:,6].min()),loaded=int(t["loaded"].sum()),
                unfinished=int((t["last"]>=0).sum()),open_memory=int((m.opened["tick"]>=0).sum()),
                paths=len(rows),body_hash=h,tool_hash=digest(dest/"tool"/name),
                raw_hash=digest(dest/"raw"/name),predict_hash=digest(dest/"predict"/name),
                sight_hash=prev["sight_hash"],previous_tool=prev["tool_hash"],code=digest(CODE))
    flag.parent.mkdir(parents=True,exist_ok=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(arch),encoding="utf8")
    tmp.replace(flag)
    print(name,c,end,flush=True)
    return arch
