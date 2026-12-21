"""Continue 004-B. No changes to Days, action scores, exposure, apparatus or episode length."""
from elders_follow import BEGIN,END,DAYS,B,OUT,LOCK,ROOT,DAY,np,read,check_snapshot,digest,save,csvout,run_jobs,token
from sequence_b import IMPL,COMMON,Y,JOBS,TEST,readnp,checkpoint,snapshot
from yard_b import Yard,Days,Memory,eq
from copy import copy
import argparse
import json

CODE = OUT/"implementation.sha256"
CONDS = ("linked","masked","frozen","short","split")


def source(c):
    return "linked" if c=="frozen" else c


def branch(folder,c):
    return folder/("diagnostic" if c in ("masked","frozen") else "test")/c


def sight(c):
    return "linked" if c in ("masked","frozen") else c


def preparations():
    for lock in (LOCK,IMPL,B/"end.sha256"):
        check_snapshot(lock)
    if not CODE.exists():
        snapshot(CODE,[LOCK,IMPL]+[ROOT/f for f in ("follow.py","follow_score.py","test_follow.py",
           "episodes_b.py","sequence_b.py","yard_b.py","apprentice.py","device.py","young.py",
           "score_b.py","../days/daylife.py","sight.py")])
    check_snapshot(CODE)


class Frozen(Memory):
    """Diagnostic. Only per-sequence empirical predictions use the saved set of pages."""
    def read(self,i):
        if hasattr(self,"fixed"):
            return self.fixed[i]
        return super().read(i)


def restore(p,tool,eyes,c,hide=None):
    eq(p.ids,tool["ids"])
    eq(p.ids,eyes["ids"])
    assert tool["tick"]==p.tick+Y["days_start"] and tool["local_tick"]==p.tick
    mask = tool["hide"].copy() if hide is None else hide.copy()
    cls = Frozen if c=="frozen" else Memory
    m = cls(tool["own"],tool["head"],eyes["pages"],mask)
    eq(m.observed,eyes["observed"])
    m.opened[:] = tool["opened"]
    m.prefix = [tuple(r["acts"][:max(0,int(r["size"]))]) for r in m.opened]
    active = m.opened["tick"]>=0
    eq(m.opened["tick"][active],tool["tick"]-1)
    if c=="frozen":
        if "fixed_own" in tool:
            m.fixed_own = tool["fixed_own"].copy()
            m.fixed = Memory(m.fixed_own,m.head,eyes["pages"]).paths
            m.paths = list(m.fixed)
        else:
            m.fixed_own = m.own.copy()
            m.fixed = list(m.paths)
    return m


class Continue(Yard):
    def __init__(self,p,state,memory):
        # B's original constructor synthesizes a pending touch only for old 660 saves.
        super().__init__(p,dict(state,last=np.full_like(state["last"],-1)),memory)
        self.last[:] = state["last"]
        self.food_today = p.fertile().copy()
        self.pre_calories = p.calories.copy()
        self.pre_tree = p.tree.copy()
        self.start_day = p.tick//DAY
        assert p.tick%DAY==0

    def verify(self,p,stock,last,basket):
        # Previous day's digestion is checked using the kind at intake, not tomorrow's kind.
        view = copy(p)
        view.fertile = lambda:self.food_today
        super().verify(view,stock,last,basket)
        eq(self.trace[:,:2,12],self.pre_calories)
        eq(p.tree,self.pre_tree[:,::-1] if self.start_day in (7,21) else self.pre_tree)
        a = self.trace[:,:,5].astype(int)-11
        consumed = (a==0)|(a==1)
        due = np.where(consumed,np.where(a==self.food_today[:,None],28,4),0)
        eq(self.trace[:,2:,12],due[:,:-2])
        eq(p.calories,due[:,-2:])


def events(op,drop,pattern):
    """World ticks of bouts from the unbroken stream beginning at 662 08:00."""
    starts = np.flatnonzero((op>=0)&np.r_[True,op[:-1]<0])
    result = []
    for j in starts:
        k = j+1
        while k<len(op) and op[k]>=0:
            k += 1
        seq = ''.join(map(str,op[j:k]))
        good = bool(drop[k-1])
        result.append((TEST+int(j),seq,good,good and seq==pattern,good and len(seq)==2))
    return result


def anchor(ev):
    copied = next((j for j,_,_,m,_ in ev if m),-1)
    omit = next((j for j,_,_,_,s in ev if s and j>copied),-1) if copied>=0 else -1
    return copied,omit


def stream(pre,z,key):
    return np.concatenate((pre[key],z[key]),axis=1)


def old_rows(seed,arm,c="linked"):
    rows = [r for r in read(B/"people.csv") if r["condition"]==c and int(r["seed"])==seed and r["arm"]==arm]
    eq([int(r["id"]) for r in rows],np.arange(Y["n"]))
    return rows


def load_source(name,c):
    src = source(c)
    folder = branch(B,src)
    rec, = [r for r in read(B/"archives.csv") if r["file"]==name and r["condition"]==src]
    for k in ("body","tool","raw"):
        assert digest(folder/k/name)==rec[k+"_hash"]
    ef = COMMON/sight(c)/name
    assert digest(ef)==rec["sight_hash"]
    p = Days.load(folder/"body"/name)
    t = readnp(folder/"tool"/name)
    assert t["body_hash"]==rec["body_hash"] and t["observation_hash"]==rec["sight_hash"]
    assert p.tick==1008 and t["tick"]==BEGIN
    eq(p.y.at,700800)
    return p,t,readnp(ef),readnp(folder/"raw"/name),rec


def continue_one(name,c,hidden):
    folder = branch(OUT,c)
    p,t,eyes,pre,rec = load_source(name,c)
    if c=="masked":
        eq(t["hide"],np.where(hidden<BEGIN,hidden,-1))
    m = restore(p,t,eyes,c,hidden if c=="masked" else None)
    done = folder/"done"/(name+".json")
    if done.exists():
        arch = json.loads(done.read_text(encoding="utf8"))
        assert arch["code"]==digest(CODE)
        for k in ("body","tool","raw"):
            assert digest(folder/k/name)==arch[k+"_hash"]
        return arch,pre,readnp(folder/"raw"/name)
    logs = []
    for day in range(DAYS):
        y = Continue(p,t,m).run(p)
        t = y.state()
        logs.append(dict(y.raw(),fertile=y.food_today[:,None]))
    z = {k:np.concatenate([d[k] for d in logs],axis=1) for k in logs[0] if k!="begin"}
    assert p.tick+Y["days_start"]==END
    eq(p.y.at,700800+600*DAY*DAYS)
    if c=="frozen":
        assert m.paths==m.fixed
        t["fixed_own"] = m.fixed_own
    body_hash = checkpoint(p,folder/"body"/name)
    save(folder/"tool"/name,ids=p.ids,tick=END,local_tick=p.tick,body_hash=body_hash,
         observation_hash=rec["sight_hash"],hide=m.hide,**t)
    save(folder/"raw"/name,ids=p.ids,begin=BEGIN,**z)
    saved = readnp(folder/"tool"/name)
    m2 = restore(Days.load(folder/"body"/name),saved,eyes,c)
    assert m.prefix==m2.prefix and m.paths==m2.paths
    for k,v in t.items():
        eq(saved[k],v)
    arch = dict(file=name,condition=c,seed=int(p.seed),arm=p.arm,source=source(c),
                n=len(p.ids),tick=END,age=int(p.y.at[0]),minimum=float(z["trace"][:,:,6].min()),
                loaded=int(y.loaded.sum()),unfinished=int((y.last>=0).sum()),
                open_memory=int((m.opened["tick"]>=0).sum()),body_hash=body_hash,
                tool_hash=digest(folder/"tool"/name),raw_hash=digest(folder/"raw"/name),
                sight_hash=rec["sight_hash"],previous_tool=rec["tool_hash"],code=digest(CODE))
    done.parent.mkdir(parents=True,exist_ok=True)
    done.write_text(json.dumps(arch),encoding="utf8")
    print(name,c,END,flush=True)
    return arch,pre,z


def run(job):
    seed,arm = job
    name = token(seed,arm)
    rows = old_rows(seed,arm)
    hidden = None
    result = []
    for c in CONDS:
        arch,pre,z = continue_one(name,c,hidden)
        if c=="linked":
            base,prior = z,pre
            op,drop = (stream(pre,z,k) for k in ("op","drop"))
            a = [anchor(events(op[i],drop[i],r["pattern"])) for i,r in enumerate(rows)]
            hidden = np.array([j+1 if j>=0 else -1 for _,j in a])
        else:
            eq(z["draw"],base["draw"])
        if c=="masked":
            for left,right,first in [(prior,pre,TEST),(base,z,BEGIN)]:
                same = (hidden[:,None]<0)|(np.arange(left["op"].shape[1])+first<=hidden[:,None])
                for k in ("trace","op","prob","drop"):
                    eq(left[k][same],right[k][same])
        if c=="frozen":
            eq(z["prob"][:,0],base["prob"][:,0])
            eq(z["trace"][:,0],base["trace"][:,0])
        result.append(arch)
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    arg = argparse.ArgumentParser()
    arg.add_argument("task",choices=["plan","run"])
    arg.add_argument("--workers",type=int,default=5)
    args = arg.parse_args()
    if args.task=="plan":
        preparations()
    else:
        check_snapshot(LOCK)
        check_snapshot(CODE)
        data = run_jobs(run,JOBS,args.workers)
        csvout(OUT/"archives.csv",[r for subset in data for r in subset])
