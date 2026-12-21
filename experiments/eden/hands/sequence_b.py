"""004-B. Run plan, watch, test, score in that order from hands/."""
from meeting import (Y,OUT,ROOT,np,T3,DAY,read,token,check_snapshot,snapshot,csvout,save,
                     digest,run_jobs)
from young import checkpoint,CODE,BRANCH,OBS
from g_life import readnp
from yard_b import Yard, Days, TEST, CONDITIONS, eq, projection, watch, column, W, Memory
from episodes_b import inherited, visible, frequencies
import argparse

B = ROOT/"results"/"sequence"
LOCK = B/"design.sha256"
IMPL = B/"implementation.sha256"
CLIPS = B/"clips.csv"
COMMON = B/"playback"
END = TEST+DAY
JOBS = [(s,a) for s in Y["seeds"] for a in Y["arms"]]


def roster(seed):
    rows = [r for r in read(CLIPS) if int(r["seed"])==seed]
    eq(column(rows,"id"),np.arange(Y["n"]))
    return rows


def remember(seq,path):
    return any(tuple(x["acts"][:x["size"]])==path and x["fruit"][len(path)-1]>=0
               for x in seq if x["size"]==len(path))


def write_end(folder,name,p,t,eyes_hash,**data):
    h = checkpoint(p,folder/"body"/name)
    save(folder/"tool"/name,ids=p.ids,tick=p.tick+Y["days_start"],local_tick=p.tick,
         body_hash=h,observation_hash=eyes_hash,**t.state(),**data)
    save(folder/"raw"/name,ids=p.ids,**t.raw())
    return dict(file=name,seed=p.seed,arm=p.arm,n=len(p.ids),tick=p.tick+Y["days_start"],
                age_s=int(p.y.at[0]),pending=int((t.last>=0).sum()),loaded=int(t.loaded.sum()),
                min_energy=t.trace[:,:,6].min(),body_hash=h,sight_hash=eyes_hash,
                tool_hash=digest(folder/"tool"/name),raw_hash=digest(folder/"raw"/name))


def see(job):
    seed,arm = job
    name = token(seed,arm)
    row, = [x for x in read(OUT/"archives.csv") if x["file"]==name and
            x["condition"]=="full" and x["location"]=="moved"]
    src = BRANCH/"moved"/"full"
    for k,path in (("body",src/"body"),("tool",src/"tool"),("sight",OBS/"full")):
        assert digest(path/name)==row[k+"_hash"]
    p = Days.load(src/"body"/name)
    start = readnp(src/"tool"/name)
    old = readnp(OBS/"full"/name)
    rows = roster(seed)
    eq(p.ids,old["ids"])
    eq(p.ids,start["ids"])
    eq(p.ids,column(rows,"id"))
    eq(start["site"],24-column(rows,"site"))
    for k in ("rule","kind"):
        eq(start[k],column(rows,k))
    assert p.seed==seed and p.arm==arm and p.tick==start["local_tick"]==720
    assert start["tick"]==T3 and start["body_hash"]==row["body_hash"]
    assert old["tick"]==T3-DAY and start["observation_hash"]==row["sight_hash"]
    eq(p.y.at,528000)
    own = inherited(start["pages"],Y["days_start"])
    m = Memory(own,start["head"],old["pages"])
    t = Yard(p,start,m).run(p)
    arch = write_end(COMMON,name,p,t,row["sight_hash"],source=row["tool_hash"])
    data = [dict(**r,arm=arm,old_drop=int((own["fruit"][i]>=0).any()),
            pending660=int(start["last"][i]>=0),loaded660=int(start["loaded"][i]),
            own_before=int((m.own["fruit"][i]>=0).any())) for i,r in enumerate(rows)]
    for c in CONDITIONS:
        film = projection(rows,c)
        eyes,frames,window = watch(old["pages"],film,t)
        obs = visible(frames)
        path = COMMON/c/name
        save(path,ids=p.ids,tick=TEST,pages=frames,eyes=eyes,film=film,observed=obs,
             body_hash=arch["body_hash"],previous=row["sight_hash"])
        arch[c] = digest(path)
        if c=="linked":
            base = film
        for k in ("before","after","tick","site","wheel_x"):
            eq(film[k],base[k])
        eq(film.reshape(len(rows),7,12)[:,:,8:],base.reshape(len(rows),7,12)[:,:,8:])
        for i,r in enumerate(rows):
            pat = tuple(map(int,r["pattern"]))
            slots = {"linked":[6,7,8,9],"split":[3,4,8,9],"short":[8,9]}[c]
            saw = [a+9 for a in range(0,W,12) if pat and window[i,a+np.array(slots)].all()]
            opportunity = any(window[i,a+3:a+10].all() and (t.trace[i,a+10:,5]==13).any()
                              for a in range(0,W,12)) and bool(pat)
            data[i].update(opportunity=int(opportunity),**{
                "saw_"+c:len(saw),"left_"+c:int(bool(saw) and (~window[i,saw[0]+1:] &
                    (t.trace[i,saw[0]+1:W,5]!=13)).any()),
                "stored_"+c:int(bool(pat) and remember(obs[i],pat)),
                "short_"+c:int(bool(pat) and remember(obs[i],pat[-2:]))})
            if opportunity and c=="linked":
                assert remember(obs[i],pat)
    return arch,data


def gate(rows):
    ok = True
    for group in ("initial","replication"):
        sub = [r for r in rows if r["group"]==group and int(r["opportunity"])]
        n = len(set(r["cluster"] for r in sub))
        print(group,len(sub),n,flush=True)
        ok &= len(sub)>=48 and n>=12
    return ok


def bouts(t,i,r):
    a = t.op[i]
    starts = np.flatnonzero((a>=0)&np.r_[True,a[:-1]<0])
    pat = tuple(map(int,r["pattern"]))
    out = []
    for j in starts:
        k = j+1
        while k<DAY and a[k]>=0:
            k += 1
        segment = tuple(a[j:k])
        match = bool(pat) and segment==pat and t.drop[i,k-1]
        short = len(segment)==2 and t.drop[i,k-1]
        out.append((int(j),bool(match),bool(short),''.join(map(str,segment))))
    return out


def path_events(t,i,r):
    ev = bouts(t,i,r)
    copied = next((j for j,m,s,_ in ev if m),-1)
    omit = next((j for j,m,s,_ in ev if s and j>copied),-1) if copied>=0 else -1
    return copied,omit


def measure(t,i,r,c,hide):
    ev = bouts(t,i,r)
    first,m,s,ops = ev[0] if ev else (-1,False,False,"")
    copied,omit = path_events(t,i,r)
    nextj,again,direct,after = next((x for x in ev if TEST+x[0]>hide),
        (-1,False,False,"")) if hide>=0 else (-1,False,False,"")
    tick = lambda j: TEST+j if j>=0 else -1
    drops = np.flatnonzero(t.drop[i])
    ready = np.flatnonzero(t.phase[i]>=0)
    return dict(**r,condition=c,near=int((t.d[i]<=1).any()),offer=int(len(ready)>0),
            tried=int(bool(ev)),first=tick(first),first_ops=ops,
            start_extra=int(bool(r["pattern"]) and ops[:2]==r["pattern"][:2]),
            match=int(m),direct=int(s),ever=int(bool(len(drops))),ate=int(t.eat[i].any()),
            first_drop=tick(int(drops[0])) if len(drops) else -1,
            food_minutes=int(10*(drops[0]-first+1)) if len(drops) else "",
            copy_tick=tick(copied),omit_tick=tick(omit),prior_direct=int(any(x[2] and
                TEST+x[0]+1<hide for x in ev)),withheld_tick=hide if c=="masked" else -1,
            eligible=int(hide>=0),next_tick=tick(nextj),next_ops=after,returned=int(nextj>=0),
            next_direct=int(direct),next_match=int(again),bouts=len(ev),
            saw=int(int(r["saw_"+("linked" if c=="masked" else c)])>0),
            min_energy=t.trace[i,:,6].min())


def alone(job):
    seed,arm = job
    name = token(seed,arm)
    row, = [x for x in read(B/"morning.csv") if x["file"]==name]
    rows = [r for r in read(B/"coverage.csv") if int(r["seed"])==seed and r["arm"]==arm]
    eq(column(rows,"id"),np.arange(Y["n"]))
    assert digest(COMMON/"body"/name)==row["body_hash"]
    assert digest(COMMON/"tool"/name)==row["tool_hash"]
    state = readnp(COMMON/"tool"/name)
    assert state["tick"]==TEST and state["body_hash"]==row["body_hash"]
    archives,people = [],[]
    for c in (*CONDITIONS,"masked"):
        p = Days.load(COMMON/"body"/name)
        assert p.tick+Y["days_start"]==TEST
        f = "linked" if c=="masked" else c
        assert digest(COMMON/f/name)==row[f]
        eye = readnp(COMMON/f/name)
        assert eye["body_hash"]==row["body_hash"] and eye["tick"]==TEST
        eq(p.ids,eye["ids"])
        eq(p.ids,state["ids"])
        mask = hidden if c=="masked" else np.full(len(rows),-1)
        m = Memory(state["own"],state["head"],eye["pages"],mask)
        eq(m.observed,eye["observed"])
        t = Yard(p,state,m).run(p)
        if c=="linked":
            base = t
            times = [path_events(t,i,r)[1] for i,r in enumerate(rows)]
            hidden = np.array([TEST+j+1 if j>=0 else -1 for j in times])
        else:
            eq(t.draw,base.draw)
            eq((t.phase>=0).any(1),(base.phase>=0).any(1))
            eq((t.phase>=0).argmax(1),(base.phase>=0).argmax(1))
            same = column(rows,"start")<0
            if c=="masked":
                same = (hidden[:,None]<0)|(np.arange(DAY)+TEST<=hidden[:,None])
            for key in ("op","trace","prob","drop"):
                eq(getattr(t,key)[same],getattr(base,key)[same])
        arch = write_end(B/("diagnostic" if c=="masked" else "test")/c,name,p,t,
                         row[f],hide=mask)
        archives.append(dict(**arch,condition=c))
        people.extend(measure(t,i,r,c,int(hidden[i]) if f=="linked" else -1)
                      for i,r in enumerate(rows))
    return archives,people


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    args = argparse.ArgumentParser()
    args.add_argument("stage",choices=["plan","watch","test"])
    a = args.parse_args()
    check_snapshot(LOCK)
    if a.stage=="plan" and not IMPL.exists():
        snapshot(IMPL,[LOCK,CODE]+[ROOT/k for k in ("sequence_b.py","episodes_b.py","yard_b.py",
                      "score_b.py","test_sequence_b.py","sight.py","young.py","apprentice.py",
                      "../days/daylife.py")])
    check_snapshot(IMPL)
    if a.stage=="watch":
        assert not (B/"coverage.csv").exists()
        batches = run_jobs(see,JOBS,4)
        csvout(B/"morning.csv",[a for a,r in batches])
        rows = [x for a,r in batches for x in r]
        csvout(B/"coverage.csv",rows)
        if not gate(rows):
            raise SystemExit("insufficient common observation")
    if a.stage=="test":
        assert not (B/"people.csv").exists()
        if not gate(read(B/"coverage.csv")):
            raise SystemExit("insufficient common observation")
        batches = run_jobs(alone,JOBS,4)
        csvout(B/"archives.csv",[x for a,r in batches for x in a])
        csvout(B/"people.csv",[x for a,r in batches for x in r])
