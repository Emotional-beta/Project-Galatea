"""Continue 003-G once per assigned world and archive the fixed 004-A trial."""
import argparse
from time import perf_counter
from device import ROOT, START, STEPS, Orchard, installation, predicted, np
from g_life import (OUT as G, EXAMPLE, batches, readnp, save, digest, indices, restore, token,
                    verify, specific, observations, gestures, save_main, csvout, run_jobs,
                    check_snapshot, snapshot)
from entry import INDEX, PARTS
import csv

OUT = ROOT/"results"/"elder"
LOCK = OUT/"plan.sha256"
FILES = [ROOT/x for x in ("ELDER.md","elder.json","device.py","elder.py","score.py","test_elder.py",
                           "results/entry.sha256")]
FILES += [ROOT.parent/x for x in ("unmet/results/G-plan.sha256","table/public_floor.py",
                                  "relay/c_life.py","nightfall/life.py","window/flowers.py")]


def checked():
    check_snapshot(LOCK)
    for f in (ROOT/"results/entry.sha256",ROOT.parent/"unmet/results/G-plan.sha256"):
        check_snapshot(f)


def read_world(seed,arm,folder):
    name = token(seed,arm)
    p,m,eyes,net,lamps,room = restore(seed,arm,folder)
    gest = readnp(folder/"gesture"/name)
    indices(seed,p.ids,gest["ids"])
    assert p.tick == room["tick"] == gest["tick"]
    tool = None
    if folder != G:
        tool = readnp(folder/"tool"/name)
        indices(seed,p.ids,tool["ids"])
        assert tool["tick"] == p.tick and tool["body_hash"] == digest(folder/"body"/name)
    return p,m,eyes,net,lamps,room,gest,tool


def validate(p,t,room,dev):
    verify(p,t)
    t.validate_bites()
    eq = np.testing.assert_array_equal
    for trace,k in ((t.stowed,"stored"),(t.picture,"pattern"),(t.remaining,"cool")):
        eq(trace[:,0],room[k])
    use = t.op>=0
    assert not (use & (~t.free | ~t.in_reach | t.loaded | t.hit | t.enter |
                       (t.intent>=0) | (t.note[...,3]>=0) | (t.stock_at<=0))).any()
    assert (t.trace[...,5][use]==10).all()
    eq(t.trace[...,0][use],t.before_position[use])
    eq(t.loaded[:,0], dev["basket"])
    after = (t.loaded & ~t.eat) | t.drop
    eq(after[:,:-1],t.loaded[:,1:])
    eq(after[:,-1],t.basket)
    assert (t.loaded <= t.stock_at).all() and (t.stock_at<=3).all()
    i = p.y.r
    kind = t.kind[:,None]
    food = t.trace[...,5] == 11+kind
    eq(t.eat, t.loaded & t.in_reach & food)
    assert not (food & ~t.eat & (t.before_position != p.tree[i,t.kind,None])).any()
    # stock includes the tray. Changes come only from old provisioning and eating.
    stock = t.trace[i,:,8+t.kind]
    eq(stock,t.stock_at-food)
    eq(t.stock_at[:,1:],np.minimum(3,stock[:,:-1]+
       ((np.arange(t.begin+1,p.tick)-p.shift)%24==0)))
    a,b = np.nonzero(t.eat[:,:-2])
    eq(t.trace[a,b+2,12],np.where(t.kind[a]==p.fertile()[a],28,4))
    start = (t.phase==0)&use
    following = np.column_stack((dev["last"]>=0,start[:,:-1]))
    eq(t.phase==1,following&(t.phase>=0))
    prev = np.column_stack((dev["last"],t.op[:,:-1]))
    eq(t.drop,following&(prev==t.rule[:,None])&(t.op==1-t.rule[:,None]))
    eq(t.last,np.where(start[:,-1],t.op[:,-1],-1))
    eq(t.freq,predicted(t.pages))
    assert (p.alive & (p.y.energy>0)).all()


def archive(world,t,folder,name):
    p,m,eyes,net,lamps,room,gest,dev = world
    extra = specific(t)
    use = t.op>=0
    extra[use] = 28+t.op[use]
    notes = observations(p.seed,t)
    log = gestures(t,notes,folder,name,gest)
    z = save_main(p,m,eyes,net,lamps,t,folder,name,t.signals(),extra,room)
    save(folder/"tool"/name,ids=p.ids,tick=p.tick,body_hash=digest(folder/"body"/name),
         **t.state_tool())
    save(folder/"events"/"main"/name,**notes,**log)
    save(folder/"raw"/"main"/name,**z,**t.room_data(),final_pos=p.y.pos,
         alive=p.alive,specific=extra,high=p.first)
    save(folder/"bites"/name,ids=p.ids,**t.starts)
    save(folder/"forks"/name,ids=p.ids,**t.fork_log())


def run(job):
    seed,arm,branch = job
    checked()
    folder = OUT/branch
    name = token(seed,arm)
    done = folder/"done"/name
    if done.exists():
        return describe(folder,seed,arm)
    with INDEX.open(encoding="utf-8-sig") as f:
        row, = [r for r in csv.DictReader(f) if r["filename"]==name]
    for part in PARTS:
        assert digest(G/part/name)==row[part+"_sha256"]
    then = perf_counter()
    world = read_world(seed,arm,G)
    p,_,eyes,_,_,room,_,_ = world
    dev = installation(p,branch=="reverse")
    assert p.tick==START
    t = Orchard(p,STEPS,eyes,room,dev).advance(p)
    validate(p,t,room,dev)
    archive(world,t,folder,name)
    save(folder/"trial"/name,**t.trials())
    parts = PARTS+["tool","raw/main","events/main","trial","raw/old","raw/relay","forks","bites"]
    hashes = {k:digest(folder/k/name) for k in parts}
    save(done,hashes=np.array(list(hashes.values())),paths=np.array(parts),
         n=len(p.ids),tick=p.tick,lowest=t.trace[...,6].min(),high=p.y.energy.max(),
         low=p.y.energy.min(),elapsed=round(perf_counter()-then,2))
    print(branch,name,p.tick,round(perf_counter()-then,1),flush=True)
    return describe(folder,seed,arm)


def describe(folder,seed,arm):
    name = token(seed,arm)
    d = readnp(folder/"done"/name)
    assert d["tick"] == START+STEPS
    for key,h in zip(d["paths"],d["hashes"]):
        assert digest(folder/key/name)==h
    return dict(branch=folder.name,seed=seed,arm=arm,file=name,
                **{k:d[k].item() for k in ("n","tick","lowest","high","low","elapsed")},
                **{k+"_sha256":h for k,h in zip(d["paths"],d["hashes"])})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","initial","confirm","all"))
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    if args.stage=="plan" and not LOCK.exists():
        snapshot(LOCK,FILES)
    checked()
    if args.stage!="plan":
        jobs = [(s,a,b) for s,a in batches(args.stage,True)
                for b in ("main","reverse") if b=="main" or s!=EXAMPLE]
        csvout(OUT/("life-"+args.stage+".csv"),run_jobs(run,jobs,args.workers))
