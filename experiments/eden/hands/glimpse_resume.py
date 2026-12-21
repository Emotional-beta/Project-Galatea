"""Open a saved 004-H family without advancing either person's clock."""
from glimpse_base import (np,Days,roster,COMMON,SPAN,BLOCKS,BEGIN,Y,NATURAL,read,readnp,
                          period,check_snapshot,folder,token,digest,eq)
from glimpse_life import check_kid
from glimpse_elders import load
from neighbor_life import restore,LagTape
from neighbor_eye import grid,unpack


def family(x,c="linked",b=BLOCKS-1):
    """Return batch and index for a real continuation. A diagnostic life cannot be mixed in."""
    assert c in NATURAL and x in roster()
    check_snapshot(period(b)/"complete.sha256")
    name = token(x["seed"],x["arm"])
    rec, = [r for r in read(period(b)/"children.csv") if r["condition"]==c and r["file"]==name]
    check_kid(rec)
    root = folder(c,b)
    p = Days.load(root/"body"/name)
    t,s,w,n = (readnp(root/k/name) for k in ("tool","social","window","net"))
    eyes = readnp(COMMON/c/name)
    assert digest(COMMON/c/name)==rec["sight_hash"]==t["observation_hash"]
    assert digest(root/"body"/name)==t["body_hash"]
    end = BEGIN+(b+1)*SPAN
    assert p.tick+Y["days_start"]==end and p.alive.all()
    assert n["tick"]==s["tick"]==t["tick"]==w["begin"]+SPAN==end
    eq(p.y.at,96000+600*p.tick)
    index, = np.flatnonzero(p.ids==x["id"])
    for z in (s,w,t,n):
        eq(p.ids,z["ids"])
    eq(s["pairs"][:,index],[x["peer0"],x["peer1"]])
    child = dict(index=index,body=p,tool=t,memory=restore(p,t,eyes,c),
                 recent=LagTape(p,t,end,end),habit=w["h"].copy(),
                 social={k:unpack(s,k) for k in ("fruit","move")},
                 shared={k:n[k].copy() for k in ("w","v","trace","count")})
    assert grid(child["social"]["move"]).shape==(128,16,4,9)
    assert child["shared"]["w"].shape==(128,24,29)
    assert child["shared"]["v"].shape==(128,14,25)
    elder_name = token(x["elder_seed"],x["arm"])
    er, = [r for r in read(period(b)/"elders.csv") if r["file"]==elder_name]
    world,wheel = load(x["elder_seed"],x["arm"],b,er)
    ix, = np.flatnonzero(world[0].ids==x["elder_id"])
    assert world[0].tick==end and world[2]["mate"][ix]>=0
    assert wheel[ix].shape==(6,7,4,2)
    return child,dict(index=ix,world=world,counter=wheel)


def example(b=BLOCKS-1):
    x = next(r for r in roster() if r["dark"] and r["seed"]==46502)
    a,e = family(x,b=b)
    p,i = a["body"],a["index"]
    print(p.seed,p.arm,p.ids[i],"next",p.tick,"age in seconds",p.y.at[i],
          "household",x["cluster"],"world",e["world"][0].tick)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    example()
