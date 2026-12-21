"""Rebuild selected prefixes using the complete saved household and child bodies."""
from reach_house import previous,records_for,Table
from reach_life import scenes
from reach_base import *


def samples():
    chosen = {}
    for seed,arm in JOBS:
        for b in range(BLOCKS):
            a,z = scenes(seed,arm,b,["chosen","dish_picture","q","roll"])
            f = readnp(period(b)/"probes"/token(seed,arm))
            eq(f["ids"],[x["id"] for x in a])
            pic,u = z["dish_picture"],z["roll"]
            change = z["chosen"]!=f["swap_opening"]
            aligned = pic%2==pic//2
            q0,q1 = [np.take_along_axis(z["q"],i[...,None],axis=2)[...,0] for i in (pic,pic^2)]
            eq(change,(u<q0)!=(u<q1))
            good = z["chosen"]!=aligned
            for label,mask in (("toward",change&good),("away",change&~good),
                               ("unchanged",~change&(np.abs(q0-q1)>1.e-9))):
                for i,k in zip(*np.nonzero(mask&f["visible"])):
                    r = a[i]
                    rank = (int(k),int(b),seed,arm,r["id"])
                    key = (r["group"],label)
                    if key not in chosen or rank<chosen[key][0]:
                        chosen[key] = (rank,dict(r,category=label,cycle=int(k)))
    return [r for _,r in chosen.values()]


def check(r):
    seed,arm,ident,b = r["seed"],r["arm"],r["id"],r["block"]
    es,ei = r["elder_seed"],r["elder_id"]
    k = r["cycle"]
    j = k*CYCLE
    visits = records_for(es,arm,b)
    i, = [m for m,x in enumerate(visits) if x["elder_id"]==ei]
    z = readnp(window(es,arm,b))
    assert (z["seed"][i],z["child"][i],z["ids"][i])==(seed,ident,ei)
    assert z["allowed"][i,k] and z["other"][i,k]<6
    pic,u = int(z["dish_picture"][i,k]),float(z["roll"][i,k])
    choices = []
    for orientation in (0,2):
        world,_,counts = previous(es,arm,b)
        p,_,eyes,_,_,room,_,dev = world
        t = Table(p,eyes,room,dev,visits,b,counts)
        assert t.pic[i,k]==pic
        t.pic[i,k] ^= orientation
        ix,child,dish = next(group for group in t.groups if i in group[0])
        local, = np.flatnonzero(ix==i)
        assert child.p.ids[local]==ident
        dish.picture[local,k] ^= orientation
        cls = type(p)
        try:
            p.__class__ = t.Actor
            t.capture(p,j+1)
        finally:
            p.__class__ = cls
        assert p.tick==r["begin"]+j+1
        h = t.hosts[i]
        eq(t.trace[t.hosts,:j],z["elder_trace"][:,:j])
        eq(t.trace[t.partners,:j+1],z["elder_partner_trace"][:,:j+1])
        eq(t.gaze[t.hosts,:j+1],z["elder_gaze"][:,:j+1])
        eq(t.before_position[t.hosts,:j+1],z["elder_pos"][:,:j+1])
        eq(t.kid[:,:j+1],z["kid_pos"][:,:j+1])
        eq(t.chosen[:,:k],z["chosen"][:,:k])
        eq(t.q[:,:k+1],z["q"][:,:k+1])
        eq(t.roll[:,:k+1],z["roll"][:,:k+1])
        eq(t.pre[:,:k+1],z["pre"][:,:k+1])
        eq(t.level[:,:k+1],z["level"][:,:k+1])
        eq(t.allowed[:,:k+1],z["allowed"][:,:k+1])
        eq(child.day.trace[local,j%DAY],z["kid_trace"][i,j])
        if not orientation:
            eq(t.trace[t.hosts,j],z["elder_trace"][:,j])
        assert t.chosen[i,k]==t.contact[h,j]==(u<z["q"][i,k,pic^orientation])
        choices.append(dict(turn=int(t.contact[h,j]),act=int(t.trace[h,j,5]),
                            probability=float(t.q[i,k,pic^orientation])))
        del t,child,p,world
    assert (choices[0]["turn"]==choices[1]["turn"])==(r["category"]=="unchanged")
    return dict(r,tick=r["begin"]+j,picture=pic,roll=u,
                **{key+str(index):value for index,c in enumerate(choices) for key,value in c.items()})


def run():
    check_snapshot(SCORED)
    found = run_jobs(check,samples(),3)
    if found:
        csvout(OUT/"retrace.csv",found)
    for r in found:
        print(r["group"],r["category"],r["tick"],r["turn0"],r["turn1"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    run()
