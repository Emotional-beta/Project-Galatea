"""Post-hoc paired choices. Only write final-probes*.csv."""
import csv
from copy import deepcopy
from interventions import comparisons
from daylife import ARMS, DAY, OUT, Days, np, readout


def scene(base, hour=15, energy=24, pressure=.25):
    p = deepcopy(base)
    p.tick = 7*DAY + 6*((hour-8)%24)
    p.s[:] = pressure
    p.y.energy[:] = energy
    p.y.pos[:] = 12
    p.asleep[:] = False
    p.stock[:] = 1
    p.tree[:] = [11,13]
    p.expected[:] = p.calories[:] = p.interval[:] = 0
    p.pending[:] = -1
    p.lastbite[:] = p.tick-24
    return p


def choices(p,draw):
    a, _ = p.decide(draw)
    high = p.fertile()
    return dict(food=np.isin(a,[11,12,14,15]),rich=(a==11+high)|(a==14+high),
                sleep=a==13,free=a==-1)


def pairs(base, draw):
    for name,a,b in comparisons(base,draw):
        # Original forget/pressure modes also replace the planner, so omit them.
        if name not in ("forget_expected","no_phase"):
            yield name,a,b
    lunch = scene(base)
    night = scene(base,23,48,.65)
    for name, a, b in (
        ("lower_energy",scene(base,energy=40),lunch),
        ("night_phase",scene(base,15,48,.65),night),
        ("night_pressure",scene(base,23,48,.25),night),
        ("night_full",night,scene(base,23,68,.65))):
        yield name, choices(a,draw), choices(b,draw)
    rng = np.random.default_rng([14408,base.seed])
    order = rng.permutation(len(base.ids))
    for label,p in (("hungry",lunch),("bedtime",night)):
        other = deepcopy(p)
        other.brain[order] = p.brain[np.roll(order,1)]
        other.belief[:] = readout(other.brain)
        yield label+"_memory",choices(other,draw),choices(p,draw)
    empty = deepcopy(lunch)
    high = lunch.fertile()
    r = lunch.y.r
    empty.tree[r,high] = 12
    empty.stock[r,1-high] = 0
    empty.lastbite[:] = empty.tick-1
    for label,i in (("high",high),("low",1-high)):
        p = deepcopy(empty)
        p.pending[:,1] = i
        p.expected[:,1] = p.belief[r,i]
        p.calories[:,1] = np.where(i==high,28.,4.)
        p.interval[:,1] = 24
        yield "bite_"+label,choices(empty,draw),choices(p,draw)
        if label == "low":
            fixed = deepcopy(p)
            fixed.expected[:,1] = 4
            yield "fixed_low",choices(p,draw),choices(fixed,draw)
        if label == "high":
            hidden = deepcopy(p)
            hidden.calories[:,1] = 4
            yield "unseen", choices(p,draw),choices(hidden,draw)
            hidden = deepcopy(p)
            p.mode = "gutless" if base.mode=="steady" else "forget"
            yield "omit",choices(hidden,draw),choices(p,draw)


def scan(base,draw):
    p = scene(base)
    for h in range(24):
        p.tick = 7*DAY + 6*((h-8)%24)
        for s in (.25,.55,.65,.75,.85,.97):
            p.s[:] = s
            for e in range(16,73,4):
                p.y.energy[:] = e
                yield dict(hour=h,pressure=s,energy=e,
                           **{k:v.sum() for k,v in choices(p,draw).items()})


def bedtime(base):
    # Start at 23:00 and continue 2 h with normal deterministic per-tick draws.
    for e in (24,40,48,56,68):
        p = scene(base,23,e,.65)
        trace = np.stack([p.step()[:,5] for _ in range(12)],axis=1)
        assert p.alive.all()
        def first(mask):
            return np.where(mask.any(1), mask.argmax(1),12)
        eat = first(np.isin(trace,[11,12]))
        sleep = first(trace==13)
        yield dict(energy=e, food_first=(trace[:,0]>=14).sum(),
                   ate_then_slept=((eat<sleep)&(sleep<12)).sum(),
                   sleep_first=(sleep<eat).sum(), ate_only=((eat<12)&(sleep==12)).sum(),
                   neither=((eat==12)&(sleep==12)).sum())


def run():
    tables = dict(pairs=[],scan=[],bedtime=[],belief=[])
    for arm in ARMS:
        p = Days.load(OUT/f"day7-steady-{arm}-15311.npz")
        assert p.mode=="steady" and p.tick==7*DAY and p.alive.all()
        np.testing.assert_array_equal(readout(p.brain),p.belief)
        low = (p.y.r,1-p.fertile())
        tables["belief"].append(dict(arm=arm,n=len(p.ids),low_untried=(p.count[low]==0).sum(),
            low_median=np.median(p.belief[low]),high_median=np.median(p.belief[p.y.r,p.fertile()])))
        draw = p.draws().copy()
        for mode in ("steady","gru"):
            base = deepcopy(p)
            base.mode = mode
            info = dict(arm=arm,mode=mode,n=len(base.ids))
            for name,a,b in pairs(base,draw):
                for k in ("food","rich","sleep","free"):
                    diff = (b[k].astype(float)-a[k])*100
                    if name in ("unseen","hidden_gain"):
                        assert not diff.any()
                    margin = 1.96*diff.std(ddof=1)/np.sqrt(len(diff))
                    tables["pairs"].append(dict(**info,name=name,metric=k,a=a[k].sum(),
                        b=b[k].sum(),diff=round(diff.mean(),3),lo=round(diff.mean()-margin,3),
                        hi=round(diff.mean()+margin,3)))
            for row in scan(base,draw):
                assert row["food"]+row["sleep"]+row["free"]==len(base.ids)
                tables["scan"].append(dict(**info,**row))
            for row in bedtime(base):
                assert sum(row[k] for k in ("ate_then_slept","sleep_first","ate_only","neither"))==len(base.ids)
                tables["bedtime"].append(dict(**info,**row))
    for name, rows in tables.items():
        with (OUT/f"final-probes-{name}.csv").open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    run()


