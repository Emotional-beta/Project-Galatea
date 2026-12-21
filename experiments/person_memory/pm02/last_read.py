"""How much of a trace is written while the old window is being overwritten?"""
import sys
from time import perf_counter

from common import (np, TRAIN, TEST, DAY, WASH, ARMS, Results, apply, assert_matched, cohort,
                    deepcopy, histories, net, scores, tv, write, sources)
from kernel import policy, _hidden
from replay import observation, event_data, accept


def crossing(p, stats):
    pair, st = histories(p,"wood")
    h, a = st
    diff = pair[0].y.memory!=pair[1].y.memory
    assert diff[:,h,a].all() and (diff.sum((1,2,3))==4).all()
    grid = []
    for source in pair:
        for record in pair:
            z = deepcopy(source)
            z.y.memory[:,h,a] = record.y.memory[:,h,a]
            apply(z, WASH[:4], *st)
            if grid:
                assert_matched(grid[0],z)
            grid.append(z)
    for z in grid:
        for x,y in zip(scores(net(z,pair[0]),*st),scores(net(grid[0],pair[0]),*st)):
            np.testing.assert_array_equal(x,y)
    reports = {}
    for output, values in zip(("choice","prediction"), zip(*(scores(z,*st) for z in grid))):
        aa,ab,ba,bb = values
        total = aa-bb
        network = .5*((aa-ba)+(ab-bb))
        record = .5*((aa-ab)+(ba-bb))
        np.testing.assert_allclose(total,network+record,atol=1e-15,rtol=0)
        def norm(x):
            return tv(x,0) if x.ndim>1 else np.abs(x)
        for name, val in dict(total=total,network=network,window=record,
                             interaction=aa-ab-ba+bb, on_A=aa-ab,on_B=ba-bb).items():
            reports[output+"_"+name] = norm(val)
        # Project the population response jointly to avoid divisions by tiny individual effects.
        flat = total.reshape(len(p.ids),-1)
        dot = np.sum(record.reshape(flat.shape)*flat,axis=1)
        mag = np.sum(flat**2,axis=1)
        reports[output+"_window_projection"] = dot/mag.mean()
    stats.add("cross","MRRM",4,reports)


def estimates(p, hand):
    y = p.y
    hidden = _hidden(y,y.memory[y.r,hand])
    return 1/(1+np.exp(-((hidden*y.u[:,None,:8]).sum(2)+y.u[:,8,None])))


def summarize(seed, label, eligible, values, rows):
    grouped = eligible.reshape(len(ARMS),-1)
    count = grouped.sum(0)
    use = count>0
    n = int(use.sum())
    if not n:
        raise ValueError("no eligible actors")
    boot = np.random.default_rng([seed,2026,4]).integers(n,size=(2000,n))
    for key, x in values.items():
        total = np.where(eligible,x,0.).reshape(grouped.shape).sum(0)
        mean = total[use]/count[use]
        lo,hi = np.quantile(mean[boot].mean(1),[.025,.975])
        rows.append(dict(seed=seed, group=label, metric=key, paths=int(eligible.sum()),
                         people=n,mean=mean.mean(),lo=lo,hi=hi,median=np.median(mean),
                         p95=np.quantile(mean,.95),max=mean.max()))


def natural(p, rows):
    n = len(p.ids)
    done = np.zeros(n,bool)
    free, active, onset, hands, prev, was_change = np.zeros((6,n))
    variants = {name:deepcopy(p) for name in ("flip","omit")}
    record = {name:np.zeros((6,n)) for name in variants}
    for t in range(DAY):
        draw = p.draws()[:,5:8].copy()
        before = observation(p)
        hand = before[2]
        law, forecast = policy(p), estimates(p,hand)
        act = p.step()[:,5].astype(int)
        _,_,area,hist,event = event_data(p,before,act)
        new = ~done & (act<10) & (hand>0) & (area==4) & (hist[:,0]!=0)
        free += done & (act<=10)
        active += done & (act<10)
        onset[new], hands[new], prev[new], was_change[new] = t+1, hand[new], hist[new,0], event[new]
        for name, q in variants.items():
            now, gap, later, penalty, pred_error, before_gap = record[name]
            idx = q.y.r[new],hand[new],4,0
            assert (q.y.memory[idx]==hist[new,0]).all()
            q.y.memory[idx] *= -1 if name=="flip" else 0
            candidate = policy(q)
            a = q.y.r,area
            score = estimates(q,hand)[a]
            before_gap[new] = np.abs(forecast[a]-score)[new]
            valid = done & (act<10)
            penalty += valid*((score-event)**2-(forecast[a]-event)**2)
            pred_error += valid*np.abs(score-forecast[a])
            later += (done & (act<=10))*.5*np.abs(law-candidate).sum(1)
            accept(q,candidate,act,draw)
            np.testing.assert_array_equal(q.y.obj,p.y.obj)
            np.testing.assert_array_equal(q.y.pos[act<=10],p.y.pos[act<=10])
            q.y.pos[:] = p.y.pos
            np.testing.assert_array_equal(q.y.memory,p.y.memory)
            np.testing.assert_array_equal(q.routine,p.routine)
            for held in (1,2):
                ix = np.flatnonzero(new & (hand==held))
                if not len(ix):
                    continue
                base, alt = p.select(ix), q.select(ix)
                left,lpred = scores(base,held,4)
                right,rpred = scores(alt,held,4)
                now[ix] = tv(left,right)
                gap[ix] = np.abs(lpred-rpred)
                for x,y in zip(scores(net(alt,base),held,4), (left,lpred)):
                    np.testing.assert_array_equal(x,y)
        done |= new
    summarize(p.seed,"eligible",done,dict(first_tick=onset, wood=hands==2, oldest_plus=prev==1,
                                        object_changed=was_change, later_free=free, later_active=active),rows)
    for name,(now,gap,later,penalty,pred_error,before_gap) in record.items():
        summarize(p.seed,name,done,dict(choice=now,predict=gap,prior_predict=before_gap),rows)
        summarize(p.seed,name,free>0,dict(later_tv=later/np.maximum(1,free)),rows)
        summarize(p.seed,name,active>0,dict(brier_penalty=penalty/np.maximum(1,active),
                                          later_predict=pred_error/np.maximum(1,active)),rows)


def main(pilot):
    sources()
    stats, rows = Results(), []
    start = perf_counter()
    for seed in ([TRAIN] if pilot else TEST):
        p = cohort(seed,8 if pilot else 256)
        stats.start(p)
        crossing(p,stats)
        natural(p,rows)
        print(seed, round(perf_counter()-start,1), flush=True)
    if not pilot:
        write("cross",stats.stats)
        write("last_read",rows)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--pilot"]):
        raise SystemExit("usage: last_read.py [--pilot]")
    main(bool(sys.argv[1:]))
