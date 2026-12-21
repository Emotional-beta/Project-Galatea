"""Separate feedback from neutral drift. A legal ramp gives two outcomes for action 7."""
import sys
from time import perf_counter

from common import (np, TRAIN, TEST, WASH, Results, apply, assert_matched, cohort,
                    deepcopy, histories, net, scores, tv, write, sources, OUT, csv)
from kernel import policy, force, _hidden, predict


def trajectory(pair, st, seq, enabled):
    a,b = deepcopy(pair)
    record = []
    for symbol in seq:
        for p in (a,b):
            moves = [4,9] if symbol=="R" else [1 if p.y.pos[0]==11 else 0]
            for action in moves:
                undo = {k:getattr(p.y,k).copy() for k in "muv" if k not in enabled}
                force(p,action)
                for key, old in undo.items():
                    setattr(p.y,key,old)
        assert_matched(a,b)
        record.append(scores(a,*st)[0]-scores(b,*st)[0])
    return np.stack(record)


def paths(pair,st,stats,pilot):
    for label, word in [("learn_M","M"*8),("learn_R","R"*8),("learn_mix","MR"*4)]:
        closed, learn, neutral, opened = [trajectory(pair,st,word,e) for e in ("","mu","v","muv")]
        total = opened-closed
        interaction = opened-learn-neutral+closed
        mu = learn-closed+.5*interaction
        value = neutral-closed+.5*interaction
        np.testing.assert_allclose(total,mu+value,atol=1e-15,rtol=0)
        metrics = {k:tv(v,0).mean(0) for k,v in dict(total=total, mu_only=learn-closed,
                   v_only=neutral-closed, interaction=interaction, mu_share=mu, v_share=value).items()}
        if not pilot:
            with (OUT/"effects.csv").open(encoding="utf-8") as f:
                match = [float(r["mean"]) for r in csv.DictReader(f)
                         if r["seed"]==str(pair[0].seed) and r["condition"]=="wood" and
                         r["probe"]==label and r["step"]=="avg" and r["metric"]=="choice"]
            assert len(match)==1
            np.testing.assert_allclose(match[0],metrics["total"].mean(),rtol=0,atol=1e-14)
        dot = (mu*total).sum((0,2,3))
        power = (total**2).sum((0,2,3))
        # The reported mean is the ratio of sums, with a fixed whole-sample denominator.
        metrics["mu_projection"] = dot/power.mean()
        metrics["v_projection"] = (power-dot)/power.mean()
        stats.add("wood",label,8,metrics)


def readouts(p,st):
    anchor = deepcopy(p)
    anchor.y.pos.fill(12)
    anchor.y.obj[:] = [24,12]
    return scores(p,*st)[0], policy(anchor)[:,None,:], predict(anchor,0,3)


def push(p, st, event):
    q = deepcopy(p)
    q.y.pos.fill(7 if event else 12)
    q.y.obj[:] = [24,q.y.pos[0]]
    assert (q.y.bin == [10,14]).all()
    force(q,7)
    assert (q.y.obj[:,1]==12).all() and (q.y.memory[:,0,3,-1]==2*event-1).all()
    return q, readouts(net(p,q),st)


def ramp(pair,st,stats):
    for label in ("own","filled"):
        outcomes, strengths, gain = [],[],[]
        for p in deepcopy(pair):
            if label=="filled":
                p.y.memory[:,0,3]=[-1,1,1,-1]
            x = p.y.memory[:,0,3]
            fresh = x[:,-1]==0
            h = _hidden(p.y,p.y.memory[:,0])[:,3]
            zero, minus = push(p,st,0)
            one, plus = push(p,st,1)
            np.testing.assert_array_equal(zero.y.v,one.y.v)
            expected = .12*np.column_stack((x,np.ones(len(x))))[:,:,None]*(
                (1-h*h)*p.y.u[:,:8]*(~fresh[:,None]))[:,None,:]
            np.testing.assert_allclose(one.y.m-zero.y.m,expected,rtol=0,atol=1e-12)
            for z1,z0 in zip(readouts(net(p,one,"v"),st),readouts(net(p,zero,"v"),st)):
                np.testing.assert_array_equal(z1,z0)
            outcomes.append(tuple(a-b for a,b in zip(plus,minus)))
            strengths.append(plus[2]-minus[2])
            prior = predict(p,0,3)
            # Improvement on a second identical outcome, 50:50 weighting of two environments.
            gain.append(.5*(prior**2+(1-prior)**2-minus[2]**2-(1-plus[2])**2))
        left,right = outcomes
        change = left[2]-right[2]
        stats.add("ramp",label,1,dict(fresh=fresh,choice=tv(left[0],right[0]),
                  push=tv(left[1],right[1]),predict=np.abs(change),signed=change,
                  response_A=strengths[0],response_B=strengths[1],gain_A=gain[0],gain_B=gain[1],
                  gain_diff=gain[0]-gain[1],gain_abs=np.abs(gain[0]-gain[1])))


def main(pilot):
    sources()
    stats = Results()
    start = perf_counter()
    for seed in ([TRAIN] if pilot else TEST):
        p = cohort(seed,8 if pilot else 256)
        stats.start(p)
        pair, st = histories(p,"wood")
        for z in pair:
            apply(z,WASH[:4],*st)
        assert_matched(*pair)
        ramp(pair,st,stats)
        paths(pair,st,stats,pilot)
        print(seed, round(perf_counter()-start,1), flush=True)
    if not pilot:
        write("feedback",stats.stats)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--pilot"]):
        raise SystemExit("usage: feedback.py [--pilot]")
    main(bool(sys.argv[1:]))
