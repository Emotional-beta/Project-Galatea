"""Teacher-forced replay of spontaneous Day 45. All online updates use Days.play."""
import sys
from time import perf_counter

from common import TRAIN, TEST, DAY, np, cohort, Results, write, sources, dump
from kernel import policy, _hidden
from daylife import D


def observation(p):
    """Snapshot only inputs needed before each reference action."""
    y = p.y
    hand = (y.obj[:,0]<0).astype(int) + 2*(y.obj[:,1]<0)
    return y.pos.copy(), y.obj.copy(), hand, y.memory[y.r, hand].copy()


def event_data(p, before, act):
    pos, obj, hand, mem = before
    y = p.y
    move = np.where(act >= 5, act-5, act).clip(0,3)
    target = np.where((act==4)|(act==9), pos, D[pos, move])
    area = np.select([target==y.bin[:,0],target==y.bin[:,1],target>=20,
                      (target==2)|(target==7)], [0,1,2,3], 4)
    history = mem[y.r, area]
    event = (obj!=y.obj).any(1)
    active = act < 10
    np.testing.assert_array_equal(y.memory[y.r[active],hand[active],area[active],-1],
                                  2*event[active].astype(int)-1)
    # ternary history + context, including zero for missing observations
    code = ((history.astype(int)+1) @ np.array([27,9,3,1]))
    return hand*5+area, code, area, history, event


def fit(p, steps):
    hits, totals = np.zeros((2,15,81))
    for _ in range(steps):
        before = observation(p)
        a = p.step()[:,5].astype(int)
        ctx, code, _, _, y = event_data(p, before, a)
        mask = a<10
        idx = ctx[mask], code[mask]
        np.add.at(hits, idx, y[mask])
        np.add.at(totals, idx, 1)
    rate = (hits.sum(1)+1)/(totals.sum(1)+2)
    return rate, (hits+8*rate[:,None])/(totals+8), int(totals.sum())


def quantiles(q, law, act, draw):
    """Set only action quantiles. Keep the reference tie between equally near objects."""
    active = 1-law[:,10]
    cond = law[:,:9].copy()
    cond[:,4] += law[:,9]
    cond /= active[:,None]
    j = np.where(act==9,4,np.minimum(8,act))
    idx = q.y.r, j
    draw[:,0] = np.where(act==10, (active+1)/2, active/2)
    draw[:,1] = cond.cumsum(1)[idx] - cond[idx]/2


def accept(q, law, act, draw):
    play = act <= 10
    quantiles(q,law,act,draw)
    actual = q.play(play, draw)
    np.testing.assert_array_equal(act[play], actual)


def emit(p, steps, rates, stats):
    from contact import METHODS, decode
    trial = {name:decode(p,name) for name in METHODS}
    n = len(p.ids)
    free, active = np.zeros((2,n))
    distances = {k:np.zeros(n) for k in METHODS}
    brier, pred_error = {}, {}
    for t in range(steps):
        before = observation(p)
        draw = p.draws()[:,5:8].copy()
        ref_law = policy(p)
        act = p.step()[:,5].astype(int)
        ctx, code, area, hist, event = event_data(p,before,act)
        free += act<=10
        active += act<10
        hand = before[2]
        indices = p.y.r, area
        forecasts = dict(window=(1+(hist>0).sum(1))/(2+(hist!=0).sum(1)),
                         context=rates[0][ctx], table=rates[1][ctx,code])
        for name,q in trial.items():
            law = policy(q)
            distances[name] += .5*np.abs(law-ref_law).sum(1)*(act<=10)
            y = q.y
            hidden = _hidden(y, y.memory[y.r, hand])[indices]
            forecasts[name] = 1/(1+np.exp(-((hidden*y.u[:,:8]).sum(1)+y.u[:,8])))
            accept(q,law,act,draw)
            play = act<=10
            # Everything except network parameters must remain paired in free-play.
            np.testing.assert_array_equal(y.pos[play], p.y.pos[play])
            np.testing.assert_array_equal(y.obj, p.y.obj)
            np.testing.assert_array_equal(y.memory, p.y.memory)
            np.testing.assert_array_equal(q.routine, p.routine)
            y.pos[:] = p.y.pos  # synchronize non-play food walks
            if name == "full":
                np.testing.assert_array_equal(law, ref_law)
                for k in "muv":
                    np.testing.assert_array_equal(getattr(y,k), getattr(p.y,k))
        for name,f in forecasts.items():
            brier.setdefault(name,np.zeros(n))[:] += (act<10)*(f-event)**2
            pred_error.setdefault(name,np.zeros(n))[:] += (act<10)*np.abs(f-forecasts["full"])
    assert (active>0).all()
    stats.add("original", "counts", steps, dict(active=active, free=free))
    for name in brier:
        metrics = dict(brier=brier[name]/active, penalty=(brier[name]-brier["full"])/active,
                       pred_error=pred_error[name]/active)
        if name in METHODS:
            metrics["choice"] = distances[name]/free
        stats.add(name,"day",steps,metrics,keep=name in METHODS)
    return dict(active=int(active.sum()), free=int(free.sum()), min_active=int(active.min()))


def main(pilot):
    start = perf_counter()
    sources()
    stats = Results()
    # Pilot uses a full day of eight identities to include sufficient active trials.
    rates = fit(cohort(TRAIN, 8 if pilot else 256), DAY)
    info = {"fit_events": rates[-1]}
    for seed in ([TRAIN] if pilot else TEST):
        p = cohort(seed, 8 if pilot else 256)
        stats.start(p)
        info[str(seed)] = emit(p,DAY,rates,stats)
        print(seed, info[str(seed)], "elapsed", round(perf_counter()-start,2), flush=True)
    if not pilot:
        write("replay", stats.stats)
        write("replay_person", stats.paired)
        dump("exposures",info)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--pilot"]):
        raise SystemExit("usage: replay.py [--pilot]")
    main(bool(sys.argv[1:]))
