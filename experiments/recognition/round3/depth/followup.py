"""Exploratory follow-up after the initial optimal design spent ten as 8+2."""
from depth import np, pool, greedy, SCHEDULES, compute, save, sys, ROOT, perf_counter
import csv

if __name__=="__main__":
    assert __debug__
    start = perf_counter()
    pilot = "--pilot" in sys.argv
    banks = {n:pool(n) for n in (6,8,10)}
    control = {}
    with (ROOT/"questions.csv").open(encoding="utf-8") as f:
        frozen = list(csv.DictReader(f))
    for name,schedule in SCHEDULES.items():
        rows, control[name] = greedy(schedule,banks)
        assert [int(r["index"]) for r in frozen if r["scheme"]==name]==[r["index"] for r in rows]
        assert all(len(r["A"])<=8 for r in rows)
        np.testing.assert_array_equal(control[name][:32], control[name][32:])
    items,probs = banks[10]
    take = [i for i,r in enumerate(items) if not r[1]]
    banks[10] = [items[i] for i in take], probs[:,take]
    rows, forced = greedy(SCHEDULES["mixed"], banks)
    assert sum(len(r["A"])==10 for r in rows)==16
    assert np.any(forced[:32]!=forced[32:])
    if not pilot:
        save("forced_questions.csv",rows)
    results = []
    for seed in ((39825,) if pilot else (39823,39824)):
        for which,prob in control.items():
            for r in compute(dict(eight=prob,mixed=forced),seed,2 if pilot else 64,30 if pilot else 2000):
                results.append(dict(control=which,**r))
        print(seed,round(perf_counter()-start,2))
    if not pilot:
        save("forced_results.csv",results)
