"""Pair the same forecasting system with a single, self-triggered grace period."""
import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from time import perf_counter
import numpy as np
from adaptive import Intervention
from change import actor, WORLDS, CONFIGS
from islands import Islands, RESULTS, summarize
from predict import MONITOR
from study import schedule

SEEDS = (1013301,1013302,1013303,1013304)
# 24 waking seconds of monitoring for every branch. No forced change of color.
GATE = Intervention(duration=24,repeat=False,threshold=2)
ARMS = {
    "plain":GATE,
    "soft":replace(GATE,soften=.25),
    "sleep":replace(GATE,rest=6,low_cost=6),
    "awake6":replace(GATE,low_cost=6),
    "awake24":replace(GATE,low_cost=24),
    "first24":replace(GATE,low_cost=24,threshold=1),
}
# Start with the fast estimate and the more conservative planner.
SPECS = [("original",None,MONITOR)]
for name in ("slow6","fast"):
    SPECS += [(name if extra=="plain" else name+"_"+extra, CONFIGS[name],arm) for extra,arm in ARMS.items()]


def run(seed):
    rows,arrays,cache=[],{},{}
    at=schedule(seed,1024)
    for label,model,spec in SPECS:
        if model not in cache:
            cache[model]=Islands(seed,agent_type=actor(model)).grow()
        for mode in WORLDS:
            t=perf_counter()
            utc=datetime.now(timezone.utc).isoformat()
            d,_=cache[model].branch(spec,mode,at=at)
            assert np.all(d["slept"]<=spec.rest) and np.all(d["saving"]<=spec.low_cost)
            # Accidental attribution can trigger before the switch. Keep every such life.
            if not spec.repeat:
                assert np.all(d["false_early"]+d["alarms"]<=1)
            i=len(rows)
            info=summarize(d)
            rows.append(dict(seed=seed,case=i,label=label,mode=mode,**info,
                spec=json.dumps(dict(model=asdict(model) if model else None,response=asdict(spec)),sort_keys=True),
                start_utc=utc,elapsed=round(perf_counter()-t,3)))
            arrays.update({f"{i}_{k}":v for k,v in d.items()})
            print(seed,label,mode,info["alert"],info["alive"],info["selective"],flush=True)
    np.savez_compressed(RESULTS/f"joint-{seed}.npz",**arrays)
    with (RESULTS/f"joint-{seed}.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seeds",type=int,nargs="*")
    for seed in parser.parse_args().seeds or SEEDS:
        run(seed)

