"""Confirmatory and sensitivity experiments for object-specific forecasts.

The same script also produces control branches with the unchanged policy or a
discrete trigger. Do not give Forecast a reaction to the measured alarms.
"""
import argparse
import csv
import json
from dataclasses import asdict, replace
from datetime import datetime, timezone
from time import perf_counter
import numpy as np

from study import schedule, STRATEGIES
from forecast import Prediction, make_forecast
from islands import Adaptive, Intervention, Islands, RESULTS, summarize


SEEDS = (713301,713302,713303,713304)
# No response to the passive observer's alarm. The model receives attributed
# outcomes, not the observer's change statistic.
MONITOR = Intervention(duration=0)
PRESETS = {
    "count":Prediction(history="all",retain=1),
    "slow":Prediction(retain=.8),
    "slow6":Prediction(retain=.8,horizon=6),
    "half":Prediction(retain=.5),
    "half6":Prediction(retain=.5,horizon=6),
    "fast":Prediction(retain=.25),
    "surprise":Prediction(history="surprise",retain=.3),
    "surprise6":Prediction(history="surprise",retain=.3,horizon=6),
}


def setup(suite,seed,label,n=1024,watch=()):
    model = PRESETS.get(label)
    agent = make_forecast(model) if model else Adaptive
    b = Islands(seed,n=n,watch=watch,agent_type=agent,jitter=int(suite=="timing"))
    if suite=="birth":
        b.agent.arm(MONITOR if model else STRATEGIES[label])
    return b.grow()


def presets(suite):
    if suite=="predict":
        return (["original","two"]+list(PRESETS),["stable","reverse","once","loss","return"])
    if suite=="timing":
        return (["original","two","slow","slow6","half","half6","fast","surprise6"],
                ["stable","reverse","once"])
    if suite=="birth":
        return (["original","two","slow6","half","half6","fast","surprise6"],
                ["stable","reverse"])
    if suite=="last":
        return (["original","two","half","slow6","half6","fast","surprise6"],
                ["stable","reverse","return"])
    raise ValueError(suite)


def measure(suite,seed):
    rows, arrays = [],{}
    labels,modes = presets(suite)
    at = schedule(seed,1024)
    shared = {}
    for label in labels:
        model = PRESETS.get(label)
        # The horizon affects decisions only after the new module is enabled.
        key = (label if suite=="birth" else (model.history,model.retain) if model else "no_model")
        if key not in shared:
            shared[key] = setup(suite,seed,label)
        b = shared[key]
        if model:
            b.agent.model = model
        monitor = MONITOR if model else STRATEGIES[label]
        for mode in modes:
            start = datetime.now(timezone.utc).isoformat()
            tic = perf_counter()
            d,_ = b.branch(monitor,mode,at=at,length=768 if suite=="last" else 256)
            summary = summarize(d)
            choices = {key:int(np.count_nonzero((d[key]>0) & d["eligible"])) if key in d else 0
                       for key in ("advised","changed_by_future","changed_by_prediction","info_chosen")}
            # Diagnostics count from first enablement, including youth in birth tests.
            i = len(rows)
            rows.append(dict(seed=seed,case=i,label=label,mode=mode,**summary,**choices,
                        spec=json.dumps(asdict(model or monitor),sort_keys=True),start_utc=start,
                        elapsed=round(perf_counter()-tic,3)))
            arrays.update({f"{i}_{k}":v for k,v in d.items()})
            print(seed,suite,label,mode,summary["eligible"],summary["risk"],summary["alive"],
                  summary["selective"],choices["changed_by_future"],flush=True)
    np.savez_compressed(RESULTS/f"{suite}-{seed}.npz",**arrays)
    with (RESULTS/f"{suite}-{seed}.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("suite")
    parser.add_argument("seeds",type=int,nargs="*")
    args=parser.parse_args()
    for seed in args.seeds or SEEDS:
        measure(args.suite,seed)
