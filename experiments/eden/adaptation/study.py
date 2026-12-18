"""Batch runner for Eden 001-C. All reported switches happen after the listed second."""
import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from time import perf_counter
import numpy as np

from islands import Islands, Intervention, RESULTS, summarize, match_old

ORIGINAL = (412181,412182)
HIDDEN = (513301,513302,513303,513304)
BASE = Intervention()
TRY = replace(BASE, search="scarce")
STRATEGIES = {
    "original": BASE,
    "one": replace(TRY,threshold=1),
    "two": TRY,
    "three": replace(TRY,threshold=3),
    "noisy_motor": replace(TRY,search="random",mix=.55),
    "coin": replace(TRY,search="coin"),
    "switch": replace(TRY,search="switch"),
    "reuse": replace(TRY,teaching=.90),
    "soften": replace(TRY,soften=.25),
    "cheaper": replace(TRY,low_cost=24),
    "cheaper_alone": replace(BASE,low_cost=24),
    "soften_alone": replace(BASE,soften=.25),
    "newborn": replace(BASE,reset_known=True),
    "fade": replace(BASE,fade="color"),
    "global": replace(BASE,fade="global"),
    "global_try": replace(TRY,fade="global"),
    "fade_try": replace(TRY,fade="color"),
    "sample_long": replace(TRY,duration=84),
    "sample_short": replace(TRY,duration=12),
    "sleep_alone": replace(BASE,rest=6,low_cost=6),
    "sleep_fade": replace(BASE,rest=6,low_cost=6,fade="color"),
    "sleep_fade_try": replace(TRY,rest=6,low_cost=6,fade="color"),
    "sleep_try": replace(TRY,rest=6,low_cost=6),
    "sleep_full": replace(TRY,rest=6,low_cost=6,offline=1,fade="color"),
}


def scenarios(suite):
    def grid(names, modes):
        return [(mode,name,STRATEGIES[name]) for mode in modes for name in names.split()]
    if suite == "classic":
        return grid(" ".join(STRATEGIES),["reverse"]) + grid(
            "original one two three coin fade_try sleep_try",["stable","once"])
    if suite in ("sleep","blind-sleep"):
        return [("reverse",f"S{nap}_L{low}_M{mem}_F{fade}",
                 replace(TRY,rest=6*nap,low_cost=6*low,offline=mem,fade="color" if fade else "off"))
                for nap in (0,1) for low in (0,1) for mem in (0,1) for fade in (0,1)]
    if suite == "hidden":
        return grid("original one two three noisy_motor coin switch fade global fade_try soften cheaper cheaper_alone "
                    "sleep_fade_try sample_long", ["reverse"]) + grid("original one two three",["stable","once"])
    if suite == "stress":
        return grid("original one two three fade_try cheaper",["return","loss","noisy"])
    if suite == "variable":
        return grid("original one two three",["stable","reverse","once"])
    raise ValueError(suite)


def schedule(seed,n):
    return np.random.default_rng([761,seed]).integers(288,384,size=n,dtype=np.int32)


def measure(suite,seed):
    RESULTS.mkdir(exist_ok=True)
    base = Islands(seed,jitter=int(suite=="variable")).grow()
    at = 256 if suite in ("classic","sleep") else schedule(seed,base.n)
    rows, arrays = [], {}
    for i,(mode,label,options) in enumerate(scenarios(suite)):
        start = datetime.now(timezone.utc).isoformat()
        tic = perf_counter()
        d,_ = base.branch(options,mode,at=at)
        if suite=="classic" and label=="original" and mode in ("reverse","stable"):
            match_old(seed,d,mode)
        stats = summarize(d)
        row = dict(case=i,seed=seed,label=label,mode=mode,**stats,
                   spec=json.dumps(asdict(options),sort_keys=True),start_utc=start,elapsed=round(perf_counter()-tic,3))
        rows.append(row)
        arrays.update({f"{i}_{k}":v for k,v in d.items()})
        print(seed,suite,i,label,mode,*(stats[k] for k in ["risk","alert","alt_eat","three","alive","selective"]),
              row["elapsed"],flush=True)
    np.savez_compressed(RESULTS/f"{suite}-{seed}.npz",**arrays)
    with (RESULTS/f"{suite}-{seed}.csv").open("w",newline="",encoding="utf-8") as f:
        wr = csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("suite")
    parser.add_argument("seeds",type=int,nargs="*")
    args=parser.parse_args()
    seeds=ORIGINAL if args.suite in ("classic","sleep") else HIDDEN
    for seed in (args.seeds or seeds):
        measure(args.suite,seed)
