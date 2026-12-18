"""Check that the new predictor can live with its own early choices, from birth."""
from copy import deepcopy
import sys
from pathlib import Path
import numpy as np
from free.transfer.live_transfer import (Participant,Counter,PRESETS,MONITOR,Islands,PLANS,
              develop,follow,NEW,MODES,START,HERE as DONORS)
from functools import partial
from results_table import write,OUT,interval

VERSIONS=("half","adult","birth")


def simulate(seed):
    data={}
    for version in VERSIONS:
        b=Islands(seed,agent_type=partial(Participant,model=PRESETS["half"]))
        b.agent.arm(MONITOR)
        if version=="birth":
            b.agent.memory=Counter(seed,b.n)
            b.agent.controls=True
        b.grow(START)
        if version=="adult":
            b.agent.memory=Counter(seed,b.n)
        data[version+"_entered"]=b.env.alive.copy()
        for arm,plan in PLANS.items():
            x=deepcopy(b)
            stage=develop(x,plan)
            prefix=f"{version}_{arm}_"
            for k,v in stage.items():
                data[prefix+k]=v
            if version=="adult":
                x.agent.controls=True
                x.agent.touched=None
            for mode in MODES:
                d=follow(deepcopy(x),mode)
                for k,v in d.items():
                    data[prefix+mode+"_"+k]=v
                if version=="adult" and arm!="natural" and seed in NEW:
                    with np.load(DONORS/f"transfer-{seed}.npz") as check:
                        for k,v in d.items():
                            np.testing.assert_array_equal(v,check[f"{arm}_{arm}_{mode}_{k}"])
            print(seed,version,arm,b.env.alive.sum(),stage["adult"].sum(),d["alive"].sum(),flush=True)
    for arm in PLANS:
        np.testing.assert_array_equal(data[f"adult_{arm}_adult"],data[f"half_{arm}_adult"])
        for version in VERSIONS:
            for mode in MODES:
                key=f"{version}_{arm}_{mode}_"
                np.testing.assert_array_equal(data[key+"alive"],data[key+"death"]==0)
                assert np.all(~data[key+"alive"]|data[f"{version}_{arm}_adult"])
    np.savez_compressed(OUT/f"lifetime-{seed}.npz",**data)


def report():
    rows=[]
    pooled={}
    for seed in NEW:
        with np.load(OUT/f"lifetime-{seed}.npz") as d:
            for k in d:
                if k.endswith(("_alive","_entered","_adult","_after","_after_alt")):
                    pooled.setdefault(k,[]).append(d[k])
    for arm in PLANS:
        for mode in MODES:
            for version in VERSIONS:
                def a(key):
                    return np.concatenate(pooled[key])
                prefix=f"{version}_{arm}_{mode}_"
                v=a(prefix+"alive")
                rows.append(dict(arm=arm,mode=mode,policy=version,n=len(v),
                                 first=a(version+"_entered").sum(),adult=a(f"{version}_{arm}_adult").sum(),
                                 after=(a(prefix+"after")>0).sum(),alt=a(prefix+"after_alt").sum(),alive=v.sum(),
                                 **interval(v.astype(float)-a(f"half_{arm}_{mode}_alive"))))
    write("lifetime",rows)
    for r in rows:
        print(*list(r.values())[:9],*[round(v,2) for v in list(r.values())[9:]])


if __name__=="__main__":
    if sys.argv[1:]==["--report"]:
        report()
    else:
        for seed in map(int,sys.argv[1:] or NEW):
            simulate(seed)
        if not sys.argv[1:]:
            report()

