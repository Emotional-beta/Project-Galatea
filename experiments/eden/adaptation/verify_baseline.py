"""Recreate each saved starting configuration. No learned states are imported."""
import argparse
import json
import numpy as np

from adaptive import HERE
from change import ChangeModel,actor
from forecast import Prediction
from islands import Islands,RESULTS
from predict import MONITOR
from study import STRATEGIES,schedule

CFG=json.loads((HERE/"baseline-001c-v1.json").read_text(encoding="utf-8"))


def initialize(seed, name=None, from_birth=True, n=None, watch=()):
    """Return a new cohort with independent personal histories and the chosen policy."""
    name=name or CFG["general"]
    params=CFG["policies"][name]["model"]
    common={k:CFG["forecast"][k] for k in ("prior","mix","margin")}
    if params is None:
        model=None
    elif "hazard" in params:
        model=ChangeModel(**common,**params)
    else:
        model=Prediction(**common,**params)
    b=Islands(seed,n=n or CFG["n"],watch=watch,agent_type=actor(model))
    if not from_birth:
        b.grow()
    b.agent.arm(MONITOR if model else STRATEGIES["original"])
    return b


def verify(seed_index=None):
    parent=json.loads((HERE/CFG["parent"]).read_text(encoding="utf-8"))
    assert any(all(p[k]==v for k,v in CFG["parent_policy"].items()) for p in parent["policies"])
    assert CFG["seconds_per_step"]==parent["world"]["seconds_per_step"]
    spec=CFG["schedule"]
    for name,entry in CFG["policies"].items():
        for suite in ("birth","predict","change"):
            if suite not in entry:
                continue
            case,expected=entry[suite]
            seeds=CFG["independent_seeds" if suite=="change" else "seeds"]
            for j,seed in enumerate(seeds):
                if seed_index is not None and j!=seed_index:
                    continue
                b=initialize(seed,name,from_birth=(suite=="birth")).grow()
                assert b.agent.rule=="history" and b.agent.recent.maxlen==6
                lo,hi=spec["after_inclusive"]
                at=np.random.default_rng([spec["stream"],seed]).integers(lo,hi+1,size=b.n,dtype=np.int32)
                np.testing.assert_array_equal(at,schedule(seed,b.n))
                d,_=b.branch(b.agent.spec,"reverse",at=at,length=spec["followup"],copy=False)
                with np.load(RESULTS/f"{suite}-{seed}.npz") as old:
                    for k in ("food","switch","death","eligible","at_risk","alive","first_alt",
                              "first_good","alert","third","good","attempts","end_energy","late_select"):
                        np.testing.assert_array_equal(d[k],old[f"{case}_{k}"])
                assert int(d["alive"].sum())==expected[j]
                print(suite,seed,name,expected[j],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--index",type=int,choices=range(4))
    verify(p.parse_args().index)

