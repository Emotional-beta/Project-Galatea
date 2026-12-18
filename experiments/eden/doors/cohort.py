"""Re-use the measured 001-D childhoods. New islands use independent irregular calendars."""
import sys
import json
from pathlib import Path
from copy import deepcopy
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
DEV=ROOT.parent/"development"
sys.path.insert(0,str(DEV))
import orchard as d

ORIGINAL=d.SEEDS
REPEAT=tuple(range(12901,12909))
ARMS=d.JUVENILE


def rng(seed,key):
    return np.random.default_rng([506,seed,key])


def prepare(seed):
    base,entry=d.birth(seed)
    take=entry["eligible"]
    data={k:entry[k] for k in ("eligible","living","initial","old")}
    for arm,seq in zip(ARMS,d.calendar(seed,loose=True)):
        body,net=deepcopy(base),d.Reader(seed)
        d.youth(body,net,data["old"],seq)
        assert np.array_equal(body.energy[take],base.energy[take])
        data[arm+"_history"]=seq
        for key in ("w","u","b"):
            data[arm+"_"+key]=getattr(net,key)[take]
    np.savez_compressed(OUT/f"start-{seed}.npz",**data)
    print(seed,take.sum(),flush=True)


class Start:
    def __init__(self,seed):
        self.seed=seed
        file=DEV/"results"/f"orchard-{seed}.npz" if seed in ORIGINAL else OUT/f"start-{seed}.npz"
        with np.load(file) as z:
            self.index=np.flatnonzero(z["eligible"])
            self.entered=z["living"].sum()
            self.n=len(self.index)
            self.energy=z["initial"][self.index]
            self.fruit=np.stack([z[g+"_history"][self.index] for g in ARMS])
            self.learned=[{k:z[g+"_"+k] for k in ("w","u","b")} for g in ARMS]
        assert (self.fruit.sum(2)==52).all() and self.fruit[:,:,-8:].all()
        assert (self.energy>=16).all()
        self.draws=rng(seed,2).random((24,self.n))

    def reader(self,arm,tied):
        model=d.Reader(self.seed)
        for key in ("w","u","b"):
            v=self.learned[arm][key] if tied else getattr(model,key)[self.index]
            setattr(model,key,v.copy())
        model.r=np.arange(self.n)
        model.fresh()
        return model


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(prepare,REPEAT))
