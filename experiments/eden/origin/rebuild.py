"""Rebuild the childhood -> natural yard -> Touch chain, without rewriting I or J."""
import csv
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
sys.path[:0] = [str(ROOT.parent/"continuity"), str(ROOT.parent/"childhood")]
from life import ARMS, Life, Touch
import yard
import grow

FRESH = 15311
K1 = ROOT.parent / "continuity" / "results"


def childhood(seed, n, destination):
    born = grow.newborn(seed, n)
    assert born.room.alive.all() and (born.at == 0).all()
    data = dict(initial_m=born.base.m, initial_u=born.base.u,
                energy=born.room.energy, slot=grow.layout(seed,n)[0])
    meals = None
    for arm in ARMS:
        child = grow.train(deepcopy(born), seed, changing=arm=="change",
                           replay=meals if arm=="replay" else None)
        early = (child["code"] & 16) > 0
        if arm == "stable":
            meals = early
        if arm == "replay":
            np.testing.assert_array_equal(early, meals)
        assert (child["at"] == 9600).all() and (child["energy"] == 60).all()
        data.update({f"{arm}_{k}": v for k,v in child.items()})
        print(seed, arm, "grown", flush=True)
    if seed != FRESH:
        with np.load(grow.OUT / f"child-{seed}.npz") as z:
            for k, v in data.items():
                np.testing.assert_array_equal(v,z[k],err_msg=k)
    np.savez_compressed(destination / f"child-{seed}.npz",**data)
    return data


def continue_day(seed, arm, ids, destination, data):
    fresh = seed == FRESH
    # Redirect only Yard's childhood reader. Never substitute old arrays in a rerun.
    with patch.object(yard, "I", destination):
        p = Life(seed, arm, ids, "K0", "solo" if fresh else "legacy", start=0)
    for name in ("m", "u", "v", "at", "energy"):
        expected = data[f"{arm}_{name}"][ids]
        np.testing.assert_array_equal(getattr(p.yard,name),expected[:,6:] if name=="m" else expected)
    first = p.run(43200)
    assert (p.yard.at==52800).all() and (p.yard.energy==36).all() and (p.yard.diet==2).all()
    if fresh:
        p.save(OUT/f"J-{arm}-{seed}.npz")
    else:
        with np.load(yard.OUT/f"yard-{arm}-{seed}.npz") as z:
            for k, x in (("before",first[:,:480]),("after",first[:,500:960]),("last",first[:,980:])):
                np.testing.assert_array_equal(x,z[k][ids])
        end = yard.Yard.resume(seed,arm)
        for k,v in vars(end).items():
            np.testing.assert_array_equal(getattr(p.yard,k),np.arange(len(ids)) if k=="r" else v[ids])
    p.mode = "solo"
    p.model = "K1"
    p.yard.__class__ = Touch
    p.yard.memory = np.zeros((len(ids),3,5,4))
    p._block = None
    last = p.run(43200)
    assert p.seconds==86400 and (p.yard.at==96000).all()
    assert (p.yard.energy==36).all() and (p.yard.diet==5).all()
    filename = f"K1-{arm}-{seed}.npz"
    if fresh:
        p.save(OUT/filename)
        np.savez_compressed(OUT/f"log-{arm}-{seed}.npz",ids=ids,first=first,last=last)
    else:
        with np.load(K1/f"log-{filename}") as z:
            np.testing.assert_array_equal(last,z["trace"])
    other = Life.load((OUT if fresh else K1)/filename)
    np.testing.assert_array_equal(other.ids,ids)
    assert (other.seed,other.arm,other.seconds,other.mode,other.model)==(seed,arm,86400,"solo","K1")
    for k,v in vars(other.yard).items():
        np.testing.assert_array_equal(getattr(p.yard,k),v,err_msg=k)
    print(seed,arm,"24h",flush=True)
    return dict(seed=seed, arm=arm, born=len(data["energy"]), yard=len(ids),
                child_at=9600, child_energy=60, j_at=52800, j_energy=36,
                k1_at=96000,k1_energy=36, meals=5,
                childhood_correct=round(((data[f"{arm}_code"][ids]&8)>0).mean(),6),
                takes=(last[:,:,5]==9).sum(), drops=(last[:,:,5]==4).sum(),
                check="reload" if fresh else "archived")


def rebuild(seed):
    n = 256 if seed == FRESH else grow.N
    if seed == FRESH:
        ids = np.arange(n)
    elif seed == 12301:
        ids = np.array([609])
    else:
        ids = np.random.default_rng(7001).choice(n,256,replace=False)
    with TemporaryDirectory(dir=OUT) as tmp:
        destination = OUT if seed == FRESH else Path(tmp)
        data = childhood(seed,n,destination)
        return [continue_day(seed,arm,ids,destination,data) for arm in ARMS]


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    rows = [row for seed in (FRESH,12301,12908) for row in rebuild(seed)]
    with (OUT/"audit.csv").open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
