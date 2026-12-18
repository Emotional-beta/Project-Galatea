"""A structural intervention changes one physical equation. +1=lamp, +2=brace."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
SETS={"first":tuple(range(12301,12309)),"new":tuple(range(12901,12909))}
SEEDS=sum(SETS.values(),())
KINDS=("switch","indicator","common")


def generator(seed,channel):
    return np.random.default_rng([509,seed,channel])


def act(kind,natural,operation):
    """Inputs may be arrays. Passive latch is hidden, revealed only by a push."""
    lamp=natural | (operation==1)
    latch=natural | (operation==2)
    opened=latch | ((kind==0)&lamp)
    visible=lamp | ((kind==1)&latch)
    return visible,opened


def effect(kind,operation):
    light,opened=act(kind,False,operation)
    return np.where(operation==1,opened,light)


def entry(seed):
    with np.load(OUT/f"start-{seed}.npz") as z:
        take=z["alive"].all(0)
        return {k:z[k][:,take] for k in z.files}
