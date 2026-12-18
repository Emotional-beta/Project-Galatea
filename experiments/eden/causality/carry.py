"""Persistence of a formerly profitable experiment. No novelty reward here."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from questions import *


class Updating(Personal):
    def __init__(self,n,retention):
        super().__init__(n)
        self.retention=retention

    def learn(self,state,query,memory,slot,ate,bonus):
        ix=self.r,state,query
        self.reward[ix]*=self.retention
        self.count[ix]*=self.retention
        super().learn(state,query,memory,slot,ate,bonus)


def run_carry(seed):
    n=entry(seed)["alive"].shape[1]
    out={}
    for key,retention in (("discount",.96),("quick",.8)):
        model=Updating(n,retention)
        out[key+"_use"],_=train(seed,model,"use")
        out[key],_=train(seed,model,"locked",offset=1)
    # A separate state for an irrevocable choice starts at its own prior.
    out["separate"],_=train(seed,Personal(n),"locked",offset=1)
    # Hold the entire useful past fixed and change only the update after the move.
    old=Updating(n,1.)
    train(seed,old,"use")
    old.retention=.96
    out["change"],_=train(seed,old,"locked",offset=1)
    np.savez_compressed(OUT/f"carry-{seed}.npz",**out)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run_carry,SEEDS))
