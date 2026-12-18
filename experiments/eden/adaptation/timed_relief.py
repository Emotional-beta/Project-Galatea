"""Yoked metabolic relief. Permute identical offers among the living at 256."""
import argparse
from copy import deepcopy
import numpy as np
from adaptive import Intervention
from analyze import save_rows, diff
from islands import Islands, RESULTS
from forecast import make_forecast
from predict import PRESETS
from study import schedule
from joint import ARMS

SEEDS=(1113301,1113302,1113303,1113304)
QUIET=Intervention(threshold=1,repeat=False,duration=24)
WORLDS=("reverse","loss")
NAMES=("slow6","fast")


class Calendar(Islands):
    def configure(self,starts=None):
        self.onset=np.zeros(self.n,np.int32)
        self.paid=np.zeros(self.n,np.int32)
        self.starts=starts
        return self

    def step(self,mode="stable",phase=None):
        live=self.env.alive.copy()
        # Only count metabolism through this island's own observation end.
        if phase is not None:
            live &= phase<=256
        if self.starts is not None:
            active=(self.starts>0)&(self.env.t>=self.starts)&(self.env.t<self.starts+24)
            self.env.cfg.cost=np.where(active,.25,1.)
            self.paid+=active&live
        result=super().step(mode,phase)
        if self.starts is None:
            self.paid+=self.agent.boosted&live
        trigger=self.agent.trigger&self.env.alive&(self.onset==0)
        self.onset[trigger]=self.env.t
        return result


def run(seed):
    arrays={}
    at=schedule(seed,1024)
    for name in NAMES:
        b=Calendar(seed,agent_type=make_forecast(PRESETS[name])).configure().grow()
        people=np.flatnonzero(b.env.alive)
        rng=np.random.default_rng([41066,seed])
        ring=rng.permutation(people)
        for mode in WORLDS:
            for arm in ("personal","plain","shuffled","clock"):
                # The last arm replays personal times exactly as a calendar sanity check.
                x=deepcopy(b)
                x.configure(None if arm in ("personal","plain") else shuffled if arm=="shuffled" else onset)
                spec=ARMS["first24"] if arm=="personal" else QUIET
                d,_=x.branch(spec,mode,at=at,copy=False)
                if arm=="personal":
                    onset=x.onset.copy()
                    onset[onset>=d["horizon"]]=0
                    shuffled=onset.copy()
                    shuffled[ring]=onset[np.roll(ring,1)]
                    assert np.array_equal(np.sort(shuffled),np.sort(onset))
                    personal=d
                    actual=x.paid.copy()
                if arm=="clock":
                    for field in ("death","alive","good","end_energy","alert","attempts"):
                        np.testing.assert_array_equal(d[field],personal[field])
                    np.testing.assert_array_equal(x.paid,actual)
                    continue
                if arm=="plain":
                    no_late=x.onset.copy()
                    no_late[no_late>=d["horizon"]]=0
                    np.testing.assert_array_equal(onset,no_late)
                key=f"{name}_{mode}_{arm}_"
                for field in ("switch","eligible","death","alive","good","late_select","end_energy"):
                    arrays[key+field]=d[field]
                starts=onset if arm=="personal" else shuffled if arm=="shuffled" else np.zeros_like(onset)
                arrays[key+"starts"]=starts
                paid=x.paid if arm!="plain" else np.zeros_like(onset)
                # The vectorized engine may continue after a particular island's endpoint.
                arrays[key+"paid"]=np.minimum(paid,np.maximum(0,d["horizon"]-starts))
                print(seed,name,mode,arm,d["eligible"].sum(),d["alive"].sum(),flush=True)
    np.savez_compressed(RESULTS/f"relief-{seed}.npz",**arrays)


def report():
    paths=[np.load(RESULTS/f"relief-{s}.npz") for s in SEEDS]
    try:
        def get(k):
            return np.concatenate([z[k] for z in paths])
        rows=[]
        for name in NAMES:
            for mode in WORLDS:
                prefix=f"{name}_{mode}_"
                keep=get(prefix+"plain_eligible")
                control=get(prefix+"shuffled_alive")
                when=get(prefix+"plain_switch")
                for arm in ("plain","personal","shuffled"):
                    k=prefix+arm+"_"
                    starts,paid=get(k+"starts"),get(k+"paid")
                    alive=get(k+"alive")
                    np.testing.assert_array_equal(keep,get(k+"eligible"))
                    rows.append(dict(model=name,mode=mode,arm=arm,eligible=int(keep.sum()),alive=int(alive.sum()),
                        assigned=int((starts>0).sum()),pre=int(((starts>0)&(starts<when)).sum()),
                        used=int((paid>0).sum()),seconds=int(paid.sum()),**diff(alive,control,keep)))
        save_rows(RESULTS/"relief.csv",rows)
        for r in rows:
            print(*r.values())
    finally:
        for z in paths:
            z.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seeds",type=int,nargs="*")
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    if args.report:
        report()
    else:
        for seed in args.seeds or SEEDS:
            run(seed)
        if not args.seeds:
            report()

