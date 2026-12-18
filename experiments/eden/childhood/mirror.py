"""Two equally diagnostic hints: always point to the answer or always point away from it."""
import csv
from concurrent.futures import ProcessPoolExecutor
import rotation as rot
import effort as e
import numpy as np

LABELS=("direct","opposite","recoded")
TRIALS=30


def assay(seed,w,last):
    n=len(w)
    rate,temp,_=e.people(seed,n)
    key=1-last
    demo=e.stream(seed,8)
    # Match precisely the flipped and demonstration-only condition of rotation.py.
    hits=rot.demonstrate(last,demo)[:,::-1].copy()
    a=rot.agreement(hits,rot.DEMOS)
    r=np.arange(n)
    assert (hits[r,key]==rot.DEMOS).all()
    rev=a.copy()
    rev[r,key]*=-1
    # In a two-answer task with 24/24 or 0/24 matches either key identifies the answer.
    # Apply a known inversion to the readout only in the recoding control.
    recoded=rev.copy()
    recoded[r,key]*=-1
    results=[]
    for quality in (a,rev,recoded):
        rng=e.stream(seed,5)
        # One matched terminal choice per time step, zero food value.
        state=np.tile(w,(2,1,1))
        known=np.repeat([0,1],n)
        keys=np.tile(key,2)
        times=[]
        for _ in range(TRIALS):
            action,value=e.choose(state,np.tile(temp,2),known,np.tile(quality,(2,1)),np.tile(rng.random(n),2))
            e.learn(state,np.tile(rate,2),known,np.tile(quality,(2,1)),action,value,0.)
            times.append(np.stack([action==keys,action==1-keys,action==2],1).reshape(2,n,3).mean(1))
        results.append(np.stack([times[0],np.mean(times,0)]))
    np.testing.assert_array_equal(results[0],results[2])
    return np.stack(results)


def run(seed):
    data=[]
    for change in (False,True):
        times=None
        for replay in (False,True):
            weights,meals,last=rot.childhood(seed,e.N,change,True,times)
            if replay:
                np.testing.assert_array_equal(times,meals)
            times=meals
            data.append(assay(seed,weights,last))
    return np.stack(data)


def report(data):
    rows=[]
    with (e.OUT/"rotation_summary.csv").open(encoding="utf8") as f:
        previous={r["group"]:float(r["mean"]) for r in csv.DictReader(f) if
                  r["wiring"]=="rotate" and r["measure_pp"]=="hint_unknown" and
                  r["reveal"]=="0" and r["flip"]=="1" and r["end"]=="30"}
    for j,label in enumerate(LABELS):
        for t,end in enumerate((1,30)):
            x=data[:,:,j,t]
            outcome=x[:,:,0]-x[:,:,1]
            gain=outcome[:,:,0]-outcome[:,:,1]
            for group,a in [("fixed_net",0),("changing_net",2)]:
                vals=100*(gain[:,a]-gain[:,a+1])
                rows.append([label,end,group,"selective",*e.interval(vals)])
            for k,group in enumerate(e.GROUPS):
                for state,known in enumerate(("unknown","known")):
                    for pick,what in enumerate(("informative","random","skip")):
                        v=x[:,k,state,pick]*100
                        if j==0 and t==1 and state==0 and pick==0:
                            np.testing.assert_allclose(v.mean(),previous[group])
                        rows.append([label,end,group,what+"_"+known,*e.interval(v)])
    with (e.OUT/"mirror.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("signal","end","group","metric","mean","low","high","first8","last8"))
        writer.writerows(rows)


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        report(np.stack(list(pool.map(run,e.SEEDS))))
