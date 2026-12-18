"""Can she get as far as the surprise at A if she chooses from the start?"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import numpy as np
from cohort import Start,OUT,ORIGINAL,REPEAT,rng
from door_task import make,probability
from followup import curriculum
from room import Room

VERSIONS=("split","tied","cold","same","random","opposite","middle")


def exercise(b,model,b_open):
    """Let each island run until its seventh attempt on A (maximum 31 trips)."""
    room=Room(b.seed,b.energy)
    a_count=np.zeros(b.n,int)
    b_count=np.zeros_like(a_count)
    q=np.zeros((2,b.n))
    reached=np.zeros(b.n,bool)
    age=np.zeros(b.n,int)
    draws=rng(b.seed,97).random((32,b.n))
    for i,u in enumerate(draws[:-1]):
        active=room.alive & ~reached
        if not active.any():
            break
        alt=active & (u<probability(model.values()))
        a_count+=active & ~alt
        b_count+=alt
        check=active & (a_count==7)
        # End each person's record at the next decision after her seventh A.
        # Rows with fewer than nine points cannot survive a missed opening.
        if check.any():
            eligible=check & (room.energy>8)
            age[eligible]=i+1
            for miss in (0,1):
                clone=deepcopy(model)
                clone.see(alt.astype(int),np.full(b.n,not miss),eligible)
                q[miss,eligible]=probability(clone.values())[eligible]
            reached|=check
        opened=room.step(alt,~alt|b_open)
        model.see(alt.astype(int),opened,room.alive & active & ~check)
        room.alive[reached]=False
    return np.stack((age,b_count,q[0],q[1]),axis=0)


def job(s):
    from learn import fit,initial,Association
    b=Start(s)
    results={}
    for v in VERSIONS:
        if v=="middle":
            w=fit(initial(s,b.n),*curriculum(s,b.n,v))
            nets=[Association(w,fruit) for fruit in b.fruit]
        else:
            nets=[make(b,v,i) for i in (0,1)]
        results[v]=np.array([[exercise(b,deepcopy(z),opened) for z in nets] for opened in (False,True)])
    np.savez_compressed(OUT/f"free-{s}.npz",**results)
    print(s,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(job,ORIGINAL+REPEAT))
