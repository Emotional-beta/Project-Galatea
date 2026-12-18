"""How much personal rehearsal is needed? Only scores on held-out doors are probed."""
from concurrent.futures import ProcessPoolExecutor
from cohort import Start,OUT,ORIGINAL,REPEAT,np
from pairing import observe,LINKS
from door_task import probability,fetch
from door_stats import save,ci,effect,SETS

STEPS=(0,1,5,10,25,50,100)


def job(args):
    from learn import fit,initial,Association
    seed,relation=args
    b=Start(seed)
    n=b.n
    f,g=observe(seed,n)
    output=[]
    def probe(step,weights):
        if step not in STEPS:
            return
        x=np.empty((2,2,n))
        a=np.zeros(n,int)
        live=np.ones(n,bool)
        for arm in range(2):
            for miss in (0,1):
                z=Association(weights,b.fruit[arm])
                for t in range(7):
                    z.see(a,live if t<6 or not miss else ~live,live)
                x[arm,miss]=probability(z.values())
        output.append(effect(x))
    init=initial(seed,n)
    probe(0,init)
    w=fit(init,f,g[relation],record=probe)
    for new,old in zip(w,fetch(seed,relation)):
        np.testing.assert_allclose(new,old,atol=1.e-6)
    print(seed,relation,flush=True)
    return (seed,relation),np.array(output)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        result=dict(pool.map(job,[(s,r) for s in ORIGINAL+REPEAT for r in LINKS]))
    rows=[]
    for name,ids in SETS.items():
        for r in LINKS:
            for step,x in zip(STEPS,np.concatenate([result[s,r] for s in ids],1)):
                rows.append(dict(set=name,group=r,step=step,n=len(x),**ci(x)))
    save("replay",rows)
