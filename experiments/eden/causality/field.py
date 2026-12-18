"""A test on the inherited moving bodies. Same remaining uncertainty, different utility."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from living import Life
from mechanism import generator,act,effect,OUT,SEEDS,np
from questions import soft,sample,context

VISITS=640


def subtract(body,cost):
    body.energy[:]=np.maximum(0,body.energy-cost)
    body.alive&=body.energy>0


def meal(body,seconds,who):
    ok=who & body.alive & (body.energy>=seconds)
    subtract(body,who*seconds*(~ok))
    body.energy[ok]=np.minimum(160,body.energy[ok]-seconds+10)


def run_body(life,locked):
    # Each apparatus is encountered only once. The direct route has the lamp;
    # the long route costs 12 seconds. The only reward is observed energy change.
    n=life.n
    r=life.idx
    body=life.room
    rest=life.rest
    rng=generator(life.seed,61)
    # Separate values for optional operation and actual route.
    # 0 skip, 1 try light, 2 try brace, 3 unrelated flash
    value=np.zeros((n,4,4))
    count=np.zeros_like(value)
    route=np.zeros((n,4,7,2))
    tries=np.zeros_like(route)
    # A modest inherited preference, diminished after the first few trips.
    # Alternate = B. Direct = A after lighting it.
    prior=life.base.values()
    route+=2*(prior[:,None,None,:]-.5)
    original=body.energy.copy()
    late=np.zeros((n,4,4),int)
    returns=np.zeros((n,3))
    for t in range(VISITS):
        # Two ordinary meals from two lit, passable doors before the next unknown device.
        for _ in range(2):
            meal(body,8,body.alive.copy())
        kind=rng.integers(0,3,n)
        first=rng.integers(1,3,n)
        state=context(first,effect(kind,first))
        query_u,blink,action_u,rest_u=rng.random((4,n))
        initial=body.energy.copy()
        live=body.alive.copy()
        def pick(memo):
            ix=r,state,memo
            score=route[ix]/(1.+tries[ix])
            return sample(soft(score,.32),action_u)
        blank=np.zeros(n,int)
        if locked:
            decision=pick(blank)
        ix=r,state
        expected=value[ix]/(1+count[ix])
        query=sample(soft(expected,.32),query_u)
        subtract(body,(query!=0)*live)
        result=np.where(query==3,blink<.5,effect(kind,query))
        memo=np.where(query==0,0,2*query-1+result)
        if locked:
            memo=blank
        else:
            decision=pick(memo)
        at_fork=body.energy.copy()
        # Pulling the switch en route adds 1 s. Success brings food at 9 s.
        # A failed try consumes 4 s (switch + return); then take the guaranteed bypass.
        direct=decision==0
        _,can=act(kind,False,1)
        opened=body._operate(~direct,body.action,can)&direct&body.alive&(body.energy>2)
        blocked=direct & ~opened & body.alive
        meal(body,9,opened)
        subtract(body,4*blocked)
        wait=rest.choose(body.energy,blocked&body.alive,rest_u)
        subtract(body,5*wait)
        meal(body,12,(~direct | blocked)&body.alive)
        rest.settle(body.energy,body.alive)
        valid=live&body.alive
        ix=r[valid],state[valid],query[valid]
        value[ix]+=(body.energy-initial)[valid]
        count[ix]+=1
        jx=r[valid],state[valid],memo[valid],decision[valid]
        route[jx]+=(body.energy-at_fork)[valid]
        tries[jx]+=1
        if t>=VISITS-128:
            late[ix]+=1
            returns[:,0]+=valid
            returns[:,1]+=valid&blocked
            returns[:,2]+=valid&(query>0)
    prob=soft(value/(1.+count),.32)
    return dict(prob=prob,late=late,returns=returns,live=body.alive,initial=original,energy=body.energy)


def run(seed):
    data={}
    for arm in (0,1):
        start=Life(seed,arm)
        for fixed in (False,True):
            result=run_body(deepcopy(start),fixed)
            for key,v in result.items():
                data[f"{arm}_{int(fixed)}_{key}"]=v
    np.savez_compressed(OUT/f"field-{seed}.npz",**data)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run,SEEDS))
