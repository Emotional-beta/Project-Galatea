"""Can the first costly test be learned with no free intervention or structure labels?"""
from concurrent.futures import ProcessPoolExecutor
from mechanism import generator,entry,OUT,SEEDS,effect,np
from questions import soft,sample,experience,NROUND

STEPS=(0,96,480,960,1920)
PRICE=1.


def token(kind,query,flash):
    result=np.where(query==3,flash<.5,effect(kind,query))
    return np.where(query==0,0,2*query-1+result)


def experiment(seed,n,locked,snapshot=None):
    price=np.array([0.,PRICE,PRICE,PRICE])
    r=np.arange(n)
    first=np.zeros((n,4))
    nf=first.copy()
    second=np.zeros((n,7,4))
    ns=second.copy()
    trays=np.zeros((n,7,7,3))
    nt=trays.copy()
    no=np.zeros(n,int)
    steps=[]
    history=[]
    def locate(y,z,draw):
        ix=r,y,z
        return sample(soft((1.+trays[ix])/(2.+nt[ix]),.08),draw)
    def choose():
        return soft((10+first)/(2+nf)-price,.48)
    for j in range(2):
        clicks=generator(seed,90+j)
        for t,(kind,_,goal,u,flash1,flash2,bin_draw) in enumerate(experience(seed,n,10+j)):
            if j*NROUND+t in STEPS:
                steps.append(choose())
            if locked:
                slot=locate(no,no,bin_draw)
            a=sample(choose(),u)
            y=token(kind,a,flash1)
            ix=r,y
            p=soft((10+second[ix])/(2+ns[ix])-price,.48)
            b=np.where(a>0,sample(p,clicks.random(n)),0)
            z=token(kind,b,flash2)
            if not locked:
                slot=locate(y,z,bin_draw)
            ate=slot==goal
            # Locked decisions cannot use the test results even to fit a future tray policy.
            tx=(r,no,no,slot) if locked else (r,y,z,slot)
            nt[tx]+=1
            trays[tx]+=ate
            first[r,a]+=10*ate-price[b]
            nf[r,a]+=1
            ok=a>0
            ix=r[ok],y[ok],b[ok]
            ns[ix]+=1
            second[ix]+=10*ate[ok]
            if j==1 and t>=NROUND-192:
                undetermined=((a==1)|(a==2)) & ~effect(kind,a)
                history.append(np.stack((a>0,a==3,b>0,undetermined,undetermined&(b==3-a),ate),1))
    steps.append(choose())
    if snapshot is not None:
        # At most 1,920 visits, each return is an integer between -1 and 10.
        for key,values in dict(first=first,nf=nf,second=second,ns=ns,trays=trays,nt=nt).items():
            snapshot[key]=values.astype(np.int16)
        snapshot["order"]=generator(seed,31).permuted(np.broadcast_to(np.arange(3),(n,3)),axis=1)
    return np.stack(steps,1),np.sum(history,axis=0,dtype=np.int16)


def run(seed):
    n=entry(seed)["alive"].shape[1]
    result={}
    memory={}
    for name in ("use","locked"):
        result[name],result[name+"_history"]=experiment(seed,n,name=="locked",memory if name=="use" else None)
    np.savez_compressed(OUT/f"free-memory-{seed}.npz",**memory)
    np.savez_compressed(OUT/f"first-{seed}.npz",**result)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,SEEDS))
