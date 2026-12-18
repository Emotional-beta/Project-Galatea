"""Amortize a model-based look ahead over bodily needs. Costs represent assumptions."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from time import perf_counter
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
P=50
E=96
DAY=144
BATCH=8192
GAINS=np.array([0,4,12,20,28,36])
HALF='--half' in sys.argv
TAG='half-' if HALF else ''
FILENAME=OUT/(TAG+'teacher.npy')


def teacher():
    # Prior world for the shared network: one reachable portion (28) available at a time.
    # Expected incoming nutrients are included in effective reserves. No schedules taught.
    pressure=np.arange(P+1)[:,None]/P
    charge=np.arange(E+1)
    def interpolate(q):
        coord=np.clip(q*P,0,P-1e-8)
        k=np.floor(coord).astype(int).ravel()
        return k,coord-k[:,None]
    wake=interpolate(1-(1-pressure)*np.exp(-1/96))
    sleep=interpolate(pressure*np.exp(-1/25.2))
    def evolve(v,coord):
        k,u=coord
        return v[k]*(1-u)+v[k+1]*u
    cost=(np.maximum(0,34-charge)/18)**2+(np.maximum(0,charge-84)/18)**2
    val=np.zeros((2,P+1,E+1))
    burn=.5 if HALF else 1.
    def consume(values,gain=0):
        arrival=np.clip(charge+gain-burn,0,E)
        lo=np.floor(arrival).astype(int)
        hi=np.ceil(arrival).astype(int)
        return values[:,lo]+(arrival-lo)*(values[:,hi]-values[:,lo])
    table=np.empty((DAY,2,P+1,E+1,1+len(GAINS)),dtype='f')
    for tick in reversed(range(6*DAY)):
        phase=np.cos(((tick/6+8)%24-15)*np.pi/12)
        awake_cost=4.0*np.maximum(0,pressure-.42-.125*phase)**2
        bed_cost=.095+.065*phase
        up=evolve(val[0],wake)*.989+cost
        down=evolve(val[1],sleep)*.989+cost
        up[:,0]=down[:,0]=60
        # A cost for interrupting rest keeps one long sleep competitive with many naps.
        sleep_q=consume(down)+bed_cost
        wait_q=consume(up)+awake_cost
        eat_q=consume(up,28)+awake_cost+.34
        if tick<DAY:
            for sl in (0,1):
                table[tick,sl,:,:,0]=wait_q+sl*.53-sleep_q-(1-sl)*.65
                for j,g in enumerate(GAINS):
                    arrival=charge+g-burn
                    after=consume(up,g)+awake_cost+.34+np.maximum(0,arrival-E)*.04
                    table[tick,sl,:,:,j+1]=wait_q-after
        val=np.stack([np.minimum(sleep_q+.65,np.minimum(wait_q,eat_q)),
                      np.minimum(sleep_q,np.minimum(wait_q,eat_q)+.53)])
    # Cap large near-death differences for stable relative training error.
    np.save(FILENAME,np.arcsinh(np.clip(table,-12,12)*6))
    print('teacher',table.shape)


def sample(table,seed):
    rng=np.random.default_rng(seed)
    t,sl,p,e=rng.integers([0,0,0,7],[DAY,2,P+1,E+1],(BATCH,4)).T
    angle=t*np.pi*2/DAY
    x=np.stack((np.cos(angle),np.sin(angle),sl,p/P,e/E),1).astype('f')
    y=table[t,sl,p,e]
    return torch.from_numpy(x),torch.from_numpy(y)


def initialize(dev):
    torch.manual_seed(615030)
    model=nn.Sequential(nn.Linear(5,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,7)).to(dev)
    return model,torch.optim.Adam(model.parameters(),lr=.004)


def update(model,opt,batch,dev):
    x,y=[a.to(dev) for a in batch]
    opt.zero_grad(set_to_none=True)
    loss=(model(x)-y).abs().mean()
    loss.backward()
    opt.step()
    return loss.detach()


def bench(table):
    records=[]
    batches=[sample(table,300+i) for i in range(10)]
    for dev,n in [('cpu',1),('cpu',4),('cpu',8)]+([('cuda',1)] if torch.cuda.is_available() else []):
        torch.set_num_threads(n)
        model,opt=initialize(dev)
        for batch in batches[:5]:update(model,opt,batch,dev)
        times=[]
        for repeat in range(3):
            if dev=='cuda':torch.cuda.synchronize()
            started=perf_counter()
            for batch in batches:loss=update(model,opt,batch,dev)
            if dev=='cuda':torch.cuda.synchronize()
            times.append(100*(perf_counter()-started))
        records.append(dict(device=dev,threads=n,ms=times,median=float(np.median(times)),loss=float(loss.cpu())))
        print(records[-1],flush=True)
    (OUT/(TAG+'plan-speed.json')).write_text(json.dumps(records,indent=2))


def train(table):
    setup=json.loads((OUT/(TAG+'plan-speed.json')).read_text())
    fastest=min(setup,key=lambda x:(x['median'],x['device']!='cpu'))
    dev=fastest['device']
    torch.set_num_threads(fastest['threads'])
    model,opt=initialize(dev)
    started=perf_counter()
    for i in range(3500):
        if i in (2100,3100):opt.param_groups[0]['lr']*=.25
        loss=update(model,opt,sample(table,63000+i),dev)
        if i%500==499:print(i+1,float(loss.cpu()),flush=True)
    duration=perf_counter()-started
    model=model.cpu().eval()
    x,y=sample(table,57932)
    with torch.no_grad():
        pred=model(x)
        def choice(v):
            return torch.stack((torch.zeros(len(v)),v[:,0],v[:,5]),1).argmax(1)
        score=float((choice(pred)==choice(y)).float().mean())
        errors=(pred-y).abs().mean(0).tolist()
    run=dict(device=dev,threads=fastest['threads'],steps=3500,batch=BATCH,seconds=duration,
             parameters=sum(w.numel() for w in model.parameters()),agreement=score,abs_errors=errors)
    print(run)
    (OUT/(TAG+'plan-fit.json')).write_text(json.dumps(run,indent=2))
    np.savez(OUT/(TAG+'future.npz'),**{k:v.numpy() for k,v in model.state_dict().items()})


if __name__=='__main__':
    if sys.argv[1]=='teacher':teacher()
    else:
        {'bench':bench,'train':train}[sys.argv[1]](np.load(FILENAME))
