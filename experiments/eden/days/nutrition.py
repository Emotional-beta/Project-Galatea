"""Learn the next delayed bodily effect from personal taste/outcome sequences."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
B,T,H=512,48,32


class Diet(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.GRU(4,H,batch_first=True)
        self.readout=nn.Linear(H,2)

    def forward(self,x):
        h,_=self.rnn(x)
        return self.readout(h).sigmoid()


def sample(seed,n=B,t=T):
    """Random diets. Targets are only the actually experienced effects, normalized by 24."""
    rng=np.random.default_rng(seed)
    a=rng.integers(0,2,size=(n,t))
    lag=rng.uniform(.05,1,(n,t))
    side=rng.integers(0,2,(n,1))
    hazard=rng.uniform(.005,.10,(n,1))
    side=(side+np.cumsum(rng.random((n,t))<hazard*lag*2,axis=1))%2
    good=rng.uniform(.85,1.35,(n,1))
    poor=rng.uniform(0,.45,(n,1))
    both=rng.random((n,1))<.18
    healthy=np.where((a==side)|both,good,poor)
    realized=np.clip(healthy+rng.normal(0,.07,(n,t)),0,1.5)
    x=np.stack((a==0,a==1,realized/1.5,lag),axis=2).astype('f')
    return torch.from_numpy(x[:,:-1].copy()),torch.from_numpy(a[:,1:].astype('int64')),torch.tensor(realized[:,1:]/1.5,dtype=torch.float32)


def prepare(device):
    torch.manual_seed(191230)
    model=Diet().to(device)
    return model,torch.optim.Adam(model.parameters(),lr=.004)


def learn(model,opt,batch,device):
    x,a,y=[b.to(device) for b in batch]
    opt.zero_grad(set_to_none=True)
    pred=model(x).gather(2,a.unsqueeze(2)).squeeze(2)
    loss=(pred-y).square().mean()
    loss.backward()
    opt.step()
    return loss.detach()


def sync(dev):
    if dev=='cuda':torch.cuda.synchronize()


def bench():
    data=[sample(500+i) for i in range(10)]
    records=[]
    devices=[('cpu',1),('cpu',4),('cpu',8)]
    if torch.cuda.is_available():devices.append(('cuda',1))
    for dev,threads in devices:
        torch.set_num_threads(threads)
        m,opt=prepare(dev)
        # Discard all timing weights. Exactly the same examples and updates per device.
        for b in data[:3]:learn(m,opt,b,dev)
        times=[]
        for _ in range(3):
            sync(dev)
            t=perf_counter()
            for b in data:loss=learn(m,opt,b,dev)
            sync(dev)
            times.append((perf_counter()-t)*100)
        with torch.no_grad():
            one=data[0][0][:1,:1].contiguous()
            for _ in range(8):m(one.to(dev)).cpu()
            sync(dev)
            t=perf_counter()
            for _ in range(100):m(one.to(dev)).cpu()
            sync(dev)
            single=(perf_counter()-t)*10
        row=dict(device=dev,threads=threads,steps_ms=times,median_ms=float(np.median(times)),single_ms=single,loss=float(loss.cpu()))
        print(row,flush=True)
        records.append(row)
    info=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              batch=B,events=T,hidden=H,records=records,winner=min(records,key=lambda r:r['median_ms']))
    (OUT/'speed.json').write_text(json.dumps(info,indent=2))


def train():
    setup=json.loads((OUT/'speed.json').read_text())
    cpu=min((r for r in setup['records'] if r['device']=='cpu'),key=lambda r:r['median_ms'])
    chosen=setup['winner']
    if chosen['device']=='cuda' and chosen['median_ms']>=cpu['median_ms']:chosen=cpu
    dev=chosen['device']
    torch.set_num_threads(chosen['threads'])
    m,opt=prepare(dev)
    log=[]
    t=perf_counter()
    for i in range(800):
        loss=learn(m,opt,sample(3000+i),dev)
        if i%100==99:
            log.append([i+1,float(loss.cpu())])
            print(log[-1],flush=True)
    sync(dev)
    duration=perf_counter()-t
    m=m.cpu().eval()
    torch.set_num_threads(4)
    with torch.no_grad():
        x,a,y=sample(908132,n=4096)
        p=m(x).gather(2,a.unsqueeze(2)).squeeze(2)
        metrics={}
        last=torch.full((len(a),2),.5)
        avg=last.clone()
        count=torch.zeros_like(last)
        base=[]
        recent=[]
        for j in range(x.size(1)):
            item=x[:,j,:2].argmax(-1)
            idx=torch.arange(len(item)),item
            count[idx]+=1
            last[idx]=x[:,j,2]
            avg[idx]+=(x[:,j,2]-avg[idx])/count[idx]
            base.append(avg[torch.arange(len(a)),a[:,j]])
            recent.append(last[torch.arange(len(a)),a[:,j]])
        for name,pred in [('gru',p),('mean',torch.stack(base,1)),('last',torch.stack(recent,1)),('constant',.5)]:
            metrics[name]=float(((pred-y)*36).square().mean().sqrt())
    np.savez(OUT/'diet.npz',**{k:v.numpy() for k,v in m.state_dict().items()})
    run=dict(device=dev,threads=chosen['threads'],seconds=duration,learning=log,rmse=metrics,
             parameters=sum(p.numel() for p in m.parameters()))
    print(run)
    (OUT/'fit.json').write_text(json.dumps(run,indent=2))


if __name__=='__main__':
    import sys
    {'bench':bench,'train':train}[sys.argv[1]]()
