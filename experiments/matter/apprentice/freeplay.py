"""Variable-length, reward-free visits on a freshly wired control panel."""
from visits import stream,observe
from panel import Panel
from sequence import Explorer,View,Command,Edge
import json

LIMIT=8


def wiring(key):
    return tuple(map(int,stream(41,key).permutation(4)))


def sight(panel, first,second):
    return View(first,second,*panel.sense())


def decode(row):
    return [Edge(View(*x),Command(*u),View(*y)) for x,u,y in json.loads(row['steps'])]


def enter(key,index,explorer,tick=-1,site=-1):
    when=index if tick<0 else tick
    stock=stream(42,key,when,site+1)
    movement=stream(43,key,when,site+1)
    n=12
    cut=int(stock.choice((3,5,7,9)))
    a,b=map(int,stock.integers(2,size=2))
    seed=int(stock.integers(1,2**31))
    v=observe(n,cut,a,b,'rows',key)
    panel=Panel(n,cut,a,b,seed,wiring(key))
    before=sight(panel,v.first,v.second)
    history=[]
    for _ in range(LIMIT):
        cmd=explorer.act(before,n,cut,movement)
        panel.press(cmd.button,cmd.offset+cut,cmd.power)
        after=sight(panel,v.first,v.second)
        event=Edge(before,cmd,after)
        history.append(event)
        explorer.see(event)
        before=after
        if movement.random()<.16:
            break
    row=dict(key=key,i=index,tick=tick,site=site,n=n,cut=cut,a=a,b=b,seed=seed,
             count=len(history),steps=json.dumps(history,separators=(',',':')),
             residual=panel.w.residual())
    return history,row


class PanelWorkshop:
    def __init__(self,key,history):
        self.key=key
        self.explorer=Explorer()
        self.book=[]
        self.audit=[]
        self.last=[(0,0,0)]*4
        for r in history:
            assert int(r['key'])==key and int(r['i'])==len(self.book)
            episode=decode(r)
            for edge in episode:
                self.explorer.see(edge)
            self.book.append(episode)
            self.last[int(r['site'])]=episode[-1].after[3:]

    def __call__(self,tick,site):
        episode,row=enter(self.key,len(self.book),self.explorer,tick,site)
        self.book.append(episode)
        self.audit.append(row)
        effect=episode[-1].after[3:]
        changed=effect!=self.last[site]
        self.last[site]=effect
        return bool(changed)
