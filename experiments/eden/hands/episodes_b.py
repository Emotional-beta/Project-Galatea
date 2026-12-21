"""004-B. Variable records of contacts and tray appearances, independent of the mechanism."""
from meeting import np
from device import CFG
from sight import points

LIMIT = 7
SEG = np.dtype([("tick","<i4"),("size","i1"),("acts","i1",LIMIT),("fruit","i1",LIMIT)])


def pack(tick, acts, fruit):
    assert 0 < len(acts) == len(fruit) <= LIMIT
    s = np.full((),-9,SEG)
    s["tick"], s["size"] = tick, len(acts)
    s["acts"][:len(acts)] = acts
    s["fruit"][:len(acts)] = fruit
    return s[()]


def inherited(pages, offset):
    out = np.full(pages.shape,-9,SEG)
    for i,j in zip(*np.nonzero(pages["tick"]>=0)):
        r = pages[i,j]
        out[i,j] = pack(int(r["tick"])+offset,[r["first"],r["second"]],[-9,r["fruit"]])
    return out


def visible(frames):
    pt = points(frames)
    wheel = frames["wheel_x"]
    op = np.where((pt!=0)&(abs(wheel)==1),(pt!=wheel).astype(int),-1)
    out = np.full(frames.shape,-9,SEG)
    for i,row in enumerate(frames):
        a,f,k,last = [],[],0,-2
        for j,x in enumerate(row):
            t = int(x["tick"])
            if t!=last+1 or op[i,j]<0 or x["before"]!=-1 or x["after"]==-9:
                if a:
                    out[i,k] = pack(last,a,f)
                    k += 1
                    a,f = [],[]
            if op[i,j]>=0 and x["before"]==-1 and x["after"]!=-9:
                a.append(op[i,j])
                f.append(x["after"])
                last = t
                if len(a)==LIMIT or f[-1]>=0:
                    out[i,k] = pack(last,a,f)
                    k += 1
                    a,f = [],[]
        if a:
            out[i,k] = pack(last,a,f)
    return out


def frequencies(records, hide=-1):
    counts = {}
    for x in records[(records["tick"]>=0)&(records["tick"]!=hide)]:
        a = ()
        for op,food in zip(x["acts"][:x["size"]],x["fruit"]):
            a += (int(op),)
            if food==-9:
                continue
            n = counts.setdefault(a,[0,0,0])
            n[0] += 1
            if food>=0:
                n[1+food] += 1
    return {k:(v[1]/v[0],v[2]/v[0]) for k,v in counts.items()}


def policy(history, prefix, gain):
    value = [0.,0.]
    d = len(prefix)
    for path,(p0,p1) in history.items():
        if len(path)>d and path[:d]==prefix:
            k = path[d]
            value[k] = max(value[k],p0*gain[0]+p1*gain[1])
    weights = np.array([np.exp(v/CFG["temperature"]) for v in value]+[4.])
    eps = CFG["explore"]
    return (1-eps)*weights/weights.sum()+eps*np.array([1.,1.,4.])/6


class Memory:
    def __init__(self,own,head,frames,hide=None):
        self.own,self.head = own.copy(),head.copy()
        self.observed = visible(frames)
        self.social = [frequencies(row) for row in self.observed]
        self.hide = np.full(len(own),-1) if hide is None else hide
        self.paths = [self.read(i) for i in range(len(own))]
        self.opened = np.full(len(own),-9,SEG)
        self.prefix = [() for _ in own]

    def read(self,i):
        return self.social[i] | frequencies(self.own[i],self.hide[i])

    def update(self,i,tick,op,fruit):
        a = self.prefix[i]
        if op>=0:
            a += (int(op),)
            self.prefix[i] = a
            self.opened[i] = pack(tick,a,[-1]*(len(a)-1)+[fruit])
        if a and (op<0 or fruit>=0 or len(a)==LIMIT):
            self.own[i,self.head[i]] = self.opened[i]
            self.head[i] = (self.head[i]+1)%self.own.shape[1]
            self.paths[i] = self.read(i)
            self.prefix[i] = ()
            self.opened[i] = np.full((),-9,SEG)
