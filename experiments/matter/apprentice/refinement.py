"""Practice variations of a resident's own first result. No operation codes in selection."""
from visits import stream, observe
from freeplay import decode, sight, wiring, LIMIT
from panel import Panel
from sequence import fit_row, Edge
import json


def variants(original,rng):
    moves=[original]
    for change in (6,12,18):
        moves.append(tuple(m._replace(power=1+(m.power-1+change)%24) for m in original))
    for step in (-1,1):
        moves.append(tuple(m._replace(offset=m.offset+step) for m in original))
    if len(original)>1:
        j=int(rng.integers(len(original)))
        moves.append(original[:j]+original[j+1:])
        i,j=rng.choice(len(original),2,replace=False)
        swapping=list(original)
        swapping[i],swapping[j]=swapping[j],swapping[i]
        if tuple(swapping) not in moves:
            moves.append(tuple(swapping))
    while len(moves)<8:
        changed=list(original)
        i=int(rng.integers(len(original)))
        changed[i]=changed[i]._replace(button=int(rng.integers(4)),power=int(rng.integers(1,25)))
        if tuple(changed) not in moves:
            moves.append(tuple(changed))
    assert len(set(moves))==8 and all(1<=len(s)<=LIMIT for s in moves)
    return moves


def replay(key,path_as_commands,target_tuple,n,cut,a,b,seed,grain='rows'):
    station=Panel(n,cut,a,b,seed,wiring(key),grain)
    view=observe(n,cut,a,b,grain,key)
    current=sight(station,view.first,view.second)
    path=[]
    for gesture in path_as_commands:
        move=fit_row(gesture,n,cut)
        station.press(move.button,move.offset+cut,move.power)
        after=sight(station,view.first,view.second)
        path.append(Edge(current,move,after))
        current=after
    assert station.w.residual()==0
    return path,int(current[3:]==target_tuple)


class Practice:
    def __init__(self,key,first_row):
        witness=decode(first_row)
        self.key=key
        self.pair=witness[0].before[:2]
        code=first_row['target']
        self.target=tuple(json.loads(code)) if code.startswith('[') else tuple(map(int,code))
        assert witness[-1].after[3:]==self.target and int(first_row['hit'])==1
        self.rng=stream(100,key,*self.pair)
        self.arms=variants(tuple(e.move for e in witness),self.rng)
        self.winner=0
        self.count=0
        self.scores=[0]*8
        self.preference=[0]+list(map(int,self.rng.permutation(range(1,8))))
        self.survivors=list(range(8))
        self.queue=[]

    def trial(self,n,cut,a,b,seed,grain='rows'):
        if self.count>=32:
            raise ValueError('the comparison has ended')
        if observe(n,cut,a,b,grain,self.key)[2:4]!=self.pair:
            raise ValueError('not the original visual cues')
        if not self.queue:
            self.queue=list(map(int,self.rng.permutation(self.survivors)))
        index=self.queue.pop()
        path,hit=replay(self.key,self.arms[index],self.target,n,cut,a,b,seed,grain)
        self.scores[index]+=hit
        self.count+=1
        if self.count in (16,24,32):
            assert not self.queue
            self.survivors.sort(key=lambda i:(-self.scores[i],self.preference.index(i)))
            self.winner=self.survivors[0]
            self.survivors=self.survivors[:len(self.survivors)//2]
        return path,dict(arm=index,hit=hit,residual=0)
