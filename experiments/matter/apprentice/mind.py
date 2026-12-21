"""Resident's side of the desk. No access to the bench, material state or scores."""
from typing import NamedTuple
import numpy as np


class Sight(NamedTuple):
    size:int
    line:int
    first:int
    second:int
    texture:int


class Move(NamedTuple):
    turn:int
    row:int
    power:int
    row2:int
    power2:int


class Feel(NamedTuple):
    light:int
    hand:int


class Event(NamedTuple):
    sight:Sight
    move:Move
    feel:Feel


def random_moves(sight, rng, count):
    return rng.integers([2, sight.size, 25, sight.size, 25], size=(count,5))


def draw_move(sight, rng):
    return Move(*map(int,random_moves(sight,rng,1)[0]))


def translate(event, sight, relative=True):
    m=event.move
    offset=(sight.line-event.sight.line) if relative else 0
    def inside(v):
        return min(sight.size-1,max(0,v+offset))
    return Move(m.turn,inside(m.row),m.power,inside(m.row2),m.power2)


def mutate(m, sight, rng):
    out=list(m)
    for j in rng.choice(5, 1+int(rng.random()<.35), replace=False):
        limit=(2,sight.size,25,sight.size,25)[j]
        if limit==2:
            out[j]=1-out[j]
        elif rng.random()<.55:
            out[j]=(out[j]+int(rng.integers(1,limit)))%limit
        else:
            change=int(rng.integers(1,1+max(1,limit//5)))
            out[j]=min(limit-1,max(0,out[j]+change*(1 if rng.random()<.5 else -1)))
    return Move(*out)


def play(events, sight, rng):
    """No target. Revisit a uniformly chosen experienced sensation and vary a control."""
    if not events or rng.random()<.37:
        return draw_move(sight,rng)
    matching=[e for e in events if e.sight.texture==sight.texture]
    nearby=[e for e in matching if e.sight[2:4]==sight[2:4]]
    pool=nearby if nearby and rng.random()<.72 else (matching or events)
    grouped={}
    for e in pool:
        grouped.setdefault(e.feel,[]).append(e)
    groups=list(grouped.values())
    selected=groups[int(rng.integers(len(groups)))]
    parent=selected[int(rng.integers(len(selected)))]
    return mutate(translate(parent,sight),sight,rng)


def describe(sight, moves, relative):
    """Discrete visual cues and switch, two hand positions and two dial settings."""
    m=np.asarray(moves,dtype=float).reshape(-1,5)
    base=sight.line-.5 if relative else 0.
    return np.column_stack((np.tile(sight[2:],(len(m),1)),m[:,0],m[:,1]-base,
                            m[:,2],m[:,3]-base,m[:,4]))


def kernel(x, y):
    """Partial matching of discrete controls and smooth changes in each motor coordinate."""
    a,b,c,t = [(x[:,i,None]==y[None,:,i]) for i in range(4)]
    buttons=(a & b & t)
    stencil=np.zeros((len(x),len(y)))
    for j,width in enumerate((2.5,6.,2.5,6.),4):
        d=(x[:,j,None]-y[None,:,j])/width
        stencil+=np.exp(-.5*d*d)
    smooth=(stencil/4)**2
    return .25 + 1.5*buttons + .8*c + buttons*c + smooth*(.65+.85*c+.25*buttons)


class Readout:
    """Regularised interpolation with one output per sensory category."""
    def __init__(self, x, y, classes):
        self.x=x
        labels=np.eye(classes)[y]
        self.mean=(labels.sum(axis=0)+.5)/(len(labels)+classes*.5)
        self.alpha=np.linalg.solve(kernel(x,x)+.32*np.eye(len(x)), labels-self.mean)

    def apply(self, k):
        scores=np.maximum(.01, self.mean+k@self.alpha)
        return scores/scores.sum(axis=1,keepdims=True)


class Model:
    """Estimate P(light) and P(hand | light) without assuming a link between sensors."""
    def __init__(self, events, *,relative=True):
        self.relative=relative
        self.x=np.array([describe(e.sight,e.move,relative)[0] for e in events]).reshape(-1,8)
        light=np.array([e.feel.light for e in events],dtype=int)
        hand=np.array([e.feel.hand for e in events],dtype=int)
        self.light=Readout(self.x,light,2)
        self.hand=[]
        for value in (0,1):
            mask=light==value
            self.hand.append((mask,Readout(self.x[mask],hand[mask],4)))

    def predict(self,sight,moves):
        k=kernel(describe(sight,moves,self.relative),self.x)
        return self.distribution(k)

    def distribution(self,k):
        """Also accepts cached similarities for fixed, paired interventions."""
        p=self.light.apply(k)
        hand=[model.apply(k[:,mask]) for mask,model in self.hand]
        return p[:,:,None]*np.stack(hand,axis=1)


def signature(s,m):
    return (int(m[0]),int(m[1])-s.line,int(m[2]),int(m[3])-s.line,int(m[4]))


def unseen(sight,events,rng,count=512):
    """Generate legal proposals independently, excluding exact motor replays."""
    relative={signature(e.sight,e.move) for e in events}
    absolute={tuple(e.move) for e in events}
    pool=[]
    while len(pool)<count:
        raw=random_moves(sight,rng,count+32)
        for m in raw:
            if tuple(m) not in absolute and signature(sight,m) not in relative:
                pool.append(m)
                if len(pool)==count:
                    break
    return np.array(pool)


def choose(pred, allowed):
    """Only used after exploration. The request describes desired sensations."""
    accept=np.asarray(allowed,dtype=bool)
    if accept.shape!=(2,4):
        raise ValueError('expected an acceptance mask on the two senses')
    return int(np.argmax(pred[:,accept].sum(axis=1)))


def replay(events,sight,allowed,rng):
    compatible=[e for e in events if e.sight[2:]==sight[2:] and allowed[e.feel]]
    if not compatible:
        return draw_move(sight,rng)
    return translate(compatible[int(rng.integers(len(compatible)))],sight)


def scramble(events,rng):
    perm=rng.permutation(len(events))
    return [e._replace(feel=events[j].feel) for e,j in zip(events,perm)]
