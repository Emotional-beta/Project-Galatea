"""Generalize observed changes to new combinations of sensory readings."""
from itertools import product, combinations
from sequence import View
import numpy as np

SENSES=tuple(product(range(2),range(2),range(2),range(4)))


def readings(book):
    return {s[3:] for ep in book for e in ep for s in (e.before,e.after)}


def questions(book):
    seen=readings(book)
    values=[sorted({s[i] for s in seen}) for i in range(3)]
    return [t for t in product(*values) if t not in seen]


def associations(book):
    """Normalised information shared by each pair of outcome readings."""
    values=np.asarray([e.after[3:] for ep in book for e in ep])
    def entropy(x):
        counts=np.unique(x,axis=0,return_counts=True)[1]
        p=counts/len(x)
        return float(-p@np.log2(p))
    h=[entropy(values[:,j]) for j in range(3)]
    scores={}
    for i,j in combinations(range(3),2):
        norm=min(h[i],h[j])
        scores[i,j]=(h[i]+h[j]-entropy(values[:,[i,j]]))/norm if norm>0 else 0.
    return scores


def strongest(book):
    scores=associations(book)
    pair=max(scores,key=scores.get)
    return pair if scores[pair]>1e-12 else ()


def centres(x,m=24):
    """Farthest-first centres, taking only gestures actually remembered."""
    chosen=[]
    gap=np.full(len(x),np.inf)
    while len(chosen)<m and np.max(gap)>1e-12:
        j=int(np.argmax(gap))
        chosen.append(j)
        gap=np.minimum(gap,np.square(x-x[j]).sum(axis=1))
    return chosen


class Effects:
    def __init__(self,book,pair,*,literal=False,bond=(),relevance=None):
        self.pair=pair
        self.states=[View(*pair,*s) for s in SENSES]
        self.moves=[]
        blocks=[]
        possible=np.asarray(SENSES,dtype=np.int16)
        for button in range(4):
            events=[e for ep in book for e in ep if e.move.button==button]
            if not events:
                continue
            x=np.array([[e.move.offset/2.5,e.move.power/6.] for e in events])
            ids=centres(x)
            self.moves.extend(events[j].move for j in ids)
            spatial=.15+np.exp(-.5*np.square(x[ids,None]-x[None,:]).sum(axis=2))
            if relevance is None:
                match=np.array([1. if e.before[:2]==pair else .08 for e in events])
            else:
                match=np.array([relevance[e.before[:2]] for e in events])
                if np.any(match<=0):
                    raise ValueError('expected a positive weight for each familiar context')
            src=np.array([e.before[2:] for e in events])
            dst=np.array([e.after[2:] for e in events])
            weight=match*.12**np.count_nonzero(possible[:,None,:]!=src,axis=2)
            # Transfer changes only. The literal control transfers the whole reading.
            if literal:
                post=np.broadcast_to(dst,(len(possible),*dst.shape))
            else:
                preserve=src==dst
                if bond:
                    i,j=(k+1 for k in bond)
                    preserve[:,i]=preserve[:,j]=preserve[:,i]&preserve[:,j]
                post=np.where(preserve,possible[:,None,:],dst)
            nxt=post@np.array([16,8,4,1])
            distrib=spatial@(np.eye(len(possible))[nxt]*weight[:,:,None])
            blocks.append(distrib/distrib.sum(axis=2,keepdims=True))
        self.transition=np.concatenate(blocks,axis=1)

    def plan(self,targets,limit=8):
        """Each column is a different target. Choose from them only before a trial."""
        if not targets:
            return None,0.,{}
        done=np.array([[v[3:]==t for t in targets] for v in self.states])
        value=done.astype(float)
        picks=[]
        for _ in range(limit):
            q=.94*(self.transition@value)
            picks.append(np.where(done,-1,q.argmax(axis=1)))
            value=np.where(done,1.,q.max(axis=1))
            picks[-1][value<=0]=-1
        cold=value[0]
        best=int(np.argmax(cold))
        policy={(s,step):self.moves[j] for step,table in enumerate(picks,1)
                for s,j in zip(self.states,table[:,best]) if j>=0}
        return targets[best],float(cold[best]),policy
