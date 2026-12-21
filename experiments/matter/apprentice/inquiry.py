"""An unlabeled material can be probed once before any use is mentioned."""
from itertools import product
import numpy as np
from sequence import Command


def entropy(p):
    return -np.sum(p*np.log2(np.maximum(1e-20,p)),axis=-1)


class Inquiry:
    """Match observations against initial reactions remembered from familiar marks."""
    def __init__(self,episodes,n,cut):
        beginnings=[ep[0] for ep in episodes]
        self.labels=sorted({e.before[:2] for e in beginnings})
        self.outcomes=sorted({e.after[2:] for e in beginnings})
        if not self.labels:
            raise ValueError('no practice')
        self.moves=[Command(button,r-cut,p) for button,r,p in product(range(4),range(n),range(1,25))]
        self.prob=np.empty((len(self.moves),len(self.labels),len(self.outcomes)))
        for button in range(4):
            subset=[e for e in beginnings if e.move.button==button]
            j=slice(button*n*24,(button+1)*n*24)
            if not subset:
                self.prob[j]=1./len(self.outcomes)
                continue
            x=np.array([[u.offset/2.5,u.power/6.] for u in self.moves[j]])
            y=np.array([[e.move.offset/2.5,e.move.power/6.] for e in subset])
            dist=np.square(x[:,None]-y[None,:]).sum(axis=2)
            weight=.15+np.exp(-.5*dist)
            readout=np.eye(len(self.outcomes))[[self.outcomes.index(e.after[2:]) for e in subset]]
            background=(weight@readout)/weight.sum(axis=1,keepdims=True)
            for k,material in enumerate(self.labels):
                select=np.array([e.before[:2]==material for e in subset])
                obs=weight[:,select]@readout[select]
                self.prob[j,k]=(obs+background)/(obs.sum(axis=1,keepdims=True)+1.)
        self.gain=entropy(self.prob.mean(axis=1))-entropy(self.prob).mean(axis=1)

    def propose(self):
        return self.moves[int(np.argmax(self.gain))]

    def weights(self,move=None,observation=None):
        if move is None or observation not in self.outcomes:
            return {label:1./len(self.labels) for label in self.labels}
        likelihood=self.prob[self.moves.index(move),:,self.outcomes.index(observation)]
        if not likelihood.sum():
            return self.weights()
        return dict(zip(self.labels,likelihood/likelihood.sum()))

    def expected_gain(self,move):
        return float(self.gain[self.moves.index(move)])
