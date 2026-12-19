"""Personal, online predictions. No world dynamics or experimental labels here."""
from itertools import combinations

import numpy as np

# The four voluntary acts and three local sights all enter symmetrically.
# -1 stands for a constant predictor. Values are binary or unknown (2).
LAGS = 6
N_INPUT = 7
PAIRS = [(-1,-1)] + [(i,-1) for i in range(N_INPUT)] + list(combinations(range(N_INPUT),2))
SPECS = [(0,-1,-1)] + [(t,i,j) for t in range(LAGS) for i,j in PAIRS[1:]]
K = len(SPECS)
LEFT = np.array([t*N_INPUT+i if i>=0 else LAGS*N_INPUT for t,i,j in SPECS])
RIGHT = np.array([t*N_INPUT+j if j>=0 else LAGS*N_INPUT for t,i,j in SPECS])
# Each motor cue occurs in exactly N_INPUT models for a given delay.
CODES = np.arange(LAGS*4)
MOTOR = CODES//4*N_INPUT+CODES%4
CHANGED, STRIDE = [], []
for a in MOTOR:
    ix = np.flatnonzero((LEFT==a)|(RIGHT==a))
    CHANGED.append(ix)
    STRIDE.append(np.where(LEFT[ix]==a,3,1))
CHANGED = np.asarray(CHANGED)
STRIDE = np.asarray(STRIDE)


def init(obj,n):
    obj.recent = np.full((n,4,LAGS,N_INPUT),2,'u1')
    obj.when = np.full((n,4,LAGS,4),-1,'i2')
    obj.link_count = np.zeros((n,2,K,9,2),'u2')
    obj.link_score = np.zeros((n,2,K))
    obj.exposures = np.zeros(n,'i4')


def weights(score):
    e = np.exp(score-score.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)


def codes(mem):
    flat = mem.reshape(len(mem),-1)
    padded = np.column_stack((flat,np.zeros(len(mem),dtype='u1')))
    return 3*padded[:,LEFT]+padded[:,RIGHT]


def values(obj,rows,states,which):
    data = obj.link_count[rows[:,None],which,np.arange(K),states]
    return (1.+data[:,:,1])/(2.+data.sum(2))


def read(obj,rows,mem,which,detail=False):
    """Return probability before seeing the outcome and strongest past act.
    For each action present, replace it by 0, holding all other cues fixed.
    Only the affected candidate models need to be recomputed.
    """
    state = codes(mem)
    w = weights(obj.link_score[rows,which])
    local = values(obj,rows,state,which)
    prob = (w*local).sum(1)
    delta = np.zeros((len(rows),LAGS*4))
    r,a = np.nonzero(mem[:,:,:4].reshape(len(rows),-1)==1)
    if len(r):
        k = CHANGED[a]
        loc = state[r[:,None],k]-STRIDE[a]
        data = obj.link_count[rows[r,None],which,k,loc]
        blank = (1.+data[:,:,1])/(2.+data.sum(2))
        delta[r,a] = (w[r[:,None],k]*(local[r[:,None],k]-blank)).sum(1)
    peak = delta.max(1)
    pick = np.where(peak>1e-12,delta.argmax(1),-1)
    if detail:
        return prob, np.maximum(peak,0), pick, delta
    return prob,np.maximum(peak,0),pick


def learn(obj,rows,mem,observed):
    """Encode only observed outcomes, once per visited garden per day.
    Calls with multiple sites for one person must be made one site at a time.
    """
    state = codes(mem)
    for c in range(2):
        local = values(obj,rows,state,c)
        y = observed[:,c,None]
        obj.link_score[rows,c] += np.log(np.where(y,local,1-local))
        obj.link_count[rows[:,None],c,np.arange(K),state,y] += 1
    obj.exposures[rows] += 1


def close_day(obj,seen,records,times):
    """Commit a day's local contacts only after all of its predictions."""
    for j in range(4):
        r = np.flatnonzero(seen[:,j])
        if len(r):
            learn(obj,r,obj.recent[r,j],records[r,j,5:7])
    obj.recent[:,:,1:] = obj.recent[:,:,:-1].copy()
    obj.recent[:,:,0] = records
    obj.when[:,:,1:] = obj.when[:,:,:-1].copy()
    obj.when[:,:,0] = times
