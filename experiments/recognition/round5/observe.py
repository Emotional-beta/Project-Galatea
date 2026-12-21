"""Public event histories and answers only. The probability column travels as a scoring label."""
from pathlib import Path
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
from dataclasses import dataclass
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = (12908,15311,12307)
NEW = (38127,38157,38183,38201)
ARMS = ("stable","replay","change")
BUDGET = 32
ORDER = np.array([27,9,3,1],int)
TRI = np.triu_indices(4)


@dataclass
class Sample:
    seed: int
    ids: np.ndarray    # repeated across arms within each birth
    n_early: np.ndarray
    person: np.ndarray # ten second moments, exposure fraction, four response moments
    slot: np.ndarray
    kind: np.ndarray
    r: np.ndarray      # local path index on each new event
    a: np.ndarray
    b: np.ndarray
    pair: np.ndarray
    d: np.ndarray
    y: np.ndarray
    truth: np.ndarray

    @property
    def n(self):
        return len(self.ids)

    def counts(self):
        return np.bincount(self.r, minlength=self.n)


def pool(r, x, n):
    """Path sums. Rows need not be contiguous."""
    if x.ndim == 1:
        return np.bincount(r, weights=x, minlength=n)
    return np.stack([np.bincount(r,weights=v,minlength=n) for v in x.T],axis=1)


def events(note, start, end):
    # Work forward over the (person, garden, item) interactions. Roll includes single-item trials.
    n = len(note)
    hist = start.copy()
    assert hist.shape == (n,4,4,4)
    take, time = np.nonzero(note[:,:,3]>=0)
    data = note[take,time]
    site, first, second, pick, event = data.T
    assert ((pick==first)|(pick==second)).all() and np.isin(event,[0,1]).all()
    assert ((site>=0)&(site<4)&(first>=0)&(first<4)&(second>=-1)&(second<4)).all()
    both = second>=0
    assert (first[both]!=second[both]).all()
    h = np.empty((len(take),2,4), np.int8)
    # A simultaneous pass over the k-th touch of each person preserves strict past history.
    counts = np.bincount(take,minlength=n)
    left = np.cumsum(counts)-counts
    for k in range(counts.max(initial=0)):
        i = left[counts>k]+k
        r, s = take[i], site[i]
        h[i,0] = hist[r,s,first[i]]
        h[i,1] = hist[r,s,second[i].clip(min=0)]
        c = pick[i]
        hist[r,s,c,:3] = hist[r,s,c,1:]
        hist[r,s,c,3] = 2*event[i]-1
    np.testing.assert_array_equal(hist,end)
    hh = h[both]
    assert np.isin(hh,[-1,0,1]).all()
    d = (hh[:,0]-hh[:,1])/2.
    pair = (hh+1)@ORDER
    assert ((pair>=0)&(pair<81)).all()
    return (take[both], time[both], first[both], second[both], pair, d,
            (pick[both]==first[both]).astype(float))


def features(early, n):
    r,t,a,b,_,d,y = early
    count = np.bincount(r,minlength=n)
    keep = np.arange(len(r))>=np.cumsum(count)[r]-BUDGET
    r,t,a,b,d,y = (x[keep] for x in (r,t,a,b,d,y))
    n_kept = np.bincount(r,minlength=n)
    np.testing.assert_array_equal(n_kept,np.minimum(BUDGET,count))
    assert (np.diff(r)>=0).all() and np.all(np.diff(t)[np.diff(r)==0]>0)
    opportunity = pool(r,d[:,TRI[0]]*d[:,TRI[1]],n)
    answer = pool(r,d*(y[:,None]-.5),n)
    person = np.column_stack((opportunity,n_kept,answer))/BUDGET
    slot = pool(r,y-.5,n)/BUDGET
    kind = pool(r,(np.eye(4)[a]-np.eye(4)[b])*(y[:,None]-.5),n)/BUDGET
    np.testing.assert_allclose(kind.sum(1),0)
    return count, person, slot, kind


def history(seed):
    """Load three arms using paired birth indices, never matching raw IDs across seeds."""
    path = (HERE.parents[1]/"eden"/"meadow"/"results"/"life" if seed in OLD
            else HERE.parent/"round2"/"generated"/str(seed)/"original")
    persons, late, ids = [], [], []
    for j,arm in enumerate(ARMS):
        tag = f"{arm}-{seed}.npz"
        with np.load(path/("early-"+tag)) as old, np.load(HERE/"cache"/("swap-"+tag)) as new:
            np.testing.assert_array_equal(old["ids"],new["ids"])
            if ids:
                np.testing.assert_array_equal(ids[0],new["ids"])
            ids.append(new["ids"])
            split = new["start_finger"]
            early = events(old["note"],np.zeros_like(split),split)
            persons.append(features(early,len(split)))
            r,t,a,b,pair,d,y = events(new["note"],split,new["end_finger"])
            prob = new["prob"]
            assert np.isfinite(prob).sum()==len(r)
            p = prob[r,t]
            assert np.isfinite(p).all() and ((p>0)&(p<1)).all()
            np.testing.assert_allclose(p[(d==0).all(1)],.5,atol=1e-14,rtol=0)
            late.append((3*r+j,a,b,pair,d,y,p))
    personal = [np.stack(arr,axis=1).reshape((-1,)+arr[0].shape[1:]) for arr in zip(*persons)]
    ev = [np.concatenate(x) for x in zip(*late)]
    return Sample(seed, np.stack(ids,axis=1).ravel(), *personal, *ev)


def small_check():
    # Touch one item only, offer both twice, and reverse the final outcome.
    x = np.array([[[0,1,-1,1,1],[0,2,1,2,0],[0,1,2,2,1]]],np.int8)
    blank = np.zeros((1,4,4,4),np.int8)
    end = blank.copy()
    end[0,0,1,3] = 1
    end[0,0,2,2:] = -1,1
    e = events(x,blank,end)
    np.testing.assert_array_equal(e[-2],[[0,0,0,-.5],[0,0,0,1]])
    np.testing.assert_array_equal(e[-1],[1,0])
    rev = (e[0],e[1],e[3],e[2],e[4][:,::-1],-e[5],1-e[6])
    _, person, slot, kind = features(e,1)
    _, two, other_slot, other_kind = features(rev,1)
    np.testing.assert_array_equal(person,two)
    np.testing.assert_array_equal(slot,-other_slot)
    np.testing.assert_array_equal(kind,other_kind)
    # Reverse the last event on the same item, verify all prediction inputs unchanged.
    x[0,-1,-1]=0
    end[0,0,2,3]=-1
    for v,w in zip(e,events(x,blank,end)):
        np.testing.assert_array_equal(v,w)


if __name__ == "__main__":
    small_check()
    x = history(OLD[0])
    print(x.n,"training paths,",len(x.r),"future events,",np.quantile(x.n_early,[0,.5,1]))

