"""Two post-hoc checks. Freeze day 338 before swapping. Never feed back a test result."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from measure import GROUPS, ANSWERS, A, ARMS, COURSE, OUT, START, BLOCK, DAY, CFG, w, np

from summarize import bootstrap, interval
from bench import key

SWAP = ('own','other_network','other_note','both','note_matches')
STORE = ('index','capopen','full','cap','last','counts')


def check(s,arm):
    token = w.key(s,arm)
    with np.load(COURSE/f'run-{token}') as f:
        ids, offset, book, flags = f['ids'],f['offsets'],f['pages'],f['flags']
        pred, grid, seen = f['pred'],f['grid'],f['seen']
    with np.load(OUT/'indexed'/f'cue-{token}') as f:
        np.testing.assert_array_equal(f['ids'],ids)
        new, cue = f['predictions'],f['grid']
    order = ids.argsort()
    n = len(ids)
    assert n%2 == 0
    ref = np.where((book['end']>=START+2*BLOCK) & (book['end']%DAY<72) & (flags==1))[0]
    d = book[ref]
    r = np.searchsorted(offset[1:],ref,side='right')
    idx = np.column_stack([new[ref],pred[ref][:,[A[k] for k in STORE[1:]]]])
    ok = d['new'][:,None]==idx
    ix = np.zeros((n,1+len(STORE)),np.int64)
    np.add.at(ix,r,np.column_stack([np.ones(len(r),bool),ok]))
    itr = np.column_stack([np.full(n,84), (cue==key()).sum((1,2)),
        (grid[:,-1]==key()[None,:,:,None]).sum((1,2))[:,[A[k] for k in STORE[1:]]]])
    # Pair adjacent identities at birth, within seed. Require a simultaneous 08:00 cue.
    # Both sides are scored, all three histories travel with their original pair.
    at = d['end']%DAY==0
    times = (d['end'][at]-START-2*BLOCK)//DAY
    table = np.full((n,CFG['period']),-1,int)
    table[r[at],times] = ref[at]
    assert (table>=0).sum()==at.sum()
    pairs = order.reshape(-1,2)
    left,right = table[pairs[:,0]],table[pairs[:,1]]
    i,t = np.where((left>=0)&(right>=0))
    pick = np.stack([left[i,t],right[i,t]],axis=1)
    x = book['old'][pick]
    y = book['new'][pick]
    ev = book['event'][pick]
    assert (ev[:,0]==ev[:,1]).all() and (book['end'][pick][:,0]==book['end'][pick][:,1]).all()
    a = pairs[i]
    b = a[:,::-1]
    frozen = grid[:,1,:,:,A['fade']]
    good = np.stack([frozen[a,x,ev]==y, frozen[b,x,ev]==y,
        frozen[a,x[:,::-1],ev]==y, frozen[b,x[:,::-1],ev]==y, x==x[:,::-1]],axis=2)
    total = np.zeros((n//2,1+len(SWAP)),np.int64)
    np.add.at(total,i,np.column_stack([np.full(len(i),2),good.sum(1)]))
    return ids[order], ix[order], itr[order], total


def main():
    parts = {}
    for s in GROUPS['all']:
        r = [check(s,a) for a in ARMS]
        assert all(np.array_equal(r[0][0],q[0]) for q in r)
        parts[s] = [sum(x) for x in zip(*(q[1:] for q in r))]
    rows = []
    for group,sub in GROUPS.items():
        for j,(test,names) in enumerate([('morning',STORE),('frozen_grid',STORE),('swap',SWAP)]):
            ix = [parts[s][j] for s in sub]
            block = np.concatenate(ix)
            t = block.sum(0)
            samples = bootstrap([x[:,None,:] for x in ix])[:,0]
            rates = samples[:,1:]/samples[:,:1]
            for k,label in enumerate(names):
                lo,hi = interval(rates[:,k])
                l,h = interval(rates[:,k]-rates[:,0])
                rows.append(dict(group=group,test=test,method=label,correct=t[k+1],n=t[0],
                    percent=100*t[k+1]/t[0],low=lo,high=hi,vs=names[0],
                    pp=100*(t[k+1]-t[1])/t[0],diff_low=l,diff_high=h))
    w.write_csv(OUT/'transfer.csv',rows)


if __name__=='__main__':
    main()
