"""Reproduce the free 534/540 start by executing complete physical branches."""
from branches import Branch, _copy, equal
from motion import TwoWindows, start, action, token, OUT, np, save, readnp


def short(p, counts, r, q, direction=None, replace=None):
    body = _copy(p)
    t = Branch(body, 3, None, 'live', counts=counts)
    if direction is not None:
        t.force = np.full(len(p.ids), -1, 'i1')
        t.force[r] = direction
    if replace is not None:
        t.target = ([r], [replace])
    t.advance(body)
    return t


def main():
    name = token(12908, 'stable')
    z = readnp(OUT/'raw'/'live'/name)
    x = readnp(OUT/'probes'/name)
    i = np.flatnonzero(x['strict'])[0]
    r, q, offset = (int(x[k][i]) for k in ('row','partner','time'))
    p, _, state = start(12908, 'stable')
    pair = [r, q]
    equal(p.ids[pair], [534, 540])
    opening = TwoWindows(p, offset, state, 'live').advance(p)
    equal(opening.before_position,z['pos'][:,:offset])
    equal(action(opening.trace,opening.note), z['act'][:,:offset])
    root = short(p,opening.h,r,q)
    alt = short(p,opening.h,r,q,x['alternative'][i])
    swap = short(p,opening.h,r,q,None,alt.before_position[q,2])
    same = short(p,opening.h,r,q,None,root.before_position[q,2])
    for attr in ('trace','view','note','h','unif','before_position'):
        equal(getattr(root,attr),getattr(same,attr))
    equal(root.before_position,swap.before_position)
    equal(root.trace[:,:2],swap.trace[:,:2])
    equal(root.unif,swap.unif)
    equal(root.trace[q], swap.trace[q])
    equal(root.view[:, :2], swap.view[:, :2])
    data = {}
    for branch, tape in [('original',root),('alternate',alt),('swap',swap)]:
        for k in ('trace','note','view','unif','before_position','probs'):
            data[branch+'_'+k] = getattr(tape,k)[pair]
    equal(root.trace[pair,:,5],z['act'][pair,offset:offset+3])
    equal(alt.trace[q,1,5], x['b1'][i])
    equal(swap.trace[r,2,5], x['a1'][i])
    print(p.tick,p.ids[pair],root.trace[pair,:,5],alt.trace[pair,:,5],swap.trace[pair,:,5])
    save(OUT/'534-540.npz',tick=p.tick,ids=p.ids[pair],**data)


if __name__ == '__main__':
    main()
