"""Open/closed-loop comparisons on the exact same eligible starts."""
from b_probe import tables, ratio_table
from motion import (OUT, np, ARMS, GROUPS, token, readnp, KEY, SITE, G, csvout, run_jobs, SPLIT)
import sys


def summarize(job):
    seed, arm = job
    name = token(seed, arm)
    z = readnp(OUT/'raw'/'live'/name)
    x = readnp(OUT/'probes'/name)
    with np.load(OUT/'raw'/'fixed'/name) as fixed:
        movie = fixed['pos']
    key, react = tables(z)
    r, t = x['row'], x['time']
    q, u, w = x['partner'], t+1, t+2
    pos, act = z['pos'], z['act']
    count = len(r)
    def trial(first, channel, back):
        to = G.D[pos[r,t],first]
        at = {'open':to,'shut':np.full_like(to,-1),'movie':movie[r,u]}[channel]
        eligible = (SITE[pos[q,u]] >= 0) & (act[q,u] != 13) & (at >= 0)
        # Only the matching orchard can project onto the current window.
        side = z['side'][r] ^ z['side'][q]
        visible = eligible & (SITE[at] == (SITE[pos[q,u]] ^ side))
        response, _ = react(q, u, np.where(visible, KEY[at], 9))
        change = response != act[q,u]
        assert (response[change] < 4).all()
        dest = pos[q,w].copy()
        dest[change] = G.D[pos[q[change],u[change]],response[change]]
        at = {'open':dest,'shut':np.full_like(dest,-1),'movie':movie[q,w]}[back]
        visible = ((SITE[pos[r,w]] >= 0) & (act[r,w] != 13) & (at >= 0) &
                   (SITE[at] == (SITE[pos[r,w]] ^ side)))
        answer, _ = react(r, w, np.where(visible, KEY[at], 9))
        return response, answer, visible
    a = np.flatnonzero(z['a'])
    b = z['mate'][a]
    nums = {}
    def add(k, mask):
        v = np.bincount(r[mask],minlength=len(z['ids']))
        nums[k] = v[a]+v[b]
    add('starts',np.ones(count,bool))
    for mode, out, back in [('live','open','open'),('one_out','open','shut'),
                             ('one_back','shut','open'),('replay','movie','movie'),
                             ('open_movie','open','movie'),('shut','shut','shut')]:
        b0, a0, vis0 = trial(x['initial'],out,back)
        b1, a1, vis1 = trial(x['alternative'],out,back)
        changed = b0 != b1
        loop = changed & (a0 != a1)
        strict = loop & vis0 & vis1
        if mode == 'live':
            for k,v in [('b0',b0),('b1',b1),('a0',a0),('a1',a1),('strict',strict),('broad',loop)]:
                np.testing.assert_array_equal(x[k],v)
        else:
            assert not loop.any()
        add(mode+'_first',changed)
        add(mode+'_strict',strict)
        add(mode+'_broad',loop)
    # At injection before any window experiences the distribution is 1/4.
    # Holding the same within-quartile random number fixes the ordinary direction.
    for j, steps in ((q, u),(r, w)):
        old = z['raw_dir'][j, steps]
        active = old >= 0
        np.testing.assert_array_equal((z['unif'][j,steps][active]*4).astype(int), old[active])
    # The same pair can be encountered naturally and yet not have a probe start.
    return [dict(seed=seed,arm=arm,a=z['ids'][ra],b=z['ids'][rb],
                 **{k:v[i] for k,v in nums.items()}) for i,(ra,rb) in enumerate(zip(a,b))]


if __name__ == '__main__':
    stage = sys.argv[1]
    groups = {'initial': GROUPS['initial']} if stage == 'initial' else GROUPS
    rows = [r for values in run_jobs(summarize, [(s,a) for s in GROUPS[stage] for a in ARMS], 3)
            for r in values]
    csvout(OUT/f'cut-pairs-{stage}.csv', rows)
    csvout(OUT/f'cuts-{stage}.csv', ratio_table(rows, groups, {k:(k,'starts') for k in rows[0]
        if k not in ('seed','arm','a','b','starts')}))
    print(stage,len(rows),'histories, same starts',sum(r['starts'] for r in rows))
