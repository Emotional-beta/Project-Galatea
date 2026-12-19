"""Follow the same individual through a one-step postponement, not just a masked image."""
from concurrent.futures import ProcessPoolExecutor

from echo import OUT, RAW, CFG, DAY, w, np, mem
from moment import Moment, DEST, EMPTY
from outcomes import PEOPLE, GROUPS, pack, interval
from witness import AUDIT, choose


class Probe:
    def exposure(self,p,r,j,image,win):
        self.selected = choose(p.film,win)
        self.view = image.copy()

    def used(self,*args):
        pass

    def record(self,p,z,note):
        self.act = np.stack((z[:,5],note[:,3]),axis=1).astype('i1')


def fork(job):
    s,arm = job
    key = w.key(s,arm)
    p = Moment.load(RAW/f'end282-{key}')
    p.last_image = np.full(len(p.ids),EMPTY,'u1')
    with np.load(AUDIT/f'moment-{key}') as src:
        keep = src['origin']
        v = {k:src[k][keep] for k in src.files}
    with np.load(DEST/f'run-{key}') as z:
        trace,note,images = z['trace'],z['note'],z['images']
    m = len(v['r'])
    v['arm'] = np.full(m,w.CFG['arms'].index(arm))
    for k in ('stay','now','late','late_next','action_diff','no_space'):
        v[k] = np.zeros(m,bool)
    sim = p.observer = Probe()
    t0 = 0
    for t in np.unique(v['t']):
        while t0<t:
            p.step()
            t0 += 1
        z = np.flatnonzero(v['t']==t)
        r,j,goal = v['r'][z],v['j'][z],v['target'][z]
        assert (p.onset[r,j]==t%DAY).all()
        v['no_space'][z] = ~(p.film[r]==goal[:,None]).all(2).any(1)
        # Make only the current site's opening wait for one 10-minute interval.
        q = p.select(r)
        obs = q.observer = Probe()
        q.onset[q.y.r,j] += 1
        result = p.step()
        t0 += 1
        np.testing.assert_array_equal(trace[r,t],result[r])
        np.testing.assert_array_equal(sim.selected[r],v['actual'][z])
        np.testing.assert_array_equal(sim.act[r,1],note[r,t,3])
        q.step()
        np.testing.assert_array_equal(obs.selected,v['defer'][z])
        np.testing.assert_array_equal(obs.view,images[r,t]^np.uint8(4))
        v['now'][z]=(sim.selected[r]==goal).all(1)
        v['late'][z]=(obs.selected==goal).all(1)
        v['action_diff'][z]=(sim.act[r]!=obs.act).any(1)
        q.step()
        v['stay'][z]=(obs.view>>3)==j
        v['late_next'][z]=(obs.selected==goal).all(1)
        assert not (v['late_next'][z]&~v['stay'][z]).any()
    np.savez_compressed(AUDIT/f'later-{key}',**v)
    return v


def main():
    jobs = [(s,a) for s in PEOPLE for a in w.CFG['arms']]
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        data = list(pool.map(fork,jobs))
    summary, ci = [],[]
    for name,seeds in GROUPS.items():
        v=pack([d for d in data if d['seed'][0] in seeds])
        totals={k:v[k].sum() for k in ('now','late','stay','late_next','action_diff','no_space')}
        summary.append(dict(group=name,views=len(v['now']),**totals))
        if name in ('all','main',str(CFG['new'])):
            items = {'next_if_present':(v['late_next'],v['stay']),
                     'act_now':(v['action_diff'],np.ones_like(v['now']))}
            ci.extend(dict(group=name,**r) for r in interval(v['seed']*100000+v['id'],items))
            print(summary[-1],flush=True)
    w.write_csv(OUT/'later.csv',summary)
    w.write_csv(OUT/'later_paired.csv',ci)


if __name__=='__main__':
    main()
