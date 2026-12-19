"""Optional live stage memory. The original Grove archives remain unchanged."""
from io import BytesIO

from world import CFG, DAY, Grove, LOOK, OUT, RAW, f, habitat, key, np, write_csv
from chain import FOLDER, TEST, attend, one_life, sensors, simulate

H = 6*DAY
equal = np.testing.assert_array_equal


def predict(obs, counts, site, end):
    """Read only prior acts and the weather through the current tick."""
    first = {}
    for t in np.flatnonzero((obs[:H,0] == site) & (obs[:H,3] >= 0)):
        code = 4*(5-int(t)//DAY)+int(obs[t,3])
        first.setdefault(code, int(t))
    best = (-np.inf, -1, -1, 0., 0.)
    for code, t in first.items():
        intact, removed = simulate(obs, counts, site, t, end, True)
        best = max(best, (intact-removed, t, code, intact, removed))
    _, _, code, intact, removed = best
    return code, intact, removed


class ChainGrove(Grove):
    @classmethod
    def resume(cls, seed, arm, rows=None):
        token = key(seed, arm)
        source = OUT/'holdout/life' if seed == TEST else RAW
        p = cls.load(source/f'end226-{token}')
        assert (p.seed, p.arm, p.tick) == (seed, arm, 226*DAY)
        with np.load(FOLDER/token) as archive:
            equal(archive['ids'], p.ids)
            p.stage_counts = archive['counts']
            p.stage_obs = np.full((len(p.ids), H+DAY, 6), -1, 'i1')
            p.stage_obs[:, :H] = archive['recent']
        p.clear_readout()
        return p if rows is None else p.select(rows)

    def clear_readout(self):
        shape = (len(self.ids), 4)
        self.stage_query = np.full(shape, -1, 'i2')
        self.stage_best = np.full(shape, -1, 'i1')
        self.stage_probs = np.zeros((*shape, 2))

    @property
    def stage_pick(self):
        delta = self.stage_probs[...,0]-self.stage_probs[...,1]
        return np.where(delta >= CFG['threshold'], self.stage_best, -1)

    def decide(self, draw):
        act, direction = super().decide(draw)
        slot = self.tick % DAY
        if slot == 0:
            self.clear_readout()
        obs = self.stage_obs[:, H+slot]
        awake = self.alive & (act != 13)
        obs[:,0] = np.where(awake, LOOK[self.y.pos], -1)
        obs[:,4] = np.where(awake, habitat.weather_at(self.tick-f.BASE) == 1, 2)
        rows = np.flatnonzero(obs[:,0] >= 0)
        sites = obs[rows,0]
        pre = self.estate[rows,sites,0]
        obs[rows,1] = pre%10 + 6*(pre//10)
        for r,j in zip(rows,sites):
            if self.sight[r,j] == slot and obs[r,1]%6 == 4:
                self.stage_query[r,j] = slot
                k, a, b = predict(self.stage_obs[r], self.stage_counts[r], j, H+slot)
                self.stage_best[r,j] = k
                self.stage_probs[r,j] = a,b
        return act, direction

    def step(self):
        slot = self.tick % DAY
        z = super().step()
        obs = self.stage_obs[:, H+slot]
        rows = np.flatnonzero(obs[:,0] >= 0)
        post = self.estate[rows,obs[rows,0],0]
        obs[rows,2] = post%10 + 6*(post//10)
        obs[:,3] = self.latest[:,3]
        obs[:,5] = np.where(obs[:,3] == 1, self.latest[:,4], -1)
        if slot == DAY-1:
            for history, counts in zip(self.stage_obs, self.stage_counts):
                attend(history, H, H+DAY, counts)
            self.stage_obs[:, :H] = self.stage_obs[:, DAY:].copy()
            self.stage_obs[:, H:] = -1
        return z


def compare(p, q):
    for a,b in ((p,q),(p.y,q.y)):
        for name, value in vars(a).items():
            if name not in ('y','_random','_date'):
                equal(value,getattr(b,name))


def check(seed, arm, rows):
    p = ChainGrove.resume(seed, arm, rows)
    plain = Grove.load(RAW/f'end226-{key(seed,arm)}').select(rows)
    ids, observed = sensors(seed, arm)
    equal(ids[rows], p.ids)
    history = observed[rows]
    equal(history[:,-H:], p.stage_obs[:,:H])
    del observed
    # Independently reproduce the first day of the last recorded segment.
    archived = ChainGrove.load(RAW/f'end198-{key(seed,arm)}').select(rows)
    equal(archived.ids,p.ids)
    start = 84*DAY
    archived.stage_counts = np.stack([one_life(obs[:start])[2] for obs in history])
    archived.stage_obs = np.full_like(p.stage_obs,-1)
    archived.stage_obs[:,:H] = history[:,start-H:start]
    archived.run(DAY)
    equal(archived.stage_obs[:,:H],history[:,start+DAY-H:start+DAY])
    equal(archived.stage_counts,np.stack([one_life(obs[:start+DAY])[2] for obs in history]))
    prior = 0
    for i, obs in enumerate(history):
        where, _, counts = one_life(obs)
        equal(counts,p.stage_counts[i])
        prior += len(where)
    saved = BytesIO()
    cut = 73
    trace = np.empty((len(rows), 2*DAY, 16), 'f4')
    queries = []
    for t in range(2*DAY):
        trace[:,t] = p.step()
        if t+1 == cut:
            p.save(saved)
            saved.seek(0)
            restored = ChainGrove.load(saved)
            compare(p,restored)
        elif t+1 > cut:
            equal(restored.step(),trace[:,t])
        if (t+1)%DAY == 0:
            compare(p,restored)
            queries.append((p.stage_query,p.stage_best,p.stage_probs,p.stage_pick))
    equal(plain.run(2*DAY),trace)
    compare(plain,p)
    equal(p.tick,228*DAY)
    combined = np.concatenate((history,p.stage_obs[:,H-2*DAY:H]),axis=1)
    queried = selected = 0
    for i, obs in enumerate(combined):
        where, details, counts = one_life(obs)
        equal(counts,p.stage_counts[i])
        for (day,site,t), facts in zip(where, details):
            if day < 112:
                continue
            when, best, probs, pick = queries[day-112]
            equal(when[i,site], t%DAY)
            queried += 1
            active = facts[:,0]>0
            if active.any():
                change = np.where(active, facts[:,3]-facts[:,4], -np.inf)
                k = np.argmax(np.where(change == change.max(), facts[:,0], 0))
                equal(best[i,site],k)
                equal(probs[i,site],facts[k,3:5])
                claim = change[k] >= CFG['threshold']
                equal(pick[i,site],k if claim else -1)
                selected += int(claim)
            else:
                equal(best[i,site],-1)
    assert queried == sum((q[0]>=0).sum() for q in queries)
    return dict(seed=seed,arm=arm,ids=' '.join(map(str,p.ids)),paths=len(rows),
                historical_queries=prior,replay199_ticks=DAY*len(rows),
                first=227,last=228,ticks=trace.shape[1]*len(rows),
                restored_ticks=(2*DAY-cut)*len(rows),queries=queried,selected=selected,
                checkpoint_bytes=saved.getbuffer().nbytes)


if __name__ == '__main__':
    result = [check(CFG['example'],arm,[0]) for arm in CFG['arms']]
    result.append(check(CFG['new'],'stable',list(range(12))))
    write_csv(OUT/'continue_chain.csv',result)
