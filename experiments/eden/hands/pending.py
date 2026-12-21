"""Attach the body's outstanding expected intake once, independent of the motor alternative."""
from sensation import Tape,FORECAST,H,bodily_cost,np,scale
from follow import eq

ROW = np.dtype(FORECAST.descr+[("oldcurve","f4",(H,2)),("oldcost","f8"),
                              ("incoming","f8",2),("delta","f8"),("energy","f8")])


def natural_change(line,origin,personal,tick):
    # The same estimate for all candidates. Use only past, personally experienced changes.
    size = personal["size"].astype(int)
    starts = personal["tick"]+1-size
    active = (size>0)&(starts>=origin)&(starts+2<=tick)
    ix = starts[active]-origin
    if not len(ix):
        return None
    hist = line[ix[:,None]+np.arange(3)]
    diff = np.diff(hist[:,:,0],axis=1)
    pending = hist[:,0,2:]
    assert np.isfinite(diff).all() and np.isfinite(pending).all()
    return float(np.median(diff[pending==0] if (pending==0).any() else diff-pending))


def estimate(samples,now,delta,local):
    dist = ((samples[:,0]-now)*scale)**2
    w = 1/(1+dist.sum(axis=1))
    w /= w.sum()
    # Subtract the experienced net change through the old pending window exactly.
    # No lookup of intake, schedule, apparatus, path length or future outcomes.
    curves = np.empty((len(samples),H,2))
    curves[:,:,1] = np.clip(now[1]+(samples[:,1:,1]-samples[:,:1,1]),0.,1.)
    curves[:,0,0] = np.clip(now[0]+delta+now[2],0.,96.)
    curves[:,1,0] = np.clip(curves[:,0,0]+delta+now[3],0.,96.)
    curves[:,2:,0] = np.clip(curves[:,1:2,0]+(samples[:,3:,0]-samples[:,2:3,0]),0.,96.)
    return np.einsum("i,ijk->jk",w,curves),float(w@bodily_cost(curves,local)),w


class LagTape(Tape):
    def __init__(self,p,t,begin,end,previous=False):
        starts = t["sensory_start"]
        valid = starts>=0
        origin = int(starts[valid].min()) if valid.any() else begin
        super().__init__(p,origin,end)
        self.sensor[:,0] = np.nan
        self.previous = previous
        self.records = []
        # The sensory windows can overlap. No reconstitution from laboratory action logs.
        for i,j in zip(*np.nonzero(valid)):
            rec = t["own"][i,j] if j<t["own"].shape[1] else t["opened"][i]
            start = int(starts[i,j])
            assert start==int(rec["tick"])+1-int(rec["size"])
            n = min(begin+1-start,H+int(rec["size"]))
            part = t["sensory"][i,j,:n]
            assert np.isfinite(part[:,:2]).all() and np.isfinite(part[:int(rec["size"])]).all()
            view = self.sensor[i,start-origin:start-origin+n]
            known = np.isfinite(view)
            eq(view[known],part[known])
            view[:] = part
        now = self.sensor[:,begin-origin,:2]
        curr = np.column_stack((p.y.energy,p.s))
        known = np.isfinite(now)
        np.testing.assert_allclose(now[known],curr[known],atol=1e-6)
        now[:] = curr

    def forecast(self,i,tick,local,prefix,history,personal,gains):
        self.rows.clear()
        prior = super().forecast(i,tick,local,prefix,history,personal,gains)
        if not self.rows:
            return None
        line = self.sensor[i]
        delta = natural_change(line,self.begin,personal,tick)
        assert delta is not None
        now = line[tick-self.begin]
        values = [[],[]]
        for r in self.rows:
            rec = np.zeros((),ROW)
            for k in FORECAST.names:
                rec[k] = r[k]
            rec["oldcurve"],rec["oldcost"] = r["curve"],r["cost"]
            rec["incoming"],rec["delta"],rec["energy"] = now[2:],delta,now[0]
            idx = r["source"][:r["nsrc"]]+1-int(r["size"])+int(r["depth"])-self.begin
            assert (idx+H<=tick-self.begin).all()
            samples = line[idx[:,None]+np.arange(H+1)]
            curve,cost,w = estimate(samples,now,delta,local)
            rec["curve"],rec["cost"] = curve,cost
            if r["best"]:
                values[r["action"]].append(cost)
            self.records.append(rec[()])
        if prior is None or self.previous:
            return prior
        assert all(values)
        return np.array([np.mean(x) for x in values])
