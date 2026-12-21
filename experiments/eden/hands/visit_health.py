"""004-E. Experienced state costs and independent tool use in each visit."""
from visit_base import OPEN, SPAN, np
from follow import Y


def behavior(op, phase, drop, eat):
    use = op >= 0
    starts = np.flatnonzero(use & (phase == 0))
    pair = success = bout = fresh = False
    completed,old_bites = 0,int(eat.sum())
    if starts.size:
        j = starts[0]
        pair = j+1 < len(op) and use[j+1] and phase[j+1] == 1
        success = pair and drop[j+1]
        # The single-slot basket is empty at j. A later bite must follow
        # the first drop from this or a subsequent attempt.
        wins = np.flatnonzero(drop)
        wins = wins[wins > j]
        completed = len(wins)
        old_bites = int(eat[:j].sum())
        fresh = wins.size > 0 and eat[wins[0]+1:].any()

        # Require an observed pause inside this interval. A failed pair can
        # reset phase to zero without ending the contiguous bout.
        bouts = np.flatnonzero(~use[:-1] & use[1:] & (phase[1:] == 0)) + 1
        if bouts.size:
            k = bouts[0]
            while k < len(op) and use[k] and not drop[k]:
                k += 1
            bout = k < len(op) and drop[k]
    drops = int(drop.sum())
    return dict(basket=int(eat.sum()), attempts=int(starts.size), drops=drops,
                completed=completed,old_bites=old_bites,
                repeated=int(completed >= 2), offer=int((phase >= 0).any()),
                tried=int(starts.size > 0), pair=int(pair), success=int(success),
                bout=int(bout), fresh=int(fresh))


def measure(z, ids):
    """Return one flat row per requested batch index, preserving order."""
    assert z["op"].shape[1] == SPAN
    # As in sensation.bodily_cost, the first post-decision state is offset 1.
    local = int(z["begin"]) - Y["days_start"]
    ticks = local + np.arange(1, SPAN+1)
    phase = np.cos((((ticks-12)/6+8)%24-15)*np.pi/12)
    rows = []
    for i in ids:
        trace = z["trace"][i]
        act = trace[:,5]
        e = trace[:,6].astype(float)
        s = trace[:,7].astype(float)/100
        deficit = (np.maximum(0.,34-e)/18)**2 + (np.maximum(0.,e-84)/18)**2
        pressure = 4*np.maximum(0.,s-.42-.125*phase)**2
        row = {}
        for label, window in (("all",slice(0,SPAN)), ("open",slice(0,OPEN)),
                              ("after",slice(OPEN,SPAN))):
            fields = behavior(*(z[k][i,window] for k in ("op","phase","drop","eat")))
            fields.update(cost=float((deficit[window]+pressure[window]).mean()),
                          deficit=float(deficit[window].mean()),
                          pressure=float(pressure[window].mean()),
                          low=10*int((e[window]<34).sum()),
                          sleep=10*int((act[window]==13).sum()),
                          meals=int(np.isin(act[window],(11,12)).sum()),
                          minimum=float(e[window].min()))
            row.update({label+"_"+k:v for k,v in fields.items()})
        rows.append(row)
    return rows
