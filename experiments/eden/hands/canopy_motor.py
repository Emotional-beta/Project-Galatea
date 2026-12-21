"""004-G. Re-evaluate a recipient's recorded dark decision with other estimates."""
from canopy_base import DAY, np
from canopy_choice import alternatives, choose
from daylife import compare_future


def pressure_at(start, ids, trace, i, j):
    # Column 7 is rounded *after* the action. Stop each history before its last event.
    last = np.zeros(len(ids), int)
    np.maximum.at(last, i, j)
    pressure = np.empty((len(ids), last.max()+1))
    pressure[:, 0] = start.s[ids]
    decay = np.exp(-1/(6*start.sleep_tau))
    rise = np.exp(-1/(6*16))
    for t in range(last.max()):
        r = np.flatnonzero(last > t)
        s = pressure[r, t]
        pressure[r, t+1] = np.where(trace[r, t, 5] == 13, s*decay, 1-(1-s)*rise)
    return pressure[i, j]


def incoming_at(start, rows, trace, i, j):
    # At t=0 the two queue slots correspond to bites at t=-2 and t=-1.
    pending = np.empty((len(i), 2))
    for slot in range(2):
        t = j-2+slot
        old = t < 0
        pending[old, slot] = start.expected[rows[old], t[old]+2]
        r, k = i[~old], t[~old]
        act = trace[r, k, 5]
        pending[~old, slot] = np.where(act == 11, trace[r, k, 13],
                                      np.where(act == 12, trace[r, k, 14], 0.))
    return pending.sum(1)


def noise_at(seed, people, tick):
    # Days.draws generates one independent (DAY, 8) array per person and day.
    day, slot = np.divmod(tick, DAY)
    keys, index = np.unique(np.column_stack((people, day)), axis=0, return_inverse=True)
    draws = np.stack([np.random.default_rng([14120, seed, int(person), int(d)]).random(
        (DAY, 8))[:, :2] for person, d in keys])
    return (draws[index.ravel(), slot]-.5)*.004


def motor(start, ids, raw, light, tool_kind, i, j, alt):
    """Return one choice per event and alternate left-side probability, in input order."""
    alt = np.asarray(alt, float)
    if alt.ndim != 2 or len(alt) != len(i) or not ((alt >= 0) & (alt <= 1)).all():
        raise ValueError("Expected an event-by-alternative matrix of probabilities")
    if not len(i):
        return np.empty(alt.shape, "i1")
    if not (light["dim"][i, j] & light["awake"][i, j]).all():
        raise ValueError("Expected awake, shaded decisions")

    trace = raw["trace"]
    rows = ids[i]
    tick = start.tick+j
    energy = start.y.energy[rows].copy()
    past = j > 0
    energy[past] = trace[i[past], j[past]-1, 6]
    incoming = incoming_at(start, rows, trace, i, j)
    pressure = pressure_at(start, ids, trace, i, j)
    # Days.step saves guess before digestion. The steady readout itself is float32,
    # then Days.belief stores those exact values in float64 for interpolation.
    guess = trace[i, j, 13:15].astype(float)
    snooze, meal = compare_future(tick-12, ~light["awake"][i, j], pressure,
                                  energy+incoming, guess, False, start.retuned)
    noise = noise_at(start.seed, start.ids[rows], tick)
    nearby = raw["full"][i, j] & (raw["d"][i, j] <= 1)
    args = meal, noise, snooze, start.stop_cost*raw["holding"][i, j], nearby, tool_kind[i]
    observed = alternatives(*(np.column_stack((p, 1.-p)) for p in
                              (light[key][i, j] for key in ("prob", "blind", "now"))))
    np.testing.assert_array_equal(choose(*args, observed), light["opts"][i, j],
                                  err_msg="Original six dark choices differ")
    return choose(*args, np.stack((alt, 1.-alt), axis=2))
