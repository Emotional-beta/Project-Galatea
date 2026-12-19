"""Build the 002-G viewer from archived first sightings and pre-action states."""
import json
from types import SimpleNamespace

from world import (CFG, D0, DAY, G, HERE, LOOK, OUT, PERIOD, RAW, f, habitat,
                   key, np, recall)

CASES = [
    (12301, 'stable', 609, [209, 121, 135, 222, 221]),
    (15311, 'change', 4, [205, 207, 188, 226]),
    (12908, 'replay', 682, [219, 222, 214, 121]),
    (26707, 'stable', 74, [223, 222, 225, 122]),
    (26707, 'stable', 3, [225, 218, 208, 124]),
]


def life(seed, arm, who):
    fields = ('sight', 'first_touch', 'visible', 'wild', 'gust', 'forecast',
              'pick', 'drop', 'note', 'state', 'trace')
    chunks = {field: [] for field in fields}
    for part in range(1, CFG['days']//PERIOD + 1):
        with np.load(RAW/f'part{part}-{key(seed, arm)}') as src:
            i, = np.flatnonzero(src['ids'] == who)
            meta = dict(layout=src['layout'][i].tolist(), delay=int(src['delay'][i]),
                        kind=int(src['release'][i]))
            if part == 1:
                p = SimpleNamespace(**meta, start=int(src['start'][i]),
                                    initial=src['initial_state'][i])
            else:
                assert meta == {name: getattr(p, name) for name in meta}
                assert src['start'][i] == chunks['trace'][-1][-1, 0]
                np.testing.assert_array_equal(src['initial_state'][i], chunks['state'][-1][-1])
            for field in fields:
                chunks[field].append(src[field][i].copy())
    for field, values in chunks.items():
        setattr(p, field, np.concatenate(values))
    p.counts = np.zeros_like(p.first_touch, dtype=int)
    t, = np.where(p.note[:, 3] >= 0)
    np.add.at(p.counts, (t//DAY, p.note[t, 0], p.note[t, 3]), 1)
    np.testing.assert_array_equal(p.counts > 0, p.first_touch >= 0)
    return p


def frame(p, d, j, slot, kind=-1):
    n = d*DAY + slot
    pos = int(p.trace[n-1, 0]) if n else p.start
    assert LOOK[pos] == j and slot >= 0
    # The archive stores the state after touching. Advance the previous
    # state on the original 002-F weather clock before replaying any touch.
    state = (p.state[n-1] if n else p.initial)[None].astype('i2')
    t = D0*DAY + n - f.BASE
    sky = habitat.weather_at(t)
    habitat.advance(state, t, sky)
    states = state[0, j].tolist()
    action = int(p.note[n, 3])
    if action >= 0:
        assert p.note[n, 0] == j
        habitat.touch(state, np.array([0]), np.array([j]), np.array([action]), t, sky)
    np.testing.assert_array_equal(state[0], p.state[n])
    assert kind < 0 or kind == action
    return dict(day=D0+1+d, slot=slot, x=int(G.X[pos]), y=int(G.Y[pos]), sky=sky,
                states=states, gust=bool(p.gust[d, j]), bloom=bool(p.wild[d, j]), kind=kind)


def event(p, day):
    d = day-D0-1
    b = d-p.delay
    assert d >= recall.LAGS
    j, = np.flatnonzero((p.sight[d] >= 0) & (p.sight[b] >= 0) & (p.wild[d] == 1))
    j = int(j)
    slot = int(p.first_touch[b, j, p.kind])
    acted = slot >= 0
    wind = bool(p.gust[b, j])
    assert acted or wind
    then = frame(p, b, j, slot, p.kind) if acted else frame(p, b, j, int(p.sight[b, j]))
    now = frame(p, d, j, int(p.sight[d, j]))
    forecast = float(p.forecast[d, j, 1])
    drop = float(p.drop[d, j, 1])
    pick = int(p.pick[d, j, 1])
    memory_day = memory_kind = -1
    omit = forecast
    if pick >= 0 and drop >= .0005:
        lag, memory_kind = divmod(pick, 4)
        memory_day = day-lag-1
        assert p.counts[d-lag-1, j, memory_kind] > 0
        omit -= drop
    history = [p.counts[k, j].tolist() + [int(p.visible[k, j, 0])]
               for k in range(d-1, d-recall.LAGS-1, -1)]
    title = '动手和飞絮都有' if acted and wind else '只有她动手' if acted else '只有飞絮'
    if forecast < .5:
        title = '她猜不会开'
    elif wind and drop >= CFG['threshold']:
        title = '高估了动作的作用'
    return dict(label=f'第 {day} 天 · {title}', patch=j, layout=p.layout, then=then, now=now,
                memoryDay=memory_day, memoryKind=memory_kind, forecast=forecast, drop=drop,
                omit=omit, without=wind, actualKind=p.kind, acted=acted,
                counts=p.counts[b, j].tolist(), seen=int((p.sight[:d] >= 0).sum()), history=history)


def case(seed, arm, who, days):
    p = life(seed, arm, who)
    correct = (np.round(p.forecast[:, :, 1],12) >= .5) == p.wild
    trend = []
    for start in range(0, CFG['days'], PERIOD):
        block = slice(start, start+PERIOD)
        scores = correct[block][p.sight[block] >= 0]
        trend.append(float(scores.mean()) if scores.size else None)
    return dict(name=f'{who} 号', events=[event(p, day) for day in days], trend=trend)


if __name__ == '__main__':
    data = dict(cases=[case(*spec) for spec in CASES], centers=f.CFG['centers'],
                offsets=f.CFG['offsets'], labels=habitat.LABELS)
    template = (HERE/'view.html').read_text(encoding='utf-8')
    assert template.count('__DATA__') == 1
    html = template.replace('__DATA__', json.dumps(data, ensure_ascii=False, allow_nan=False,
                                                    separators=(',', ':')))
    (OUT/'伊甸园-002G.html').write_text(html, encoding='utf-8')
