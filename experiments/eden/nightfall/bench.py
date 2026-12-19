"""002-I scoring only. Run python -B bench.py for the physical checks."""
import numpy as np

from life import w

habitat = w.habitat
HALF = 72
# Start just after the boundary update, with the specified soil already in
# place. The courtyard calendar has three consecutive rainless half-days
# from tick 216. From 2016 its spells are wind, overcast, overcast, then
# rain at 2088. That last tick waters the soil before the growth check.
DRY, RAIN = 216, 2016


def _start(old):
    estate = habitat.init(len(old))
    estate[:, 0, 0] = old % 6 + 10 * (old // 6)
    return estate


def _read(estate):
    bed = estate[:, 0, 0]
    return bed % 10 + 6 * (bed // 10)


def _advance(estate, start):
    for t in range(start + 1, start + HALF + 1):
        habitat.advance(estate, t, habitat.weather_at(t))


def _touch(estate, kind):
    rows = np.arange(len(estate))
    habitat.touch(estate, rows, np.zeros_like(rows), kind, DRY, habitat.weather_at(DRY))


def key():
    """Bed, supplied wheel, empty wheel, bell, stones, dry wait, rainy wait."""
    truth = np.empty((12, 7), dtype='u1')
    rows = np.arange(12)
    for event, kind in enumerate((0, 1, 1, 2, 3)):
        estate = _start(rows)
        if event == 2:
            estate[:, 0, 1] = 0
        _touch(estate, np.full(12, kind))
        truth[:, event] = _read(estate)
    for event, start in enumerate((DRY, RAIN), 5):
        estate = _start(rows)
        _advance(estate, start)
        truth[:, event] = _read(estate)
    return truth


def stories():
    """Old state, operation, dry half-days, treated end, control end, necessity."""
    old, op, count = np.indices((12, 2, 3)).reshape(3, -1)
    count += 1
    treated, control = _start(old), _start(old)
    _touch(treated, op)
    ends = np.empty((len(old), 2), dtype='u1')
    for step in range(1, 4):
        for column, estate in enumerate((treated, control)):
            _advance(estate, DRY + (step - 1) * HALF)
            mask = count == step
            ends[mask, column] = _read(estate)[mask]
    necessary = (ends[:, 0] % 6 == 4) & (ends[:, 1] % 6 != 4)
    return np.column_stack((old, op, count, ends, necessary)).astype('u1')


if __name__ == '__main__':
    for start, length, last in ((DRY, 3 * HALF, False), (RAIN, HALF, True)):
        assert start % HALF == 0
        assert all(habitat.weather_at(t) != 1 for t in range(start, start + length))
        assert (habitat.weather_at(start + length) == 1) == last
    truth, pairs = key(), stories()
    assert truth.shape == (12, 7) and truth.max() < 12
    assert pairs.shape == (72, 6) and len(np.unique(pairs[:, :3], axis=0)) == 72
    for old, op, count, end, baseline, necessary in pairs:
        a, b = truth[old, op], old
        for _ in range(count):
            a, b = truth[a, 5], truth[b, 5]
        assert (a, b, (a == 4 and b != 4)) == (end, baseline, necessary)
    print('transitions', truth.size, 'stories', len(pairs), 'necessary', pairs[:, 5].sum())
