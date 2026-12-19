"""002-F courtyard. Every persistent local variable is visible in state."""
import numpy as np

WEATHER = ("晴", "雨", "风", "阴")
# Four-hour spells from 08:00. Shift the sequence by one spell each week.
_SKY = (
    "002331" "110023" "320003" "331132" "200032" "201133" "300022"
)
_FLOWERS = ("空土", "种子", "嫩芽", "花苞", "盛开", "枯花")
_PATTERNS = ("弧线", "波纹", "花瓣", "螺旋")
LABELS = (
    _FLOWERS + ("",) * 4 + tuple("湿润·" + stage for stage in _FLOWERS),
    tuple(f"{'转动' if code >= 10 else '静止'}·蓄水{code % 10}格" if code % 10 <= 4 else ""
          for code in range(15)),
    ("静", "手拨·低音", "手拨·中音", "手拨·高音", "风吹·低和音", "风吹·中和音", "风吹·高和音"),
    ("空白",) + tuple(f"{pattern}·{count}颗" for pattern in _PATTERNS for count in range(1, 9)),
)


def weather_at(t):
    block = t // 24
    return int(_SKY[(block + block // len(_SKY)) % len(_SKY)])


def init(n):
    state = np.zeros((n, 4, 4), dtype=np.int16)
    state[:, :, 1] = 2
    return state


def advance(state, t, weather):
    """Call once before observations and actions for tick t."""
    if t % 3:
        return
    flowers, water, bells = (state[:, :, i] for i in range(3))
    water %= 10
    bells[:] = 4 + (t // 3 + np.arange(4)) % 3 if weather == 2 else 0

    if weather == 1 and t % 12 == 0:
        flowers[:] = flowers % 10 + 10
        water[:] = np.minimum(water + 1, 4)
    if t and t % 72 == 0:
        # Wet seeds, shoots and buds grow. Blossoms age even in dry soil.
        phase = flowers % 10
        grows = (flowers >= 11) & (flowers <= 13)
        flowers[:] = np.where(phase == 5, 0, phase + (grows | (phase == 4)))


def touch(state, rows, patch, kind, t, weather):
    """Update one site per participating row, returning immediate sensory changes."""
    old = state[rows, patch, kind]
    new = old.copy()
    garden = kind == 0
    if garden.any():
        phase = old[garden] % 10
        new[garden] = np.where((phase == 0) | (phase == 5), old[garden] - phase + 1, phase + 10)

    release = (kind == 1) & (old % 10 > 0)
    if release.any():
        new[release] = 10 + old[release] % 10 - 1
        site = rows[release], patch[release], 0
        state[site] = state[site] % 10 + 10

    ring = kind == 2
    if ring.any():
        new[ring] = old[ring] % 3 + 1

    draw = kind == 3
    if draw.any():
        stones = old[draw]
        pattern = (stones // 8 + t // 6 + weather) % 4
        new[draw] = np.where(stones % 8 == 0, pattern * 8 + 1, stones + 1)

    state[rows, patch, kind] = new
    return new != old
