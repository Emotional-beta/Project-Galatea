"""Small synthetic schedule with a midnight, a nap and delayed meals."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from canopy_base import Days, np
from canopy_choice import alternatives, choose
from canopy_motor import motor
from daylife import compare_future


def sample():
    ids = np.array([2, 0])
    start = SimpleNamespace(seed=42, ids=np.array([31, 41, 59]), tick=143,
                            s=np.array([.123456789, .67, .43]), sleep_tau=4.2,
                            y=SimpleNamespace(energy=np.array([51., 70., 22.])),
                            expected=np.array([[0., 5.], [0., 0.], [8., 0.]]),
                            stop_cost=.14, retuned=True)
    clock = SimpleNamespace(seed=start.seed, ids=start.ids, tick=start.tick, _date=None)
    kind = np.array([1, 0])
    act = np.array([[11, 12, 13, 1, 2, 3], [12, 0, 1, 11, 1, 2]])
    trace = np.full((*act.shape, 16), np.nan, "f4")
    trace[..., 5] = act
    trace[..., 6] = [[21.5, 21, 24.5, 28, 27.5, 27], [50.5, 54, 81.5, 81, 80.5, 84]]
    trace[..., 13:15] = np.random.default_rng(3).uniform(4, 28, (*act.shape, 2))
    raw = dict(trace=trace, d=act % 3, full=act % 2 == 0, holding=act > 3)
    light = dict(dim=np.ones_like(act, bool), awake=np.ones_like(act, bool),
                 opts=np.empty((*act.shape, 6), "i1"))
    for key, value in zip(("prob", "blind", "now"), (.2, .65, .9)):
        light[key] = np.full(act.shape, value)
    s, energy, expected = start.s[ids], start.y.energy[ids], start.expected[ids]
    history = []
    for t, action in enumerate(act.T):
        draw = Days.draws(clock)[ids]
        belief = trace[:, t, 13:15].astype(float)
        snooze, meal = compare_future(clock.tick-12, ~light["awake"][:, t], s,
                                      energy+expected.sum(1), belief, False, start.retuned)
        args = (meal, (draw[:, :2]-.5)*.004, snooze, start.stop_cost*raw["holding"][:, t],
                raw["full"][:, t] & (raw["d"][:, t] <= 1), kind)
        history.append(args)
        ps = alternatives(*(np.column_stack((p, 1.-p)) for p in
                            (light[k][:, t] for k in ("prob", "blind", "now"))))
        light["opts"][:, t] = choose(*args, ps)
        eating = (action == 11) | (action == 12)
        perceived = np.where(eating, belief[np.arange(2), np.where(eating, action-11, -1)], 0.)
        expected = np.column_stack((expected[:, 1], perceived))
        energy = trace[:, t, 6].astype(float)
        nap = action == 13
        s = np.where(nap, s*np.exp(-1/(6*start.sleep_tau)), 1-(1-s)*np.exp(-1/(6*16)))
        if t+1 < act.shape[1]:
            light["awake"][:, t+1] = ~nap
        clock.tick += 1
    i, j = np.array([0, 1, 0, 0, 1, 0]), np.array([5, 0, 1, 2, 4, 0])
    args = tuple(np.stack(values, axis=1)[i, j] for values in zip(*history))
    return (start, ids, raw, light, kind, i, j), args


class Motor(unittest.TestCase):
    def test_original_inputs_and_interventions(self):
        data, args = sample()
        alt = np.tile([1., .5, .15, 0.], (len(data[-1]), 1))
        with patch("canopy_motor.choose", wraps=choose) as observed:
            result = motor(*data, alt)
        for actual, expected in zip(observed.call_args.args, args):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(result.dtype, np.int8)
        np.testing.assert_array_equal(result, choose(*args, np.stack((alt, 1.-alt), axis=2)))

    def test_check_all_columns_before_intervention(self):
        data, _ = sample()
        data[3]["opts"][0, 1, 5] = -2
        with patch("canopy_motor.choose", wraps=choose) as observed:
            with self.assertRaisesRegex(AssertionError, "six dark choices"):
                motor(*data, np.ones((len(data[-1]), 1)))
        self.assertEqual(observed.call_count, 1)


if __name__ == "__main__":
    unittest.main()
