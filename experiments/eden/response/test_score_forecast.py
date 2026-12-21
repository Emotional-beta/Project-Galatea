import unittest

import numpy as np

import score_forecast as s


class ScoreTest(unittest.TestCase):
    def test_common_live_questions(self):
        view = np.tile(np.array([0, 0, 3, 0, 1], 'i1'), (4, 10, 1))
        view[2:] = -1
        view[0, 5, 3] = 1
        view[0, 6, 2:] = -1
        view[0, 8] = -1
        live = dict(ids=np.array([3, 1, 5, 7]), a=np.array([False, True, True, False]),
                    mate=np.array([1, 0, 3, 2]), begin=100, view=view,
                    act=np.zeros((4, 10), 'i1'))
        replay = dict(live, view=view.copy())
        replay['view'][0, 2] = -1
        replay['view'][:, 4:] = -1
        data = s.compare(live, replay, 4)
        np.testing.assert_array_equal(data['limit'], [1, 3, 0, 0])
        np.testing.assert_array_equal(data['episodes'], [3, 1, 0, 0])
        reference, _ = s.evaluate(view, live['act'], 4)
        np.testing.assert_array_equal(reference['prob'][data['row'], data['tick']-100],
                                      data['full_live_prob'])
        for h in s.HISTORIES:
            self.assertEqual(data[f'equal_{h}_counts'].sum(), 4*4)
        a, b, counts, sums = s.pair_scores(data, live)
        np.testing.assert_array_equal(a, [1, 2])
        np.testing.assert_array_equal(b, [0, 3])
        for key, expected in dict(asked=10, censored=2, interrupted=1, all=7, still=5,
                                  changed=2, moved=1, gone=1).items():
            np.testing.assert_array_equal(counts[key], [expected, 0])
        np.testing.assert_array_equal(sums[0, :, 0, 0], [4, 4])
        np.testing.assert_allclose(sums[..., -1], sums[..., -3]-sums[..., -2], atol=1e-12)
        state = s.network(live)
        self.assertEqual(state['tick'], 110)
        np.testing.assert_array_equal(state['pending'], [True, True, False, False])
        np.testing.assert_array_equal(state['learned'], [6, 9, 0, 0])

    def test_pair_weighting_and_stratification(self):
        rows = []
        for seed, n, gain in [(1, 3, 0.5), (2, 1, -0.5)]:
            for arm in s.ARMS:
                info = dict.fromkeys(s.FREQUENCIES+tuple(s.SUBSETS), 0)
                info.update(seed=seed, arm=arm, a=1, b=3, seen_A=seed==1,
                            all=n, still=n, asked=n)
                sums = np.zeros((2, 5, len(s.METRICS)))
                sums[:, :2, -1] = n*gain
                rows.append((info, sums))
        freq = []
        result = list(s.summarize(rows, {'test': [1, 2]}, freq, draws=20))
        gains = {r['prior']: r for r in result if r['metric'] == 'gain_diff'
                 and r['subset'] == 'all' and r['arm'] == 'all'}
        for prior, value in [('any', .25), ('seen', .5), ('unseen', -.5)]:
            for key in ('mean', 'lower', 'upper'):
                self.assertEqual(gains[prior][key], value)
        self.assertEqual(gains['any']['n'], 4*len(s.ARMS))
        self.assertTrue(all(r['still_rate'] == 1 for r in freq))
