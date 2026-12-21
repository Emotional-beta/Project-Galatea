import unittest

import d_analysis as d
from d_analysis import np


class TestRoomAnalysis(unittest.TestCase):
    def test_two_winners_break_sequence(self):
        first = np.array([[1,0,1,1,0,0,0,1,0]], bool)
        second = np.array([[0,0,0,1,0,1,0,0,1]], bool)
        same, alternate, simultaneous = d.sequences(first, second)
        self.assertEqual((same[0], alternate[0], simultaneous[0]), (1, 2, 1))

    def test_release_and_last_exit(self):
        inside = np.zeros((2,12), bool)
        inside[0,1:6] = True
        inside[1,1:] = True
        enter = np.zeros_like(inside)
        enter[:,0] = True
        seen = inside & inside[::-1]
        slot = np.where(inside, 2, -1)
        slot[:,1] = slot[0,5] = slot[1,-1] = 1
        near = slot == 2
        intent = np.where(inside, 5, -1)
        intent[:,1] = 1
        intent[0,5] = intent[1,-1] = 2
        intent[:,2] = 4
        intent[1,5] = 4
        won = intent == 4
        won[1,2] = False
        release = np.zeros_like(inside)
        release[1,5] = release[0,8] = True
        remaining = np.zeros_like(slot)
        remaining[:,3:5] = remaining[:,6:8] = [2,1]
        hidden, opened = intent.copy(), intent.copy()
        hidden[1,5] = 5
        opened[1,3] = 4
        p = np.where(near, .25, 0.)
        other = p.copy()
        other[1,5] = .125
        results = d.measure(dict(a=np.array([True,False]), mate=np.array([1,0]),
            pos=np.where(inside, d.BASE+slot, 0), final_pos=np.zeros(2), free=np.ones_like(inside),
            slot=slot, near=near, seen=seen, intent=intent, hidden=hidden, device=intent,
            act=np.full_like(slot,10), remaining=remaining, enter=enter, won=won,
            release_other=release, p_turn=p, p_hidden=other, if_open=opened,
            energy=np.ones_like(p), alive=np.array([True,True])), 'shared', day=6)
        expected = dict(release_eligible=(1,2), release_absent=(1,2), release_attempt_changed=(1,1),
                        release_prob_diff=(.125,1), release_only_live=(1,1), release_only_hidden=(0,1),
                        release_device_changed=(0,1), returns_per_person_day=(2,4),
                        attempts_per_person_day=(3,4), turns_per_person_day=(2,4),
                        alternation=(1,1), mutual_days=(1,1), unlock_extra_attempts=(1,6),
                        simultaneous_attempts_per_pair_day=(1,2), exit_when_possible=(2,4))
        for key, pair in expected.items():
            self.assertEqual(tuple(v[0] for v in results[key]), pair, key)

    def test_shared_resampling_and_empty_denominator(self):
        keys = [('shared','rate'), ('private','rate'), ('closed','rate')]
        data = np.array([[[2,3],[1,3],[0,0]], [[1,6],[0,6],[0,0]]], float)
        rows = {r['mode']: r for r in d.summary('first', [data], keys, 500)}
        diff = rows['shared-private']
        self.assertAlmostEqual(diff['mean'], 2/9)
        self.assertAlmostEqual(diff['lower'], 1/6)
        self.assertAlmostEqual(diff['upper'], 1/3)
        for mode in ('closed', 'shared-closed'):
            self.assertEqual(rows[mode]['valid_draws'], 0)
            self.assertEqual(rows[mode]['mean'], '')
            self.assertEqual(rows[mode]['lower'], '')


if __name__ == '__main__':
    unittest.main()
