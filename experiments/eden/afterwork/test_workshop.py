import unittest

from workshop import Workshop, STORED, mix, sample, texture_history, np
from e_life import restore, OUT, observations, specific, verify, DAY
from room import TURN, ENTRY
from travel import body_bytes


class WorkshopTest(unittest.TestCase):
    def test_mix(self):
        base = np.array([[.2, .3, 0, .25, 0, .25]])
        legal = base[:, :5] > 0
        counts = np.array([[0, 0, 20, 0, 10, 0]])
        np.testing.assert_array_equal(mix(base, legal, counts), base)
        counts[0, 1] = 6
        np.testing.assert_allclose(mix(base, legal, counts), .75*base + [[0,.25,0,0,0,0]])

    def test_natural_opportunities(self):
        total = 0
        for seed in (12908, 15311, 12307):
            p, _, state, _, _, prior = restore(seed, 'stable', OUT)
            t = Workshop(p, DAY, state, prior=prior)
            initial = t.texture_habit.sum((1,2,3,4))
            pages = prior['pages']
            np.testing.assert_array_equal(initial, ((pages['mark'] >= 0) &
                                          (pages['action'] >= 22)).sum(1))
            t.advance(p)
            verify(p, t)
            observations(seed, t)
            np.testing.assert_array_equal(t.device, t.intent)
            np.testing.assert_array_equal(t.texture_habit.sum((1,2,3,4))-initial,
                                          (t.seen & t.free).sum(1))
            log = t.fork_log()
            i, j = log['i'], log['j']
            total += len(i)
            ask = (t.slot == 1) & t.free & t.seen & t.near[t.mate]
            self.assertEqual(len(i), ask.sum())
            self.assertTrue(ask[i,j].all())
            np.testing.assert_array_equal(sample(log['p'], log['u']), t.intent[i,j])
            np.testing.assert_array_equal(sample(log['absent'], log['u']), t.hidden[i,j])
            for k in ('p', 'base', 'absent'):
                np.testing.assert_allclose(log[k].sum(1), 1)
                self.assertTrue((log[k][:, TURN] == 0).all())
        self.assertGreater(total, 0)

    def test_cycle_resume(self):
        p, _, state, _, _, prior = restore(12908, 'stable', OUT)
        a = np.flatnonzero(state['mate'] >= 0)[0]
        pair = np.array([a, state['mate'][a]])
        prior['pattern'][pair] = 7
        prior['cool'][pair] = 0
        p.y.pos[pair] = ENTRY[0]+prior['table_side'][pair]
        p.startE[pair] += 80-p.y.energy[pair]
        p.y.energy[pair] = 80
        p.s[pair] = .1
        p.asleep[pair] = False
        q = p.select(np.arange(len(p.ids)))

        class FirstTurn(Workshop):
            def inside_moves(self, body, rows, t, draw):
                if t == 0:
                    draw = draw.copy()
                    draw[pair, 1] = 0.0
                    # Set the uniform inside the interval for a turn.
                    r = pair
                    from room import D
                    legal = np.column_stack((D[body.y.pos[r]] != body.y.pos[r,None], [True, True]))
                    prob, _ = self.distribution(r, self.slot[r,t], self.cue[r,t],
                                                self.shape[r,t], legal, body.routine[r,0])
                    draw[r,1] = prob[:,:TURN].sum(1) + .5*prob[:,TURN]
                super().inside_moves(body, rows, t, draw)

        end, split = STORED+2, STORED//2
        full = FirstTurn(p, end, state, prior=prior).advance(p)
        self.assertEqual(full.won[pair,0].sum(), 1)
        self.assertTrue(full.stowed[pair,1:-1].all())
        self.assertFalse(full.stowed[pair,-1].any())
        self.assertFalse((full.intent[full.stowed] == TURN).any())
        for r in pair:
            np.testing.assert_array_equal(full.remaining[r,1:], np.arange(STORED,-1,-1))
        first = FirstTurn(q, split, state, prior=prior).advance(q)
        checkpoint = first.state(q.ids, first.begin, specific(first), prior)
        np.testing.assert_array_equal(first.texture_habit, texture_history(len(q.ids), checkpoint))
        second = Workshop(q, end-split, dict(state, h=first.h), prior=checkpoint).advance(q)
        self.assertTrue(checkpoint['stored'][pair].all())
        self.assertEqual(body_bytes(p), body_bytes(q))
        for k in ('intent','slot','stowed','remaining','picture','device'):
            np.testing.assert_array_equal(getattr(full,k),
                                          np.column_stack((getattr(first,k), getattr(second,k))))
        expected = full.state(p.ids, full.begin, specific(full), prior)
        resumed = second.state(q.ids, second.begin, specific(second), checkpoint)
        for k, value in expected.items():
            np.testing.assert_array_equal(value, resumed[k], err_msg=k)
