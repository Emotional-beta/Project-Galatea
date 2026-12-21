import unittest
from f_attribution import np, select, BEGIN, DAY, exchange
from workshop import mix


class Attribution(unittest.TestCase):
    def test_before_sleep_and_visit(self):
        # The first stored opportunity must still be fixed if no history qualifies.
        t = np.array([3, 9, 17, DAY+1, DAY*2+5, DAY*2+11, DAY*3])
        z = dict(i=np.zeros(7, int), tick=t+BEGIN, home=np.array([1]), guest=np.array([2]),
                 marks=np.array([5, 0, 6]), condition=np.array([0,1,0,1,0,0,1]),
                 visit=np.array([1,1,2,3,4,4,5]), switched=np.zeros(7, bool),
                 stowed=np.array([0,0,0,0,1,1,1]), cue=np.full(7, 2))
        asleep = np.zeros((1, 4*DAY), bool)
        self.assertEqual(select(z, asleep)['last'].shape, (0, 3))
        asleep[0, DAY+20] = True
        s = select(z, asleep)
        self.assertEqual(s['last'].tolist(), [[4, 2, 3]])
        self.assertEqual(s['yesterday'].tolist(), [[4, 2, 3]])
        self.assertEqual(s['penultimate'].tolist(), [[4, 0, 1]])
        z['switched'][3] = True
        self.assertEqual(select(z, asleep)['last'].tolist(), [[4, 2, 1]])
        self.assertEqual(select(z, asleep)['yesterday'].shape, (0, 3))
        z['marks'][2] = 0
        self.assertFalse(select(z, asleep)['last'].size)

    def test_one_vote_moves_but_exposure_is_fixed(self):
        z = dict(i=np.zeros(3, int), cue=np.full(3, 2), condition=np.array([0, 1, 0]),
                 raw_counts=np.zeros((3,2,6), int), u=np.array([0., 0., .44]),
                 action=np.array([1, 2, 1]), next_inside=np.array([True, False, True]))
        z['base'] = np.tile([.1, .25, .2, .2, 0., .25], (3,1))
        z['raw_counts'][2, 0, 1] = 4
        z['raw_counts'][2, 1, 2] = 3
        z['p'] = mix(z['base'], np.ones((3,5), bool), z['raw_counts'][:,0])
        p, q, act, other = exchange(z, np.array([[2,0,1]]))
        self.assertAlmostEqual(q[0,2] - p[0,2], .05)
        self.assertEqual([*act, *other], [1,2])
        self.assertEqual(z['raw_counts'][2,0,1], 4)
        self.assertEqual(exchange(z, np.empty((0,3),int))[0].shape, (0,6))
