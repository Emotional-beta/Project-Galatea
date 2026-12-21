import unittest
import numpy as np

import cues as c


class CueTests(unittest.TestCase):
    def test_before_learning_and_mask(self):
        log, state = c.run([[3,4,5,6,-1]], [[5,5,5,7,-1]], [[0,0,2,0,-1]],
                           [[1,0,-1,0,-1]], learn=[[True,False,True,True,True]])
        self.assertEqual(log['learned'][0], 2)
        np.testing.assert_array_equal(log['recall'][0], [-1,3,3,-1,-1])
        np.testing.assert_array_equal(log['exact_tick'][0], [-1,3,-1,-1,-1])
        p = log['prob'][0]
        np.testing.assert_array_equal(p[0], .5)
        np.testing.assert_array_equal(p[-1], -1)
        net, blind = 1/(1+np.exp(-.15)), 1/(1+np.exp(-.1))
        np.testing.assert_allclose(p[1], [1,1,2/3,2/3,2/3,2/3,net,blind,(net+2/3)/2])
        np.testing.assert_allclose(p[2,:6], [1,1,.5,2/3,2/3,.5])
        np.testing.assert_allclose(p[3,:6], [1,.5,2/3,.5,.5,.5])
        self.assertEqual(state['head'][0], 2)

    def test_wrap_and_continue(self):
        tick = np.arange(98)[None,:]
        mark = np.zeros_like(tick)
        mark[0,0] = 1
        scene = tick % 4
        y = tick % 2
        whole, expected = c.run(tick, mark, scene, y)
        _, partial = c.run(tick[:,:96], mark[:,:96], scene[:,:96], y[:,:96])
        tail, final = c.run(tick[:,96:], mark[:,96:], scene[:,96:], y[:,96:], partial)
        np.testing.assert_array_equal(tail['prob'], whole['prob'][:,96:])
        for key in final:
            np.testing.assert_array_equal(final[key], expected[key])
        self.assertEqual(partial['head'][0], 0)
        self.assertEqual(whole['recall'][0,96], 95)
        self.assertEqual(whole['exact_tick'][0,96], 92)
        log, frozen = c.run([[98,99]], [[1,1]], [[0,0]], [[1,0]], final, False)
        np.testing.assert_array_equal(log['recall'], -1)
        np.testing.assert_allclose(log['prob'][0,0,:6], [1,0,1/27,1/3,.5,.5])
        np.testing.assert_array_equal(log['prob'][0,0], log['prob'][0,1])
        for key in final:
            np.testing.assert_array_equal(final[key], frozen[key])

    def test_independent_exchange(self):
        _, state = c.run([[1],[1]], [[2],[2]], [[3],[3]], [[1],[0]])
        def query(s):
            return c.predict(s, [[2,7,2],[2,7,2]], [[3,3,3],[3,3,3]])
        p = query(state)
        np.testing.assert_array_equal(p[:,0], p[:,2])
        np.testing.assert_array_equal(p[:,0,7], p[:,1,7])
        self.assertNotEqual(p[0,0,6], p[0,1,6])
        book_swap = query(dict(state, pages=state['pages'][::-1], head=state['head'][::-1]))
        np.testing.assert_array_equal(book_swap[:,:,4:6], p[::-1,:,4:6])
        np.testing.assert_array_equal(book_swap[:,:,6:8], p[:,:,6:8])
        net_swap = query(dict(state, weights=state['weights'][::-1]))
        np.testing.assert_array_equal(net_swap[:,:,6], p[::-1,:,6])
        np.testing.assert_array_equal(net_swap[:,:,:6], p[:,:,:6])
        self.assertEqual(c.TOTAL_BYTES, sum(x.nbytes for x in state.values())//2)
        self.assertEqual(c.COST['blend'], c.COST['book']+c.COST['net'])

    def test_time_order(self):
        with self.assertRaises(ValueError):
            c.run([[20,-1,19]], [[0,-1,0]], [[0,-1,0]], [[1,-1,1]])
        _, state = c.run([[10]], [[3]], [[0]], [[0]])
        with self.assertRaises(ValueError):
            c.run([[9]], [[3]], [[0]], [[1]], state)


if __name__ == '__main__':
    unittest.main()

