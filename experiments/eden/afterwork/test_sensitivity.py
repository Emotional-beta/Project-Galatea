import unittest

from f_sensitivity import np, body_values, work_prior, practice, directions
from routes import choose, motor


class SensitivityTest(unittest.TestCase):
    def test_subjective_digestive_clock(self):
        energy = np.array([30., 45., 75.])
        expected = np.array([[1.,2.], [0.,0.], [0.,0.]])
        belief = np.array([[0.,12.], [10.,0.], [0.,20.]])
        food = np.array([1,0,1])
        v = body_values(energy, expected, belief, food)
        # Starting at 30 with two expected gains, reserves are 30.5, 32,
        # 31.5, then 31 or 43 depending on whether a one-step bite arrived.
        cost = ((3.5/18)**2 + .989*(2/18)**2 + .989**2*(2.5/18)**2)
        later = cost + .989**3*(3/18)**2
        np.testing.assert_allclose(-v[0], [cost, later, later+.989**4*(3.5/18)**2])
        np.testing.assert_array_equal(v[1], np.zeros(3))
        self.assertLess(v[2,0], v[2,2])
        self.assertEqual(work_prior(np.array([.875]), v[1:2], 'body')[0], .5)

    def test_perturbation(self):
        q = np.array([.1, .9])
        values = np.array([[.004,0,.004],[.004,0,.004]])
        np.testing.assert_array_equal(work_prior(q, values, 'constant'), [.5,.5])
        np.testing.assert_allclose(work_prior(q, values, 'jitter4'), 1-.5*.75**2)

    def test_rotate_swap_and_mirror(self):
        textures = np.array([[2,6],[4,4]])
        roles = np.tile([0,1,1,0], 5)
        left = np.array([False, True])
        u = np.random.default_rng(3).random((2,20))
        base = np.tile(np.linspace(.1,.9,20), (2,1))
        answers = []
        for h in (0,1):
            mark = textures[:,roles^h]
            side = directions(left, mark, textures, True)
            np.testing.assert_array_equal(side[:,:2], left[:,None].repeat(2,axis=1))
            np.testing.assert_array_equal(side[:,2:], ~side[:,:-2])
            probs, desk, counts = practice(base, side, mark, u)
            answers.append((probs, desk))
            memory = counts[np.arange(2)[:,None], textures]
            p = motor(.5, left[:,None], memory)
            mirror = motor(.5, ~left[:,None], memory)
            np.testing.assert_allclose(p+mirror,1)
            np.testing.assert_array_equal(choose(p, left[:,None], u[:,:2]),
                                          ~choose(mirror, ~left[:,None], u[:,:2]))
        for first, second in zip(*answers):
            np.testing.assert_array_equal(first, second)
