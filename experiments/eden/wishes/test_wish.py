import unittest
from tempfile import TemporaryDirectory
from neural import Neural,learn,estimate
from wish import *


class Checks(unittest.TestCase):
    def test_learning(self):
        # Use the original simulator as the oracle for the K1 plasticity update.
        p = Neural.load(OUT/'entry-stable-12908.npz')
        q = p.select(np.arange(len(p.ids)))
        rng = np.random.default_rng(812)
        seen = set()
        for _ in range(12):
            pre = [p.state(i) for i in range(len(p.ids))]
            draw = rng.random((len(p.ids),3))
            acts = p.y.step(draw)[:,5]
            for r,a in enumerate(acts):
                if a==10:
                    continue
                seen.add(a)
                after = actual(pre[r],4 if a==9 else a,tie=1 if draw[r,2]>=.5 else 2)
                self.assertEqual(after,p.state(r))
                q.y.pos[r],q.y.obj[r] = after[0],after[1:]
                learn(q.y,r,pre[r],a)
            for field in ('memory','m','u','v'):
                np.testing.assert_allclose(getattr(p.y,field),getattr(q.y,field),atol=1e-12,rtol=0)
        self.assertEqual(seen,set(range(10)))

    def test_continue(self):
        for cls,policy in [(Wish,'own'),(Neural,'net3')]:
            key = 'stable-12908.npz'
            saved = np.load(OUT/f'{policy}-{key}')
            starts = np.argwhere(saved['notes'][:,:180,0]==START)
            r,t = starts[0]
            p = cls.load(OUT/f'entry-{key}').select([r])
            if cls==Neural:
                p.price = 3
            p.run(t+1)
            self.assertGreaterEqual(p.target[0],0)
            with TemporaryDirectory() as d:
                path = Path(d)/'save.npz'
                p.save(path)
                q = cls.load(path)
                # Carry the outstanding intention, food queue and random clocks.
                x,m = q.record(160)
                np.testing.assert_array_equal(x[0],saved['trace'][r,t+1:t+161])
                np.testing.assert_array_equal(m[0],saved['notes'][r,t+1:t+161])

    def test_origins(self):
        p = Wish.load(OUT/'entry-stable-12908.npz').select([0])
        p.frequency.fill(0)
        p.origin[0] = 1,3
        p.y.obj[0] = 1,3
        p.remember(np.array([True]),np.array([[1,-1,3]]),np.array([4]),np.array([False]))
        self.assertEqual(p.frequency.sum(),0)
        p.y.obj[0,0] = 4
        p.remember(np.array([True]),np.array([[4,-1,3]]),np.array([4]),np.array([False]))
        self.assertEqual(p.frequency[0,4],1)
        note = np.full((1,7),-1.)
        p.propose(0,np.zeros(4),note)
        self.assertEqual(p.target[0],-1)


if __name__=='__main__':
    unittest.main()
