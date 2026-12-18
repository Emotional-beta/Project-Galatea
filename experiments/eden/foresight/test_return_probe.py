import unittest
import numpy as np

from return_probe import START,END,episode,search,Model,actual


class ReturnProbe(unittest.TestCase):
    def test_at_pickup_and_after_break(self):
        x = np.zeros((END+30,16),int)
        x[:,:3] = (12,12,1)
        x[:,5] = 10
        x[5:10,1] = 13
        x[5,5] = 6
        x[10,5] = 5
        x[START:,1] = -1
        x[START,5] = 9
        x[START+1:START+4,5] = [14,11,13]
        d,m = episode(x,609)
        self.assertEqual(d['back'],START+4)
        self.assertEqual({d['goal'],d['other']},{12,13})
        x[START+4:,1] = 17
        x[START+4,5] = 4
        after,models = episode(x,609)
        self.assertEqual(after,d)
        self.assertEqual(list(m[0].records),list(models[0].records))

    def test_change_means(self):
        s = (12,-1,1)
        m = Model(mode='count')
        for state,a in [(s,1),(s,4),((12,12,1),6)]:
            m.observe(state,a,actual(state,a))
        self.assertEqual(search(m,s,1,13,False),(1,4))
        self.assertEqual(search(m,s,1,13,True),(4,6))
        self.assertEqual(search(m,(12,13,1),1,13,False),())
        self.assertEqual(search(Model(),s,1,13,True),())


if __name__=='__main__':
    unittest.main()
