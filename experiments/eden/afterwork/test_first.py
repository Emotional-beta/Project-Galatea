import unittest

from f_first import first, measure, mix, np


class FirstTests(unittest.TestCase):
    def test_order(self):
        rows = np.array([0,1,0,0,1])
        ticks = np.array([145,4,6,144,3])
        np.testing.assert_array_equal(first(rows,ticks,ticks//144,np.array([1,1,1,1,0],bool)),
                                      [False,True,True,True,False])

    def test_initial_visit_and_current_history(self):
        slot = np.array([[1,-1,1,1,-1,1],[2]*6])
        i = np.zeros(4,int)
        j = np.array([0,2,3,5])
        ids = np.array([8,9])
        intent = np.array([[2,-1,5,2,-1,5],[5]*6])
        z = dict(ids=ids,slot=slot,mate=np.array([1,0]), free=slot>=0,seen=slot>=0,
                 near=slot==2,stowed=slot>=0,intent=intent,shape=np.ones_like(slot),
                 cue=np.full_like(slot,3),enter=slot==-1)
        pages = np.full((2,1),-1,[('mark','i1'),('slot','i1'),('other_slot','i1'),('action','i1')])
        pages[0,0] = (1,1,3,27)
        base = np.tile([.125,.125,.25,.125,0,.375],(4,1))
        counts = np.zeros((4,6),int)
        counts[:,2] = [0,1,1,2]
        counts[:,5] = [1,1,2,2]
        p = mix(base,np.ones((4,5),bool),counts)
        forks = dict(ids=ids,i=i,j=j,p=p,base=base,u=np.array([.35,.9,.35,.9]))
        result = measure(z,forks,pages)
        self.assertEqual(result['stowed','coverage','history']['boundary_stowed'].sum(),1)
        for subset, n in [('stowed',4),('witnessed',3),('first_visit',2),('first_day',1)]:
            self.assertEqual(result[subset,'new','question']['n'].sum(),n)
        prior = result['prior_visits','new','question']['stay_p']
        self.assertAlmostEqual(prior.sum(), (1-p[[1,1,3],2]).sum())
        forks['p'] = base
        with self.assertRaises(AssertionError):
            measure(z,forks,pages)


if __name__ == '__main__':
    unittest.main()
