import unittest
from e_assay import (np, DAY, N, appointments, histories, order, query, effect, sleep_orders,
                     recency, replay_weights)


class Assay(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([103,102,104,101])
        self.free = np.tile(np.arange(DAY)<82,(4,N+2))
        partner = np.array([2,3,0,1])
        guest = np.array([1,0,3,2])
        self.inputs = order(12,self.ids,partner,guest,np.array([1,4,4,2],'i1'))

    def test_changes_only_earlier_appearance(self):
        _,textures,role,y,scene,site = self.inputs
        visits,test = appointments(self.free,~self.free)
        self.assertTrue((test==N*DAY).all())
        arms = histories(visits,textures,role,y,scene)
        a,b = arms
        np.testing.assert_array_equal(a[0][:,-4:],b[0][:,-4:])
        for m,s in arms:
            np.testing.assert_array_equal(s['pages']['y'][:,:24],y)
            np.testing.assert_array_equal(s['pages']['tick'][:,:24],visits)
        pred = np.stack([query(s,textures,site) for m,s in arms],1)
        np.testing.assert_array_equal(effect(pred[...,1]),0)
        np.testing.assert_array_equal(effect(pred[...,8])[0],0)
        np.testing.assert_allclose(effect(pred[...,3])[1],6/14)
        np.testing.assert_allclose(effect(recency([a[0],b[0]],y,textures,2)),0)

    def test_sleep_order(self):
        visits,test = appointments(self.free,~self.free)
        schedule,clock = sleep_orders(12,self.ids,visits,test,~self.free)
        for i in range(4):
            for j in range(2):
                np.testing.assert_array_less(visits[i,schedule[i,j]],clock[i]+1)
                self.assertTrue((np.diff(clock[i])>=0).all())
                self.assertTrue((clock[i]<test[i]).all())
        _,textures,role,y,scene,site = self.inputs
        (mark,state),_ = histories(visits,textures,role,y,scene)
        np.testing.assert_allclose(replay_weights(np.tile(np.arange(24),(4,1)),mark,scene,y),
                                   state['weights'],atol=1e-12)

if __name__=='__main__':
    unittest.main()
