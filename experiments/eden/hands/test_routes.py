import unittest
from routes_score import *


class Routes(unittest.TestCase):
    def test_archive(self):
        for job in JOBS:
            p,t,m,eyes,rec = start(token(*job),"linked")
            tape = LagTape(p,t,BEGIN,END)
            with np.load(B/"natural/children/linked/raw"/token(*job)) as z:
                prev = z["op"][:,-1]
            y = Natural(p,t,m,tape,prev)
            eq(y.loaded,t["loaded"])
            eq(m.opened,t["opened"])
            eq(y.last,t["last"])
            assert all(prev[i]>=0 or not m.prefix[i] for i in range(len(prev)))

    def test_first_bout(self):
        for a,d,n,s in (([0,1,-1],[0,1,0],2,"01"),([0,0,0,1],[0,0,0,1],4,"0001"),
                         ([1,-1,0,1],[0,0,0,1],0,"1"),([1,1],[0,0],-1,"11")):
            self.assertEqual(sequence(np.array(a),d),(n,s))

    def test_old_meal_and_censoring(self):
        z = np.zeros((3,W,16))
        z[:,1,12]=4
        z[0,2,5]=11
        z[0,4,12]=28
        z[1,-1,5]=12
        z[:,:,6]=34
        z[0,:4,6]=33
        r = measures(dict(a_trace=z,a_eat=z[:,:,5]==12),"a")
        eq(r["meal"],[3,12,13])
        eq(r["tray"],[13,12,13])
        eq(r["gain"],[5,13,13])
        eq(r["low"],[40,0,0])
        eq(r["recover"],[5,1,1])
