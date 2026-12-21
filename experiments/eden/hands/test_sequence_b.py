import unittest
from sequence_b import roster,projection,visible,remember,np,Memory,frequencies,eq
from yard_b import CONDITIONS
from episodes_b import LIMIT, SEG, policy, pack
from sight import FRAME
from device import mechanism


class Check(unittest.TestCase):
    def test_all_lengths_sources_and_read_mask(self):
        for size in range(1,LIMIT+1):
            own = np.full((1,16),-9,SEG)
            frames = np.full((1,96),-9,FRAME)
            m = Memory(own,np.zeros(1,"i1"),frames)
            a = tuple(i%2 for i in range(size))
            for i,op in enumerate(a):
                m.update(0,i,op,0 if i==size-1 else -1)
            self.assertEqual(m.paths[0][a],(1,0))
            self.assertEqual(len(m.paths[0]),size)
            self.assertFalse(m.prefix[0])
            self.assertFalse(frequencies(m.observed[0]))
            self.assertFalse(frequencies(m.own[0],size-1))
            eq(own["tick"],-9)
            eq(policy(m.paths[0],(),[0,0]),policy({},(),[20,20]))

    def test_same_end_and_split(self):
        rows = roster(46501)
        for c in CONDITIONS:
            film = projection(rows,c)
            obs = visible(film)
            if c=="linked":
                ref = film
            eq(film["after"],ref["after"])
            for i,r in enumerate(rows):
                if not r["pattern"]:
                    continue
                a,b,d,e = pat = tuple(map(int,r["pattern"]))
                self.assertFalse(mechanism(int(r["rule"]),a,b))
                self.assertTrue(mechanism(int(r["rule"]),d,e))
                self.assertEqual(remember(obs[i],pat),c=="linked")
                self.assertEqual(remember(obs[i],pat[2:]),c!="linked")
        film = projection(rows[:1],"linked")[:,:12]
        film[:,7] = np.full((),-9,FRAME)
        self.assertFalse((visible(film)["size"]>2).any())

    def test_own_priority(self):
        x = projection(roster(46501)[:1],"linked")
        own = np.full((1,16),-9,SEG)
        m = Memory(own,np.zeros(1,"i1"),x)
        a = tuple(map(int,roster(46501)[0]["pattern"]))
        old = m.observed.copy()
        for i,op in enumerate(a):
            m.update(0,100+i,op,-1)
        m.update(0,104,-1,-1)
        self.assertEqual(m.paths[0][a],(0,0))
        self.assertEqual(sum(m.social[0][a]),1)
        eq(m.observed,old)
        self.assertEqual(sum(Memory(m.own,m.head,x,np.array([103])).paths[0][a]),1)

    def test_two_predictions_can_compete(self):
        h = {(0,0,0,1):(1,0),(0,1):(1,0)}
        q = policy(h,(0,),[20,0])
        self.assertEqual(q[0],q[1])
        self.assertGreater(q[2],0)
        self.assertGreater(policy(h,(0,0),[20,0])[0],.8)
        eq(policy(h,(1,),[20,0]),policy({},(),[0,0]))
