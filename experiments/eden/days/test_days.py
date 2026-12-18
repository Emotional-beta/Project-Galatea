import unittest
import tempfile
from daylife import *


class LifeCheck(unittest.TestCase):
    def test_neural_math(self):
        import torch
        from nutrition import Diet
        from torch import nn
        torch.set_num_threads(1)
        m=Diet()
        m.load_state_dict({k:torch.from_numpy(v) for k,v in weights().items()})
        x=np.random.default_rng(31).random((11,17,4),dtype='f')
        q=torch.from_numpy(x)
        with torch.no_grad():
            y=m(q).numpy()
        h=np.zeros((11,32),'f')
        for i in range(17):
            h=recurrence(x[:,i],h)
            np.testing.assert_allclose(readout(h)/36,y[:,i],atol=1e-6)
        net=nn.Sequential(nn.Linear(5,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,7))
        net.load_state_dict({k:torch.from_numpy(v) for k,v in future_weights().items()})
        e=np.arange(8,96,dtype=float)
        phase=11*np.pi*2/144
        feat=np.column_stack((np.full_like(e,np.cos(phase)),np.full_like(e,np.sin(phase)),e%2,e/96,e/96))
        v=net(torch.tensor(feat,dtype=torch.float32)).detach().numpy()
        target=np.sinh(np.clip(v,-5,5))/6
        nap,meal=compare_future(11,e%2,e/96,e,np.tile([4.,28.],(len(e),1)))
        np.testing.assert_allclose(np.c_[nap,meal],target[:,[0,2,5]],atol=2e-5)

    def test_personal_resume(self):
        p=Days.load(OUT/'day7-steady-stable-15311.npz')
        with np.load(OUT/'log-steady-stable-15311.npz') as z:
            expected=z['trace'][[5,11],7*DAY:11*DAY]
        other=p.select([11,5])
        branch=other.run(4*DAY)
        np.testing.assert_array_equal(branch,expected[::-1])
        solo=p.select([5])
        with tempfile.TemporaryDirectory() as tmp:
            cuts=[]
            for offset in (0,1,19,72,119,153,293,301,411,572,576):
                if offset>0:cuts.append(solo.run(offset-previous))
                path=Path(tmp)/'solo.npz'
                solo.save(path)
                solo=Days.load(path)
                previous=offset
            np.testing.assert_array_equal(np.concatenate(cuts,axis=1)[0],expected[0])
        for k,v in vars(other.y).items():
            if k!='r':np.testing.assert_array_equal(getattr(solo.y,k)[0],v[1])
        for k in ('brain','routine','seen','s','pending','calories','belief','stock','interval'):
            np.testing.assert_array_equal(getattr(solo,k)[0],getattr(other,k)[1])

    def test_feedback_and_conservation(self):
        for arm in ARMS:
            p=Days.load(OUT/f'end-steady-{arm}-15311.npz')
            with np.load(OUT/f'log-steady-{arm}-15311.npz') as z:
                log=z['trace']
            a=log[:,:,5]
            tick=np.arange(a.shape[1])
            side=p.first[:,None]^((tick>=9*DAY)&(tick<19*DAY))
            bites=(a==11)|(a==12)
            self.assertTrue((log[:,:,8:10]>=0).all())
            self.assertTrue((~bites|(log[:,:,0]==np.where(a==11,log[:,:,10],log[:,:,11]))).all())
            g=np.where(bites,np.where(a==11+side,28,4),0)
            np.testing.assert_array_equal(log[:,2:,12],g[:,:-2]*(a[:,2:]!=16))
            self.assertTrue(((log[:,:,6]>=0)&(log[:,:,6]<=96)).all())
            np.testing.assert_array_equal(p.y.diet-5,bites.sum(1))

    def test_absorbing(self):
        p=Days.load(OUT/'day7-steady-stable-15311.npz').select([3])
        p.y.energy[:]=1
        p.startE+=1-(p.startE+p.totalgain-p.spill-p.tick)
        p.calories[:]=0
        p.pending[:]=-1
        p.run(1)
        self.assertFalse(p.alive[0])
        old=deepcopy(p)
        log=p.run(300)
        self.assertTrue((log[:,:,5]==16).all())
        for obj,obj2 in ((p,old),(p.y,old.y)):
            for k,v in vars(obj).items():
                if isinstance(v,np.ndarray) and k!='_random':
                    np.testing.assert_array_equal(v,getattr(obj2,k))


if __name__=='__main__':unittest.main()
