"""Restore the fourth group's own locomotion after the controlled meals."""
from orchard import *
from forecast import Forecast
from adaptive import Adaptive
from islands import Islands
from predict import MONITOR,PRESETS
from functools import partial


class Live(Forecast):
    memory=None

    def _watch(self,s,a):
        super()._watch(s,a)
        if self.memory is None:
            return
        # Attribute delayed rises using the original event net, no food or delay label.
        wins=self.wins[:,1:,:].sum(1)
        h=s%3
        likely=wins.argmax(1)
        keep=self.live & (h>0) & (a==likely) & (wins[self.rows,likely]>=3)
        if keep.any():
            self.memory.see((h-1).clip(0),self.link[(self.t-6)%7],keep)

    def probs(self,obs):
        if self.memory is None:
            return super().probs(obs)
        p=Adaptive.probs(self,obs)
        mass=p[:,:2].sum(1)
        if not ((mass>0)&self.live).any():
            return p
        alt=self.memory.policy(np.zeros(len(mass),int))
        p[:,0]=mass*(1-alt)
        p[:,1]=mass*alt
        return p


def run(seed):
    n=N
    b=Islands(seed,agent_type=partial(Live,model=PRESETS["half"]))
    b.agent.arm(MONITOR)
    b.grow(256)
    e=b.env
    e.mode="fixed"
    for action in (3,4,4,4):
        e.step(np.full(n,action))
    e.fx[:],e.fy[:]=e.x,e.y
    with np.load(OUT/f"orchard-{seed}.npz") as old:
        d=dict(ids=np.flatnonzero(old["eligible"]))
        mask=old["eligible"]
        f=old["new_color"]
        d["same"]=(f==old["old"])[mask]
        np.testing.assert_array_equal(e.energy,old["initial"])
        e.alive[:]=mask
        # Motor weights frozen during meals. Reconstruct the matched physical state once.
        youth(e,Reader(seed),old["old"],old["scattered_history"])
        for _ in range(6):
            bite(e,f,f,10)
        for mode in ("normal","once","reverse"):
            template=deepcopy(b)
            t=template.env
            bite(t,f,f if mode=="normal" else 1-f)
            np.testing.assert_array_equal(t.energy[mask],old[f"runs_{mode}_energy"])
            assert not t._stomach.any()
            t.food[:]=1-f if mode=="reverse" else f
            t.mode="moving"
            template.obs=t.obs()
            template.agent.live[:]=mask
            template.agent.pending.clear()
            template.agent.recent.clear()
            template.agent.used[:]=False
            template.agent.link[:]=False
            for name in JUVENILE:
                x=deepcopy(template)
                z=x.agent.memory=Reader(seed)
                for attr in ("w","u","b"):
                    getattr(z,attr)[mask]=old[name+"_"+attr]
                z.fresh()
                for _ in range(6):
                    z.see(f,mask,mask)
                z.see(f,mask&(mode=="normal"),mask)
                target=old[name+"_"+mode+"_p"]
                np.testing.assert_allclose(z.policy(f)[mask],target)
                w=x.env
                first=np.zeros(n,int)
                first_alt=np.zeros(n,bool)
                ate=np.zeros(n,int)
                ok=np.zeros(n,int)
                for k in range(1,257):
                    x.step()
                    take=(first==0)&w.picked
                    first_alt[take]=(w.hand!=f)[take]
                    first[take]=k
                    ate+=w.swallowed
                    ok+=w.good
                key=name+"_"+mode+"_"
                for label,v in dict(when=first,alt=first_alt,ate=ate,good=ok,alive=w.alive,
                                    energy=w.energy,death=x.death).items():
                    d[key+label]=v[mask]
                print(seed,name,mode,(first>0).sum(),first_alt.sum(),w.alive.sum(),flush=True)
        for mode in ("normal","once","reverse"):
            np.testing.assert_array_equal(d["scattered_"+mode+"_when"],d["runs_"+mode+"_when"])
        for name in JUVENILE:
            np.testing.assert_array_equal(d[name+"_once_alt"],d[name+"_reverse_alt"])
    np.savez_compressed(OUT/f"motion-{seed}.npz",**d)


if __name__=="__main__":
    for s in map(int,sys.argv[1:] or SEEDS):
        run(s)

