"""Export end-of-outing bodies for the next experiment, checking against saved trajectories."""
from concurrent.futures import ProcessPoolExecutor
from mechanism import OUT, SEEDS, np
from living import Life

STATE={"room":("energy","alive"), "base":("m","u","hist","z"),
       "touch":("w","mass","loss"), "rest":("total","count","waited","pending","start","metrics"),
       "self":("hits","count","at")}


def arrays(life):
    for group,keys in STATE.items():
        obj=life if group=="self" else getattr(life,group)
        for key in keys:
            yield group+"_"+key,getattr(obj,key)


def resume(seed,arm,kind):
    """Ready to enter a NEW task. Use fresh random draws for future actions."""
    if arm not in (0,1) or kind not in (0,1,2):
        raise ValueError((arm,kind))
    life=Life(seed,arm)
    prefix=f"{arm}_{min(kind,1)}_"
    with np.load(OUT/f"end-{seed}.npz") as z:
        for key,x in arrays(life):
            x[:]=z[prefix+key]
    return life


def save(seed):
    data={}
    with np.load(OUT/f"life-{seed}.npz") as old:
        for arm in (0,1):
            for kind in (0,1):
                life=Life(seed,arm)
                out=life.journey(kind,"mark")
                for name,x in zip(("track","belief","duration"),out):
                    np.testing.assert_array_equal(x,old[f"{arm}_mark_{name}"][kind])
                life.at+=out[-1]
                for name,x in arrays(life):
                    data[f"{arm}_{kind}_{name}"]=x
    np.savez_compressed(OUT/f"end-{seed}.npz",**data)
    print(seed,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(save,SEEDS))
