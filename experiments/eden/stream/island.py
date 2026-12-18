"""Carry the saved 001-E individuals into their own continuously running islands."""
import sys
from pathlib import Path
import numpy as np
from perception import reliability,observe,HORIZON
from flow_world import World

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
DOORS=ROOT.parent/"doors"
sys.path.insert(0,str(DOORS))
from cohort import Start,ORIGINAL,REPEAT
from door_task import make,probability
from room import Room

DURATION=1024
SETS={"first":ORIGINAL,"new":REPEAT}
POLICIES=("E","now","memory","detect","alone","ahead")


def scene(b,kind="change",duration=DURATION):
    return World(170000+b.seed,b.n,kind,duration)


def travel(b,world,arm,policy,forecast=None,log=False):
    """Movement unchanged. Only the physical scene can see current and future latch states."""
    room=Room(b.seed,b.energy)
    base=make(b,"middle",arm)
    n=b.n
    ticks=world.senses.shape[0]-1
    random=np.random.default_rng([507,b.seed,1])
    died=np.full(n,ticks+1,int)
    meals=np.zeros(n,int)
    trips=np.zeros(n,int)
    if log:
        steps=[]
    for t in range(0,ticks,8):
        alive=room.alive.copy()
        if not alive.any() and not log:
            break
        energy=room.energy.copy()
        values=base.values()
        if policy=="ahead":
            # Comparison upper bound under the same noisy choice rule; never used in training.
            p=(world.senses[t+2,:,6]+1.)/2.
            values=np.column_stack((1-p,p))
        elif policy!="E":
            p=forecast[t,:,0]
            trust=reliability(p)[:,None]
            if policy=="alone":
                values[:]=.5
            values=values*(1-trust)+trust*np.column_stack((1-p,p))
        prob=probability(values)
        alt=(random.random(n)<prob)&alive
        # Only now resolve the true state of the door at the time the hand reaches it.
        access=(world.senses[t+2,:,6]>0)==alt
        opened=room.step(alt,access)
        base.see(alt.astype(int),opened,room.alive)
        trips+=alive
        meals+=opened&room.alive
        stopped=alive & ~room.alive
        died[stopped]=t+energy[stopped].astype(int)
        if log:
            steps.append(dict(energy=energy,alt=alt,opened=opened,choice=prob,
                              end=room.energy.copy(),live=room.alive.copy()))
    results=dict(live=room.alive,meals=meals,trips=trips,seconds=np.minimum(died,ticks),
                 at256=died>256,at512=died>512)
    if log:
        return {k:np.stack([v[k] for v in steps]) for k in steps[0]}
    return results


def life(b,world,policy,p=None):
    rows=[travel(b,world,a,policy,p) for a in (0,1)]
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
