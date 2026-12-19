"""002-A: extend the original yard, preserving ids, physiology and daily draws."""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from types import FunctionType, SimpleNamespace

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "garden"
ORIGINAL = HERE.parent / "wishes" / "natural" / "results"
sys.path.insert(0, str(HERE.parent / "days"))
import daylife as dl
from daylife import DAY, Days
from touch import Touch

# Old ids are row-major. Append concentric square rings without renumbering.
@lru_cache(None)
def grid(width):
    if width < 5 or width % 2 != 1:
        raise ValueError("An odd width >= 5 is required")
    cells = [(i % 5 - 2, i // 5 - 2) for i in range(25)]
    for radius in range(3, width // 2 + 1):
        axis = range(-radius, radius + 1)
        cells.extend((x, y) for y in axis for x in axis if max(abs(x), abs(y)) == radius)
    index = {point: i for i, point in enumerate(cells)}
    delta = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    D = np.array([[index.get((x+dx, y+dy), i) for dx, dy in delta]
                  for i, (x, y) in enumerate(cells)])
    X, Y = np.array(cells).T
    ramp = np.arange(len(cells))
    ramp[[2, 7]] = 12
    return SimpleNamespace(X=X, Y=Y, D=D, RAMP=ramp, index=index)


class OuterTouch(Touch):
    def step(self, draw):
        context = (self.obj[:, 0] < 0).astype(int) + 2 * (self.obj[:, 1] < 0)
        self.hist[:, :5] = self.memory[self.r, context]
        log = self.local_step(draw)
        self.memory[self.r, context] = self.hist[:, :5]
        return log

    # Adaptation of purpose/yard.py: restrict water to ids 20..24 and use
    # wider log fields. Coordinates, adjacency and ramps are bound by map_ops.
    def local_step(self,draw,control=False,guide=None):
        r=self.r
        here=self.pos
        obj=self.obj
        held=(obj<0).any(1)
        distance=abs(X[np.maximum(0,obj)]-X[here,None])+abs(Y[np.maximum(0,obj)]-Y[here,None])
        # Touch the closest item within arm's reach. Random ties.
        dist=np.where(obj<0,-1,distance)
        j=(dist[:,1]+draw[:,2]<dist[:,0]+.5).astype(int)
        near=dist[r,j]
        move=D[here]
        push=D[obj[r,j]]
        legal=np.column_stack((move!=here[:,None],near<=1,
                               (near[:,None]==0)&(push!=here[:,None])))
        # Visible sensor context for a one-cell gesture: empty, red, blue, water, ramp.
        dst=np.column_stack((move,here,push))
        region=np.where(dst==self.bin[:,0,None],0,np.where(dst==self.bin[:,1,None],1,
                 np.where((dst>=20)&(dst<=24),2,np.where((dst==2)|(dst==7),3,4))))
        # Personal weights from I see the last four sensory events of each region.
        h=np.tanh(np.matmul(self.hist[:,:5],self.m[:,:4])+self.m[:,None,4])
        score=np.einsum('nki,ni->nk',h,self.v[:,:8])+self.v[:,8,None]
        score=np.where(self.hist[:,:5,-1]==0,0.,score)
        val=1/(1+np.exp(-score))
        weight=np.exp((val-.5)*5/.48)
        mass=legal*(1 if control else weight[r[:,None],region])
        # Optional assay calibration only: provide a direction while carrying.
        if guide is not None:
            goal=self.bin[r,guide]
            d0=abs(X[here]-X[goal])+abs(Y[here]-Y[goal])
            d1=abs(X[dst]-X[goal,None])+abs(Y[dst]-Y[goal,None])
            better=(d1<d0[:,None])|((d0[:,None]==0)&(np.arange(9)==4))
            mass*=np.where(held[:,None]&better,5.,1.)
        odds=mass.sum(1)/legal.sum(1)
        active=draw[:,0]<.05+.9*odds/(1+odds)
        prob=.94*mass/mass.sum(1,keepdims=True)+.06*legal/legal.sum(1,keepdims=True)
        a=(prob.cumsum(1)[:,:-1]<draw[:,1,None]).sum(1)
        area=region[r,a]
        end=dst[r,a]
        place=active&(a==4)&held
        take=active&(a==4)&~held
        shove=active&(a>=5)
        self.pos=np.where(active&(a<4),end,here)
        prev=obj[r,j].copy()
        dropped=place|shove
        obj[r,j]=np.where(take,-1,np.where(dropped,RAMP[end],prev))
        # Observe movement of a loose object or a change of hand. No payoff.
        event=active&(obj[r,j]!=prev)
        idx=r,area
        hidden=h[idx]
        fresh=self.hist[r,area,-1]==0
        prediction=1/(1+np.exp(-((hidden*self.u[:,:8]).sum(1)+self.u[:,8])))
        grad=.12*(event-prediction)*active*~fresh
        delta=grad[:,None]*(1-hidden**2)*self.u[:,:8]
        self.m[:,:4]+=self.hist[idx][:,:,None]*delta[:,None,:]
        self.m[:,4]+=delta
        self.u[:,:8]+=grad[:,None]*hidden
        self.u[:,8]+=grad
        neutral=.12*(.5-val[idx])*active
        self.v[:,:8]+=neutral[:,None]*hidden
        self.v[:,8]+=neutral
        old=self.hist[idx].copy()
        self.hist[r,area,:3]=np.where(active[:,None],old[:,1:],old[:,:3])
        self.hist[r,area,3]=np.where(active,2*event.astype(int)-1,old[:,3])
        self.at+=30
        # log position, stone, wood, red, blue, action, item, ramp, transition.
        return np.stack([self.pos,obj[:,0],obj[:,1],self.bin[:,0],self.bin[:,1],
                         np.where(active,np.where(take,9,a),10),j,
                         dropped&(end!=RAMP[end]),event],1).astype(np.int16)


def bind(function, **constants):
    """Share the original kernel with a private map. Other live yards are untouched."""
    return FunctionType(function.__code__, {**function.__globals__, **constants},
                        function.__name__, function.__defaults__, function.__closure__)


@lru_cache(None)
def map_ops(width):
    board = grid(width)
    coord = dict(X=board.X, Y=board.Y)
    touch = type("MapTouch", (OuterTouch,), {
        "local_step": bind(OuterTouch.local_step, **coord, D=board.D, RAMP=board.RAMP)
    })
    distance = bind(dl.dist, **coord)
    return SimpleNamespace(
        step=bind(Days.step, D=board.D, dist=distance),
        orient=bind(Days.orient, dist=distance, **coord),
        play=bind(Days.play, Touch=touch),
    )


class Garden(Days):
    width = 5

    @classmethod
    def load(cls, path):
        p = super().load(path)
        p.width = int(p.width)
        return p

    def select(self, rows):
        p = super().select(rows)
        p.__class__ = type(self)
        return p

    def expand(self, width):
        if width < self.width:
            raise ValueError("Cannot remove already occupied land")
        grid(width)
        self.width = width

    def move_trees(self, distance):
        if distance % 2 or not 0 < distance < self.width:
            raise ValueError("Expected an even distance between 2 and width-1")
        h = distance // 2
        index = grid(self.width).index
        self.tree[:] = [index[-h, -h], index[h, h]]

    def orient(self):
        return map_ops(self.width).orient(self)

    def step(self):
        return map_ops(self.width).step(self)

    def play(self, mask, draw):
        return map_ops(self.width).play(self, mask, draw)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(z):
    action = z[:, :, 5]
    return dict(
        food_min=np.isin(action, [11, 12, 14, 15]).sum(1)*10,
        meals=np.isin(action, [11, 12]).sum(1),
        sleep_min=(action == 13).sum(1)*10,
        play_min=(action <= 10).sum(1)*10,
        min_energy=z[:, :, 6].min(1),
        survival=z[:, -1, 15],
        at_home_18h=(z[:, 59, 0] == 12),
    )


def simulate(case):
    start = perf_counter()
    seed, arm = case
    key = f"{arm}-{seed}.npz"
    src = HERE / "results" / "fresh" if seed == 26219 else ORIGINAL
    p = Garden.load(src / f"end-{key}")
    assert (p.tick, p.stride, p.burn, p.width) == (44 * DAY, 8, .5, 5)
    before = p.y.energy.copy()
    daily, tracks, controls = [], [], {}
    for day in range(45, 52):
        alt = {}
        if day in (46, 47, 49, 50):
            p.save(OUT / f"before{day}-{key}")
            ref = p.select(np.arange(len(p.ids)))
            control = ref.run(DAY)
            controls[f"day{day}"] = control
            alt = metrics(control)
            if day in (46, 49):
                p.expand(13 if day == 46 else 21)
            else:
                p.move_trees(10 if day == 47 else 18)
        trace = p.run(DAY)
        tracks.append(trace)
        record = metrics(trace)
        daily.append(dict(seed=seed, arm=arm, day=day, n=len(p.ids), width=p.width,
                          survivors=int(p.alive.sum()), lowest=record["min_energy"].min(),
                          **{k: float(v.mean()) for k, v in record.items()}))
        if alt:
            daily[-1]["paired_food_min"] = record["food_min"] - alt["food_min"]
    elapsed = perf_counter() - start
    p.save(OUT / f"end-{key}")
    full = np.concatenate(tracks, axis=1)
    current = full[:, :, 6]
    previous = np.column_stack((before, current[:, :-1]))
    gain = full[:, :, 12]
    relief = np.where(gain > 0, np.maximum(64-previous, 0) - np.maximum(64-current, 0), 0)
    np.savez_compressed(OUT / f"events-{key}", ids=p.ids, relief=relief.astype("f"), gain=gain,
                        play=full[:, :, 5] <= 10, energy=current, asleep=full[:, :, 5] == 13)
    np.savez_compressed(OUT / f"life-{key}", ids=p.ids, trace=full,
                        columns=np.array(dl.NAMES), **controls)
    total = perf_counter() - start
    print(f"{key} {len(p.ids)} rows, {total:.2f} s", flush=True)
    return daily, dict(seed=seed, arm=arm, n=len(p.ids), simulation_s=elapsed, total_s=total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [26219] if args.fresh else [12908, 15311, 12307, 12301]
    cases = [(s, a) for s in seeds for a in dl.ARMS]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(simulate, cases))
    prefix = "fresh-" if args.fresh else ""
    daily = [r for rows, _ in records for r in rows]
    pair = {(r["seed"], r["arm"], r["day"]): r.pop("paired_food_min")
            for r in daily if "paired_food_min" in r}
    write_csv(OUT / f"{prefix}daily.csv", daily)
    summary = []
    for day in (46, 47, 49, 50):
        for seed in seeds:
            if seed == 12301:
                continue
            d = np.mean([pair[seed, a, day] for a in dl.ARMS], axis=0)
            rng = np.random.default_rng([26220, day, seed])
            boot = d[rng.integers(len(d), size=(5000, len(d)))].mean(1)
            lower, upper = np.percentile(boot, [2.5, 97.5])
            summary.append(dict(seed=seed, day=day, n=len(d), paired_min=d.mean(),
                                lower=lower, upper=upper))
    write_csv(OUT / f"{prefix}pairs.csv", summary)
    write_csv(OUT / f"{prefix}runtime.csv", [row for _, row in records])
    print(f"Wall time {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
