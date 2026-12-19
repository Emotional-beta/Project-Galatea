"""Run four synchronized copies of each Days trajectory."""
from pathlib import Path
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for env in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[env] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
EDEN = ROOT.parents[1]
sys.path.insert(0, str(EDEN / 'days'))
from daylife import Days, DAY, sigmoid

GROUPS = ('B_self', 'B_tape', 'C_self', 'C_tape')
SEEDS = (12908, 15311, 12307)


class SoundDays(Days):
    def play(self, mask, draw):
        day = self.tick // DAY - 45
        eligible = mask & ~self.asleep & (self.pending < 0).all(1)
        index = self.offers[day+1]
        available = eligible.reshape(4, -1).all(0)
        if day < 0:
            available &= index < 16
        else:
            available &= (index < 4) & (self.tick - self.last >= 6)
        i = np.flatnonzero(available)
        skip = np.zeros_like(mask)
        if len(i):
            k = index[i]
            if day < 0:
                code = self.practice[i, k]
                press = np.array([code // 2, code % 2] * 2, bool)
            else:
                u = self.coin[day, k, i].T
                press = np.tile(u, (2, 1)) < sigmoid(3*self.value[:, i] - 1.5)
                self.minutes[day, :, i] += press.T * 10
                if day == 0:
                    self.first_choice[:, i[k == 0]] = press[:, k == 0]
            heard = np.repeat(press[::2] ^ self.flip[i], 2, axis=0)
            self.audio[:, i] += heard
            self.last[i] = self.tick
            index[i] += 1
            skip.reshape(4, -1)[:, i] = press | (day < 0)
            self.update = i, press, heard, np.abs(self.y.energy.reshape(4, -1)[:, i]-64)
        result = np.full(mask.sum(), 17)
        if (mask & ~skip).any():
            result[~skip[mask]] = super().play(mask & ~skip, draw)
        return result

    def step(self):
        self.update = None
        note = super().step()
        if self.update is not None:
            i, press, heard, before = self.update
            assert not note[:, 12].reshape(4, -1)[:, i].any()
            rates = (1+self.hits[:, :, i]) / (2+self.trials[:, :, i])
            control = (rates[1]-rates[0])**2
            feedback = before - np.abs(self.y.energy.reshape(4, -1)[:, i]-64)
            feedback[:2] += control[:2]
            self.value[:, i] += .3*press*(feedback-self.value[:, i])
            for action in range(2):
                self.trials[action][:, i] += press == action
                self.hits[action][:, i] += (press == action) & heard
        return note


def simulate(seed, arm):
    p = SoundDays.load(EDEN/'wishes'/'natural'/'results'/f'end-{arm}-{seed}.npz')
    assert (p.tick, p.arm, p.seed) == (44*DAY, arm, seed)
    ids = p.ids.copy()
    n = len(ids)
    for obj in (p, p.y):
        for name, arr in vars(obj).items():
            if isinstance(arr, np.ndarray):
                setattr(obj, name, np.concatenate([arr]*4))
    p.y.r = np.arange(4*n)
    rng = np.random.default_rng([51541, seed])
    order = ids.argsort().argsort()
    p.practice = rng.random((n, 4, 4)).argsort(2).reshape(n, 16)[order]
    p.flip = rng.integers(2, size=n).astype(bool)[order]
    p.coin = rng.random((7, 4, n, 2))[:, :, order]
    p.offers = np.zeros((8, n), int)
    p.last = np.zeros(n, int)
    p.minutes = np.zeros((7, 4, n), int)
    p.first_choice = np.zeros((4, n), int)
    p.trials = np.zeros((2, 4, n), int)
    p.hits = np.zeros_like(p.trials)
    p.audio = np.zeros((4, n), int)
    p.value = np.zeros((4, n))
    p.run(DAY)
    assert (p.trials == 8).all() and (p.hits[:, 1::2] == 4).all()
    assert (p.audio == 8).all()
    p.run(7*DAY)
    np.testing.assert_array_equal(p.audio[::2], p.audio[1::2])
    assert (p.trials[1] == 8+p.minutes.sum(0)//10).all()
    print(seed, arm, p.minutes.sum(0).mean(1), flush=True)
    return ids[ids.argsort()], np.concatenate([
        p.minutes, p.first_choice[None], p.alive.reshape(1, 4, n),
        np.broadcast_to(p.offers[1:].sum(0), (1, 4, n))
    ])[:, :, ids.argsort()]


def batch(seed):
    arms = ('stable', 'replay', 'change')
    results = [simulate(seed, arm) for arm in arms]
    ids = results[0][0]
    assert len(np.unique(ids)) == len(ids) == 256
    for keys, _ in results:
        np.testing.assert_array_equal(ids, keys)
    data = np.stack([x for _, x in results])
    with (OUT/f'paths-{seed}.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['arm', 'id', 'group', *range(46, 53), 'first', 'alive', 'offers'])
        for arm, log in zip(arms, data):
            for group, block in zip(GROUPS, log.transpose(1, 2, 0)):
                out.writerows([arm, who, group, *r] for who, r in zip(ids, block))
    avg = data.mean(0)
    week = avg[:7].sum(0)
    delta = np.array([1, -1, -1, 1]) @ week
    sample = np.random.default_rng(1410).choice(delta, size=(5000, len(ids)))
    ci = np.percentile(sample.mean(1), [2.5, 97.5])
    return [seed, *week.mean(1), delta.mean(), *ci, *avg[7].mean(1),
            *avg[6].mean(1), data[:, 8].sum(), avg[9].mean()]


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool, (OUT/'summary.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['seed', *GROUPS, 'delta', 'low', 'high',
                      *['first_'+g for g in GROUPS], *['last_'+g for g in GROUPS],
                      'alive', 'offers'])
        out.writerows(pool.map(batch, SEEDS))
