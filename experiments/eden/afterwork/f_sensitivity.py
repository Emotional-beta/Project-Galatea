"""003-F route sensitivity. Read only sealed assay records, run initial or all.

train_uncertain is the share of pre-habit work choices strictly inside (0,1).
work/stay compare new poses, work_old/stay_old the original poses. mirror
reverses the test desk after practice. All effects are probability half-differences.
"""
import argparse

from f_life import np, CFG, OUT, token, batches
from cluster import output
from e_assay import effect, M
from routes import motor, choose, wins, value

CASES = ('original','discount','body','constant','scene','rotate','jitter4')
N = CFG['study_visits']


def body_values(energy, expected, belief, food):
    """Negative discounted reserve discomfort over six waking slots.

    Two queued subjective gains mature at slots 0 and 1. The first new
    expected bite arrives two slots after reaching the food at k=1,2,3.
    """
    portion = np.take_along_axis(belief, food.astype(int)[..., None], axis=-1)
    reserve = energy[..., None]
    costs = np.zeros((*energy.shape, 3))
    for t in range(6):
        incoming = expected[..., t, None] if t < 2 else portion*(np.arange(3)+3 == t)
        reserve = np.clip(reserve+incoming-.5, 0, 96)
        costs += .989**t * ((np.maximum(0, 34-reserve)/18)**2 +
                           (np.maximum(0, reserve-84)/18)**2)
    return -costs


def work_prior(q, values, case):
    if case == 'constant':
        return np.full(q.shape, .5)
    early, direct, late = np.moveaxis(values, -1, 0)
    if case == 'body':
        # Equal utilities must give an exact tie irrespective of forecast.
        via = late+q*(early-late)
    else:
        via = q*early+(1-q)*late
    if case == 'jitter4':
        return wins(via/4, direct/4)
    return wins(via, direct)


def practice(base, left, mark, u):
    n = len(base)
    r = np.arange(n)
    counts = np.zeros((n,16,2), 'i2')
    prob = np.empty_like(base)
    desk = np.empty(base.shape, bool)
    for t in range(base.shape[1]):
        key = mark[:,t]
        prob[:,t] = motor(base[:,t], left[:,t], counts[r,key])
        desk[:,t] = choose(prob[:,t], left[:,t], u[:,t])
        counts[r,key,(desk[:,t] != left[:,t]).astype(int)] += 1
    return prob, desk, counts


def directions(left, marks, textures, rotate):
    side = np.broadcast_to(left[:, None], marks.shape)
    if rotate:
        side = side ^ ((np.arange(N)//2 % 2) == 1)
        distinct = textures[:,0] != textures[:,1]
        for key in textures.T:
            matches = marks == key[:,None]
            for orientation in (side, ~side):
                assert ((matches & orientation).sum(1)[distinct] == N//4).all()
    return side


def evaluate(z):
    left, draws, textures = z['desk_left'], z['u'], z['textures']
    meal = z['body_value']
    default = np.stack([value(meal, k) for k in (1,2,3)], -1)
    discount = np.stack([meal*.93**k for k in (1,2,3)], -1)
    body = body_values(z['body_energy'], z['body_expected'], z['body_belief'], z['body_food'])
    tied = body[...,0] == body[...,2]
    metrics = dict(body_train_equal=tied[:,:N].mean(1), body_test_equal=tied[:,24])
    blind = z['models'].tolist().index('blind')
    r = np.arange(len(left))[:,None]
    for case in CASES:
        values = {'body': body, 'discount': discount}.get(case, default)
        memory = []
        for h in (0, 1):
            prefix = f'train{h}_'
            mark = z[prefix+'mark'][:,:N]
            side = directions(left, mark, textures, case == 'rotate')
            if case == 'constant':
                base = np.full(mark.shape, .5)
            else:
                q = z[prefix+('hidden' if case == 'scene' else 'forecast')]
                base = work_prior(q, values[:,:N], case)
            prob, desk, counts = practice(base, side, mark, draws[:,:N])
            if case == 'original':
                for key, actual in (('base',base), ('probs',prob), ('desk',desk), ('memory',counts)):
                    np.testing.assert_array_equal(actual, z[prefix+key])
            elif case == 'scene':
                np.testing.assert_array_equal(desk, z[prefix+'blind_desk'])
            if h == 0:
                first = (base, prob, desk)
            else:
                for a, b in zip(first, (base, prob, desk)):
                    np.testing.assert_array_equal(a, b)
            memory.append(counts[r, textures])
        history = np.stack(memory, axis=1)
        orientation, u = left[:,None,None], draws[:, -1, None, None]
        out = dict(train_uncertain=((base > 0) & (base < 1)).mean(1),
                   train_desk=desk.mean(1), train_left=(desk == side).mean(1),
                   train_initial_side=((desk == side) == orientation[:,:,0]).mean(1))
        for pose, suffix in (('prob',''), ('old','_old')):
            q = (np.full(history.shape[:-1], .5) if case == 'constant' else
                 z[pose][...,blind if case == 'scene' else M].astype(float))
            route = work_prior(q, values[:,24,None,None,:], case)
            work = motor(route, orientation, history)
            stay = motor(np.full(q.shape,.5), orientation, history)
            mirror = motor(np.full(q.shape,.5), ~orientation, history)
            selected = choose(stay, orientation, u)
            np.testing.assert_allclose(mirror, 1-stay, rtol=0, atol=2e-15)
            np.testing.assert_array_equal(choose(mirror, ~orientation, u), ~selected)
            if case == 'original':
                for k, answer in (('work' if not suffix else 'old_work', work),
                                  ('stay' if not suffix else 'old_site', stay)):
                    np.testing.assert_allclose(answer, z[k+'_p'], rtol=0, atol=2e-15)
                    np.testing.assert_array_equal(choose(answer, orientation, u), z[k+'_picked'])
            out['work'+suffix] = effect(work)
            out['stay'+suffix] = effect(stay)
            out['mirror'+suffix] = effect(mirror)
            if not suffix:
                out.update(work_prior=effect(route), work_mean=work.mean((1,2)),
                           stay_mean=stay.mean((1,2)), stay_abs=np.abs(effect(stay)),
                           stay_flip=(selected[:,0] != selected[:,1]).any(1),
                           stay_reverse=effect(stay) < -1e-12,
                           stay_tie=np.abs(effect(stay)) <= 1e-12)
        metrics.update({case+'_'+key: v for key, v in out.items()})
    return metrics


def process(seed, arm):
    # Load only subjective states and saved choices. Physical settlements and
    # the realized food return are separate, unused columns in the archive.
    with np.load(OUT/'assay'/token(seed,arm), allow_pickle=False) as data:
        z = {k:data[k] for k in data.files if k.startswith('train') or
             k in ('ids','group','textures','desk_left','u','models','prob','old',
                   'body_value','body_expected','body_belief','body_food','body_energy',
                   'work_p','work_picked','old_work_p','old_work_picked',
                   'stay_p','stay_picked','old_site_p','old_site_picked')}
    return z['ids'], z['group'], evaluate(z)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['initial','all'])
    stage = parser.parse_args().stage
    output({job: process(*job) for job in batches(stage)}, stage, OUT, 'f-sensitivity', CFG)
