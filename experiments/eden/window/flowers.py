"""Continue 002-I flower predictions from completed Night tapes."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

# Pin the 002-I short module names before earlier experiments extend sys.path.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'nightfall'))
from continue_life import batch, choose
from life import DAY, Night, Tape, tiny_load, tiny_save, w
from study import jobs, rain_at
from journal import EVENT, NEW, SLEEP, PAGE, observe
from learner import K, LIMIT, P
from indexed import ENTRY
sys.path.insert(0, str(HERE))


def load(seed, arm):
    return batch(seed, arm)


def advance(body, minds, tape):
    """Return updated minds and predictions in row order, sliced by offsets.

    The body has already advanced. Only local 002-I observations contribute to
    its flower journal. Each prediction pair is (cap, latest) before learning.
    """
    np.testing.assert_array_equal(body.ids, minds['ids'])
    np.testing.assert_array_equal(body.ids, tape.ids)
    steps = tape.trace.shape[1]
    if tape.begin + steps != body.tick:
        raise ValueError('Expected a complete tape ending at the current tick')
    rain = rain_at(tape.begin, steps)
    updated = {k: np.empty_like(minds[k]) for k in ('weights', 'eyes', 'memo', 'latest', 'nights')}
    updated['ids'] = body.ids.copy()
    answers, outcomes = [], []
    for r in range(len(body.ids)):
        person = choose(body, minds, r)
        events, asleep, nights = observe(
            tape.begin, tape.obs[r], tape.note[r,:,3], tape.trace[r,:,5] == 13,
            rain, person.eyes, bool(tape.asleep[r]), person.nights)
        person._consume(events, answers)
        assert person.nights == nights and body.asleep[r] == asleep
        outcomes.append(events[events[:,EVENT] != SLEEP, NEW])
        for key in updated:
            if key != 'ids':
                updated[key][r] = getattr(person, key)
    learned = np.array([len(row) for row in outcomes])
    sleeps = updated['nights'] - minds['nights']
    record = dict(ids=body.ids.copy(), learned=learned, sleeps=sleeps, replays=K*sleeps,
                  offsets=np.r_[0, learned.cumsum()], pred=np.asarray(answers, 'u1').reshape(-1, 2),
                  new=np.concatenate(outcomes).astype('u1'))
    assert len(record['pred']) == len(record['new'])
    return updated, record


def save(body, minds, folder, filename):
    """Pair compact Night bytes and the current 002-I minds by file digest."""
    np.testing.assert_array_equal(body.ids, minds['ids'])
    folder = Path(folder)
    for sub in ('body', 'minds'):
        (folder/sub).mkdir(parents=True, exist_ok=True)
    path = folder/'body'/filename
    tiny_save(body, path)
    fields = dict(minds, body_sha256=sha256(path.read_bytes()).hexdigest())
    np.savez_compressed(folder/'minds'/filename, **fields)


def restore(folder, filename):
    folder = Path(folder)
    path = folder/'body'/filename
    with np.load(folder/'minds'/filename, allow_pickle=False) as archive:
        minds = dict(archive)
    if sha256(path.read_bytes()).hexdigest() != str(minds['body_sha256']):
        raise ValueError('The mind and body must come from the same run')
    body = tiny_load(path)
    np.testing.assert_array_equal(body.ids, minds['ids'])
    n = len(body.ids)
    assert isinstance(body, Night)
    assert minds['memo'].dtype == PAGE and minds['memo'].shape == (n, LIMIT)
    assert minds['latest'].dtype == ENTRY and minds['latest'].shape == (n, 84)
    assert minds['weights'].shape == (n, P) and minds['eyes'].shape == (n, 4, 5)
    assert minds['nights'].shape == (n,)
    return body, minds
