"""Post hoc conditional choice probabilities at three saved endpoints."""
from meadow import CFG, GROUPS, OUT, PATCH, RAW, REACH, Meadow, dl, key, np, write_csv


def probabilities(p):
    # One ordinary walking history and all sixteen garden histories per life.
    n = len(p.ids)
    y = p.y
    hist = np.concatenate((y.memory[:, 0, 4, None], p.finger.reshape(n, 16, 4)), axis=1)
    hidden = np.tanh(hist @ y.m[:, :4] + y.m[:, None, 4])
    score = np.einsum('nkj,nj->nk', hidden, y.v[:, :8]) + y.v[:, 8, None]
    val = dl.sigmoid(np.where(hist[:, :, 3] == 0, 0, score))
    mass = np.exp((val-.5)*5/.48)
    cells = REACH[:, 1] >= 0
    patch = PATCH[cells]
    assert len(patch) == 16 and (np.bincount(patch) == 4).all()
    kinds = p.layout[:, REACH[cells]]
    hands = mass[np.arange(n)[:, None, None], 1+4*patch[:, None]+kinds]
    total = 4*mass[:, :1] + hands.sum(axis=2)
    prob = .94*hands/total[:, :, None] + .06/6
    return prob / prob.sum(axis=2, keepdims=True)


def rows():
    for group, seeds in GROUPS.items():
        for endpoint in ('end100', 'end114', 'swap114'):
            peaks = []
            for seed in seeds:
                for arm in CFG['arms']:
                    p = Meadow.load(RAW/f'{endpoint}-{key(seed, arm)}')
                    prob = probabilities(p)
                    np.testing.assert_allclose(prob.sum(axis=2), 1, rtol=1e-14)
                    peaks.append(prob.max(axis=(1, 2)))
            peak = np.concatenate(peaks)
            deviation = peak-.5
            yield dict(group=group, endpoint=endpoint, paths=len(peak),
                       median_deviation=np.median(deviation),
                       p95_deviation=np.percentile(deviation, 95),
                       max_deviation=deviation.max(), max_probability=peak.max(),
                       paths_ge_055=int((peak >= .55).sum()))


if __name__ == '__main__':
    write_csv(OUT/'probe.csv', list(rows()))
