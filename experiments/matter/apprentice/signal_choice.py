"""Identify button and sensory channel pairs that distinguish materials."""
from invariance import GroupModel, bits, groups
import numpy as np


def compare(book, pair, labels):
    # A context is either orientation of the stock with the initial sensory signature.
    observations = [[] for _ in range(4)]
    for ep, label in zip(book, labels, strict=True):
        for edge in ep:
            if edge.before[3:] == ep[0].before[3:]:
                observations[edge.move.button].append((label, edge.before.turned, edge.after[2:]))
    options = groups(2)
    assert options[-1] == (0,1,2,3)
    relative = np.zeros((4, 4, len(options)-1))
    for button, trials in enumerate(observations):
        if not trials:
            continue
        cues, orientation, post = zip(*trials)
        for field, levels in enumerate((2,2,2,4)):
            model = GroupModel(cues, [v[field] for v in post], levels, orientation)
            relative[button,field] = model.log_evidence[:-1] - model.log_evidence[-1]
    # The prior mass of the null equals that of all selective alternatives together.
    alternatives = relative - np.log(relative.size)
    peak = max(0., alternatives.max())
    weights = np.exp(alternatives - peak)
    null = np.exp(-peak)
    total = null + weights.sum()
    weights /= total
    null /= total
    distribution = np.r_[weights.sum(axis=(0,1)), null]
    best = int(np.argmax(distribution))
    interest = weights.sum(axis=2)
    button, field = np.unravel_index(interest.argmax(), interest.shape)
    relevance = {}
    for old in sorted(set(labels)):
        delta = bits(old)^bits(pair)
        p = sum(w for g,w in zip(options, distribution) if delta in g)
        relevance[old] = float(.08 + .92*p)
    info = dict(button=int(button), field=int(field), evidence=float(interest[button,field]),
                n=len(observations[button]), best=options[best], mass=float(distribution[best]),
                null=float(null), distribution=distribution.tolist(), attention=interest.tolist())
    return relevance, info
