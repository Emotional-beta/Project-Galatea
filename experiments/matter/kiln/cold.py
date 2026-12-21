"""Whole-edge readings of a cold sample at offsets from one fixed origin."""
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property

from dormant import advance, can_sleep
from samples import stiffness
from sheet import network_conductance


@dataclass(frozen=True)
class ColdReading:
    tick: int
    links: int
    g: float
    k: float


def _duration(n):
    if int(n) != n or n < 0:
        raise ValueError("invalid duration")
    return int(n)


class ColdSample:
    """At zero heat and positive barrier, bonds cannot form or break.

    Only monomers and isolated dimers can move. They cannot span three
    rows or brace a corner, so whole top-to-bottom G and K stay fixed.
    Use snapshot for closer electrodes, local probes or positions.
    """
    def __init__(self, w):
        w.check()
        if w.height < 3 or w.h.any() or w.rules.barrier <= 0:
            raise ValueError("expected at least three rows, zero heat and a positive barrier")
        self._origin = deepcopy(w)

    @property
    def can_skip(self):
        """Whether even a full snapshot can skip all local proposals."""
        return can_sleep(self._origin)

    @cached_property
    def _metrics(self):
        w = self._origin
        return int(w.b.sum()), network_conductance(*w.adjacency()), stiffness(w)

    def read(self, n=0):
        return ColdReading(self._origin.tick + _duration(n), *self._metrics)

    def snapshot(self, n=0):
        n = _duration(n)
        return advance(deepcopy(self._origin), n)
