"""Continue a single 002-G life with an optional workshop at each kind-3 slot.

Use p.save(path) and checkpoint the visitor's state separately at the same
tick. Resume with restore_person(path, restored_visit) to keep finger history.
"""
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

ORIGINS = Path(__file__).resolve().parents[2] / "eden" / "origins"
sys.path.insert(0, str(ORIGINS))
from continue_chain import ChainGrove, DAY
from world import bind, f, gestures, habitat, np

with (ORIGINS / "results/people.csv").open(encoding="utf-8-sig", newline="") as stream:
    PEOPLE = [ORIGINS / "results/people" / row["file"] for row in csv.DictReader(stream)]


class Person(ChainGrove):
    # Eden saves vars(self). Keep the private play function outside that archive.
    __slots__ = ("_workshop_play",)

    def play(self, mask, draw):
        if hasattr(self, "_workshop_play"):
            return self._workshop_play(self, mask, draw)
        return super().play(mask, draw)


def restore_person(path, visit=None):
    """Attach visit(absolute_tick, site) -> bool without changing any memories."""
    person = Person.load(path)
    if len(person.ids) != 1:
        raise ValueError("Expected a single resident")
    if visit is not None:
        def touch(state, rows, patch, kind, t, weather):
            # Meadow also calls touch with empty arrays on a walk or pause.
            if len(kind) and kind[0] == 3:
                return np.array([visit(int(t + f.BASE), int(patch[0]))], dtype=bool)
            return habitat.touch(state, rows, patch, kind, t, weather)

        local = SimpleNamespace(touch=touch, weather_at=habitat.weather_at)
        person._workshop_play = bind(gestures(person.width), habitat=local)
    return person


def load_person(path, visit=None):
    """Start a branch, clearing only the replaced object’s four tactile histories."""
    person = restore_person(path, visit)
    if visit is not None:
        person.finger[:, :, 3, :] = 0
    return person
