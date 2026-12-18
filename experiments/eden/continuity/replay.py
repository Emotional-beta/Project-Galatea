"""Audit J replay, archive legacy continuations, and write the 609 event extract."""
import csv
from life import ARMS, Life, np
from study import SAMPLE, OUT

ACTIONS = "左 右 上 下 放 左推 右推 上推 下推 拿 休息 用餐".split()


def clock(t):
    return f"{t // 120:02}:{t % 120 // 2:02}:{t % 2 * 30:02}"


def export():
    rows, events = [], []
    for seed, ids in [(12301, [609]), (12908, SAMPLE)]:
        for arm in ARMS:
            old = Life(seed, arm, ids, mode="legacy")
            trace = old.run(43200)
            old.save(OUT / f"legacy-{arm}-{seed}.npz")
            with np.load(OUT / f"log-K0-{arm}-{seed}.npz") as z:
                np.testing.assert_array_equal(ids, z["ids"])
                solo = z["trace"]
            with np.load(OUT / f"log-K1-{arm}-{seed}.npz") as z:
                touch = z["trace"]
            for label, other in (("legacy", trace), ("K1", touch)):
                diff = solo[:, :, 5] != other[:, :, 5]
                for i, island in enumerate(ids):
                    j = diff[i].argmax()
                    rows.append(dict(seed=seed, arm=arm, island=island, versus=label,
                                     end_time=clock(1441+j) if diff[i].any() else "",
                                     solo=solo[i,j,5] if diff[i].any() else "",
                                     other=other[i,j,5] if diff[i].any() else ""))
            if seed == 12301 and arm == "stable":
                early = Life(seed, arm, ids, mode="legacy", start=0).run(43200)[0]
                take = np.flatnonzero((early[:, 5] == 9) & (early[:, 6] == 1))[0]
                hit = np.flatnonzero((early[:, 8] == 1) & (early[:, 6] == 1) &
                                     (early[:, 2, None] == early[:, 3:5]).any(1))[0]
                for label, frames, offset, ticks in (
                    ("J", early, 0, sorted({take, hit, 479, 480, 499, 500, 1439, *range(hit-4,hit)})),
                    ("K0", solo[0], 1440, [0, 19, 20, 21, 22, 23, 1439]),
                    ("K1", touch[0], 1440, [0, 19, 20, 21, 22, 23, 1439])):
                    for t in ticks:
                        pos, stone, wood, red, blue, act, item, ramp, event = frames[t]
                        events.append(dict(model=label, end_time=clock(offset+t+1), pos=pos,
                                           stone=stone, wood=wood, red=red, blue=blue,
                                           action=ACTIONS[act]+("石头" if item == 0 else "木块")
                                           if 4 <= act <= 9 else ACTIONS[act]))
    for name, data in [("first", rows), ("609", events)]:
        with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    export()
