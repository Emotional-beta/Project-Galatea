"""64 张脸形模板连续混合，运行脚本复算 mix_check.json。"""
import json
from pathlib import Path
from random import Random
from statistics import fmean

from residents import KEYS, body, inherit, source

FACE = KEYS[KEYS.index("脸宽"):KEYS.index("颌角圆度") + 1]
SEEDS = tuple(range(8))
N = 64
ROUNDS = 12
METHODS = ("可见中点", "双份分区", "双份分区每轮换入4张")


def visible(template):
    sliders = body(template)
    return tuple(sliders[k] for k in FACE)


def distances(rows):
    """每对仅算一次，距离同时更新两端的最近邻。"""
    n = len(rows)
    nearest = [float("inf")] * n
    total = 0.0
    for i, a in enumerate(rows):
        for j in range(i):
            d = sum(abs(x - y) for x, y in zip(a, rows[j])) / len(a)
            total += d
            nearest[i] = min(nearest[i], d)
            nearest[j] = min(nearest[j], d)
    return total / (n * (n - 1) // 2), fmean(nearest)


def trial(seed, ring=False):
    initial = source("adam"), source("eve")
    b = [inherit(f"mix-{seed}-1-{i}", *initial) for i in range(N)]
    c = b.copy()
    a = list(map(visible, b))
    history = []
    for step in range(1, ROUNDS + 1):
        if step > 1:
            key = f"mix-{seed}-{step}"
            order = list(range(N))
            Random(key).shuffle(order)
            # 两种方式都让每个输入参与两次，环形方式每对仅生成一个输出。
            if ring:
                pairs = list(zip(order, order[1:] + order[:1]))
            else:
                pairs = [pair for pair in zip(order[::2], order[1::2]) for _ in range(2)]
            assert sorted(i for pair in pairs for i in pair) == sorted(order * 2)
            assert all(i != j for i, j in pairs)
            a = [tuple((x + y) / 2 for x, y in zip(a[i], a[j])) for i, j in pairs]

            def blend(batch):
                return [inherit(f"{key}-{p}", batch[i], batch[j])
                        for p, (i, j) in enumerate(pairs)]

            b, c = blend(b), blend(c)
            for i in Random(key + "-replace").sample(range(N), 4):
                c[i] = source(f"{key}-new-{i}")
        rows = a, list(map(visible, b)), list(map(visible, c))
        if step == 1:
            assert rows[0] == rows[1] == rows[2]
        history.append([distances(batch) for batch in rows])
    reference = distances([visible(source(f"ref-{seed}-{i}")) for i in range(N)])
    return history, reference


def summary(results):
    return {name: {"均值": fmean(values), "最小": min(values), "最大": max(values)}
            for name, values in zip(("无序对平均绝对差", "最近邻距离均值"), zip(*results))}


def report():
    assert len(FACE) == 14
    # 三点距离为 1/2、1、1/2，三个最近邻距离都是 1/2。
    assert distances([(0, 0), (1, 0), (1, 1)]) == (2 / 3, .5)
    histories, refs = zip(*(trial(seed) for seed in SEEDS))
    assert trial(SEEDS[0]) == (histories[0], refs[0])
    rings = [trial(seed, ring=True)[0] for seed in SEEDS]
    assert all(h[0] == r[0] for h, r in zip(histories, rings))
    assert all(r[1][0][1] > 0 for r in rings)

    def table(batches):
        return [{"轮": step + 1, **{name: summary(h[step][m] for h in batches)
                                  for m, name in enumerate(METHODS)}} for step in range(ROUNDS)]

    return {"脸形列": FACE, "固定种子": SEEDS, "模板数": N, "独立来源参考": summary(refs),
            "轮次": table(histories), "环形轮次": table(rings)}


if __name__ == "__main__":
    data = report()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name in ("轮次", "环形轮次"):
        print(name)
        for row in data[name]:
            if row["轮"] in (1, 2, 6, 12):
                print(row["轮"], [[round(v["均值"], 7) for v in row[m].values()] for m in METHODS])
        print(data[name][-1])
