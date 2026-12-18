"""Build the self-contained Chinese report. Replay the chosen lives and compare to raw data."""
import argparse
import csv
import json
from functools import partial
from pathlib import Path

import numpy as np

from experiment import RESULTS, SEEDS, cases, run
from memory_net import EventNet, MemoryNet

HERE = Path(__file__).resolve().parent
ISLAND = 7
LIVES = RESULTS / "island-7.json"
PAIR = RESULTS / "island-119.json"
REPORT = RESULTS / "伊甸园-001B.html"
METRICS = ("arrived", "picked", "ate", "again", "alive")
# Each row references the same two cohorts. Stories all use the same island.
GROUPS = [
    ("main", 2, "自己摸索 · B", "出生只会做动作，九种动作都能试。",
     "她第 1 秒就走到了果子旁，第 3 秒也拿到了。看看后来发生了什么，她一直没把果子吃下去。"),
    ("reach", 2, "伸手时会走近", "想拿却够不着时，身体先走近一步。她还得再伸手。",
     "跟上一种生活相比，她的身体多了一个本领。远处伸手会先迈近一步。她吃对了两次，能多活多久？"),
    ("memory-net", 4, "记下这一次", "只尝试做得到的动作。等 3 秒，再记下这一步的效果。",
     "她可以朝果子走，也可以走开。每次只记一次动作的后果。她第 60 秒拿到果子，后来一直没吃下去。"),
    ("memory-net", 5, "回想最近几步", "也知道要等 3 秒，还会把之前六步倒回来再想一遍。",
     "第 36 秒，她第一次吃对了。再过 3 秒，身体才有反应。她会回想刚才做了什么。这一生她吃对了 48 次。"),
    ("memory-net-events", 2, "自己找原因", "没告诉她要等多久。她会回想最近 7 次选择，找出哪一步后常常恢复体力。",
     "她不知道果子要多久才能消化。第 50 秒，她第一次吃对。到最后，吃下的 49 颗果子里有 47 颗帮她补充了能量。"),
    ("ac", 2, "出生前练过 · A", "在别的岛上练过找果子，出生后沿用学到的本领。",
     "出生前已经练过。第 1 秒走近，第 2 秒伸手，第 3 秒吃下。她吃得很快，选对颜色的次数却只有一半。"),
    ("ac", 6, "练过又能改 · C", "和 A 从同一处起跑，还能边生活边调整做法。",
     "她跟 A 从同一套本领起步。每次身体感受有变化，都有机会调整今后的选择。"),
    ("direction", 0, "走路不听使唤", "沿用 A 的本领，每次迈步时随机换一个方向。",
     "她还是会决定什么时候走，脚却不一定朝她想去的地方迈。注意看她要绕几次，才又走回果子旁。"),
]


def row(suite, index, seed):
    with (RESULTS / f"{suite}-{seed}.csv").open(encoding="utf-8") as f:
        r = list(csv.DictReader(f))[index]
    assert int(r["case"]) == index and int(r["seed"]) == seed
    return r


def gather():
    stories = {}
    for suite, case, name, detail, intro in GROUPS:
        if suite == "memory-net":
            args = ("both", "moving", dict(factory=partial(MemoryNet, replay=6 if case == 5 else 0)))
        elif suite == "memory-net-events":
            args = ("both", "moving", dict(factory=partial(EventNet, rule="history")))
        else:
            args = cases(suite)[case]
        who, where, options = args
        data, logs = run(who, where, seed=SEEDS[0], watch=[ISLAND], **options)
        with np.load(RESULTS / f"{suite}-{SEEDS[0]}.npz") as archive:
            for key in ("food", "death", "first", "arrival", "pick", "portions", "eaten", "alive"):
                np.testing.assert_array_equal(data[key], archive[f"{case}_{key}"])
        frames = logs[ISLAND]
        assert frames[-1]["step"] == (data["death"][ISLAND] or 512)
        assert sum(f["swallow"] for f in frames) == data["eaten"][ISLAND]
        print(suite, case, name, "end", frames[-1]["step"], "good", data["portions"][ISLAND])
        stories[f"{suite}:{case}"] = dict(food=int(data["food"][ISLAND]), frames=frames)
    LIVES.write_text(json.dumps(stories, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    pair = []
    for changed in (False, True):
        d, logs = run("both", seed=412181, watch=[119], factory=partial(EventNet, rule="history"),
                      reverse_at=256 if changed else None)
        with np.load(RESULTS / "transfer-412181.npz") as archive:
            for key in ("death", "food", "post_eaten", "post_good", "first", "alive"):
                np.testing.assert_array_equal(d[key], archive[f"{10+changed}_{key}"])
        if changed:
            assert logs[119][:257] == pair[0]["frames"][:257]
            assert d["death"][119] == 310 and d["post_eaten"][119] == 7 and d["post_good"][119] == 0
        pair.append(dict(name="119 号岛 · "+("换成紫果" if changed else "仍吃红果"),
                         intro=("前 256 秒，两段生活一模一样。此后只有紫果能补充能量。她接连吃了 7 颗红果，第 310 秒耗尽能量。"
                                if changed else "她自己摸索出红果有营养。这里红果一直能补充能量，她活到了第 512 秒。换到另一段生活，看看第 256 秒后会怎样。"),
                         food=int(d["food"][119]), reverse=changed, start=256, frames=logs[119]))
    PAIR.write_text(json.dumps(pair, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def build():
    raw = json.loads(LIVES.read_text(encoding="utf-8"))
    rows, stories = [], []
    for suite, case, name, detail, intro in GROUPS:
        cohorts = [row(suite, case, seed) for seed in SEEDS]
        assert all(int(r["n"]) == 1024 for r in cohorts)
        counts = {k: sum(int(r[k]) for r in cohorts) for k in METRICS}
        rows.append(dict(name=name, detail=detail, **counts))
        stories.append(dict(name=name, intro=intro, **raw[f"{suite}:{case}"]))
    # Open on the example where one can see the first bite, digestion, and later return.
    stories.insert(0, stories.pop(4))
    stories.extend(json.loads(PAIR.read_text(encoding="utf-8")))
    notes = [
        "选单前八段来自 7 号岛，最后两段来自另一批的 119 号岛。两座岛都是特意挑来展示差别的。每个人只活一次。图表合并两批实验，每批每组 1,024 人。",
        "每个人出生时有 60 点能量。前 60 秒每秒消耗半点，之后每秒消耗 1 点。她在 80 点左右最舒服。如果一直没吃对，第 90 秒能量就会耗尽。这里每秒代表一次选择。",
        "每座岛只有一种颜色能补充能量。她看得到果子在哪边，能感觉到手里有什么、身体舒不舒服。网页上告诉你哪种有营养，她自己要靠尝试发现。这里的“经常挑对”指最后 128 秒吃对了至少 8 颗，而且吃进去的果子里至少四分之三有营养。",
        "三组会记经验的小网络都从零开始。她会优先尝试没做过的事，能分清朝向和背离，够不到时不会空抓，空手时不会吞咽，随时能走开。前两组知道要等 3 秒，第三组自己找原因。",
        "把 A 每次迈步的方向打乱，2,048 人里没人活到最后。另两批岛上，把每颗果子的补给降到 6 点，第一套 A 在紫果有营养的 1,014 座岛上都活到了最后，在红果有营养的 1,034 座岛上却全都饿死了。换一次训练，偏好的颜色也跟着变了。",
    ]
    data = json.dumps(dict(stories=stories, rows=rows, notes=notes, n=2048),
                      ensure_ascii=False, separators=(",", ":")).replace("</", r"<\/")
    license_text = (HERE/"vendor/THREE-LICENSE.txt").read_text(encoding="utf-8")
    three = (HERE/"vendor/three.min.js").read_text(encoding="utf-8")
    scene = (HERE/"scene.js").read_text(encoding="utf-8")
    assert "</script" not in (three+scene).lower()
    template = (HERE/"viewer.txt").read_text(encoding="utf-8")
    html = (template.replace("__THREE__", "/*\n"+license_text+"\n*/\n"+three+"\n")
            .replace("__SCENE__", scene).replace("__DATA__", data))
    REPORT.write_text(html, encoding="utf-8")
    print(REPORT, REPORT.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true", help="Replay all seven lives from scratch")
    if p.parse_args().refresh or not LIVES.exists() or not PAIR.exists():
        gather()
    build()
