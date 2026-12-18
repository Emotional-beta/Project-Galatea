"""Reproduce the illustrated lives, checking them against complete recorded cohorts."""
from pathlib import Path
import json
import numpy as np
from islands import Islands,RESULTS
from study import STRATEGIES,scenarios,schedule

PICKS = (37,44,119)
SEED = 412181
FILM = RESULTS / 'episodes.json'


def confirm(d,archive,case):
    for field in ("food","switch","eligible","alive","death","first_pick","first_alt","first_good",
                  "third","alert","slept","saving","attempts","good","end_energy","late_select"):
        np.testing.assert_array_equal(d[field],archive[f"{case}_{field}"])


def make_story(name, intro, clock, color, changed, left, right, start, marks):
    for side in (left,right):
        assert [f["step"] for f in side[1]] == list(range(len(side[1])))
    end = max(len(left[1]),len(right[1]))-1
    assert max([start] + [s for s,t in marks]) <= end
    return dict(name=name, intro=intro, color=int(color), switchStep=int(clock),
                changed=changed, start=start, marks=[dict(step=int(s),label=t) for s,t in marks],
                sides=[dict(name=title,frames=frames) for title,frames in (left,right)])


def classic_stories():
    b=Islands(SEED,watch=PICKS).grow()
    seen={}
    with np.load(RESULTS / f"classic-{SEED}.npz") as z:
        for i,(mode,label,param) in enumerate(scenarios("classic")):
            if (mode,label) not in (("reverse","original"),("reverse","two"),("reverse","cheaper"),
                                   ("reverse","sleep_try"),("once","one"),("once","two")):
                continue
            d,logs=b.branch(param,mode)
            confirm(d,z,i)
            for island,frames in logs.items():
                assert len(frames)-1==(d["death"][island] or 512)
                assert sum(f["swallow"] for f in frames[257:])==d["attempts"][island]
                # A passive observer is not a behavioral response in the original.
                if label=="original":
                    for f in frames:
                        f["testing"]=f["alert"]=False
                if mode=="once" and d["first_wrong"][island]:
                    miss=next((f["step"] for f in frames[257:] if f["swallow"] and
                               frames[f["step"]-1]["hand"]==d["food"][island]),None)
                    if miss:
                        frames[miss]["omission"]=True
                seen[island,mode,label]=frames
    def side(title,i,label,mode="reverse"):
        return title,seen[i,mode,label]
    assert all(b.original[i]==0 for i in PICKS)
    stories=[
        make_story("37 号岛 · 红果变了",
            "以前红果能恢复体力。第 257 秒起，只有紫果有用。她看不见这个变化，得靠身体的反应来判断。",
            256,0,True,side("沿用原来的习惯",37,"original"),side("两次落空后试别的",37,"two"),
            289,[(256,"换色前"),(277,"吃下红果"),(287,"两次落空"),(289,"不同的选择"),
                 (294,"紫果起效"),(330,"第 330 秒"),(512,"看结局")]),
        make_story("37 号岛 · 只有一颗例外",
            "这回只有第 277 秒吃下的那颗红果没起作用。之后红果照样有用。太早放弃它，会发生什么？",
            256,0,False,side("落空一次就多试",37,"one","once"),side("再等一次证据",37,"two","once"),
            277,[(256,"分开前"),(277,"例外的红果"),(283,"第一次落空"),(285,"再伸手"),(340,"第 340 秒"),(512,"看结局")]),
        make_story("119 号岛 · 省点力气",
            "上次她在第 310 秒耗尽体力。现在两边都会试紫果，右边在警觉后有 24 秒消耗降到平常的四分之一。",
            256,0,True,side("照常消耗体力",119,"two"),side("暂时少消耗体力",119,"cheaper"),
            274,[(256,"换色前"),(269,"开始警觉"),(274,"都吃到紫果"),(293,"省力结束"),(410,"第 410 秒"),(512,"看结局")]),
        make_story("44 号岛 · 先歇一歇",
            "两次落空后，左边继续找，右边睡 6 秒，每秒消耗四分之一点体力。这个例子里，休息帮她活了下来。",
            256,0,True,side("接着试",44,"two"),side("先睡 6 秒",44,"sleep_try"),
            275,[(256,"换色前"),(273,"开始警觉"),(275,"睡着了"),(280,"醒来"),(390,"第 390 秒"),(512,"看结局")]),
        make_story("37 号岛 · 同样睡六秒",
            "换一座岛，同样的安排带来了不同结果。她晚了一些才拿到紫果。下面的统计把所有人都算了进去。",
            256,0,True,side("接着试",37,"two"),side("先睡 6 秒",37,"sleep_try"),
            289,[(256,"换色前"),(287,"开始警觉"),(289,"睡着了"),(294,"醒来"),(311,"吃下紫果"),(355,"第 355 秒"),(512,"看结局")])
    ]
    assert stories[0]["sides"][1]["frames"][289]["picked"]
    assert stories[0]["sides"][1]["frames"][294]["gain"]
    assert stories[1]["sides"][0]["frames"][277]["omission"]
    return stories


def prediction_story():
    from evidence import engine,MONITOR
    seed=813301
    person=60
    at=schedule(seed,1024)
    class Annotated(Islands):
        def record(self,i,a):
            super().record(i,a)
            f = self.logs[i][-1]
            f["alert"] = f["testing"] = False
            if f["picked"] and self.env.t>256:
                f["estimate"]=np.round(self.agent.initial_value[i],6).tolist()
                f["forecast"]=np.round(self.agent.forecast_value[i],6).tolist()
                f["mostLinked"]=int(self.agent.ids[i])
    both=[]
    with np.load(RESULTS/f"evidence-{seed}.npz") as archive:
        for case,label in ((16,"blind6"),(21,"look6")):
            b=Annotated(seed,watch=[person],agent_type=engine(label)).grow()
            d,logs=b.branch(MONITOR,"reverse",at=at)
            confirm(d,archive,case)
            frames=logs[person][:int(at[person])+257]
            assert frames[-1]["step"]==(d["death"][person] or at[person]+256)
            both.append(frames)
    l,r=both
    for a,b in zip(l[:375],r[:375]):
        assert all(a[k]==b[k] for k in ("energy","action","x","y","hand","foodX","foodY"))
    assert d["first_paid"][person]==375 and int(at[person])==364
    assert l[375]["picked"] and r[375]["picked"] and l[375]["hand"]==0 and r[375]["hand"]==1
    assert r[375]["estimate"]==l[375]["estimate"] and r[375]["mostLinked"]==2
    np.testing.assert_allclose(r[375]["estimate"],[.6,.5],atol=.002)
    assert r[377]["swallow"] and r[380]["gain"] and l[-1]["step"]==400
    return make_story("60 号岛 · 试一口的价值",
        "第 365 秒起，只有紫果能补充体力。两边都没收到提示。看第 375 秒，同样的经历带来了两个选择。",
        364,0,True,("先打算好后面吃什么",l),("试过再决定后面吃什么",r),375,
        [(364,"换色前"),(374,"拿之前"),(375,"不同的选择"),(377,"尝一口"),(380,"体力回升"),(400,"第 400 秒"),(620,"看结局")])


def export(stories):
    FILM.write_text(json.dumps(stories,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    print(len(stories),"paired stories",FILM.stat().st_size,"bytes")


if __name__=="__main__":
    export([prediction_story()]+classic_stories())
