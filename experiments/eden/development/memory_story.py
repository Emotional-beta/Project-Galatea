"""A matched body with two different sets of learned expectations."""
from free.transfer.live_transfer import Participant,Counter,PRESETS,MONITOR,Islands,PLANS,develop,equip,observe
from functools import partial
from copy import deepcopy
from pathlib import Path
import numpy as np


def memory_story():
    seed,i=12501,66
    b=Islands(seed,watch=[i],agent_type=partial(Participant,model=PRESETS["half"]))
    b.agent.arm(MONITOR)
    b.grow(256)
    b.agent.memory=Counter(seed,b.n)
    bodies={}
    for arm in ("scatter","cluster"):
        x=bodies[arm]=deepcopy(b)
        develop(x,PLANS[arm])
    sides=[]
    with np.load(Path(__file__).resolve().parent/"free"/"transfer"/f"transfer-{seed}.npz") as f:
        both=f["both"]
        assert both[i]
        color=int(b.original[i])
        print("original fruit",color)
        for donor,title in [("scatter","学自零散落空"),("cluster","学自成串落空")]:
            x=equip(bodies["scatter"],bodies[donor])
            values=observe(x,"once")
            for k,v in values.items():
                np.testing.assert_array_equal(f[f"scatter_{donor}_once_{k}"],v if donor=="scatter" else v[both])
            frames=x.logs[i]
            assert len(frames)==817
            assert values["probe"][i]==563 and values["after"][i]==572
            ordinal=0
            misses=0
            for t,frame in enumerate(frames):
                frame["omission"]=False
                if t>256 and frame["swallow"] and frames[t-1]["hand"]==color:
                    ordinal+=1
                    if (t<=496 and ordinal in PLANS["scatter"]) or t==563:
                        frame["omission"]=True
                        misses+=1
                frame["count"]=misses
            assert frames[572]["picked"] and frames[572]["hand"]==(color if donor=="scatter" else 1-color)
            sides.append(dict(name=title,frames=frames))
    left,right=[s["frames"] for s in sides]
    assert left[:572]==right[:572]
    print("before pickup",left[571])
    return dict(name="66 号岛 · 同一个人换一份经验",color=color,start=572,sides=sides,
        intro="同一副成年身体，左边沿用自己的判断，右边换上从另一段童年学来的判断。直到第 571 秒，两边的每个动作都相同。",
        phase="这次固定她走过的路。第 560 秒结束后，只替换预测网络学到的参数。第 563 秒吃下的那颗没效果，第 572 秒她们拿起了不同的果子。",
        marks=[dict(step=t,label=name) for t,name in [(560,"同一身体"),(563,"吃下坏果"),(566,"体力没回升"),
                                         (569,"等满六秒"),(571,"伸手之前"),(572,"不同的选择"),(816,"看结局")]])


if __name__=="__main__":
    memory_story()

