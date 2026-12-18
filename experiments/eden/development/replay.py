"""Exact free-life playback, including nutrient omissions hidden from the agent."""
import json
from copy import deepcopy
from orchard import *
from free.free_life import PLANS,develop,follow
SEED=12201
CASES=(7,710,131,27)


def trace():
    b=initialize(SEED,watch=CASES).grow(256)
    sides={}
    with np.load(HERE/"free"/f"free-{SEED}.npz") as archive:
        for label in ("scatter","cluster"):
            x=deepcopy(b)
            earlier=develop(x,PLANS[label])
            later=follow(x,"once")
            for d,tag in ((earlier,label+"_"),(later,label+"_once_")):
                for k,v in d.items():
                    np.testing.assert_array_equal(v,archive[tag+k])
            for i,frames in x.logs.items():
                ordinal=0
                missed=[]
                for t,f in enumerate(frames):
                    assert t==f["step"]
                    f["omission"]=False
                    if t>256 and f["swallow"] and frames[t-1]["hand"]==int(b.original[i]):
                        ordinal+=1
                        if (t<=496 and ordinal in PLANS[label]) or t==later["probe"][i]:
                            missed.append(t)
                            f["omission"]=True
                            if t+3<len(frames):
                                assert not frames[t+3]["gain"]
                    f["count"]=len(missed)
                assert len(missed)==earlier["misses"][i]+bool(later["probe"][i])
                assert len(frames)-1==(later["death"][i] or 816)
                print(i,label,missed,later["after"][i],later["after_alt"][i])
                sides[i,label]=dict(name="零散落空" if label=="scatter" else "成串落空",frames=frames)
    descriptions={
        7:("谁能长大","两边开始时体力相同。右边接连三颗没有恢复体力。看看第 370 秒，还来得及吃下一颗吗？"),
        710:("右边先改拿","成年后，左边第 589 秒、右边第 590 秒各落空一次。等六秒以后再看第一次拿取，只有右边换了颜色。"),
        131:("左边先改拿","这次是紫果通常有营养。成年落空六秒以后，左边先拿了红果，右边仍拿紫果。"),
        27:("一起活到最后","两边都挺过了童年的六次落空。成年后又遇到一次，两边都活到了第 816 秒。")
    }
    stories=[]
    for i in CASES:
        l,r=sides[i,"scatter"],sides[i,"cluster"]
        assert l["frames"][:257]==r["frames"][:257]
        series=[s["frames"] for s in (l,r)]
        end=max(len(f) for f in series)-1
        miss=[[f["step"] for f in arr if f["omission"]] for arr in series]
        marks=[(256,"分开前"),(miss[0][0],"左边首次落空"),(miss[1][2],"右边第三次落空")]
        start=miss[1][2]
        if i==7:
            marks+=[(370,"第 370 秒")]
        else:
            start=min(m[-1] for m in miss)
            marks.append((560,"进入成年"))
            marks.extend((m[-1],s+"成年落空") for m,s in zip(miss,("左边","右边")))
            for m,arr,s in zip(miss,series,("左边","右边")):
                k=next(f["step"] for f in arr if f["picked"] and f["step"]>m[-1]+6)
                marks.append((k,s+"再拿"))
        marks.append((end,"看结局"))
        short,intro=descriptions[i]
        stories.append(dict(name=f"{i} 号岛 · {short}",intro=intro,start=start,
                    color=int(b.original[i]),sides=[l,r],
                    marks=[dict(step=k,label=v) for k,v in sorted(marks)]))
    from memory_story import memory_story
    data=dict(title="同一颗红果，两种判断",lead="第 572 秒，左边又拿了红果，右边改拿了紫果。她们从哪里学来不同的判断？",
              stories=[memory_story()]+stories,notes=["第一段选自新八批的 66 号岛。两边都从零散落空的同一个身体出发，累计次数记录这副身体的经历。预测网络在第 561 秒接管了拿哪种果子的选择。两边都活到了第 816 秒。",
              "后四段选自另一批自由生活的岛。每个人保留 001-C 的选择方法，靠自己的经历判断食物。",
              "3,459 人走到第 256 秒。零散落空后 1,575 人进入成年，成串落空后 720 人进入成年。这四段经过挑选，方便观察成长差别。"])
    (OUT/"stories.json").write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")),encoding="utf-8")


if __name__=="__main__":
    trace()

