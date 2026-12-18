"""Pack the recorded 170th island, charts and movement library into a single offline page."""
import csv,json
from island import *


def rows(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def replay():
    b=Start(12301)
    w=scene(b)
    i=np.flatnonzero(b.index==170).item()
    z=observe(w.senses)
    log=travel(b,w,1,"detect",z["p"],True)
    assert log["live"][:,i].all()
    def rule(j):
        return dict(source=int(w.source[i,j]),sign=int(w.sign[i,j]),delay=int(w.delay[i,j]))
    at=int(w.at[i])
    chapters=[dict(t=t,title=title) for t,title in (
        (72,"先看萤火"),(at-2,"第一次猜错了新规律"),(461,"放下旧判断"),(480,"改看浪花"),(0,"从头看"))]
    assert at==458 and z["alarm"][461,i,0] and z["src"][480,i,0]==5
    trips=[dict(alt=bool(a),open=bool(o)) for a,o in zip(log["alt"][:,i],log["opened"][:,i])]
    frames=[]
    for t,x in enumerate(w.senses[:,i]):
        energy=log["energy"][t//8,i]-t%8 if t<DURATION else log["end"][-1,i]
        frames.append(dict(x=(x>0).astype(int).tolist(),p=float(z["p"][t,i,0]),
                           src=int(z["src"][t,i,0]),lag=int(z["lag"][t,i,0]),
                           sign=int(z["sign"][t,i,0]),alarm=bool(z["alarm"][t,i,0]),energy=int(energy)))
    return dict(island=170,side=int(Room(b.seed,b.energy).side[i]),at=at,old=rule(0),next=rule(1),
                tree=rule(2),frames=frames,trips=trips,chapters=chapters)


def chart():
    values=[r for r in rows("curve") if r["cohort"]=="first"]
    svg=['<svg viewBox="0 0 700 216" width="100%" role="img" aria-label="换规律后，用警报的组在前六十四秒内恢复更快" font-size="15" fill="#526458">']
    sx=lambda t:52+3.15*(t+32)
    sy=lambda v:17+(1-v)*272
    for y in (.5,.75,1):
        svg.append(f'<text x="2" y="{sy(y)+5}">{y*100:g}%</text><path d="M52 {sy(y)}H660" stroke="#dbe3d6"/>')
    for tick in (-32,0,32,64,96,128,160):
        label="换规律" if tick==0 else str(tick)+" 秒"
        svg.append(f'<text x="{sx(tick)}" y="201" text-anchor="middle">{label}</text>')
    svg.append(f'<path d="M{sx(0)} 10V175" stroke="#858d81" stroke-dasharray="5 4"/>')
    for col,color in (("memory","#b05a2a"),("change","#177757")):
        points=" ".join(f'{sx(int(r["relative"])):.1f},{sy(float(r[col])):.1f}' for r in values)
        svg.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="3.5" stroke-linejoin="round"/>')
    return "".join(svg)+"</svg>"


def findings():
    life={r["method"]:r for r in rows("survival") if r["cohort"]=="first"}
    mixed={r["method"]:r for r in rows("mixed") if r["cost"]=="3"}
    choices={r["method"]:r for r in rows("initiative") if r["kind"]=="change" and r["cohort"]=="first"}
    schedule="".join(f'<tr><td>{title}</td><td>{float(choices[k]["rate"]):.2%}</td></tr>'
                     for k,title in (("stay","总是再等五秒"),("coin","每次随机决定"),("learn","从上次的体力变化中学"),("go","总是马上出发")))
    pace=[r for r in rows("pace") if r["cohort"]=="first" and r["kind"]=="jitter" and r["method"]!="steady"]
    survival="".join(f'<tr><td>{title}</td><td>{float(life[k]["rate"]):.2%}</td></tr>'
                     for k,title in (("E","只靠以前学到的推门经验"),("now","再看此刻的岛"),("memory","记住过去十几秒的线索"),("detect","接连猜错后重新找线索")))
    timing="".join(f'<tr><td>{"选一条" if r["method"]=="detect" else "综合多条"}</td><td>{r["cost"]} 秒</td><td>{float(r["live"]):.2%}</td></tr>' for r in pace)
    return f"""
<section class="block"><h2>她什么时候发现自己猜错了？</h2>
<p>第 456 秒，她依照萤火猜 A，走到门口却打不开。岛上从第 458 秒起改由浪花预告门。到了第 461 秒，她接连四次猜错，清掉对门的旧判断，仍然记得风和树上熟果的关系。</p>
<p>下面把 3,242 座岛换规律的那一秒对齐，看每一秒有多少人提前两秒猜对。所有人都有补给，能从头看到尾。</p>
<p><b style="color:#177757">绿线 · 接连猜错就重新找</b>　<b style="color:#b05a2a">棕线 · 让旧记忆慢慢淡掉</b></p>
{chart()}
<p>换规律后的前 64 秒，绿线平均猜对 82.05%，棕线 70.37%。过一会儿，两边都跟上了。</p></section>
<section class="block"><h2>猜得准，能多活多久？</h2>
<p>现在撤掉额外补给。每次出发要花 8 点体力，吃到果子能补回 10 点。她要靠自己撑过 1,024 秒。每座岛都从两种童年各走一次，表里取两边的平均。</p>
<table><thead><tr><th>她能用什么</th><th>活到终点</th></tr></thead><tbody>{survival}</tbody></table>
<p>单独用新增的时间记忆和警报，保留相同身体和动作，存活率为 91.67%。在这批岛上，过去的推门经验对最终存活率影响很小。</p></section>
<section class="block"><h2>遮住门上的提示，她还学得会吗？</h2>
<p>现在她只能推门试。第 3 秒空手回来时，可以马上再出发，也可以等 5 秒。两种选择一开始机会相同。她记住上次怎样选、下次回来时体力变了多少。</p>
<table><thead><tr><th>失败后怎么办</th><th>活到终点</th></tr></thead><tbody>{schedule}</tbody></table>
<p>在自己学的版本里，最初四次失败后，她有 67.4% 的时候马上再出发，之后升到 91.5%。从另一批岛重新开始，88.47% 活到终点。</p></section>
<section class="block"><h2>如果浪花有时早来一秒，有时晚来一秒呢？</h2>
<p>恢复门上的提示，换一批日程，让同一个信号的生效时间前后浮动一秒。只信一条线索时，最后 256 秒猜对 69.25%。把几个可能的时刻合起来考虑，能猜对 79.97%。</p>
<table><thead><tr><th>怎样猜</th><th>失败后再出发</th><th>活到终点</th></tr></thead><tbody>{timing}</tbody></table>
<p>最后，让 3,331 人在新日程里过 2,048 秒，岛上五次悄悄换规律。她根据过去谁猜得准调整两种猜法的分量，全程猜对 {float(mixed["learn"]["acc"]):.2%}，单用一种分别是 {float(mixed["fast"]["acc"]):.2%} 和 {float(mixed["broad"]["acc"]):.2%}。</p></section>
<details><summary>她知道什么？我们安排了什么？</summary>
<p>她能看见八路信号。我们给了短时记忆和比较线索的办法，让她提前两秒猜哪扇门能开、另一棵树有没有熟果。每秒她都能核对两秒前的猜测。哪条线索有用、要隔几秒、出现时预示 A 还是 B，由她自己学。</p>
<p>岛上只有一扇门能开，约 3% 的时刻会偏离规律。我们给了她判断接连出错的办法，也决定了推不开时要等几秒。画面展示的是第一批 170 号岛，沿用连续遇到坏果的童年和见过长故障的经历。</p></details>"""


def build():
    data=replay()
    tpl=(ROOT/"viewer.txt").read_text(encoding="utf8")
    vendor=ROOT.parent/"movement"/"vendor"
    js="/*"+(vendor/"THREE-LICENSE.txt").read_text(encoding="utf8")+"*/\n"+(vendor/"three.min.js").read_text(encoding="utf8")
    assert "</script" not in js.lower()
    for name,body in (("__FINDINGS__",findings()),("__DATA__",json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))),("__THREE__",js)):
        assert tpl.count(name)==1
        tpl=tpl.replace(name,body)
    (OUT/"伊甸园-001F.html").write_text(tpl,encoding="utf8")


if __name__=="__main__":
    build()
