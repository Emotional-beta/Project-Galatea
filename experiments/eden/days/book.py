"""Offline diary for the fixed demonstration identity and matched group comparisons."""
import json
from daylife import OUT,ROOT,ARMS
import numpy as np
from stats import read

def records():
    result=dict(island=609,days=30,startHour=8,changes=[9,19])
    for tag,condition in (('new','bothPause-b0500'),('old','steady'),('memory','bothRest-b0500')):
        result[tag]={}
        for arm in ARMS:
            with np.load(OUT/f'log-{condition}-{arm}-12301.npz') as z:
                assert z['ids'].tolist()==[609]
                x=z['trace'][0]
            result[tag][arm]=[[int(v) if j not in (6,7,13,14) else round(float(v),1) for j,v in enumerate(r)] for r in x]
    return result


def findings():
    data=read(OUT/'metabolism.csv')
    def get(name,rate):
        return next(x for x in data if x['seed']=='15311' and x['arm']=='all' and x['schedule']==name and float(x['burn'])==rate)
    bars=''
    for title,s,r in [('原来的身体','regular',1.),('只把消耗减半','regular',.5),
                      ('再学会安排长路与休息','bothRest',.5),('再加上手头事情的优先权','bothPause',.5)]:
        row=get(s,r)
        values=[float(row[k]) for k in ('free_h','sleep_h')]+[float(row['food_minutes'])/60]
        assert abs(sum(values)-24)<1e-5
        spans=''.join(f'<i style="width:{v/24*100:.4f}%;background:{c}"></i>' for v,c in zip(values,('#4d8666','#8994c4','#da9254')))
        bars+=f'<div class="band"><b>{title}</b><span>吃和找食物 {60*values[2]:.0f} 分钟</span><div>{spans}</div><small>自由活动 {values[0]:.2f} 小时　睡眠 {values[1]:.2f} 小时</small></div>'
    return """<style>
    #notes{margin:0 auto;max-width:820px;line-height:1.9;color:#314839;font-size:17px}
    #notes h2{font:700 clamp(22px,3vw,30px)/1.45 SimSun,serif;margin:36px 0 12px}
    #notes p{margin:10px 0}#notes a,#notes strong{color:#1b694c}#notes aside{padding:16px 20px;background:#e6eddd;border-radius:12px}
    #notes button{font:inherit;color:var(--leaf);background:var(--paper);border:1px solid #94b296;border-radius:19px;cursor:pointer;margin:3px 6px 3px 0;padding:2px 12px}
    #notes .band{margin:18px 0;font-size:15px}#notes .band span{float:right;color:#934c20}
    #notes .band div{background:#d5d9cf;border-radius:4px;display:flex;height:18px;overflow:hidden;margin:5px 0}
    #notes small{display:block;color:#526659;font-size:14px}#notes details{margin:22px 0}
    #notes summary{font-weight:bold;color:var(--leaf);cursor:pointer}
    @media(max-width:580px){#notes .band span{display:block;float:none}#notes{font-size:16px}}
    </style><section id="notes">
    <aside><strong>第十天，金果突然不顶饿了。</strong>
    <p>稳定童年的她早上 9 点 20 分吃了金果，原本预计能补回约 28 点体力。二十分钟后，只补回了 4 点。10 点 30 分，她试了青果。</p>
    <button data-moment="1304">看她吃金果</button><button data-moment="1306">看身体的反馈</button><button data-moment="1311">看她改选</button></aside>
    <h2>一天里，有多少时间由她支配？</h2>
    <p>上面是 609 号岛的一个人。下面是另一批 256 个个体各走过三种童年的平均一天。绿色是自由活动，包括停下来不动。蓝色是睡眠，橙色是找食物和吃饭。</p>
    """+bars+"""
    <p>每天少花约 99 分钟找吃的。她把大部分省下来的时间用来睡觉，自由活动平均多了约 15 分钟。另一个变化更明显，她搬东西时很少再被吃饭打断。</p>
    <h2>还差几步就能放下木块，要现在去吃吗？</h2>
    <p>从同一批刚拿起物品的时刻出发，让她试着把物品送到自己去过的地方。我们从她过去的记录里抽取落点，保留同一份计划，只改变手上有事时转去找吃的代价。</p>
    <p><strong>757 次里，一口气送到的从 634 次增至 726 次。</strong>把观察时间延长到十二小时，两边都完成了 743 次。少打断她，改变的是完成的过程。</p>
    <details><summary>这次给了她哪些能力？</summary>
    <p>她会用自己的进食经历估计下一口能恢复多少体力。另一个网络比较继续活动、吃和睡的后果。饥饿、睡意和昼夜节律的计算办法由我们提供。</p>
    <p>新版每十分钟消耗半点体力。每四小时两棵树各补一颗果，最多各存三颗。她可以沿已学会的方向用一段活动走到树边，下一段才决定吃不吃。正在拿东西时，转去觅食有一小笔额外代价。“取消优先权”可以看到去掉这条规则的同一个人。</p>
    <p>回放每十分钟一格，钟表表示这段活动开始的时刻，画面和身体读数是这段结束后的状态。两种果子的预计补给量取自行动前。每个观察日从早上八点开始。</p></details>
    <p><a href="../README.md">完整实验记录</a>　<a href="../../foresight/LONG_BALANCE.md">中断后会接着做吗</a>　<a href="metabolism.csv">每日时间统计</a>　<a href="../../purpose/results/伊甸园-001J.html">回到 001-J</a></p>
    </section>"""


if __name__=='__main__':
    data=records()
    demo=data['new']['stable']
    assert demo[1304][5]==12 and demo[1306][12]==4 and demo[1311][5]==11
    txt=(ROOT/'daybook.txt').read_text(encoding='utf8')
    html=txt.replace('__DAYS__',json.dumps(data,ensure_ascii=False,separators=(',',':'))).replace('__FINDINGS__',findings())
    (OUT/'伊甸园-001O.html').write_text(html,encoding='utf8')
