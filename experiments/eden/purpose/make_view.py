"""Build the offline 001-J viewer from recorded states and summary tables."""
from yard import ROOT, OUT, ARMS
import numpy as np
import csv
import json

def frame(row,step):
    p,s,w,r,b,a,j,roll,_=map(int,row)
    thing=['石头','木块'][j]
    if a<4:
        caption='走了一步'
    elif a==9:
        caption='拿起'+thing
    elif a==10:
        caption='停了一会儿'
    else:
        caption=('放下' if a==4 else '推了一下')+thing
        pos=[s,w][j]
        if roll: caption+='，它沿坡滑到底下'
        elif pos in (r,b): caption+='，落进了'+('红篮' if pos==r else '蓝篮')
        elif pos>=20: caption+='，落在浅水里'
    return [step*30,p,s,w,r,b,caption]


def section(log,t,prev=None,swap=False):
    result=[]
    if prev is not None:
        p,s,w,r,b=map(int,prev[:5])
        if swap: r,b=b,r
        for i in range(1,21):
            caption='正在吃饭' if i<20 else '吃完了，准备继续活动'
            result.append([(t+i)*30,p,s,w,r,b,caption+(' · 两篮已调换' if swap else '')])
        t+=20
    return result+[frame(row,t+i) for i,row in enumerate(log,1)]


def example():
    i=609
    jumps=[('第一餐后',499),('第一次入红篮',204),('第二次入红篮',310),('饭前',479),('饭后第 3 分钟',505)]
    room=dict(island=i,groups={},swap={},jumps=[dict(label=l,i=t) for l,t in jumps])
    for arm in ARMS:
        with np.load(OUT/f'yard-{arm}-12301.npz') as z:
            a,b,c,d=[z[k][i] for k in ('before','after','last','swapped')]
        room['groups'][arm]=section(a,0)+section(b,480,a[-1])+section(c,960,b[-1])
        room['swap'][arm]=section(d,480,a[-1],True)
    assert room['groups']['stable'][505][3:6]==[10,10,14]
    assert room['swap']['stable'][25][3:6]==[10,14,10]
    return room


def findings():
    def read(name):
        with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    data=read('outcome')
    labels=dict(stable='稳定可控',replay='跟随配餐',change='反复改变',random='随机操作')
    def table(test):
        rows=''
        for x in data:
            if (x['group'],x['part'],x['test'])!=('all','all',test):continue
            numbers=[float(x[k])*100 for k in ('follow','opposite','missing')]
            cells=''.join(f'<td>{v:.2f}%</td>' for v in numbers)
            rows+=f'<tr><th>{labels[x["arm"]]}<small>{int(x["n"]):,} 人</small></th>{cells}</tr>'
        return '<table><thead><tr><th>饭前经历</th><th>原来的颜色</th><th>原来的地点</th><th>没再入篮</th></tr></thead><tbody>'+rows+'</tbody></table>'
    identity=read('identity')
    fresh=[x for x in read('fresh') if x['group']=='fresh']
    touch=[x for x in read('touch') if x['group']=='all']
    changed='、'.join(f"{float(row['changed']):.1%}" for row in touch)
    compare=''.join(f"""<tr><th>{labels[x['arm']]}</th><td>{float(x['orig_color']):.2%}</td><td>{float(x['other_color']):.2%}</td></tr>""" for x in fresh)
    n=sum(int(x['n']) for x in identity)
    assert sum(int(x['changed']) for x in identity)==0
    return """<style>
    article{max-width:850px;margin:0 auto;font-size:17px;line-height:1.9}
    article h2{line-height:1.45;font:700 clamp(23px,3vw,30px)/1.45 SimSun,serif;margin:1.4em 0 .4em}
    article p{margin:.7em 0}
    article a{color:var(--leaf)} article strong{color:#136143}
    article aside{padding:18px 24px;background:#e7eddf;border-left:4px solid var(--leaf)}
    article table{border-collapse:collapse;width:100%;background:var(--paper);margin:18px 0;font-size:16px}
    article th,article td{text-align:right;padding:10px 16px;border-bottom:1px solid var(--line)}
    article th:first-child{text-align:left}article small{display:block;color:var(--dim);font-weight:normal}
    article td:nth-child(2){color:var(--leaf);font-weight:700}
    article td:nth-child(3){color:var(--rust);font-weight:700}
    article summary{cursor:pointer;font-weight:bold;color:var(--leaf)}
    @media(max-width:600px){article{font-size:16px}article table{font-size:13px}article th,article td{padding:9px 3px}}
    </style><article>
    <aside><strong>她会反复做同一件事。暂时看不出她在坚持一个自己定下的目标。</strong><br>
    试试上面的“稳定可控”。跳到饭后第 3 分钟，切换两只篮子。她把木块放在同一块地上，篮子却变了颜色。</aside>
    <h2>如果她想找的是红篮呢？</h2>
    <p>609 号岛的她饭前两次把木块送进红篮。吃完饭，她还拿着木块。我们从这一刻分出两条路，只在其中一条调换篮子。她走了三步，中途停了两次，放下木块。两条路一模一样。</p>
    <p>这是特意挑出来方便对照的一段。下面来看全部 16,384 人，每个人都经历了三种不同的童年。成年后，她们可以随便玩，做什么都没有奖品，到了饭点就开饭。</p>
    <h2>调换两篮后，下一次放到哪里？</h2>
    <p>饭前至少两次把同一件东西送进同色篮子，且这个组合次数最多、没有并列，我们才猜她想再做一次。饭后只看这件东西第一次重新入篮。一直到下一餐还没放进去的人也算在内。</p>
    """+table('swap')+"""
    <p>每 100 人里，大约 33 人回到旧地点，24 人跟着颜色走。让她随机选能做的动作，结果也很相似。物品本来就可能落在旧篮附近，拿起来再放下就能重复一次。</p>
    <h2>给她同样远的两条路</h2>
    <p>这次让她拿着那件东西站到正中间，左右各走两步就能到篮子。还是把颜色对调，看接下来一小时。</p>
    """+table('free1')+"""
    <p>两边几乎打平。我们另外试了一次，明确让她拿着东西时更倾向于走向原色篮、到达后放下。三组有约 85% 把东西送到了原色篮。加入这条规则，结果立刻变了。</p>
    <h2>她知道自己拿的是什么吗？</h2>
    <p>把手里的木块和场上的石头对调，或反过来做。直到她第一次放下东西，三组合计 <strong>"""+f'{n:,}'+"""</strong> 次对照里，没有一次改变走法或放下的时刻。她做选择时能用到某种颜色附近最近发生了什么，却用不上自己拿的是木块还是石头。</p>
    <h2>如果她能分开记住木块和石头呢？</h2>
    <p>这次只把她空着手、拿着石头、拿着木块的经历分开记。换掉手里的物品，三组分别有 """+changed+""" 的记录改变了动作。我们又从同一批童年出发，另跑了三套路程，看手里的东西会不会影响她去哪个篮子。</p>
    <table><thead><tr><th>童年</th><th>原物品进原色篮</th><th>替代物进原色篮</th></tr></thead><tbody>"""+compare+"""</tbody></table>
    <p><strong>稳定组里，拿原物品时，每百次约多一次进原色篮。</strong>这是一点偏好。如果她真想让木块待在红篮里，提前帮她放进去，她会就此停手吗？这是下一次最值得看的地方。</p>
    <details><summary>如果她能保留一幅自己见过的画面呢？</summary>
    <p>另一个实验让她随手转动三个旋钮，从她见过的画面中抽一幅，给她比较差距、尝试恢复画面的能力。饭后悄悄换掉接线。没做完的人中，约 23% 到 27% 换了动作、恢复原画面并停手。照搬旧动作只有约 0.3% 到 0.4% 成功。</p>
    <p>画面来自她自己的经历。抽哪一幅由程序随机决定，为什么要恢复它也由程序规定。下一步值得追问，哪些经历会让她自己想再试一次？</p></details>
    <p><a href="../README.md">实验记录</a>　<a href="../IMAGINE.md">旋钮实验</a>　<a href="../../../../研究资料/自发目标与物体操作.md">相关论文</a>　<a href="outcome.csv">查看统计表</a></p></article>"""


if __name__=='__main__':
    txt=(ROOT/'viewer.txt').read_text(encoding='utf8')
    html=txt.replace('__ROOM__',json.dumps(example(),ensure_ascii=False,separators=(',',':'))).replace('__FINDINGS__',findings())
    (OUT/'伊甸园-001J.html').write_text(html,encoding='utf8')
