"""Natural scenes only. The controlled comparisons live in the separate plot area."""
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]
MOVE = ('向左走','向右走','向上走','向下走','伸手转盘','原地停留')


def clock(tick):
    hour = (8+tick//6)%24
    return f'第 {tick//144+1} 天 {hour:02d}:{10*(tick%6):02d}'


def actor(z,q,t,invert):
    movement = int(z['intent'][q,t])
    if z['slot'][q,t]<0:
        return '进屋' if z['enter'][q,t] else '在屋外'
    if movement<0:
        return '睡着了' if z['act'][q,t]==13 else '正忙'
    if movement==2 and z['slot'][q,t]==1:
        return '出门'
    if movement==4 and not z['won'][q,t]:
        return '伸手未转成'
    return MOVE[movement^1 if invert and movement<4 else movement]


def physical(z,a,t0,t1,title,extra,description):
    b,tick = int(z['mate'][a]),int(z['begin'])
    desk = int(z['table_side'][a])
    assert z['table_side'][b]==-desk
    frames = []
    for t in range(t0,t1+1):
        remaining,picture = (int(z[k][a,t]) for k in ('remaining','picture'))
        assert remaining==z['remaining'][b,t] and picture==z['picture'][b,t]
        stored = bool('stowed' in z and z['stowed'][a,t])
        frame = dict(time=clock(tick+t),remaining=remaining,picture=picture,stowed=stored)
        for name,q in (('A',a),('B',b)):
            s = int(z['slot'][q,t])
            if s>=0 and q==b:
                s = 5-s
            frame[name.lower()] = None if s<0 else [s%3-1,s//3]
            frame['see'+name] = bool(z['seen'][q,t])
            frame['mark'+name] = int(z['marks'][q])
            frame['awake'+name] = bool(z['act'][q,t]!=13)
            frame['act'+name] = actor(z,q,t,q==b)
            frame['own'+name] = actor(z,q,t,False)
            known = '看见另一幅轮廓。' if z['seen'][q,t] else '没看见另一幅轮廓。'
            tools = '盘已收好。' if stored else ('盘还没空。' if remaining else '盘已空出。')
            if s<0:
                known,tools = '现在在屋外。',''
            frame['sense'+name] = known+tools
            if (q,t) in z['questions']:
                p,y = z['questions'][q,t]
                frame['sense'+name] += f'动作前，预计对方会伸手的概率为 {p:.1%}。'
        summary = f"甲{frame['actA']}，乙{frame['actB']}。"
        if (a,t) in z['questions']:
            p,y = z['questions'][a,t]
            assert y==(z['intent'][b,t]==4)
            summary = f'甲先估计乙会伸手的概率为 {p:.1%}。'+summary
        frame['caption'] = summary+extra.get(t,'')
        frames.append(frame)
    return dict(type='room',desk=desk,title=title,description=description,
                nameA='甲 · '+str(z['ids'][a]),nameB='乙 · '+str(z['ids'][b]),
                source=z['source'],slot=t0,frames=frames)


def load(folder,seed):
    name = f'stable-{seed}.npz'
    source = BASE/folder/'results'
    with np.load(source/'raw'/'main'/name) as f:
        fields = ['ids','begin','slot','seen','won','intent','act','enter','table_side',
                  'mate','marks','picture','remaining','near']
        if 'stowed' in f:
            fields.append('stowed')
        z = {k:f[k] for k in fields}
    with np.load(source/'events'/'main'/name) as e:
        np.testing.assert_array_equal(z['ids'],e['ids'])
        i,j = np.where(e['mark']>=0)
        when = e['tick'][i,j]-z['begin']
        z['questions'] = {(a,t):(float(p),int(y)) for a,t,p,y in
                          zip(i,when,e['prob'][i,j,8],e['y'][i,j])}
    z['source'] = 'raw/main/'+name
    return z


def save(folder,scenes):
    data = json.dumps(scenes,ensure_ascii=False,indent=2,allow_nan=False)
    (BASE/folder/'results'/'scenes.json').write_text(data+'\n',encoding='utf8')


def identity(z,who):
    i, = np.flatnonzero(z['ids']==who)
    return i


def anticipation():
    z = load('recognize',12908)
    i = identity(z,534)
    assert z['ids'][z['mate'][i]]==540
    assert all(z['questions'][i,t][1]==0 for t in range(5359,5363))
    assert all(z['questions'][i,t][1]==1 for t in (5978,5981))
    source = '12908 批 · 稳定童年 · 日常主线。两人各有自己的位置和记忆。'
    save('recognize',[
        physical(z,i,5358,5363,'534 号第一次预测伸手',
                 {5359:'这是她启用这份桌边记忆后的第一道题。',5362:'连续三次没见乙伸手，第四次动手前甲的估计已降到三成。'},source),
        physical(z,i,5977,5982,'同一位桌伴，接连两次伸手',
                 {5978:'两人同时伸手，只有一人能转成。',5981:'盘子空出后，二人又一起伸手。'},source)])


def fork_scene():
    z = load('afterwork',12908)
    with np.load(BASE/'afterwork'/'results'/'forks'/'stable-12908.npz') as archive:
        f = dict(archive)
    scenes = []
    for k,title in [(127,'看见熟悉轮廓时出门'),(251,'看见熟悉轮廓时往里走')]:
        a,t = int(f['i'][k]),int(f['j'][k])
        assert z['ids'][a]==705 and z['stowed'][a,t]
        u = f['u'][k]
        p,q = f['p'][k],f['base'][k]
        act = int((p[:-1].cumsum()<u).sum())
        new = int((q[:-1].cumsum()<u).sum())
        assert z['intent'][a,t]==act and ((act==2)!=(new==2))
        assert (z['slot'][a,t+1]<0)==(act==2)
        other = '出门' if new==2 else MOVE[new]
        note = f'只换成没有这段运动史的新纹理，甲会{other}。留在屋内的概率分别为 {1-p[2]:.1%} 和 {1-q[2]:.1%}。'
        scenes.append(physical(z,a,t-2,t+1,title,{t:note},
                      '12908 批 · 稳定童年 · 日常主线。盘已收好。在当时的位置和同一抽签下做一次换纹理比较。'))
    save('afterwork',scenes)


def surprises():
    z = load('unmet',12307)
    i = identity(z,299)
    assert z['ids'][z['mate'][i]]==300
    assert z['questions'][i,3235][1] and not z['questions'][i,3239][1]
    assert z['questions'][i,3235][0]>.5 and z['questions'][i,3239][0]>.5
    source = '12307 批 · 稳定童年 · 日常主线。相同两人，相隔四十分钟。'
    save('unmet',[
        physical(z,i,3233,3237,'这一次，300 号伸了手',
                 {3235:'甲的估计超过一半，乙伸了手。'},source),
        physical(z,i,3238,3242,'刚才的高预期接连落空',
                 {3239:'甲的估计更高，乙却在原地停下。',3240:'两人都在自由活动，乙换了位置。'},source)])


if __name__=='__main__':
    anticipation()
    fork_scene()
    surprises()
