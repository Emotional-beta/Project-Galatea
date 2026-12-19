"""Make the offline casebook directly from the dated records, including the forgotten trace."""
import json

from echo import OUT, RAW, HERE, DAY, mem, np, w, Echo, LOOK
from witness import AUDIT
from moment import DEST, respond

G = w.grid(93)
ARMS = dict(stable='稳定童年',replay='跟随配餐',change='反复改变')
WHERE = ['西北果园','东南果园','西北远园','东南远园']
WHAT = ['花圃','水轮','风铃','卵石画']
MOVES = ['向左走','向右走','向上走','向下走','拿起东西','向左推','向右推','向上推',
         '向下推','放下东西','停在原地','吃果子','吃果子','睡觉','向果树走去','向果树走去']


def clock(t):
    minute = (480+10*int(t))%1440
    return f'{minute//60:02d}:{minute%60:02d}'


def states(start,notes,day0):
    st = start.copy().reshape(1,4,4).astype('i2')
    history = []
    for step,n in enumerate(notes):
        t = (day0-86)*DAY+step
        sky = w.habitat.weather_at(t)
        w.habitat.advance(st,t,sky)
        history.append(st[0].copy())
        if n[3]>=0:
            v = w.habitat.touch(st,np.array([0]),n[0:1],n[3:4],t,sky)
            assert int(v[0])==n[4]
    return np.stack(history)


def episode(seed,arm,who,t,style,label,title,story,after):
    token = w.key(seed,arm)
    edge = style=='edge'
    day0 = 282 if edge else 226
    folder = DEST if edge else RAW
    with np.load(folder/f'run-{token}') as z:
        r, = np.where(z['ids']==who)[0]
        trace,note,wind,wild = (z[k][r] for k in ['trace','note','gust','wild'])
        start = int(z['start'][r])
        delay,kind = int(z['delay'][r]),int(z['release'][r])
        if edge:
            batch = Echo.load(RAW/f'end282-{token}')
            layout = batch.layout[r]
            landscape = batch.estate[r]
            schedule = z['onset'][r]
            idx, = np.where((z['r']==r)&(z['t']==t))[0]
            site = int(z['j'][idx])
            win = int(z['win'][idx])
            film = z['film'][idx]
            # Same instant with an unopened flower.
            withheld = respond(z['before'][[idx]],z['now'][[idx]]&np.uint8(251),
                film[None],z['wire'][[r]],z['past'][[idx]])
            assert withheld[0]==-1 and win>=0
        else:
            layout = z['layout'][r]
            landscape = z['estate'][r]
            with np.load(RAW/f'views-{token}') as raw:
                idx, = np.where((raw['r']==r)&(raw['t']==t))[0]
                site = int(raw['site'][idx])
                win = int(raw['win'][idx])
                film = raw['film'][idx]
            with np.load(AUDIT/f'check-{token}') as a:
                ix, = np.where((a['r']==r)&(a['t']==t))[0]
                assert a['no_wild'][ix,0]==mem.EMPTY
                if style=='lost':
                    assert a['n'][ix]==3 and not a['present'][ix]
                    assert np.array_equal(a['slots24'][ix],a['target'][ix])
                if style=='wind':
                    assert a['wind'][ix] and a['n'][ix]>0
    before = states(landscape,note,day0)
    center = w.f.CFG['centers'][site]
    def frame(u):
        u = int(u)
        d,slot = divmod(u,DAY)
        pos = int(trace[u-1,0]) if u else start
        n = note[u]
        k = int(n[3])
        desc = MOVES[int(trace[u,5])]
        if k>=0:
            desc = [('播下种子' if before[u,n[0],0]%10 in (0,5) else '给花圃浇水'),
                    ('转动水轮送水' if n[4] else '试了试空水轮'),'拨动风铃','摆放卵石'][k]
        return dict(day=day0+1+d,time=clock(u),x=int(G.X[pos]-center[0]),
             y=int(G.Y[pos]-center[1]),state=before[u,site].tolist(),
             wild=bool(wild[d,site] and (not edge or slot>=schedule[d,site])),gust=bool(wind[d,site]),
             sky=w.habitat.WEATHER[w.habitat.weather_at((day0-86)*DAY+u)],action=desc)
    def stamp(tag):
        return (t//DAY-int(tag[0])//16)*DAY+int(tag[1])
    keys = []
    target = None
    mask = '没有浮现旧事'
    if style=='bed':
        with np.load(AUDIT/f'bed-{token}') as z:
            k, = np.where((z['r']==r)&(z['t']==t))[0]
            for lag,op in np.argwhere(z['need'][k]):
                keys.append(16*(lag+1)+4*site+op)
        with np.load(AUDIT/f'bit-{token}') as z:
            assert z['phase_ok'][ix] and win<0
            pick = int(z['phase'][ix])
            assert film[pick,0] in keys
            target = stamp(film[pick])
            mask = f"第 {frame(target)['day']} 天 {clock(target)} · {frame(target)['action']}"
    elif style!='wind':
        keys = [delay*16+4*site+kind]
        d = t//DAY-delay
        part = note[d*DAY:(d+1)*DAY]
        exact = np.flatnonzero((part[:,0]==site)&(part[:,3]==kind))
        target = d*DAY+int(exact[0])
        assert not wind[d,site]
        if win>=0:
            assert target==stamp(film[win]) and film[win,0]==keys[0]
    current = frame(t)
    past = frame(stamp(film[win])) if win>=0 else None
    target_frame = frame(target) if target is not None else None
    memories = []
    for i,tag in enumerate(film):
        addr = int(tag[0])
        if addr==255 or addr//4%4!=site:
            continue
        u = stamp(tag)
        k = addr%4
        assert note[u,0]==site and note[u,3]==k and u<t
        feel = ('物件有变化' if note[u,4] else '触碰后没变')
        item = frame(u)
        item['touch'] = mem.DECODE[tag[2]].tolist()
        memories.append(dict(day=item['day'],time=item['time'],name=item['action'],feel=feel,op=k,
                             selected=i==win,target=bool(addr in keys),frame=item))
    if past:
        past['touch'] = mem.DECODE[film[win,2]].tolist()
    if style=='wind':
        assert win<0
    if style=='lost':
        assert win<0 and not any(e['target'] for e in memories)
    if edge:
        assert not frame(t-1)['wild'] and current['wild']
    hit = (f"第 {past['day']} 天 {past['time']} · {past['action']}" if past else '没有浮现旧事')
    return dict(label=label,title=title,story=story,person=f'{who} 号 · {ARMS[arm]} · {seed} 批',
                site=WHERE[site],layout=layout.tolist(),now=current,past=past,target=target_frame,
                hit=hit,masked=mask,memories=memories,next=after,kind=style,
                frames=[frame(u) for u in range(t-1,t+6)],edge=edge)


def cases():
    yield episode(12301,'stable',609,1643,'edge','01　609 号 · 花在眼前打开',
       '17:50，野花开了',
       '十分钟前她已经在这里。花一开，浮现的是四天前晚上的花圃操作。这几天里，她还碰过好几次同一座花圃。',
       '她停了十分钟，又往下走。18:10，旧手感进入了当时的选择，她留在原地。')
    yield episode(12301,'replay',609,1643,'edge','02　609 号 · 另一种童年',
       '同一片花，另一个时刻',
       '换看跟随配餐长大的 609 号。花开在同一天、同一分钟，她取回的却是第 290 天上午的经历。上一条里的她是在晚上操作花圃。',
       '随后一小时，两条路径里的脚步相同。点开两人的旧事，可以比较她们当时最近四次操作的反馈。')
    yield episode(12301,'stable',609,5616,'step','03　609 号 · 走开还是转水轮',
       '她伸手转了水轮',
       '四天前 09:10，她给一株带花苞的植物浇了水。今天看见野花，这段经历越过了几次更新的花圃操作。',
       '08:10，保留相同的身体、过去和随机数。送入这次旧手感，她转了水轮。只关掉这一次输入，她向下走。')
    yield episode(26505,'replay',66,5184,'lost','04　66 号 · 被挤掉的风铃声',
       '那天的记录已经不在了',
       '第 259 天 08:10、08:30 和 08:40，她三次碰过风铃。这一天的首条风铃记录被后来的经历挤出了 16 个位置。',
       '她向右走。把同一时刻保留的记录扩至 24 段，再试一次，提取结果是第 259 天 08:10。')
    yield episode(12301,'stable',609,1584,'wind','05　609 号 · 飞絮也带来了种子',
       '她动过手，风也来过',
       '四天前的花圃操作还在。但那天飞絮也带来了种子。即使撤去她送种的作用，今天仍会开花。',
       '她向上走。列表里的旧事仍能逐条查看，这次没有哪一条被唤起。')
    yield episode(26918,'stable',58,1008,'bed','06　58 号 · 还记得，却没想起',
       '花圃盛开，她没有提取旧事',
       '第 232 天她播下种子，次日又来浇水。少了其中任一天的花圃操作，今天都看不到这朵花。两条记录都还在。',
       '她留在原地。补查给每段记忆多留一位，记录动手时生长阶段是否改变，重新学这条联系。这次取回了播种的时刻。')


def build():
    data = list(cases())
    for e in data:
        print(e['label'],e['now']['day'],e['hit'],e['masked'],len(e['memories']))
    template = (HERE/'view.html').read_text(encoding='utf-8')
    assert template.count('__DATA__')==1
    body = json.dumps(data,ensure_ascii=False,separators=(',',':'))
    (OUT/'伊甸园-002H.html').write_text(template.replace('__DATA__',body),encoding='utf-8')


if __name__=='__main__':
    build()
