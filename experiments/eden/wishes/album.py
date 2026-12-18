"""Build the offline replay from the saved timelines only."""
import json,csv
from wish import *


def rows(file):
    with (OUT/file).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def scene(arm,night=False):
    seed = 12307 if night else 12301
    idx = 244 if night else 609
    key = f'{arm}-{seed}.npz'
    tracks = {}
    for name,mode in [('own','net3' if night else 'own'),('natural',None),('barrier','barrier')]:
        if night and name=='barrier':
            continue
        with np.load(OUT/f'{mode}-{key}' if mode else NAT/f'log-{key}') as z:
            r = z['ids'].tolist().index(idx)
            x = z['trace'][r,-WEEK:]
            m = z['notes'][r] if mode else np.zeros((WEEK,7))
        if name=='own':
            t = int(np.flatnonzero(m[:,0]==START)[0])
            j,q = unpack(m[t,1])
            start,end = t-6,t+(56 if night else 36)
            prefix = x[start:t]
        np.testing.assert_array_equal(prefix,x[start:t])
        tags = m[:,0].astype(int)
        # Later tasks have a different meaning from the first highlighted plan.
        new = np.flatnonzero(tags==START)
        if len(new)>1:
            tags[(np.arange(len(tags))>=new[1])&(tags>0)] = 6
        tracks[name] = [list(map(int,f[:6]))+[float(f[6])]+list(map(int,f[7:]))+[int(k)]
                        for f,k in zip(x[start:end],tags[start:end])]
    story = ('第 40 天，稳定童年组。她才走了一步就先去找果子，接着睡着了。点「重新想路线」看她醒来后做了什么。'
             if night else '从同一刻过六小时。红圈标出她回想的地方。点「首次送到」，再切换「落点不能站人」，看看最后一步有什么不同。')
    return dict(id=idx,start=BEGIN+start,on=t-start,j=j,q=q,tracks=tracks,story=story)


if __name__=='__main__':
    total = next(r for r in rows('summary.csv') if r['seed']=='0' and r['arm']=='all')
    n = int(total['test'])
    pct = lambda k:f'{int(total[k])/n:.1%}'
    payload = dict(lead='原来她常回到熟悉的地方。给她一种想再做一次的倾向后，她能自己挑选物件和落点，也能为此换条路。送到没有额外奖励。',
        stats=[['原来玩法',pct('natural'),'六小时内碰巧送到'],
               ['记住念头',pct('achieve'),f'同样的 {n:,} 个起点'],
               ['每天花多久',f"{int(total['busy'])*10/int(total['n'])/7:.0f} 分钟",'包括想路线和动手']],
        finding='复测中，每组 256 人。稳定童年组有 68 人至少出发过一次，按同一时刻吃饭、却不能靠操作提早吃饭的组有 7 人。把网络反应调到同样强后，前一组的优势消失了。',
        arms={a:scene(a) for a in ARMS})
    payload['arms']['night'] = scene('stable',True)
    template = (ROOT/'album.txt').read_text(encoding='utf-8')
    assert template.count('__PAYLOAD__')==1
    (OUT/'伊甸园-001Q.html').write_text(template.replace('__PAYLOAD__',json.dumps(
        payload,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')
