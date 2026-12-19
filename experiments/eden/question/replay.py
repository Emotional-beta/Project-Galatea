"""One offline page. Each frame comes from the actual selected trajectory."""
import json
import csv
from flower import RAW,NAT,OUT,HERE,G,W,np
from summary import measures,MEASURES

CASES=[(12908,528,0,'她回来单按了左杆。对照提前知道答案的她，看看时间和动作有没有变。'),
       (12908,274,0,'她又把两根杆一起压下。切换到加分组，看同样的路通向哪种操作。'),
       (12301,609,1,'609 号单列。这里把行动机会推迟至醒后，看看进食如何打断计划。')]


def xy(x):
    return [int(G.X[int(x)]),int(G.Y[int(x)])]


def variant(title,d,z,i,h,j):
    w=int(d['wake'][i])
    t=int(d['take'][i,h,j])
    k=d['route'][i,h,j]
    trial=z[w:w+W].copy()
    labels={}
    assert t<0 or t>=w
    outcome='六小时内没有动身。'
    first=d['first'][i,h]
    if first>=0:
        labels[first]='想起机械花'
    if t>=0:
        trial[t-w:]=d['trace'][k,:w+W-t]
        labels[t]='决定动身'
        outcome='观察结束时，行程尚未完成。'
        for u in range(t+1,w+W):
            if u==d['interrupt'][k]:
                outcome='途中被饮食或睡眠打断。'
                labels[u]='中断 · '+('睡觉' if trial[u-w,5]==13 else '觅食或进食')
                break
            if u==d['touch'][k]:
                cmd=int(d['command'][i,h,j])
                result='花开' if d['output'][i,h,j] else '花没开'
                labels[u]=['单按左杆','单按右杆','两杆同按'][cmd]+' · '+result
                if cmd==2:
                    outcome='两根杆一起压下，仍无法区分哪根控制花。' if j!=1 else '两根杆一起压下，已知答案没有改变。'
                elif j==2:
                    outcome='单按得到一次结果，下一次控制杆仍会重抽。'
                elif j==1:
                    outcome='已经知道答案，仍回来单独按了一根杆。'
                else:
                    outcome='完成查验，预测只压另一根时'+('花会开。' if d['prediction2'][i,h,j] else '花不会开。')
                break
            labels[u]='抵达机械花' if u==d['reach'][k] else '赶路'
    return dict(name=title,outcome=outcome,steps=[xy(row[0])+[int(row[5]),float(row[6]),labels.get(w+l,'')]
                                                for l,row in enumerate(trial)])


def case(seed,identity,h,note):
    key=f'stable-{seed}.npz'
    with np.load(RAW/key) as f,np.load(NAT/f'life-{key}') as natural,np.load(OUT/'attribution'/key) as post:
        i=int(np.flatnonzero(f['ids']==identity)[0])
        z=natural['trace'][i]
        variants=[variant(name,post if j==4 else f,z,i,h,j)
                  for name,j in [('未解',0),('已解',1),('随机',2),('校正后未解',4),('给求知加分',6)]]
        return dict(name=f'{identity} 号 · 稳定童年',note=note,site=xy(f['site'][i]),wake=int(f['wake'][i]),
                    encounter=int(f['t0'][i]),origin=xy(f['wake_pos'][i]),variants=variants)


def adjusted(seeds):
    parts=[]
    for s in seeds:
        for arm in ('stable','replay','change'):
            with np.load(OUT/'attribution'/f'{arm}-{s}.npz') as f:
                parts.append(measures(f)[f['eligible'].astype(bool),0,4])
    return dict(zip(MEASURES,np.concatenate(parts).mean(0).tolist()))


def groups():
    from flower import GROUPS
    with (OUT/'summary.csv').open(encoding='utf-8-sig') as f:
        table={(r['group'],r['mode'],r['measure']):r for r in csv.DictReader(f)
               if r['sample']=='eligible' and r['control']=='solved' and r['timing']=='free'}
    for g,title in [('old','原三批'),('26404','新出生批 26404'),('26219','复测批 26219'),
                    ('26227','复测批 26227'),('26303','复测批 26303')]:
        rows=[]
        for label,m in [('未解','open'),('已解','solved'),('随机','noise'),('校正后未解','adjusted'),('给求知加分','bonus')]:
            r=adjusted(GROUPS[g]) if m=='adjusted' else {k:float(table[g,m,k]['rate']) for k in MEASURES}
            rows.append(dict(name=label,**r))
        yield dict(name=title,n=int(table[g,'open','test']['paths']),rows=rows)


if __name__=='__main__':
    data=dict(cases=[case(*c) for c in CASES],groups=list(groups()))
    src=(HERE/'view.html').read_text(encoding='utf-8')
    assert src.count('__DATA__')==1
    page=src.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')))
    (OUT/'伊甸园-002D.html').write_text(page,encoding='utf-8')
