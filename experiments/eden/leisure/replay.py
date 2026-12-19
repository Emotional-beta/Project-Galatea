"""Generate the self-contained one-week viewer from actual paired records."""
import json
import csv
from bench import HERE,OUT,RAW,T,np
from hands import DIR,MODES
from native import DIR as ONE

LABELS=['等机会','旧网络','注意未解','续摇','较少机会','宽限一刻']


def pack(trace,stations,operations):
    result=[]
    for row,s,entry in zip(trace,stations,operations):
        result.append([int(row[5]),float(row[6]),int(s),*map(int,entry)])
    return result


def actor(seed,identity,example,opening,note):
    key=f'stable-{seed}.npz'
    variants=[]
    with np.load(RAW/key) as f,np.load(DIR/key) as d,np.load(ONE/key) as z:
        i=int(np.flatnonzero(f['ids']==identity)[0])
        assert d['ids'][i]==z['ids'][i]==identity
        traces=f['trace'][:,i]
        all_hand=f['hand']
        assert f['conflict'][i,example]>=0 and all_hand[2,i,example]>=0
        for label,j in [('standard',0),('flex',2),('small',1)]:
            station=all_hand[j,i]
            count=int((all_hand[j,:i]>=0).sum())
            used=station>=0
            records=d[label][count:count+used.sum()]
            for m in ([0,1,2,3] if j==0 else [0]):
                op=np.full((T,4),-1)
                op[used]=records[:,m,2*opening]
                variants.append(dict(name=LABELS[m if j==0 else j+3],single=False,
                                     steps=pack(traces[j],station,op)))
        for b,name in enumerate(['单柄 · 正常','单柄 · 卡住']):
            station=z['station'][b,i]
            stage=z['stage'][b,i]
            op=np.full((T,4),-1)
            op[stage>0,0]=0
            op[:,1]=stage
            op[stage==3,3]=1-b
            variants.append(dict(name=name,single=True,steps=pack(z['trace'][b,i],station,op)))
    return dict(name=f'{identity} 号 · 稳定童年',note=note,at=example,variants=variants)


def groups():
    with (OUT/'summary.csv').open(encoding='utf-8-sig') as f:
        primary={(r['group'],r['mode'],r['metric']):r for r in csv.DictReader(f) if r['outcome']=='both'}
    with (ONE/'summary.csv').open(encoding='utf-8-sig') as f:
        native={r['group']:r for r in csv.DictReader(f) if r['metric']=='minutes'}
    for g,label in [('old','原三批'),('26505','新批 26505'),*[ (s,s) for s in ('26219','26227','26303','26404')]]:
        rows=[]
        for m,l in zip(MODES,LABELS):
            r={k:float(primary[g,m,k]['mean']) for k in ('minutes','finished','consecutive','resume','lead')}
            rows.append(dict(name=l,delta=r.pop('lead'),**r))
        a={k:float(v) for k,v in native[g].items() if k not in ('group','metric')}
        message=(f"撤掉双花的机会比例，把一根手柄放回她原来的动作里。正常时每周平均摇 {a['working']:.2f} 分钟，"
                 f"卡住时 {a['blocked']:.2f} 分钟。配对差 {a['delta']:+.2f} 分钟，95% 区间 [{a['low']:.2f}, {a['high']:.2f}]。")
        yield dict(name=label,n=int(a['paths']),rows=rows,native=message)


if __name__=='__main__':
    cases=[actor(12301,609,295,1,'609 号在第 82 天上午遇到饭点。试着在同一刻切换等机会和宽限一刻，看她何时去找果子。'),
           actor(12908,88,373,0,'88 号在第 82 天晚上准备吃饭。切换等机会和宽限一刻，看看入睡前最后十分钟发生了什么。')]
    data=dict(cases=cases,groups=list(groups()))
    page=(HERE/'view.html').read_text(encoding='utf-8')
    assert page.count('__DATA__')==1
    (OUT/'伊甸园-002E.html').write_text(page.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')
