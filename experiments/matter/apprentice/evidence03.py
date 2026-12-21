"""Summarize printed records only. Resample whole independent histories, not test cards."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import numpy as np
from collections import defaultdict,Counter

BASE=Path(__file__).resolve().parent/'results'


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        out=list(csv.DictReader(f))
    assert all(int(v)==0 for r in out for k,v in r.items() if k.endswith('residual'))
    return out


def write(path,data):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def select(rs,**filters):
    return [r for r in rs if all(r[k]==str(v) for k,v in filters.items())]


def group(rows,key):
    out=defaultdict(list)
    for row in rows:
        out[row[key]].append(row)
    return out


def col(rs,field):
    return np.array([float(r[field]) for r in rs])


def avg(rs,field):
    return float(col(rs,field).mean())


def diff_by_history(a,b,field,second=None):
    second=second or field
    def keys(data):
        seq=[(int(d['subject']), int(d['card'])) for d in data]
        assert len(seq)==len(set(seq))
        return seq
    assert keys(a)==keys(b)
    x={int(s):rs for s,rs in group(a,'subject').items()}
    y={int(s):rs for s,rs in group(b,'subject').items()}
    assert set(x)==set(y)
    return np.array([avg(x[s],field)-avg(y[s],second) for s in sorted(x)])


def uncertainty(values):
    assert len(values) and np.isfinite(values).all()
    g=np.random.default_rng([73023,len(values)])
    means=values[g.integers(len(values),size=(5000,len(values)))].mean(axis=1)
    low,high=np.percentile(means,[2.5,97.5])
    return dict(difference=float(values.mean()),lo=float(low),hi=float(high),
                better=int(sum(values>1e-10)),worse=int(sum(values< -1e-10)),n=len(values))


def print_diff(m,stats):
    return f'{m} {stats["difference"]:+.4f} [{stats["lo"]:+.4f}, {stats["hi"]:+.4f}]'


def controlled(base,panel=False):
    choices=rows(base/('exam.csv' if panel else 'choices.csv'))
    n=32 if panel else 64
    assert len(choices)==n*16*7*2
    main='route' if panel else 'memory'
    report=[]
    estimates=[]
    contrasts=[]
    for stock in ('move','grow','shift','all'):
        view=choices if stock=='all' else select(choices,stock=stock)
        for use in ('firm','soft'):
            by_method=group(select(view,use=use),'method')
            personal=by_method[main]
            detail=[]
            for method,block in by_method.items():
                stats=dict(stock=stock,use=use,method=method,n=len(block),
                           hits=int(col(block,'hit').sum()),rate=avg(block,'hit'))
                measures=('ever','length','new_buttons','fallback','warm','altered') if panel else ('power_total','nearest')
                for k in ('lamp','touch','novel',*measures):
                    stats[k]=avg(block,k)
                estimates.append(stats)
                if method==main:
                    continue
                d=uncertainty(diff_by_history(personal,block,'hit'))
                contrasts.append(dict(stock=stock,use=use,comparison=method,outcome='hit',**d))
                detail.append(print_diff(method,d))
                if panel and method in ('order','last'):
                    anytime=uncertainty(diff_by_history(personal,block,'hit','ever'))
                    contrasts.append(dict(stock=stock,use=use,comparison=method,outcome='ever',**anytime))
                    detail.append(print_diff(method+'_ever',anytime))
            report.append(stock+' '+use+' '+str(len(personal))+' '+', '.join(
                 k+'='+str(int(col(b,'hit').sum())) for k,b in by_method.items()))
            if stock=='shift':
                report.extend(detail)
                if panel:
                    new=[x for x in personal if x['hit']=='1' and x['new_buttons']=='1']
                    novel=[x for x in personal if x['hit']=='1' and x['novel']=='1']
                    nofallback=[x for x in personal if x['hit']=='1' and int(x['fallback'])==0]
                    report.append(f'new key sequences {len(new)}, new full actions {len(novel)}, '
                                  f'no random fallback {len(nofallback)}, '
                                  f'mean steps {avg(personal,"length"):.3f}')
                    for m in ('last','order'):
                        paired=[(x,y) for x,y in zip(personal,by_method[m],strict=True)
                                if y['altered']=='1']
                        report.append(f'{m} changed {len(paired)}, hits before '
                                      f'{sum(int(x["hit"]) for x,y in paired)}, '
                                      f'after {sum(int(y["hit"]) for x,y in paired)}, '
                                      f'ever {sum(int(y["ever"]) for x,y in paired)}')
                else:
                    no_match=select(personal,matching=0)
                    report.append(f'mean power {avg(personal,"power_total"):.3f}, nearest '
                                  f'{avg(personal,"nearest"):.3f}, no exact cue success '
                                  f'{int(col(no_match,"hit").sum())}/{len(no_match)}')
        both=select(view,method=main)
        report.append('both uses '+str(int(sum(col(select(both,use='firm'),'hit')*
                                                  col(select(both,use='soft'),'hit')))))
    write(base/'rates.csv',estimates)
    write(base/'contrasts.csv',contrasts)
    if not panel:
        predictions=rows(base/'predictions.csv')
        for age,block in group(predictions,'age').items():
            report.append(f'age {age} Brier {avg(block,"brier"):.5f} lamp {avg(block,"correct"):.5f}')
        report.append(print_diff('Brier before-after',uncertainty(diff_by_history(
            select(predictions,age=0),select(predictions,age=160),'brier'))))
        props=rows(base/'properties.csv')
        report.append(f'different hand {sum(col(props,"distinguishable")):.0f}, '
                      f'right {sum(col(props,"right")):.0f}, picked rows {sum(col(props,"chose_first")):.0f}/{len(props)}')
    else:
        seq=Counter(r['action_codes'] for r in select(choices,method='route',stock='shift',hit=1))
        report.append('most used successful sequences '+str(seq.most_common(10)))
    return report


def living(base,panel=False):
    r=rows(base/('exam.csv' if panel else 'choices.csv'))
    people=rows(base/'summary.csv')
    m='route' if panel else 'memory'
    logs=[]
    out=[]
    days=sorted(set(int(x['day']) for x in r))
    for day in days:
        subset=select(r,day=day)
        for person in people:
            block=select(subset,subject=person['branch'],method=m)
            assert len(block)==32
            xx=dict(subject=person['branch'],id=person['id'],arm=person['arm'],day=day,
                    visits=block[0]['visits'])
            xx.update({goal:int(col(select(block,use=goal),'hit').sum()) for goal in ('firm','soft')})
            xx['both']=sum(int(a['hit'])*int(b['hit']) for a,b in zip(
                select(block,use='firm'),select(block,use='soft'),strict=True))
            out.append(xx)
        for use in ('firm','soft'):
            arms=group(select(subset,use=use),'method')
            logs.append(f'day {day} {use} /128 '+', '.join(
                k+'='+str(int(col(b,'hit').sum())) for k,b in arms.items()))
    write(base/'progress.csv',out)
    return logs


def summarize(panel=False):
    folder=BASE/'panel' if panel else BASE
    report=controlled(folder/'controlled',panel)+living(folder/'lives',panel)
    text='\n'.join(report)+'\n'
    (folder/'report.txt').write_text(text,encoding='utf-8')
    print(text)


if __name__=='__main__':
    import sys
    summarize('--panel' in sys.argv)
