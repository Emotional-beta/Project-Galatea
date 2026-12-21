"""Aggregate by independent notebook, keeping unfamiliarity and first success separate."""
from visits import OUT, read, write
from effects import readings
from freeplay import decode
from first_study import FIRM
from evidence03 import group, select, uncertainty
import numpy as np
import json
from collections import Counter

BASE=OUT/'cross'


def main():
    tests=read(BASE/'exam.csv')
    logs=group(read(BASE/'practice.csv'),'key')
    interrogations=group(read(BASE/'signals.csv'),'key')
    people=group(tests,'key')
    assert len(logs)==len(interrogations)==len(people)==96
    summary=[]
    pairs=[]
    report=[]
    for key,rs in people.items():
        assert len(rs)==8 and len(logs[key])==36
        practice=[decode(r) for r in logs[key]]
        observed=readings(practice)
        pairs_seen={t[0].before[:2] for t in practice}
        assert len(pairs_seen)==3
        questions=interrogations[key]
        active,same=questions[0],questions[2]
        assert active['button']==same['button']
        for d in questions:
            assert (int(d['first']),int(d['second'])) not in pairs_seen
            assert (int(d['warm']),int(d['lamp']),int(d['touch']))!=FIRM
        for r in rs:
            assert int(r['prior'])==int(FIRM in observed)
            assert int(r['hand3_seen'])==int(any(t[2]==3 for t in observed))
            assert int(r['residual'])==0
            for name in ('active','same_button','random_probe','pooled','shuffled','chance'):
                if not r[name]:
                    assert r['group']=='known'
                    continue
                trace=json.loads(r[name+'_steps'])
                assert int(r[name])==int(tuple(trace[-1][2][3:])==FIRM)
                assert (tuple(trace[0][0][:2]) in pairs_seen)==(r['group']=='known')
        assert [r['seed'] for r in select(rs,group='known')]==[r['seed'] for r in select(rs,group='new')]
    fresh=select(tests,group='new',prior=0)
    selected_keys=set(group(fresh,'key'))
    report.append('no first result: '+str(len(selected_keys))+'/96')
    report.append('question operations: '+str(Counter(int(interrogations[k][0]['operation']) for k in selected_keys)))
    for condition,rows in [('never',select(tests,prior=0)),('no_hand3',select(tests,hand3_seen=0)),
                           ('saw_hand3_only',select(tests,prior=0,hand3_seen=1)),('prior',select(tests,prior=1))]:
        if not rows:
            continue
        for label in ('new','known'):
            cohort=select(rows,group=label)
            by_person=group(cohort,'key')
            assert all(len(x)==4 for x in by_person.values())
            names=['active','shuffled','chance']
            if label=='new':
                names[1:1]=['same_button','random_probe','pooled']
            scores={}
            for m in names:
                hits=np.array([sum(int(r[m]) for r in by_person[k]) for k in sorted(by_person,key=int)])
                scores[m]=hits
                summary.append(dict(cohort=condition,stock=label,method=m,people=len(hits),trials=len(cohort),
                                    hits=int(hits.sum()),once=int((hits>0).sum()),twice=int((hits>=2).sum()),
                                    planned_hits=sum(1 for r in cohort if r[m]=='1' and r[m+'_fallback']=='0')))
            for other in names[1:]:
                for metric,x,y in [('rate',scores['active']/4,scores[other]/4),
                                   ('twice',(scores['active']>=2)*1.,(scores[other]>=2)*1.)]:
                    d=uncertainty(x-y)
                    pairs.append(dict(cohort=condition,stock=label,comparison=other,metric=metric,**d))
            report.append(f'{condition} {label} | {len(by_person)} people, {len(cohort)} trials')
            for r in summary[-len(names):]:
                report.append(f"{r['method']} {r['hits']} (planned {r['planned_hits']}), "
                              f"once {r['once']}, twice {r['twice']}")
            if condition=='never':
                for d in pairs:
                    if d['cohort']==condition and d['stock']==label and d['metric']=='rate':
                        report.append(f"{d['comparison']} {d['difference']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    write(BASE/'rates.csv',summary)
    write(BASE/'contrasts.csv',pairs)
    data='\n'.join(report)+'\n'
    print(data)
    (BASE/'report.txt').write_text(data,encoding='utf8')


if __name__=='__main__':
    main()
