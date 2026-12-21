"""Separate remembered episodes, new button strings, order effects and fallback."""
from collections import defaultdict
from panel_study import ROOT, objective, evidence, past_successes
from freeplay import decode
from visits import read, write

USES=('firm','soft')


def audit(study):
    folder=ROOT/study
    log=defaultdict(list)
    if study=='controlled':
        for r in read(folder/'practice.csv'):
            log[int(r['key'])].append(decode(r))
    else:
        for i in range(8):
            for d in (394,450):
                log[i].extend(decode(r) for r in read(folder/str(i)/f'day{d}.csv'))
    cases=defaultdict(dict)
    for r in read(folder/'exam.csv'):
        if study=='controlled' or r['day']=='450':
            cases[int(r['subject']),int(r['card']),r['use']][r['method']]=r
    records=[]
    memories={i:evidence(episodes) for i,episodes in log.items()}
    for (who,j,use),methods in cases.items():
        source=methods['route']
        route=decode(source)
        old=log[who]
        ok=objective(use)
        paths=past_successes(old,route[0].before,ok)
        assert bool(paths)==(int(methods['copy']['fallback'])==0)
        hits=[int(methods[m]['hit']) for m in ('route','mispair','random','copy')]
        controls=[int(methods[m]['ever']) for m in ('order','last')]
        moves,buttons=memories[who]
        seq=tuple(x.move for x in route)
        unseen=int(tuple(m.button for m in seq) not in buttons)
        assert unseen==int(source['new_buttons']) and int(seq not in moves)==int(source['novel'])
        assert all(x.after==y.before for x,y in zip(route,route[1:]))
        assert hits[0]==int(ok(route[-1].after))
        last=tuple(x.move for x in decode(methods['last']))
        assert sorted(seq)==sorted(last) and seq[-1]==last[-1]
        eligible=not int(source['fallback']) and unseen
        joint=eligible and hits[0] and not controls[1]
        prior_any=sum(any(ok(x.after) for x in p) for p in old)
        raw={k:source[k] for k in ('stock','visits','action_codes','wiring','length','fallback')}
        records.append(dict(subject=who,card=j,use=use,**raw,prior_matching=len(paths),
                            prior_any=prior_any,hit=hits[0],mispair=hits[1],random=hits[2],
                            copy=hits[3],order_ever=controls[0],last_ever=controls[1],
                            new_buttons=unseen,new_motions=int(seq not in moves),
                            all_planned=int(not int(source['fallback'])),
                            joint=int(joint),joint_no_copy=int(joint and not hits[3]),
                            last_buttons_changed=int([m.button for m in seq]!=[m.button for m in last])))
    write(folder/'paths.csv',records)
    lines=[]
    for stock in ('shift','all'):
        for use in USES:
            rows=[r for r in records if r['use']==use and (stock=='all' or r['stock']==stock)]
            lines.append(f'{study} {stock} {use} /{len(rows)}')
            for name,block in [('all',rows),
                               ('no matched precedent',[r for r in rows if not r['prior_matching']]),
                               ('no success at all',[r for r in rows if not r['prior_any']]),
                               ('new buttons and zero fallback',[r for r in rows if r['new_buttons'] and r['all_planned']])]:
                lines.append(f'{name}: {len(block)} | '+', '.join(f'{k}={sum(r[k] for r in block)}' for k in
                            ('hit','mispair','random','copy','last_ever','joint','joint_no_copy')))
            joint=[r for r in rows if r['joint']]
            lines.append(f"joint subjects {len(set(r['subject'] for r in joint))}, "
                         f"last buttons changed {sum(r['last_buttons_changed'] for r in joint)}")
    return lines


if __name__=='__main__':
    report='\n'.join(audit('controlled')+audit('lives'))+'\n'
    print(report)
    (ROOT/'paths.txt').write_text(report,encoding='utf8')
