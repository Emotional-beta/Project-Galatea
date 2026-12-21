"""Score all assigned questions and all self-proposed trials, including abstention."""
from evidence03 import rows, select, avg, group, uncertainty, write, BASE
import numpy as np

ROOT=BASE/'aim'
METHODS=['hit','shuffled','literal','chance']


def tally(data):
    return ', '.join(k+'='+str(sum(int(r[k]) for r in data)) for k in METHODS)


def summarize(folder=ROOT):
    exam=rows(folder/'exam.csv')
    plans=rows(folder/'proposals.csv')
    lines=[]
    contrasts=[]
    selected=[]
    if any(r['kind']=='assigned' for r in exam):
        prior=select(exam,kind='assigned')
        assert len(prior)==24 and not any(int(r['prior']) for r in prior)
        lines.append(f'earlier no precedent {len(prior)}: '+tally(prior))
    fresh=select(exam,kind='early')
    for old in ('0','1'):
        firm=select(fresh,task='firm',firm_seen=old)
        if not firm:
            continue
        keys=group(firm,'subject')
        assert all(len(block)==12 for block in keys.values())
        lines.append(f'firm seen={old} {len(keys)} books /{len(firm)}: '+tally(firm))
        lines.append(f'hits with no fallback {len(select(firm,hit=1,fallback=0))}, '
                     f'books with at least one hit {len(group(select(firm,hit=1),"subject"))}')
        for k in METHODS[1:]:
            d=uncertainty(np.array([avg(rs,'hit')-avg(rs,k) for rs in keys.values()]))
            contrasts.append(dict(seen=old,comparison=k,**d))
            lines.append(f"{k}: {d['difference']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    if contrasts:
        write(folder/'contrasts.csv',contrasts)
    all_questions=select(plans,task='own')
    tasks=select(fresh,task='own')
    assert len(all_questions)==192 and all(not int(r['prior']) for r in all_questions)
    for p in all_questions:
        pairs=select(tasks,subject=p['subject'],a=p['a'],b=p['b'])
        assert len(pairs)==(4 if p['target'] else 0)
        selected.append({**p,**{k:sum(int(r[k]) for r in pairs) for k in METHODS}})
    write(folder/'questions.csv',selected)
    lines.append(f'own choices {len(tasks)//4}/192 proposals, {len(tasks)} trials: '+tally(tasks))
    for t,block in sorted(group(selected,'target').items()):
        lines.append(f'{t or "abstain"}: {len(block)} choices | '+tally(block))
    for k in METHODS:
        active=[r for r in selected if r[k]]
        multiple=[r for r in active if r[k]>=2]
        lines.append(f'{k} once {len(active)}/192 twice {len(multiple)}/192; '
                     f'books {len(group(active,"subject"))} and {len(group(multiple,"subject"))}')
    lines.append('no fallback among own wins '+str(len(select(tasks,hit=1,fallback=0))))
    report='\n'.join(lines)+'\n'
    print(report)
    (folder/'report.txt').write_text(report,encoding='utf8')


if __name__=='__main__':
    summarize()
