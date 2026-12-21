"""Paired transfer contrasts, plus a separate reanalysis of the earlier 142 misses."""
from collections import Counter
from evidence03 import rows, write, group, avg, uncertainty, diff_by_history, select, BASE
from freeplay import decode
from sequence import Command
from inquiry import Inquiry

ROOT=BASE/'probe'


def hits(block):
    return sum(int(r['hit']) for r in block)


def summarize(natural=False):
    folder=ROOT/'natural' if natural else ROOT
    trials=rows(folder/'signals.csv')
    exam=rows(folder/'exam.csv')
    lines=[]
    n=128 if natural else 64
    books=group(rows((BASE/'panel'/'controlled' if natural else ROOT)/'practice.csv'),'key')
    assert len(trials)==2*n
    for name,cases in group(trials,'method').items():
        op=Counter(int(r['operation']) for r in cases)
        lines.append(f'{name} | expected bits {avg(cases,"gain"):.4f} | '
                     f'mirror heat cool wait {[op[i] for i in range(4)]}')
    for row in select(trials,method='active'):
        # Check the proposed question using only lived, visible observations.
        omitted=int(row['first']),int(row['second'])
        history=[decode(r) for r in books[row['key']]]
        others=[p for p in history if p[0].before[:2]!=omitted]
        if not natural:
            assert len(history)==len(others)==160
        learner=Inquiry(others,12,6)
        cmd=Command(*(int(row[k]) for k in Command._fields))
        assert cmd==learner.propose()
        assert abs(learner.expected_gain(cmd)-float(row['gain']))<1e-9
    stats=[]
    for use,rs in group(exam,'use').items():
        methods=group(rs,'method')
        out=methods['active']
        assert len(out)==(256 if natural else 512)
        lines.append(f'{use} /{len(out)} '+', '.join(f'{name}={hits(block)}' for name,block in methods.items()))
        for name,block in methods.items():
            assert all(all(a[k]==b[k] for k in ('seed','cut','n','a','b','card','subject'))
                       for a,b in zip(out,block,strict=True))
            if name=='active':
                continue
            d=uncertainty(diff_by_history(out,block,'hit'))
            stats.append(dict(use=use,comparison=name,**d))
            lines.append(f"{name} {d['difference']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] "
                         f"better/worse {d['better']}/{d['worse']}")
        no=select(out,has_precedent=0)
        lines.append(f'no goal experience anywhere in other contexts {hits(no)}/{len(no)}')
        if natural:
            prior=rows(BASE/'panel'/'controlled'/'paths.csv')
            old={(r['subject'],r['card']):r for r in prior if r['use']==use and r['stock']=='shift'}
            for criterion in ('prior_matching','prior_any'):
                absent={k for k,r in old.items() if r[criterion]=='0'}
                def restricted(block):
                    return [r for r in block if (r['subject'],r['card']) in absent]
                lines.append(f'previous {criterion}=0 /{len(absent)} old={hits([old[k] for k in absent])}, '+
                             ', '.join(f'{m}={hits(restricted(block))}' for m,block in methods.items()))
        else:
            chosen=select(out,hit=1)
            planned=select(chosen,fallback=0)
            lines.append(f'no fallback among wins {len(planned)}/{len(chosen)}')
            per_use={(r['subject'],r['card']):int(r['hit']) for r in out}
            if use=='firm':
                firm=per_use
            else:
                lines.append('both on same stock '+str(sum(firm[k]*x for k,x in per_use.items())))
    write(folder/'contrasts.csv',stats)
    data='\n'.join(lines)+'\n'
    print(data)
    (folder/'report.txt').write_text(data,encoding='utf-8')


if __name__=='__main__':
    import sys
    summarize('--natural' in sys.argv)
