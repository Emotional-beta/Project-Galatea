"""Post-hoc audit of the 609 stable branch, holding the 16 proposal sets fixed."""
from functools import lru_cache
from visits import OUT, stream, observe, read, write, event, run
from mind import Model, Move, choose, unseen, describe, kernel
from exam import USES, cards, as_move, DAYS
from build_desk import record
import numpy as np

BASE=OUT/'lives'
SUBJECT=1
REPEATS=24


def main():
    folder=BASE/str(SUBJECT)
    identity=read(folder/'summary.csv')[0]
    assert identity['arm']=='stable' and identity['id']=='609'
    key=int(identity['key'])
    history=[r for d in DAYS[:-1] for r in read(folder/f'day{d}.csv')]
    start=len(history)
    history+=read(folder/'day338.csv')
    total=len(history)
    book=[event(r) for r in history]
    target=USES['firm']
    problems=list(cards(key))
    views=[observe(c['n'],c['cut'],c['a'],c['b'],c['grain'],key) for c in problems]
    def candidates(k):
        return [unseen(v,book[:k],stream(23,key,j)) for j,v in enumerate(views)]
    pools=candidates(total)
    changed=sum(not np.array_equal(x,y) for x,y in zip(candidates(start),pools))
    finished=Model(book)
    distances=[kernel(describe(v,p,True),finished.x) for v,p in zip(views,pools)]
    ref={(int(r['visits']),int(r['card'])):r
         for r in read(BASE/'choices.csv') if int(r['subject'])==SUBJECT
         and r['method']=='memory' and r['use']=='firm'}
    lines=[]
    def note(*s):
        lines.append(' '.join(map(str,s)))
        print(lines[-1],flush=True)
    note('609 stable | entries',start,'to',total,'| proposal sets changed',changed)

    @lru_cache(None)
    def physical(j,move,seed):
        p=problems[j]
        out=run(p['n'],p['cut'],p['a'],p['b'],move,seed,grain=p['grain'])
        assert out.residual==0
        return out

    def evaluate(indices,omitted=0):
        idx=np.asarray(indices)
        model=Model([book[i] for i in idx])
        decisions=[]
        for j,p in enumerate(pools):
            pred=model.distribution(distances[j][:,idx])
            k=choose(pred,target)
            move=as_move(p[k])
            out=physical(j,move,problems[j]['seed'])
            if not omitted and len(idx) in (start,total):
                r=ref[len(idx),j]
                same=all(int(r[f])==step for f,step in zip(Move._fields,move))
                if len(idx)==total or not changed:
                    assert same and int(r['touch'])==out.touch and int(r['lamp'])==out.lamp
            decisions.append(dict(visits=len(idx),omitted=omitted,card=j,
                                  **move._asdict(),chosen=k,forecast=float(pred[k][target].sum()),
                                  lamp=out.lamp,touch=out.touch,k=out.k,
                                  hit=int(target[out.lamp,out.touch])))
        return decisions

    def hits(rows):
        return sum(r['hit'] for r in rows)

    def difference(x,y,field):
        return [a['card']+1 for a,b in zip(x,y) if b[field]>a[field]]

    chain={k:evaluate(range(k)) for k in range(start,total+1)}
    write(BASE/'turns.csv',[r for rows in chain.values() for r in rows])
    a,b=chain[start],chain[total]
    note('Fixed proposals, firm:',hits(a),'->',hits(b),'| lost cards',difference(b,a,'hit'),
         '| gained cards',difference(a,b,'hit'))
    omit=[]
    effects=[]
    for k in range(start+1,total+1):
        r=record(history[k-1])
        dropped=evaluate([i for i in range(total) if i!=k-1],omitted=k)
        omit.extend(dropped)
        old,new=chain[k-1],chain[k]
        effect=dict(entry=k,day=r['day'],time=r['time'],site=r['site'],lamp=r['lamp'],
                    touch=r['touch'],before=hits(old),after=hits(new),
                    lost=str(difference(new,old,'hit')),gained=str(difference(old,new,'hit')),
                    without=hits(dropped),recovered=str(difference(b,dropped,'hit')),
                    impaired=str(difference(dropped,b,'hit')))
        effects.append(effect)
        if hits(dropped)!=hits(b) or hits(new)!=hits(old):
            note('entry',k,r['day'],r['time'],'prefix',hits(old),'->',hits(new),
                 'without',hits(dropped),'recovered',effect['recovered'],'lost',effect['impaired'])
    write(BASE/'omit.csv',omit)
    write(BASE/'influence.csv',effects)
    # For each pair of frozen decisions, use the same 24 new draws; no retuning.
    repeats=[]
    for j in range(len(problems)):
        for i in range(REPEATS):
            seed=int(stream(60,key,j,i).integers(1,2**31))
            for day,row in ((310,a[j]),(338,b[j])):
                action=Move(*(row[f] for f in Move._fields))
                out=physical(j,action,seed)
                repeats.append(dict(card=j,draw=i,seed=seed,day=day,**action._asdict(),
                                    lamp=out.lamp,touch=out.touch,k=out.k,
                                    hit=int(target[out.lamp,out.touch])))
    write(BASE/'retest.csv',repeats)
    for j in range(len(problems)):
        if a[j]['chosen']!=b[j]['chosen']:
            note('Card',j+1,'new draws | 310,338:',
                 [hits([r for r in repeats if r['day']==t and r['card']==j])
                  for t in (310,338)],'/',REPEATS)
    note('All new draws | 310,338:',
         [hits([r for r in repeats if r['day']==t]) for t in (310,338)],'/',16*REPEATS)
    (BASE/'turning_point.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
