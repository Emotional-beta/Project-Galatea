"""A first result on a never-supplied pair. One trial before learning the use."""
from visits import OUT, observe, read, write, stream
from probe_practice import heldout, supplies
from probe_study import diagnose
from effects import Effects, readings
from first_study import FIRM, BUDGET
from freeplay import enter, Explorer, decode, LIMIT
from sequence import mispair
from aims import attempt
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from functools import partial
from time import perf_counter
from itertools import islice
import json

BASE=OUT/'cross'
CACHE=OUT/'work'/'cross'
KEYS=range(5000,5096)


def plans(key,book,pair,weights):
    v=observe(12,6,*pair,'rows',key)
    marks=v.first,v.second
    policies={}
    estimates={}
    for label,p in weights.items():
        _,score,policy=Effects(book,marks,relevance=p).plan([FIRM],LIMIT)
        estimates[label]=score
        policies[label]=policy
    # Keep the choice of probe and material weights. Damage only the transition record.
    mixed=mispair(book,stream(92,key,*marks))
    _,score,policy=Effects(mixed,marks,relevance=next(iter(weights.values()))).plan([FIRM],LIMIT)
    estimates['shuffled']=score
    policies['shuffled']=policy
    policies['chance']={}
    estimates['chance']=0.
    return dict(target=FIRM,pair=marks,policies=policies,estimates=estimates)


def job(key,resume):
    folder=CACHE/str(key)
    files=[folder/(name+'.csv') for name in ('practice','signals','exam')]
    if resume and all(p.is_file() for p in files):
        data=[read(p) for p in files]
        assert [len(rows) for rows in data]==[BUDGET,3,8]
        assert all(int(r['key'])==key for rows in data for r in rows)
        return data
    explorer=Explorer()
    training=[]
    omitted=heldout(key)
    for i,cut,a,b,seed in islice(supplies(key),BUDGET):
        _,r=enter(key,i,explorer)
        assert (r['a'],r['b'])==(a,b)!=omitted and (r['cut'],r['seed'])==(cut,seed)
        training.append(r)
    book=[decode(r) for r in training]
    known=readings(book)
    seen=sorted(set((r['a'],r['b']) for r in training))
    assert len(seen)==3
    prior=seen[int(stream(96,key).integers(len(seen)))]
    weights,details=diagnose(key,omitted,book)
    more,random_dials=diagnose(key,omitted,book,retune=True)
    weights.update(same_button=more['same_button'])
    details+=random_dials
    assert details[0]['button']==details[-1]['button']
    assert all((d['warm'],d['lamp'],d['touch'])!=FIRM for d in details)
    order={k:weights[k] for k in ('active','same_button','random_probe','pooled')}
    out=[]
    for group,pair,mass in [('new',omitted,order),('known',prior,{'active':None})]:
        plan=plans(key,book,pair,mass)
        assert bool([p for p in book if p[0].before[:2]==plan['pair']])==(group=='known')
        for j,cut in enumerate([4,6,10,12]):
            seed=int(stream(97,key,j).integers(1,2**31))
            datum=dict(key=key,card=j,group=group,a=pair[0],b=pair[1],cut=cut,seed=seed,
                       prior=int(FIRM in known),hand3_seen=int(any(z[2]==3 for z in known)),
                       residual=0)
            for method in ('active','same_button','random_probe','pooled','shuffled','chance'):
                if method not in plan['policies']:
                    result={'hit':'','fallback':''}
                    path=[]
                else:
                    local=dict(plan,policies={'hit':plan['policies'][method]})
                    path,result=attempt(key,local,16,cut,*pair,seed,'shift')
                    assert result['residual']==0 and result['hit']==int(path[-1].after[3:]==FIRM)
                datum[method]=result['hit']
                datum[method+'_fallback']=result['fallback']
                datum[method+'_forecast']=plan['estimates'].get(method,'')
                datum[method+'_steps']=json.dumps(path,separators=(',',':')) if path else ''
            out.append(datum)
    for p,records in zip(files,(training,details,out),strict=True):
        temp=p.with_suffix('.tmp')
        write(temp,records)
        temp.replace(p)
    return [training,details,out]


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    data=[[],[],[]]
    start=perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,block in enumerate(pool.map(partial(job,resume=args.resume),KEYS),1):
            for table,partial_rows in zip(data,block,strict=True):
                table.extend(partial_rows)
            if i==1 or i%8==0:
                print(i,'of',len(KEYS),round(perf_counter()-start,1),flush=True)
    for name,table in zip(('practice','signals','exam'),data,strict=True):
        write(BASE/(name+'.csv'),table)
