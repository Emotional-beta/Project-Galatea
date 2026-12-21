"""Assemble both separate day-394 continuations, including failures and abstentions."""
from visits import OUT, read, HERE, stream
from freeplay import decode, wiring
from effects import associations, readings
from build_desk import ARMS, SITES, KILN, ints
from refinement import Practice
from aims import make_plan
from sequence import random_press
import json


def target(r):
    return ''.join(map(str,json.loads(r['target']))) if r['target'] else ''


def load_mode(name,branch,book):
    folder=OUT/'aim'/name/str(branch)
    plans=[dict(pair=r['first']+r['second'],target=target(r),forecast=float(r['forecast']))
           for r in read(folder/'plans.csv')]
    trials=read(folder/'day450.csv')
    prior=readings(book)
    seen=prior.copy()
    runs=[]
    assert all(not p['target'] or tuple(map(int,p['target'])) not in prior for p in plans)
    for r in trials:
        ep=decode(r)
        if r['target']:
            sig=tuple(json.loads(r['target']))
            assert int(r['novel'])==int(sig not in seen)
            assert int(r['hit'])==int(ep[-1].after[3:]==sig)
            t=int(r['tick'])
            minute=(480+t%144*10)%1440
            cut=int(r['cut'])
            steps=[[e.move.button,cut+1+e.move.offset,e.move.power] for e in ep]
            views=[ep[0].before[2:]]+[e.after[2:] for e in ep]
            runs.append(dict(day=t//144+1,time=f'{minute//60:02}:{minute%60:02}',
                             site=SITES[int(r['site'])],pair=r['first']+r['second'],target=target(r),
                             cut=cut,steps=steps,views=views,
                             **{k:int(r[k]) for k in ('novel','hit','fallback','shuffled','chance')}))
        seen.update(readings([ep]))
    return dict(plans=plans,runs=runs,visits=len(trials))


def refinements():
    data=[]
    rules={(r['branch'],str(r['first'])+str(r['second'])):r
           for r in json.loads((OUT/'rules/rules.json').read_text(encoding='utf8'))
           if r['branch']}
    assert len(rules)==10
    skills={(r['branch'],r['pair']):r for r in read(OUT/'remember/skills.csv')}
    visits=read(OUT/'remember/uses.csv')
    assert len(visits)==286 and set(skills)==set(rules)
    def case_id(r):
        return r['branch'],r['source_i'],r['rep']
    scores={case_id(r):r for r in read(OUT/'refine/life_checks/cards.csv')}
    decisions={case_id(r):r for r in read(OUT/'refine/response/cards.csv') if r['group']=='life_checks'}
    assert set(scores)==set(decisions) and len(scores)==640
    for r in read(OUT/'refine/life_checks/retained.csv'):
        branch=r['branch']
        key=int(r['key'])
        pair=r['first']+r['second']
        rule=rules[branch,pair]
        learned=skills[branch,pair]
        personal=json.loads((OUT/'remember'/branch/'memory450.json').read_text(encoding='utf8'))['skills'][pair]
        assert personal['tree']==rule['tree'] and personal['demos']==rule['demo_ids']
        assert personal['first']==rule['examples_moves'][0]
        later=[]
        for trial in visits:
            if (trial['branch'],trial['pair'])!=(branch,pair):
                continue
            moment=int(trial['tick'])
            minute=(480+moment%144*10)%1440
            replay=dict(**ints(trial,'day cut hit first rule'),choice=trial['use'],
                        time=f'{minute//60:02}:{minute%60:02}',site=SITES[int(trial['site'])])
            for option in ('first','rule'):
                steps=json.loads(trial[option+'_steps'])
                replay[option+'Code']=''.join('ABCD'[m[0]] for _,m,_ in steps)
                replay[option+'Hand']=[v[-1] for _,_,v in steps]
                assert int(''.join(map(str,steps[-1][2][3:]))==rule['target'])==replay[option]
            assert replay[replay['choice']]==replay['hit']
            later.append(replay)
        assert len(later)==int(learned['trials']) and sum(v['hit'] for v in later)==int(learned['made'])
        record=next(row for row in read(OUT/'aim/coupled_lives'/branch/'day450.csv')
                    if row['i']==r['source_i'])
        revised=Practice(int(r['key']),record)
        assert (rule['key'],rule['target'],rule['demo_ids'][0])==(key,target(record),int(r['source_i']))
        assert rule['examples_moves'][0]==[list(m) for m in revised.arms[0]]
        winner=int(r['winner'])
        attempts=[row for row in read(OUT/'refine/lives'/branch/'day618.csv')
                  if row['source_i']==r['source_i']]
        assert len(attempts)==int(r['count'])==32
        assert [int(t['attempt']) for t in attempts]==list(range(1,33))
        marks=[int(t['hit']) for t in attempts]
        times=[int(t['tick'])//144+1 for t in attempts]
        history=[decode(v) for v in read(OUT/'panel/lives'/branch/'day394.csv')]
        plan=make_plan(key,history,tuple(map(int,pair)),coupled=True)
        assert plan['target']==revised.target
        policy={str(left)+'-'+''.join(map(str,state[2:])):action
                for (state,left),action in plan['policies']['hit'].items()}
        cards=[]
        for rep in range(64):
            idx=(branch,r['source_i'],str(rep))
            fixed,live=scores[idx],decisions[idx]
            assert all(fixed[c]==live[c] for c in ('a','b','cut','seed','feedback'))
            rng=stream(93,key,int(fixed['seed']))
            donor=decisions[branch,r['source_i'],live['donor_rep']]
            assert live['cut']==donor['cut'] and live['seed']!=donor['seed']
            cards.append(dict(**ints(fixed,'seed cut original retained feedback'),
                              **ints(live,'borrowed ever'),donor=json.loads(donor['commands']),
                              randomPress=[random_press(12,int(fixed['cut']),rng) for _ in range(8)]))
        # Start on a contrast when one exists, keeping every draw selectable.
        example=max(range(64),key=lambda i:(cards[i]['feedback']-cards[i]['retained'],
                                            -cards[i]['borrowed'],-cards[i]['original']))
        item=dict(person=int(branch),pair=pair,target=target(record),marks=marks,
                  days=times,winner=winner,cards=cards,policy=policy,example=example,rule=rule,
                  later=later,learned=int(learned['day']),
                  a=int(r['a']),b=int(r['b']),wiring=''.join(map(str,wiring(key))),
                  borrowed=sum(c['borrowed'] for c in cards),ever=sum(c['ever'] for c in cards),
                  start=revised.arms[0],finish=revised.arms[winner],
                  **{k:round(float(r[k])*64) for k in ('original','retained','feedback','random')})
        data.append(item)
    data.sort(key=lambda r:(not (r['person']==3 and r['pair']=='10'),r['person'],r['pair']))
    assert len(data)==10 and (data[0]['person'],data[0]['pair'])==(3,'10')
    timing=json.loads((OUT/'rules/when.json').read_text(encoding='utf8'))
    assert timing['first64']['short']==data[0]['rule']['hit']
    assert timing['fresh']['fixed']==max(timing['fresh']['by_wait'])
    data[0]['timing']=timing['fresh']
    return data


def extract():
    people=[]
    for person in read(OUT/'panel/lives/summary.csv'):
        branch=int(person['branch'])
        key=int(person['key'])
        assert len(people)==branch
        book=[decode(r) for r in read(OUT/'panel/lives'/str(branch)/'day394.csv')]
        hist=[[0]*4 for _ in range(4)]
        for episode in book:
            for e in episode:
                _,w,l,h=e.after[2:]
                hist[2*w+l][h]+=1
        weights=list(associations(book).values())
        modes=[load_mode(name,branch,book) for name in ('lives','coupled_lives')]
        people.append(dict(name=person['id']+' 号 · '+ARMS[person['arm']],count=len(book),
                           wiring=''.join(map(str,wiring(key))),hist=hist,weights=weights,modes=modes))
    for i,folder in enumerate(['lives','coupled_lives']):
        totals=read(OUT/'aim'/folder/'total.csv')[0]
        attempts=[r for p in people for r in p['modes'][i]['runs']]
        assert len(attempts)==int(totals['attempts'])
        for measure in ('hit','shuffled','chance'):
            assert sum(r[measure] for r in attempts)==int(totals[measure])
    comparisons={}
    for r in read(OUT/'aim/day398.csv'):
        seq=comparisons.setdefault(r['buttons'],[])
        assert int(r['rep'])==len(seq)-1 and int(r['residual'])==0
        seq.append(dict(views=json.loads(r['signals']),hit=int(r['hit'])))
    assert len(comparisons)==9 and all(len(r)==97 for r in comparisons.values())
    first=next(r for r in people[3]['modes'][0]['runs'] if r['hit'])
    assert (first['day'],first['time'])==(398,'10:00')
    assert [list(x) for x in first['views'][1:]]==comparisons['CBD'][0]['views']
    return dict(people=people,example=[3,0],comparisons=comparisons,practice=refinements())


def build():
    data=extract()
    page=(HERE/'first.template.html').read_text(encoding='utf-8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'))
    assert page.count('__DATA__')==1 and '</script>' not in payload.lower()
    dest=OUT/'第一次做成.html'
    engine='\n'.join(f.read_text(encoding='utf8') for f in
                     [KILN/'workshop.js',KILN/'measure.js',HERE/'table.js',HERE/'buttons.js',HERE/'takeover.js'])
    partial=(HERE/'takeover.partial.html').read_text(encoding='utf8')
    assert page.count('<footer>')==1 and '</script>' not in engine.lower()
    page=page.replace('<footer>',partial+'\n<footer>').replace('__DATA__',payload)
    page=page.replace('<script>const BOOK=', '<script>'+engine+'</script>\n<script>const BOOK=')
    dest.write_text(page,encoding='utf8')
    print(dest.name,dest.stat().st_size)


if __name__=='__main__':
    build()
