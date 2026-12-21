"""Embed replayable day-450 traces and the four-button workshop."""
from build_desk import ARMS, HERE, KILN, ints, read
import json

BASE=HERE/'results'/'panel'/'lives'
TRACKS=('route','last','copy')


def trace(row):
    seq=json.loads(row['steps'])
    assert len(seq)==int(row['length']) and all(x[2]==y[0] for x,y in zip(seq,seq[1:]))
    views=[seq[0][0][2:]]+[step[2][2:] for step in seq]
    assert views[-1][1:]==[int(row[k]) for k in ('warm','lamp','touch')]
    hit=[not w and l and (h==3 if row['use']=='firm' else h<2) for _,w,l,h in views]
    assert (int(row['hit']),int(row['ever']))==(int(hit[-1]),int(any(hit)))
    return dict(steps=[step[1] for step in seq],views=views,**ints(row,'hit ever new_buttons fallback'))


def extract():
    people=[]
    rank=[]
    exam={(int(r['subject']),int(r['card']),r['use'],r['method']):r
          for r in read(BASE/'exam.csv') if r['day']=='450' and r['method'] in TRACKS}
    assert len(exam)==8*16*2*len(TRACKS)
    for p in read(BASE/'summary.csv'):
        who=int(p['branch'])
        assert who==len(people)
        records=[r for day in [394,450] for r in read(BASE/str(who)/f'day{day}.csv')]
        assert len(records)==int(p['visits'])
        cards=[]
        for j in range(16):
            r=exam[who,j,'firm','route']
            card=dict(grain=r['grain'],wiring=r['wiring'],**ints(r,'n cut a b seed first second'))
            for u,use in enumerate(('firm','soft')):
                group={}
                for method in TRACKS:
                    t=exam[who,j,use,method]
                    assert all(r[k]==t[k] for k in ('seed','cut','a','b','wiring','grain','n'))
                    group[method]=trace(t)
                card[use]=group
            cards.append(card)
            for u,use in enumerate(('firm','soft')):
                a,b,c=(card[use][m] for m in TRACKS)
                assert sorted(a['steps'])==sorted(b['steps']) and a['steps'][-1]==b['steps'][-1]
                # Select a useful contrast for the opening page. Every case stays selectable.
                score=(a['hit'] and not a['fallback'] and not b['ever'],a['new_buttons'],
                       card['soft' if u==0 else 'firm']['route']['hit'],not c['hit'],
                       r['stock']=='shift',-len(a['steps']),-u,-who,-j)
                rank.append((score,[who,j,use]))
        people.append(dict(name=p['id']+' 号 · '+ARMS[p['arm']],count=len(records),
                           visits=sum(int(r['count']) for r in records),cards=cards))
    return dict(people=people,example=max(rank)[1])


def build():
    data=extract()
    template=(HERE/'panel.template.html').read_text(encoding='utf-8')
    engine='\n'.join(f.read_text(encoding='utf8') for f in
                     [KILN/'workshop.js',KILN/'measure.js',HERE/'table.js'])
    play=(HERE/'buttons.js').read_text(encoding='utf8')
    for name,content in dict(ENGINE=engine,PLAY=play,
                             DATA=json.dumps(data,ensure_ascii=False,separators=(',',':'))).items():
        marker=f'__{name}__'
        assert template.count(marker)==1 and '</script>' not in content.lower()
        template=template.replace(marker,content)
    dest=HERE/'results'/'四个无说明的按钮.html'
    dest.write_text(template,encoding='utf-8')
    who,j,use=data['example']
    p=data['people'][who]
    print(dest.name,dest.stat().st_size,'presses',sum(a['visits'] for a in data['people']))
    print(p['name'],j+1,use,p['cards'][j])


if __name__=='__main__':
    build()
