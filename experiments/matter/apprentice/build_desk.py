"""Package the eight personal histories with a live, offline trial desk."""
from pathlib import Path
import csv
import json

HERE=Path(__file__).resolve().parent
BASE=HERE/'results/lives'
KILN=HERE.parent/'kiln'
SITES=['西北果园','东南果园','西北远园','东南远园']
ARMS={'stable':'稳定可控','change':'反复改变','replay':'跟随配餐'}
NAMES={'move':'移动接缝','grow':'放大片材','shift':'放大并换锁角行'}


def read(path):
    with path.open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def ints(r,fields):
    return {field:int(r[field]) for field in fields.split()}


def hand(r):
    return ints(r,'turn row power row2 power2')


def record(r):
    t=int(r['tick'])
    clock=(t%144*10+480)%1440
    return dict(day=t//144+1,time=f'{clock//60:02}:{clock%60:02}',
                site=SITES[int(r['site'])],n=int(r['size']),cut=int(r['line']),
                **ints(r,'first second texture'),**hand(r),
                lamp=int(r['light']),touch=int(r['hand']))


def extract():
    data=[]
    exam={(int(r['subject']),int(r['day']),int(r['card']),r['use']):r
          for r in read(BASE/'choices.csv') if r['method']=='memory'}
    assert len(exam)==8*4*16*2
    for p in read(BASE/'summary.csv'):
        who=int(p['branch'])
        entries=[]
        stages=[]
        for day in (254,282,310,338):
            entries.extend(record(r) for r in read(BASE/str(who)/f'day{day}.csv'))
            cards=[]
            for j in range(16):
                r=exam[who,day,j,'firm']
                assert int(r['visits'])==len(entries)
                card=dict(grain=r['grain'],stock=NAMES[r['stock']],
                          **ints(r,'n cut a b seed first second texture'))
                for use in ('firm','soft'):
                    actual=exam[who,day,j,use]
                    assert all(actual[k]==r[k] for k in ('seed','n','cut','a','b','grain'))
                    card[use]=dict(**hand(actual),**ints(actual,'lamp touch'))
                cards.append(card)
            stages.append(dict(day=day,count=len(entries),cards=cards))
        assert len(entries)==int(p['visits'])
        data.append(dict(name=p['id']+' 号 · '+ARMS[p['arm']],stages=stages,entries=entries))
    return dict(people=data)


def build():
    template=(HERE/'desk.template.html').read_text(encoding='utf-8')
    parts=dict(ENGINE=(KILN/'workshop.js').read_text(encoding='utf-8'),
               MEASURE=(KILN/'measure.js').read_text(encoding='utf-8'),
               BENCH=(HERE/'table.js').read_text(encoding='utf-8'),
               DATA=json.dumps(extract(),ensure_ascii=False,separators=(',',':')))
    for name,content in parts.items():
        marker=f'/*__{name}__*/'
        assert template.count(marker)==1 and '</script>' not in content.lower()
        template=template.replace(marker,content)
    dest=HERE/'results'/'学徒手记.html'
    dest.write_text(template,encoding='utf-8')
    print(dest.name,dest.stat().st_size)


if __name__=='__main__':
    build()
