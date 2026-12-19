"""Personal scenes from the stable and following-meals branches, never in the estimates."""
from pathlib import Path
import json
import csv
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study import OUT, COURSE, DAY, CFG, w, ANSWERS, np
from learner import P, K, CUTOFF

HERE = Path(__file__).resolve().parent
SITE = ['西北果园','东南果园','西北远园','东南远园']
HISTORY = dict(stable='稳定童年',replay='跟随配餐',change='反复改变')
HAND = ['碰花圃','转动有水的水轮','转动空水轮','拨风铃','摆卵石']
PHASE = ['空土','种子','嫩芽','花苞','盛开','枯花']
DISPLAY = {'net':'fade','open':'open','lookup':'last','plain':'online','uniform':'uniform'}


def stamp(t):
    day,slot = divmod(int(t),DAY)
    return f'第 {day+1} 天 {(slot//6+8)%24:02}:{slot%6}0'


def soil(x):
    return ('湿土' if int(x)>=6 else '干土')+'·'+PHASE[int(x)%6]


def compact(page):
    x,e,y = [int(page[z]) for z in ('old','event','new')]
    use = (HAND[e] if e<5 else ('半日后见雨' if e==6 else '半日后未见雨'))
    return SITE[page['site']]+'　'+soil(x)+' → '+use+' → '+soil(y)


def episode(arm,day,title,story,detail,expected):
    with np.load(COURSE/f'run-{arm}-12301.npz') as d:
        assert list(d['ids'])==[609]
        p = d['pages']
        i, = np.flatnonzero((p['end']==(day-1)*DAY)&(d['flags']==1))
        e = p[i]
        ref = int(d['refs'][i])
        night = int(e['night'])-1
        t,size = map(int,d['onset'][night])
        draws = d['draws'][night,2]
        answers = {k:int(d['pred'][i,ANSWERS.index(v)]) for k,v in DISPLAY.items()}
    assert int(e['origin']) < t < e['end'] and size==i
    assert int(e['site'])==1 and len(draws)==K and (draws<size).all()
    assert (int(e['old']),int(e['new']),*answers.values()) == expected
    sky = w.habitat.WEATHER[w.habitat.weather_at(int(e['end'])-w.f.BASE)]
    if ref<0:
        match = '备忘录里还没有这一搭配。只查旧例会猜花况没变。'
    else:
        prior = p[ref]
        age = int(e['night']-prior['night'])
        change = '仍可直接取用' if age<=CUTOFF else '已超出十四次睡眠的近期范围'
        match = f'上次相同搭配记在{stamp(prior["end"])}，结果是{soil(prior["new"])}。相隔 {age} 次睡眠，{change}。'
    count = np.bincount(draws,minlength=size)
    notes = [dict(when=stamp(note['end']),what=compact(note),repeat=int(count[j]))
             for j,note in enumerate(p[:size])]
    return dict(name='609 号',history=HISTORY[arm],title=title,story=story,detail=detail,day=day,
                site=SITE[e['site']],sky=sky,anchor=stamp(e['origin']),time=stamp(e['end']),
                old=int(e['old']),actual=int(e['new']),**answers,pages=size,
                study=K,older=int((p['night'][draws]<night).sum()),weights=P,
                match=match,notes=notes,asleep=stamp(t),source=arm,record=int(i))


def report():
    cases = [
        episode('stable',359,'五十二次睡眠以前',
          '九点五十分，土是干的，枝头有一枚花苞。再过十分钟她就要入睡。下次再看这里，恰好会遇上雨。',
          '花开了。网络还在猜花苞。把查阅范围放宽，能翻到第 307 天的一页。那天清晨也是雨，花开了。',
          (3,4,3,3,4,3,3)),
        episode('replay',359,'换一种童年，同一个早晨',
          '这一次，609 号从小跟随配餐长大。睡前时刻、干土、花苞和清晨的雨都相同。她自己留下的是另一册经历。',
          '这条经历里，合上备忘录也答对了。她第 334 天见过相同搭配。两种童年的许多经历都不同，无法把差别只归给那一页。',
          (3,4,4,4,4,3,3)),
        episode('stable',362,'她睡着时下过雨',
          '睡前又是干土上的花苞。明早八点天会放晴。这次她能想起十一轮睡眠前的一页，那里也是干土、花苞、眼下没下雨。',
          '夜里零点下了雨，四点放晴。花已打开。上次相同搭配时它仍是花苞。睡前和早上的两眼看不到中间这场雨。',
          (3,4,3,3,3,3,4)),
        episode('stable',365,'昨晚她亲手浇过水',
          '晚上九点十分，她碰了花圃。土从干变湿，还是一株嫩芽。十点二十分她最后看了一眼，十分钟后入睡。',
          '早上八点，嫩芽变成花苞。只在白天学一遍的网络仍答嫩芽。两种整夜重温策略都答对，近期也有相同例子。',
          (8,3,3,3,3,2,3)),
        episode('stable',366,'没有相同旧页的那一题',
          '晚上九点四十分，609 号把花苞下的土浇湿。十分钟后，湿土和花苞一同留在睡前记录里。第二天还会下雨。',
          '她第一次遇到“湿土花苞、跨过半日、眼下有雨”这组输入。网络答对了盛开和干土。第一次遇见的其他组合里，她也会猜错。',
          (9,4,4,4,9,3,4))]
    with (OUT/'rates.csv').open(encoding='utf-8-sig') as f:
        rates = {z['model']:z for z in csv.DictReader(f)
                 if z['group']=='all' and z['test']=='morning3'}
    metrics = [dict(label=key,value=f'{float(rates[k]["percent"]):.2f}%',note=note) for k,key,note in (
        ('online','白天学一遍','睡着后不再练习'),
        ('fade','夜间重温，合上备忘录','每晚抽 16 次，旧页逐渐少抽'),
        ('full','相同网络，查阅全部旧页','用最近一次同类结果，找不到再问网络'))]
    doc = dict(title='合上备忘录以后',days=CFG['days'],metrics=metrics,cases=cases,
               scope=f"最后 28 天，{int(rates['fade']['n']):,} 次晨间预测")
    src = (HERE/'view.html').read_text(encoding='utf8')
    assert src.count('__DATA__')==1
    dst = OUT/'伊甸园-002I.html'
    dst.write_text(src.replace('__DATA__',json.dumps(doc,ensure_ascii=False,separators=(',',':'))),
                   encoding='utf8')
    w.write_csv(OUT/'scenes.csv',[{k:v for k,v in row.items() if k!='notes'} for row in cases])
    print([(row['day'],row['record'],row['older']) for row in cases],dst.stat().st_size)


if __name__=='__main__':
    report()
