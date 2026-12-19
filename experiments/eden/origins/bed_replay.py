"""Physically replay one old bed at a time with a day of inputs suppressed."""
from replay import life
from world import DAY, D0, HERE, OUT, habitat, f, np
from chain_summary import truth, records, select, LIMIT
import json

SPECS=[(193,8,'三天前的花圃'),(157,5,'送水改变了花期'),(157,1,'另一回送水'),
       (125,1,'一次误判'),(205,8,'她没有认出来'),(221,9,'有多种必要条件')]


def pair(p,day,j,slot,code,record):
    lag,kind=divmod(code,4)
    d=day-D0-1
    omit_day=d-1-lag
    start=omit_day*DAY+int(p.first_touch[omit_day,j,kind])
    assert start==int(record[0]-1)
    end=d*DAY+slot
    state=np.repeat(p.state[start-1][None],2,axis=0).astype('i2')
    steps=[]
    def add(t,k,cut,action):
        steps.append(dict(day=D0+1+t//DAY,slot=t%DAY,sky=sky,kind=k,cut=bool(cut),
                          original=int(state[0,j,0]),without=int(state[1,j,0]),action=action))
    for t in range(start,end+1):
        time=D0*DAY+t-f.BASE
        sky=habitat.weather_at(time)
        old=state[:,j,0].copy()
        habitat.advance(state,time,sky)
        if t==end:
            add(t,-1,False,'今天第一次走近花圃')
            break
        if t==start:
            add(t,-1,False,'动手之前')
        elif time%72==0 or (old!=state[:,j,0]).any():
            add(t,-1,False,'晨昏的花圃'+(' · 降雨' if sky==1 else '') if time%72==0 else '雨水润土')
        patch,_,_,k,_=map(int,p.note[t])
        if patch==j and k in (0,1):
            cut=t//DAY==omit_day and k==kind
            prev=int(state[1,j,0])
            if k==0:
                label='触碰花圃 · 原线'+('播种' if state[0,j,0]%10 in (0,5) else '浇水')
            else:
                label='拨动水轮 · '+('放水' if state[0,j,1]%10 else '槽里缺水')
            habitat.touch(state,np.arange(2),np.full(2,j),np.full(2,k),time,sky)
            if cut:
                state[1,j,0]=prev
            add(t,k,cut,label)
        assert (state[0,j,:2]==p.state[t,j,:2]).all()
    assert steps[-1]['original']%10==4 and len(steps)>=3
    return steps


def build():
    lab=truth(OUT)
    cases=group(lab,12908,1,283,[(209,21,'撤去第 203 天送水'),(209,9,'撤去第 206 天送水')])
    cases+=group(lab,12301,0,609,SPECS)
    return dict(cases=cases,labels=habitat.LABELS[0])


def group(lab,seed,arm,who,specs):
    p=life(seed,('stable','replay','change')[arm],who)
    (source,necessary,_,values),_=records([seed],lab)
    delta=values[:,:,3]-values[:,:,4]
    pick=select(delta,values[:,:,0]>0,values[:,:,0],LIMIT)
    cases=[]
    for day,code,name in specs:
        ix,=np.flatnonzero((source[:,1]==arm)&(source[:,2]==who)&(source[:,3]==day))
        j=int(source[ix,4])
        slot=int(source[ix,5]%DAY)
        steps=pair(p,day,j,slot,code,values[ix,code])
        needed=steps[-1]['without']%10!=4
        assert needed==necessary[ix,code]
        cases.append(dict(name=f'{who} 号 · 第 {day} 天 · {name}',day=day,patch=j,kind=code%4,
                          removedDay=day-1-code//4,needed=needed,delta=float(delta[ix,code]),
                          factual=float(values[ix,code,3]),omitted=float(values[ix,code,4]),
                          chosen=bool(pick[ix]==code),steps=steps))
    return cases


if __name__=='__main__':
    template=(HERE/'bed_view.html').read_text(encoding='utf-8')
    assert template.count('__DATA__')==1
    data=build()
    html=template.replace('__DATA__',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    (OUT/'伊甸园-002G-花圃.html').write_text(html,encoding='utf-8')
