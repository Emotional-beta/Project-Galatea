"""Package the paired group results and independent natural trajectories offline."""
import csv
import json
from trail import OUT,HERE,G,CFG,np


def xy(cell):
    return [int(G.X[int(cell)]),int(G.Y[int(cell)])]


def life(arm,branch):
    with np.load(OUT/'natural'/f'{branch}-{arm}-12301.npz') as z:
        assert z['ids'].tolist()==[609]
        t=z['trace'][0]
        return dict(start=xy(z['start'][0]),trees=list(map(xy,t[0,10:12])),
                    steps=[xy(v[0])+[int(v[5]),float(v[6])] for v in t])


def examples():
    key='incidental-stable-12908.npz'
    result=[]
    with np.load(OUT/'trails'/key) as f,np.load(OUT/'choices'/key) as c:
        z=f['trace']
        for who,j,side in [(1013,1,1),(73,0,0)]:
            i=int(np.flatnonzero(f['ids']==who)[0])
            row=i*4+2*j+side
            assert c['index'][row,1]==who
            paths=[]
            for gate in ('open','closed'):
                route=int(c['learned_'+gate][row])
                start=int(f['began'][i,side,route])
                assert f['home'][i,side,route]==start+11
                trace=z[i,side,route,start-1:start+12,0]
                paths.append([xy(v) for v in trace])
            result.append(dict(who=who,side=side,paths=paths,site=xy(f['sites'][i,j])))
    return result


def report():
    with (OUT/'choices/summary.csv').open(encoding='utf-8-sig') as f:
        lookup={(r['group'],r['model'],r['subset'],r['measure']):r for r in csv.DictReader(f)}
    groups=[]
    for g,label in [('old','原三批'),('26303','新出生批 26303'),('26219','复测批 26219'),('26227','复测批 26227')]:
        conditions=[]
        for model,sub,name,text in [
            ('learned','all','自由生活','七天里，她靠自己遇见天气。两条外路都可能遇风，她还记得往日走进新地和熟地后受过多少寒。'),
            ('learned','exposed','遇到过保护','只看她在那块地听到过警讯、身体却没有受寒的经历。'),
            ('learned','none','没遇到保护','只看她没有在那里遇到过警讯的经历。'),
            ('guided','all','六轮走访','另从安排走访的生活出发，每人都在挡风地听过六次警讯。两条外路的风险估计相同。'),
            ('joint','all','分开估风险','追加检验用她过去初访和重访后受寒的比例，分别估计两条路的风险。'),
            ('bonus','all','给新路加分','对照中直接赋予陌生路 0.18 点相对优势。')]:
            r=[lookup[g,model,sub,k] for k in ('out','new','repeat','new_end')]
            conditions.append(dict(name=name,description=text+f" 共 {int(r[0]['views']):,} 次配对比较。",
                                   **{key:[float(item[key]) for item in r] for key in ('open','closed')}))
        groups.append(dict(name=label,n=int(lookup[g,'learned','all','out']['identities']),conditions=conditions))
    data=dict(groups=groups,examples=examples(),life={a:{b:life(a,b) for b in ('wide','keep')} for a in CFG['arms']})
    page=(HERE/'view.html').read_text(encoding='utf-8')
    assert page.count('__DATA__')==1
    (OUT/'伊甸园-002C.html').write_text(page.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))),encoding='utf-8')


if __name__=='__main__':
    report()
