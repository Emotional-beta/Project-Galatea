"""Search over external manipulations; there is no repairing operation in the kernel."""
from study import OUT, write, ledger, seeds
from report import diff, desc
from samples import crystal, stiffness
from core import World
from itertools import product
import numpy as np

METHODS=('line','both','point','edge','pulses')


def pieces(n,cut,seed,flip=False):
    g=crystal(n,n)
    if flip:
        g[cut:]=g[cut:,::-1]
    full=World(g,seed,bonded=True)
    b=full.b.copy()
    b.reshape(n,n,2)[cut-1,:,1]=0
    return World(g,seed,bonded=b)


def recipe(n,cut,method,dose):
    line=np.arange(n*(cut-1),n*cut)
    if method=='line':
        return [(0,line,dose)]
    if method=='edge':
        return [(0,np.arange(n),dose)]
    if method=='point':
        return [(0,line[n//2-1:n//2+1],dose*n//2)]
    if method=='both':
        return [(0,np.r_[line,line+n],dose//2)]
    if method=='pulses':
        return [(tick,line,dose//4 + int(i < dose%4)) for i,tick in enumerate((0,12,24,36))]
    raise ValueError(method)


def trial(n,cut,seed,method,dose,ref,flip=False):
    w=pieces(n,cut,int(seed),flip)
    for tick,sites,addition in recipe(n,cut,method,dose):
        w.step(tick-w.tick)
        w.apply(sites,addition)
    assert w.external==dose*n
    w.step(96-w.tick)
    drain=int(w.h.sum())
    w.apply(np.arange(w.size),0,True)
    w.step(32)
    k=stiffness(w)
    seam=int(w.adjacency()[1][cut-1].sum())
    return dict(seed=seed,n=n,cut=cut,method=method,dose=dose,flip=int(flip),
                added=dose*n,drain=drain,k=k,ref=ref,ratio=k/ref,pass75=int(k>=.75*ref),
                seam=seam,damage=2*n*(n-1)-n-int(w.b.sum())+seam,**ledger(w))


def reference(n,cut):
    ref=stiffness(World(crystal(n,n),1123,bonded=True))
    assert ref>0 and stiffness(pieces(n,cut,1123))==0
    return ref


def select():
    data=[]
    score=[]
    ref=reference(16,8)
    for method,dose in product(METHODS,(4,8,16,32)):
        group=[trial(16,8,s,method,dose,ref) for s in seeds(5,24)]
        data.extend(group)
        score.append((float(np.mean([r['ratio'] for r in group])),dose,method))
    score.sort(key=lambda x:(-round(x[0],14),x[1],x[2]))
    write('search',data)
    write('rank',[dict(method=m,dose=d,ratio=r) for r,d,m in score])
    return score[0][2],score[0][1]


def confirm(method,dose):
    out=[]
    log=[f'Chosen {method}, dose per column {dose}']
    control='edge' if method!='edge' else 'point'
    for batch,n,cut,count in [(6,16,8,128),(7,24,12,64),(8,16,6,64)]:
        ref=reference(n,cut)
        log.append(f'batch {batch}, n={n}, cut={cut}, N={count}')
        groups={}
        for arm,m,d,flip in [('chosen',method,dose,False),('control',control,dose,False),
                             ('mirror',method,dose,True),('cold',method,0,False),
                             ('half',method,dose//2,False),('high',method,4*dose,False)]:
            block=[]
            for seed in seeds(batch,count):
                row=trial(n,cut,seed,m,d,ref,flip)
                block.append(dict(batch=batch,arm=arm,**row))
            groups[arm]=block
            log.append(arm+' '+desc(block,'ratio pass75 seam damage k')+
                       ' count='+str(sum(r['pass75'] for r in block)))
            out.extend(block)
        for arm in ['control','mirror','half','high']:
            log.append('chosen minus '+arm+' '+diff(groups['chosen'],groups[arm],'ratio',batch))
        print(log[-10],log[-4],flush=True)
    write('repair',out)
    (OUT/'repair.txt').write_text('\n'.join(log)+'\n',encoding='utf-8')


if __name__=='__main__':
    choice=select()
    print(choice,flush=True)
    confirm(*choice)
