"""003-G. Same observations at different times, then the same disappointment."""
import argparse
from g_life import (np,ROOT,F,CFG,OUT,token,batches,indices,save,readnp,snapshot,check_snapshot)
from cluster import output
from routes import value,motor,wins,choose
import cues

LOCK = OUT/'G-probe.sha256'
PREFIX = CFG['test_slots']
COMMON = CFG['common_hits']
REPAIR = CFG['repair']
LOSS = PREFIX + COMMON
N = LOSS + 1 + REPAIR
P = cues.MODELS.index('blend')
BOOK = cues.MODELS.index('book')
NET = cues.MODELS.index('net')
EPS = 1e-10
# What the observer can see. No hidden intention is a predictor input.
# Columns are tool ready before, reach seen (-1 unknown) and actual opening.
CASES = dict(other=(1,0,0),jam=(1,1,0),obscured=(1,-1,0),locked=(0,-1,0),
             unseen_by_other=(1,0,0),opened=(1,1,1))


def schedule():
    assert (PREFIX,COMMON,REPAIR)==(12,4,8)
    y = np.ones((2,3,N),'i1')
    for slot in range(3):
        y[0,slot,slot*4:slot*4+4] = 0
        y[1,slot,slot:PREFIX:3] = 0
    np.testing.assert_array_equal(y[:,:,:PREFIX].sum(1),2)
    np.testing.assert_array_equal(y[:,:,:PREFIX].sum(2),8)
    return y


def read_body(bites):
    dates = bites['tick']
    assert ((dates>=0).sum(1)>=N).all()
    return np.sort(np.where(dates>=0,dates,np.iinfo('i4').max),1)[:,:N].astype('i4')


def trajectories(z,bites):
    n = len(z['ids'])
    r,h,kind,phase = np.indices((n,2,2,3)).reshape(4,-1)
    texture = z['textures'][r,h]
    alternate = z['textures'][r,1-h]
    date = read_body(bites)[r]
    date = np.column_stack([date,date[:,-1]+1])
    assert (np.diff(date)>0).all()
    state = {key:np.stack([z['h0_'+key],z['h1_'+key]],1)[r,h] for key in cues.empty(n)}
    labels = schedule()[kind,phase]
    mark = np.tile(np.column_stack((alternate,texture)),(1,N+1))
    scene = np.broadcast_to(z['site'][r,None],mark.shape)
    tick = np.repeat(date,2,axis=1)
    y = np.full(mark.shape,-1,'i1')
    y[:,1:-1:2] = labels
    # A same-moment read of the comparison texture does not update any state.
    def run(symbol):
        y[:,2*LOSS+1] = symbol
        log,_ = cues.run(tick,mark,scene,y,state)
        prob = log['prob'].reshape(len(r),N+1,2,-1)
        np.testing.assert_array_equal(log['learned'],N-int(symbol<0))
        return prob
    original = run(0)
    # Before the first new association, recover the fixed F snapshot prediction.
    np.testing.assert_array_equal(original[:,0,1],z['prob'][r,h,h])
    np.testing.assert_array_equal(original[:,0,0],z['prob'][r,h,1-h])
    full = {0:original}
    for symbol in (-1,1):
        full[symbol] = run(symbol)
        np.testing.assert_array_equal(full[symbol][:,:LOSS+1],original[:,:LOSS+1])
    cases = {}
    for name,(ready,seen,opened) in CASES.items():
        gesture = seen if ready else -1
        gate = opened if ready else -1
        cases[name] = np.stack([full[k][:,LOSS+1] for k in (gesture,gate)],1)
    np.testing.assert_array_equal(cases['other'],cases['unseen_by_other'])
    np.testing.assert_array_equal(cases['obscured'][:,0],original[:,LOSS])
    np.testing.assert_array_equal(cases['locked'][:,1],original[:,LOSS])
    np.testing.assert_array_equal(cases['jam'][:,0],cases['opened'][:,0])
    np.testing.assert_array_equal(cases['jam'][:,1],cases['other'][:,1])
    # One row for each observer, ownership, order type and phase.
    return dict(r=r,h=h,kind=kind,phase=phase,mark=texture,other=alternate,day=date,
                forecast=original,scenarios=np.stack(list(cases.values()),1),
                cases=np.array(list(cases)),evidence=np.array(list(CASES.values()),'i1'),
                labels=original_labels(labels))


def original_labels(y):
    x = y.copy()
    x[:,LOSS] = 0
    return x


def accept(forecast,meal,k,side,memory,draw,threshold=None):
    a = forecast*value(meal,1)+(1-forecast)*value(meal,k)
    b = value(meal,2)
    x,y = wins(a,b,threshold),wins(b,a,threshold)
    go = np.clip(x+y,0.,1.)
    prob = np.divide(x,go,out=np.full_like(x,.5),where=go>0)
    if memory is not None:
        prob = motor(prob,side,memory)
    u = np.divide(draw,go,out=np.ones_like(go),where=go>0)
    return go*prob,(draw<go)&choose(prob,side,u),1-go


def recovery(curve):
    drop = curve[:,0]-curve[:,1]
    back = curve[:,2:]>=curve[:,:1]-EPS
    count = np.where(back.any(1),back.argmax(1)+1,REPAIR+1)
    return np.where(drop>EPS,count,0)


def approach(seed,z,obs):
    r,h = obs['r'],obs['h']
    ids = z['ids']
    meal = z['body_value'][r,24,None]
    threshold = np.maximum(0,z['body_nap'][r,24,None])+z['body_stop'][r,24,None]
    side = z['desk_left'][r,None]
    memory = z['memory'][r,h,h,None,:]
    u = np.array([np.random.default_rng([CFG['probe_seed'],seed,int(i)]).random() for i in ids])
    draw = u[r,None]
    context = obs['forecast'][:,LOSS:].astype(float)
    belief = context[:,:,1,P]
    curves = dict(pred=belief,second=context[:,:,0,P],net=context[:,:,1,NET],
                  book=context[:,:,1,BOOK],second_book=context[:,:,0,BOOK],
                  last=context[:,:,1,1],count=context[:,:,1,3])
    for k in CFG['late_routes']:
        q,moved,_ = accept(belief,meal,k,side,memory,draw)
        curves[f'k{k}'] = q
        curves[f'choice{k}'] = moved.astype(float)
    curves['plain'] = accept(belief,meal,3,side,None,draw)[0]
    q,moved,defer = accept(belief,meal,3,side,memory,draw,threshold)
    curves.update(optional=q,abstain=defer)
    return dict(u=u,**curves)


def collapse(x):
    """Mean across both ownership histories and three counterbalanced positions."""
    return x.reshape(-1,2,2,3).mean((1,3))


def statistics(z,obs,curves):
    score = {}
    collision = z['textures'][:,0]==z['textures'][:,1]
    score['collision'] = collision
    def paired(name,values):
        mean = collapse(values)
        score[name+'_block'] = mean[:,0]
        score[name+'_spread'] = mean[:,1]
        score[name+'_contrast'] = mean[:,0]-mean[:,1]
    for name,x in curves.items():
        if name=='u':
            continue
        paired(name+'_before',x[:,0])
        paired(name+'_drop',x[:,0]-x[:,1])
        paired(name+'_after',x[:,1])
        if name in ('pred','k3','k4','k5','optional'):
            for k in (1,2,3,4,6,8):
                paired(f'{name}_plus{k}',x[:,1+k])
            steps = recovery(x)
            paired(name+'_no_drop',steps==0)
            for step in (1,2,3,4,5,6,7,8,9):
                paired(f'{name}_back{step}',steps==step)
    for k in CFG['late_routes']:
        x = curves[f'choice{k}']
        paired(f'leave{k}',(x[:,0]==1)&(x[:,1]==0))
        paired(f'won_back{k}',(x[:,0]==0)&(x[:,1]==1))
        paired(f'saturated{k}',curves[f'k{k}'][:,0]>1-EPS)
    for subset,valid in (('separable',~collision),('overlap',collision)):
        for key in ('pred_drop','k3_drop','second_drop','second_book_drop'):
            for group in ('block','spread','contrast'):
                score[f'{subset}_{key}_{group}'] = np.where(valid,score[f'{key}_{group}'],np.nan)
    for i,name in enumerate(obs['cases']):
        # Difference from the common prediction just before the target opportunity.
        for j,goal in enumerate(('hand','gate')):
            delta = obs['scenarios'][:,i,j,1,P].astype(float)-curves['pred'][:,0]
            score[f'{name}_{goal}'] = collapse(delta).mean(1)
    for label,kind in (('block',0),('spread',1)):
        for phase in range(3):
            keep = (obs['kind']==kind)&(obs['phase']==phase)
            for key in ('pred','k3'):
                series = curves[key][keep,:2].reshape(-1,2,2).mean(1)
                score[f'{key}_{label}_{phase}_before'] = series[:,0]
                score[f'{key}_{label}_{phase}_drop'] = series[:,0]-series[:,1]
    return score


def process(seed,arm):
    name = token(seed,arm)
    state = readnp(F/'assay'/name)
    with np.load(OUT/'bites'/name) as file:
        bites = {k:file[k] for k in ('ids','tick')}
    indices(seed,state['ids'],bites['ids'])
    obs = trajectories(state,bites)
    curves = approach(seed,state,obs)
    score = statistics(state,obs,curves)
    save(OUT/'assay'/name,ids=state['ids'],group=state['group'],models=state['models'],
         **obs,**curves,**{'recovery_'+k:recovery(curves[k]) for k in ('pred','k3','k4','k5','optional')})
    return state['ids'],state['group'],score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['plan','initial','all'])
    stage = p.parse_args().stage
    if stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[ROOT/n for n in ('PROTOCOL.md','PROBE.md','config.json','g_probe.py','g_natural.py')])
    check_snapshot(LOCK)
    if stage!='plan':
        reports = {job:process(*job) for job in batches(stage)}
        output(reports,stage,OUT,'g-probe',CFG,details=False)


if __name__=='__main__':
    main()
