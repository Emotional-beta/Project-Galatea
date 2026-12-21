"""003-F. Pair two chronologically identical series of timed gates within one observer."""
import argparse
from f_life import (OUT,ROOT,E,CFG,DAY,batches,token,snapshot,check_snapshot,digest,save,
                    readnp,np,indices)
from e_assay import M, query, effect
import cues
from cluster import output
from routes import appointments,build_draws,practice,waiting,settle,value

LOCK = OUT/'F-choice.sha256'


def test_memory(records,state_keys):
    return np.stack([s['memory'][np.arange(len(state_keys))[:,None],state_keys] for s in records],1)


def exposures(e,t,draws,side):
    n = len(side)
    r = np.arange(n)
    keys,role,y,scene = (e[k] for k in ('textures','role','y','scene'))
    moving = []
    blind = []
    files = {}
    forecasts = []
    inferences = []
    for h in (0,1):
        # A complete exchange during the earlier E history. Verify E's original prediction.
        names = keys[r[:,None],role[:,0]^h]
        _,s0 = cues.run(e['tick'],names,scene,y)
        first = query(s0,keys,e['site'])
        np.testing.assert_array_equal(first,e['prob'][:,0,::(1-2*h)])
        mark = keys[r[:,None],role[:,h]]
        log,state = cues.run(t['tick'][:,:24],mark,scene,y,s0)
        # This module observes a hand before learning the outcome. No body value enters it.
        q = log['prob'][:,:20,M].astype(float)
        hidden = log['prob'][:,:20,cues.MODELS.index('blind')].astype(float)
        act = (t['value'][:,:20],side,mark[:,:20],y[:,:20],draws[:,:20])
        a,b = practice(q,*act),practice(hidden,*act)
        moving.append(a)
        blind.append(b)
        forecasts.append(query(state,keys,e['site']))
        inferences.append(query(state,keys,e['site']-2))
        files.update({f'h{h}_{key}':v for key,v in state.items()})
        files.update({f'train{h}_{key}':v for key,v in a.items()})
        files[f'train{h}_mark'] = mark
        files[f'train{h}_forecast'] = q
        files[f'train{h}_hidden'] = hidden
        files[f'train{h}_blind_desk'] = b['desk']
        files[f'train{h}_blind_memory'] = b['memory']
        files[f'train{h}_first'] = first
    for learner in (moving,blind):
        for key in ('desk','delay','probs','base'):
            np.testing.assert_array_equal(learner[0][key],learner[1][key])
    np.testing.assert_array_equal(files['train0_forecast'],files['train1_forecast'])
    np.testing.assert_array_equal(files['train0_mark'][:,-4:],files['train1_mark'][:,-4:])
    np.testing.assert_array_equal(files['train0_mark'],e['marks'][:,0])
    np.testing.assert_array_equal(files['train1_mark'],e['marks'][:,1])
    p = np.stack(forecasts,1)
    old = np.stack(inferences,1)
    trials = [t[k][:,:20] for k in ('energy','calories','actual','pressure')]
    energy,sleep,spill = settle(*trials,moving[0]['delay'])
    for other,x in zip(settle(*trials,moving[1]['delay']),(energy,sleep,spill)):
        np.testing.assert_array_equal(other,x)
    # Same decisions, same assistance and costs in the two training histories.
    files.update(energy=energy,pressure=sleep,spill=spill,prob=p,old=old,models=e['models'],
                 memory=test_memory(moving,keys),blind_memory=test_memory(blind,keys))
    return files


def variants(e,data,t,side,u):
    p = data['prob'][...,M].astype(float)
    old = data['old'][...,M].astype(float)
    base = e['prob'][...,M].astype(float)
    memory = data['memory']
    hidden = data['blind_memory']
    meal = t['value'][:,24,None,None]
    hurdle = (np.maximum(t['nap'][:,24],0)+t['stop'][:,24])[:,None,None]
    left,draw = side[:,None,None],u[:,None,None]
    empty = p*0+.5
    variants = {}
    def trial(key,q,mode,m=None,rev=False,stop=False):
        variants[key] = waiting(q,meal,mode,~left if rev else left,m,draw,hurdle if stop else None)
    # Direct transfer from yesterday's E state, with no practice at this fork.
    trial('direct',base,'work')
    trial('direct_solo',base,'solo')
    trial('direct_done',base,'free')
    trial('direct_optional',base,'work',stop=True)
    trial('work',p,'work',memory)
    trial('solo',p,'solo',memory)
    trial('done',p,'done',memory)
    trial('stay',p,'free',memory)
    trial('hungry',p,'long',memory)
    trial('independent',p,'work')
    trial('optional',p,'work',memory,stop=True)
    trial('optional_long',p,'long',memory,stop=True)
    trial('cut_now',empty,'free',memory)
    trial('cut_work',empty,'work',memory)
    trial('no_habit',p,'free')
    trial('cut_training',p,'free',hidden)
    trial('empty',empty,'free')
    trial('object',p,'free',memory)
    trial('mirror',p,'free',memory,rev=True)
    trial('mirror_work',p,'work',memory,rev=True)
    trial('old_site',old,'free',memory)
    trial('old_work',old,'work',memory)
    # Replacing meal returns cannot change a free slot. Exchanging directions mirrors habits.
    for mode in ('object','cut_now','done','solo','old_site'):
        np.testing.assert_array_equal(variants[mode]['p'],variants['stay']['p'])
    np.testing.assert_allclose(variants['mirror']['p'],1-variants['stay']['p'],atol=2e-15)
    np.testing.assert_array_equal(variants['mirror']['picked'],~variants['stay']['picked'])
    return variants


def physical(t):
    one = [t[k][:,24] for k in ('energy','calories','actual','pressure')]
    positions = np.broadcast_to(np.arange(1,4),(len(one[0]),3))
    steps,sleep,spill = settle(*(v[:,None] for v in one),positions)
    np.testing.assert_allclose(steps[:,:,-1]+spill,(steps[:,1:2,-1]+spill[:,1:2]).repeat(3,axis=1))
    return dict(paths=steps,pressures=sleep,spill_after=spill)


def scores(e,data,t,variants):
    response = {}
    for key,x in variants.items():
        q = x['p']
        picked = x['picked']
        diff = effect(q)
        flips = picked[:,0]!=picked[:,1]
        response[key] = diff
        response[key+'_mean'] = q.mean((1,2))
        response[key+'_flip'] = flips.any(1)
        response[key+'_both'] = flips.all(1)
        response[key+'_against'] = diff < -1e-12
        if key in ('direct_optional','optional','optional_long'):
            response[key+'_miss'] = x['miss'].mean((1,2))
            response[key+'_abstain'] = x['abstain'].mean((1,2))
    p = variants['stay']['p']
    original,altered = p[:,0],p[:,1]
    controls = t['value'][:,24]
    strong = (value(controls,3)-.002-t['stop'][:,24]>np.maximum(0,t['nap'][:,24]))
    collision = e['textures'][:,0]==e['textures'][:,1]
    diff = response['stay']
    assert np.all(diff[collision]==0)
    response.update(stay_abs=np.abs(diff),stay_orig_a=original[:,0],stay_orig_b=original[:,1],
                    stay_swap_a=altered[:,0],stay_swap_b=altered[:,1],
                    positive=diff>1e-12,tied=np.abs(diff)<=1e-12,
                    positive_absorb=effect(variants['stay']['picked'].astype(float))>0,
                    reversed_absorb=effect(variants['stay']['picked'].astype(float))<0,
                    training=effect(data['prob'][...,M]),collision=collision,
                    clean=np.where(collision,np.nan,diff),shared_limit=np.where(collision,diff,np.nan),
                    missed_days=(t['day_col'][:,24]-24),strict=strong,
                    direct_if_strong=np.where(strong,response['direct'],np.nan),
                    long_if_strong=np.where(strong,response['hungry'],np.nan),
                    stay_if_strong=np.where(strong,diff,np.nan),
                    first_meal=controls,helped=(data['train0_delay']==1).sum(1),
                    late=(data['train0_delay']==3).sum(1),
                    average_steps=data['train0_delay'].mean(1),
                    exposure_blind=(data['train0_blind_desk']!=data['train0_desk']).sum(1),
                    six_steps_energy=(data['paths'][:,2,-1]-data['paths'][:,1,-1]),
                    five_steps_energy=(data['paths'][:,2,4]-data['paths'][:,1,4]))
    return response


def process(seed,arm):
    name = token(seed,arm)
    e = readnp(E/'assay'/name)
    bites = readnp(OUT/'bites'/name)
    ids = e['ids']
    indices(seed,ids,bites['ids'])
    with np.load(OUT/'raw'/'main'/name) as z:
        t = appointments(bites,z)
        side = z['table_side']==-1
    draws = build_draws(seed,ids)
    data = exposures(e,t,draws,side)
    data.update(physical(t))
    tests = variants(e,data,t,side,draws[:,-1])
    score = scores(e,data,t,tests)
    save(OUT/'assay'/name,ids=ids,group=e['group'],textures=e['textures'],partners=e['partners'],
         desk_left=side,u=draws,y=e['y'],scene=e['scene'],site=e['site'],marks=e['marks'],
         source_tick=e['tick'],first_prob=e['prob'],**data,
         **{'body_'+k:v for k,v in t.items()},
         **{mode+'_'+k:v for mode,result in tests.items() for k,v in result.items()})
    return ids,e['group'],score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['plan','initial','all'])
    stage = p.parse_args().stage
    if stage=='plan' and not LOCK.exists():
        snapshot(LOCK,[ROOT/n for n in ('routes.py','f_assay.py','PROTOCOL.md','LIMIT.md','config.json')])
    check_snapshot(LOCK)
    if stage!='plan':
        reports = {job:process(*job) for job in batches(stage)}
        output(reports,stage,OUT,'f-assay',CFG,details=False)

if __name__=='__main__':
    main()
