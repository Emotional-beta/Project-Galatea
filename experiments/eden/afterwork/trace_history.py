"""Replay the four archived door histories with two local changes of perception."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

from extended_life import (DAY, STEPS, OUT, LONG, ORIGIN, STATE, VisitingShop, restore,
                           indices, token, np, readnp, save, csvout, specific, digest)
from visits import GuestHall
from f_attribution import BEGIN, exchange
from workshop import Workshop, D, TURN
import cues

CASES = ((26606,'stable',39,133403), (12307,'change',22,135980), (12908,'stable',811,133500), (26918,'replay',30,120170))
DEST = OUT/'branches'/'history'


class ChangedChoice(Exception):
    pass


class Replay(VisitingShop):
    def before(self,p,act):
        super().before(p,act)
        if p.tick in self.plan:
            i,t = self.who,p.tick-self.begin
            role = self.plan[p.tick]
            assert self.condition[i,t] == role and self.seen[i,t] and not self.switched[i,t]
            assert self.slot[i,t] == 1 and self.cue[i,t] == self.expected_cue
            assert self.shape[i,t] == self.textures[i,role]
            self.shape[i,t] = self.textures[i,1-role]
            self.applied.append(p.tick)

    def inside_moves(self,p,r,t,draw):
        if p.tick in self.plan:
            assert self.who in r
            GuestHall.inside_moves(self,p,r,t,draw)
        else:
            super().inside_moves(p,r,t,draw)

    def record(self,p,z,note):
        super().record(p,z,note)
        j = p.tick-1-self.begin
        if p.tick-1 < self.target and np.any(self.intent[:,j] != self.original[:,j]):
            raise ChangedChoice


def case_row(case):
    with (OUT/'f-attribution-events-all.csv').open(encoding='utf-8-sig',newline='') as stream:
        row, = [r for r in csv.DictReader(stream) if r['subset']=='last' and
                (int(r['seed']),r['arm'],int(r['identity']),int(r['tick'])) == case]
    return row


def physical(name,ids,begin,target):
    pieces = []
    for k in range((begin-BEGIN)//STEPS+1,(target-BEGIN)//STEPS+2):
        root = LONG/'texture'/str(k)
        path = root/'physical'/name
        assert digest(path) == readnp(root/'receipt'/name)['physical'].item()
        ref = readnp(path)
        np.testing.assert_array_equal(ref['ids'],ids)
        assert ref['begin'] == BEGIN+(k-1)*STEPS
        ref['next_pos'] = np.column_stack((ref['pos'][:,1:],ref['final']))
        ref['partner'] = ref['partner'].repeat(DAY,axis=1)
        pieces.append(ref)
    return {k:np.concatenate([x[k] for x in pieces],1)[:,:target+1-begin]
            for k,v in pieces[0].items() if v.ndim==2}


def run(case):
    started = datetime.now(timezone.utc).isoformat()
    seed,arm,identity,target = case
    row = case_row(case)
    times = [int(row[k+'_tick']) for k in ('home','guest')]
    part = (min(times)-BEGIN)//STEPS
    source = LONG/'texture'/str(part) if part else ORIGIN
    name = token(seed,arm)
    p,minds,eyes,network,lamp,room = restore(seed,arm,source)
    gesture = readnp(source/'gesture'/name)
    indices(seed,p.ids,gesture['ids'])
    assert p.tick == gesture['tick'] == BEGIN+part*STEPS
    i, = np.flatnonzero(p.ids==identity)
    ref = physical(name,p.ids,p.tick,target)
    t = Replay(p,target+1-p.tick,eyes,'texture',prior=room)
    t.who,t.plan,t.expected_cue = i,dict(zip(times,(0,1))),int(row['cue'])
    t.original,t.target,t.applied = ref['intent'],target,[]
    print(seed,'starting',p.tick,target,flush=True)
    try:
        t.advance(p)
    except ChangedChoice:
        pass
    return report(case,row,started,source,name,p,t,ref)


def report(case,row,started,source,name,p,t,ref):
    seed,arm,identity,target = case
    i,end = t.who,p.tick-1
    n = end+1-t.begin
    assert t.applied == sorted(k for k in t.plan if k<=end)
    z = readnp(LONG/'events'/'texture'/name)
    np.testing.assert_array_equal(z['ids'],p.ids)
    v = Workshop.fork_log(t)
    mask = (z['tick']>=t.begin)&(z['tick']<=end)
    for key,actual in [('tick',v['j']+t.begin),('i',v['i']),('u',v['u'])]:
        np.testing.assert_array_equal(actual,z[key][mask])
    observed = dict(pos=t.before_position,action=specific(t),partner=t.partner,
                    energy=t.trace[...,6],pattern=t.picture,next_pos=t.trace[...,0],
                    **{k:getattr(t,k) for k in ('enter','remaining','stowed','seen','shape','intent','won')})
    changes = {}
    for k,x in observed.items():
        delta = x[:,:n]!=ref[k][:,:n]
        if k=='shape':
            js = np.array(t.applied)-t.begin
            assert delta[i,js].all()
            delta[i,js] = False
        if delta.any():
            assert not delta[:,:-1].any(),k
            changes[k] = p.ids[delta[:,-1]]
    assert set(changes)=={'intent','action','next_pos'}
    for ids in changes.values():
        np.testing.assert_array_equal(ids,[identity])
    times = [*t.applied] + ([] if end in t.applied else [end])
    js = np.array(times)-t.begin
    other = t.partner[i,js]
    idx = np.array([np.flatnonzero((v['i']==i)&(v['j']==j)).item() for j in js])
    prob = v['p'][idx]
    now = t.intent[i,js]
    before = ref['intent'][i,js]
    data = dict(tick=times,partner_id=p.ids[other],pos=t.before_position[i,js],
                partner_pos=t.before_position[other,js],cue=t.cue[i,js],
                mark=ref['shape'][i,js],observed_mark=t.shape[i,js],draw=v['u'][idx],
                original_p=z['p'][mask][idx],replay_p=prob,original_choice=before,
                choice=now,next_pos=t.trace[i,js,0],original_next=ref['next_pos'][i,js],
                original_gesture_eligible=(t.remaining[i,js]==0)&~t.switched[i,js],
                remaining=t.remaining[i,js],stowed=t.stowed[i,js],pattern=t.picture[i,js],
                source_keys=STATE,source_hash=[digest(source/k/name) for k in STATE])
    expected = data['pos'].copy()
    move = now<TURN
    expected[move] = D[expected[move],now[move]]
    np.testing.assert_array_equal(data['next_pos'],expected)
    triple = [int(row['event'])]+[np.flatnonzero((z['i']==i)&(z['tick']==k)).item() for k in t.plan]
    _,alt,_,choice = exchange(z,np.array([triple]))
    data['target_exchange_p'] = alt[0]
    if end == target:
        np.testing.assert_array_equal(prob[-1],alt[0])
        assert now[-1]==choice[0]==int(row['exchanged'])
        assert data['draw'][-1]==float(row['draw']) and data['partner_id'][-1]==int(row['present'])
    result = dict(seed=seed,arm=arm,identity=identity,target=target,begin=t.begin,
                  home_tick=row['home_tick'],guest_tick=row['guest_tick'],cue=row['cue'],
                  trigger='visible,slot=1,same cue and scheduled partner,unswitched',
                  applied=' '.join(map(str,t.applied)),people=len(p.ids),checked_ticks=n,
                  checked_draws=len(v['u']),first_difference=end,at_target=int(end==target),
                  partner=data['partner_id'][-1],pos=data['pos'][-1],partner_pos=data['partner_pos'][-1],
                  draw=data['draw'][-1],original=before[-1],choice=now[-1],
                  stay=1-data['original_p'][-1,2],replay_stay=1-prob[-1,2],
                  original_next=data['original_next'][-1],next_pos=int(data['next_pos'][-1]),
                  gesture_updates=int(data['original_gesture_eligible'][:len(t.applied)].sum()),
                  started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),
                  command=f'python trace_history.py --seed {seed}')
    save(DEST/name,**data,**{'summary_'+k:x for k,x in result.items()})
    print(result,flush=True)
    return result


def predict_history(case):
    """Read the independent gesture learner only after both physical paths are fixed."""
    seed,arm,identity,target = case
    name = token(seed,arm)
    data = readnp(DEST/name)
    summary = {k[8:]:v.item() for k,v in data.items() if k.startswith('summary_')}
    part = (summary['begin']-BEGIN)//STEPS
    source = LONG/'texture'/str(part) if part else ORIGIN
    gesture = readnp(source/'gesture'/name)
    i, = np.flatnonzero(gesture['ids']==identity)
    initial = {k:gesture[k][i:i+1] for k in cues.empty(1)}
    times = data['tick']
    # Through the first changed action, the partner and its outcome are unchanged.
    entries = {}
    for k in range(part+1,(times[-1]-BEGIN)//STEPS+2):
        events = readnp(LONG/'texture'/str(k)/'events'/name)
        assert events['ids'][i]==identity
        for tick,m,s,y in zip(*(events[key][i] for key in ('tick','mark','scene','y'))):
            if 0<=tick<=times[-1]:
                entries[tick] = (m,s,y)
    for tick,m,s,eligible in zip(times,data['mark'],data['cue']//3,data['original_gesture_eligible']):
        assert (tick in entries)==eligible
        if eligible:
            assert entries[tick][:2]==(m,s)
        else:
            entries[tick] = (m,s,-1)  # offline question, no observed label or learning
    ticks = np.array(sorted(entries))
    at = np.searchsorted(ticks,times)
    marks,scenes,y = np.array([entries[k] for k in ticks]).T
    data['gesture_label'] = y[at]
    for channel in ('mark','observed_mark'):
        marks[at] = data[channel]
        log,state = cues.run(ticks[None],marks[None],scenes[None],y[None],initial)
        assert log['learned'][0]==(y>=0).sum()
        data['gesture_net_'+channel] = log['prob'][0,at,cues.MODELS.index('net')]
        data['weights_'+channel] = state['weights'][0]
        summary['last_net_'+channel] = float(data['gesture_net_'+channel][-1])
    summary['last_query'] = 'offline' if y[-1]<0 else 'available'
    save(DEST/name,**data)
    return summary


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=[case[0] for case in CASES])
    parser.add_argument('--summarize',action='store_true')
    args = parser.parse_args()
    if args.seed:
        case = next(case for case in CASES if case[0]==args.seed)
        run(case)
        predict_history(case)
    else:
        if not args.summarize:
            with ProcessPoolExecutor(max_workers=2) as pool:
                list(pool.map(run,CASES))
        csvout(OUT/'f-trace-history.csv',map(predict_history,CASES))


