"""002-A paired choice probes. World facts are used to generate observations and score, not to select."""
import csv
import json
from pathlib import Path
from garden import Garden, OUT as GARDEN, write_csv
import numpy as np

ROOT = Path(__file__).resolve().parent
CONF = json.loads((ROOT/'config.json').read_text())
RES = ROOT/'results'
OUT = RES/'choices'
MORN = RES/'morning'
COST, TEMP = CONF['one_slot_cost'], CONF['temperature']
W = CONF['probes']


def choose(values, noise, eligible, current=None, cost=COST):
    # Columns 0 and 1 are local hooks. Last column keeps current state.
    # Paying a second slot to switch must beat the option of doing nothing.
    rows = np.arange(len(values))
    if current is None:
        current = np.full(len(rows), -1)
    stay = np.where(current < 0, 0, values[rows, current])
    utility = np.column_stack((values-cost, stay)) + TEMP*noise
    utility[rows[current >= 0], current[current >= 0]] = -np.inf
    a = utility.argmax(1)
    return np.where(eligible & (a < 2), a, current)


def score(action, target):
    return np.where(action < 0, 0, np.where(action == target, 1, -1))


def observe(previous, hook, marker):
    # Known structure: two bijective connectors. Learn the current pairing
    # from an observed end-to-end trip of a marked EMPTY car on this segment.
    return np.where(marker < 0, previous, hook ^ marker)


def compose(first, second, values):
    # Local hook -> junction port -> distant item. Lookup, no direct payoff.
    n = len(values)
    ports = first[:, None] ^ np.arange(2)
    items = ports ^ second[:, None]
    return values[np.arange(n)[:, None], items]


def sample_cards(log, seed, ids):
    # Counterfactual sensory histories, not part of original Days state.
    records, paired, mixed, neutral = [], [], [], []
    k = CONF['max_pairs']
    for i, ident in enumerate(ids):
        rng = np.random.default_rng([seed, int(ident), 175])
        awake = ~log['asleep'][i]
        eating = np.flatnonzero((log['gain'][i] > 0) & awake)
        other = np.flatnonzero(log['play'][i] & (log['gain'][i] == 0) & awake)
        m = min(k, len(eating), len(other)//2)
        a = eating[:m]
        b, c = rng.choice(other, size=(2,m), replace=False)
        mixed_cues = rng.permutation(np.repeat([0,1], m))
        def learn(t, labels, group):
            v = np.zeros(2)
            for j in np.argsort(t):
                when, cue = t[j], labels[j]
                relief = log['relief'][i,when]/28
                v[cue] += CONF['card_alpha']*(relief-v[cue])
                records.append((ident, group, when, cue, relief))
            return v
        labels = np.repeat([0,1], m)
        paired.append(learn(np.r_[a,b], labels, 0))
        mixed.append(learn(np.r_[a,b], mixed_cues, 1))
        neutral.append(learn(np.r_[b,c], labels, 2))
    return np.array(paired), np.array(mixed), np.array(neutral), np.array(records)


class CardDay(Garden):
    """Single clock. The device occupies free slots only and cannot modify food."""
    def decide(self, draw):
        act, direct = super().decide(draw)
        t = self.tick-self.start
        if t < W['evening_slots']:
            mask = self.alive & ~self.asleep & (self.y.pos == W['home']) & (act == -1)
            first = mask & (self.offer < 0)
            again = mask & ~first & (self.second < 0)
            self.offer[first] = t
            self.second[again] = t
            if self.reserve:
                act[first | again] = 17  # equal-duration stationary alternative
        if t == W['delivery_slot']:
            # Arrives even if she is asleep. Record the first later viewing at home.
            self.delivered = np.where(self.offer >= 0, self.parcel, -1)
        if t >= W['delivery_slot']:
            seen = (self.delivered >= 0) & (self.y.pos == W['home']) & (act != 13) & self.alive
            self.viewed[seen] = self.delivered[seen]
        return act, direct


def card_day(start, parcel, reserve=True):
    p = start.select(np.arange(len(parcel)))
    p.__class__ = CardDay
    p.start, p.reserve, p.parcel = p.tick, reserve, parcel
    p.offer, p.second, p.viewed = (np.full(len(parcel), -1) for _ in range(3))
    trace = p.run(W['stop_slot'])
    return p, trace


def food_memory(start, rich, order):
    # Intervene on the sensory history alone. Reuse the original personal
    # nutrition GRU with equal counts, total calories and inter-bite interval.
    p = start.select(np.arange(len(rich)))
    for j in (0,1,0,1):
        item = order ^ j
        p.digest(p.alive, item, np.where(item == rich,28.,4.), np.full(len(item), 48))
    return p.belief.copy()


def probe(seed, arm, paths):
    key = f'{arm}-{seed}.npz'
    p = Garden.load(MORN/f'start-{key}')
    ids = p.ids
    n = len(ids)
    rows = np.arange(n)
    rng = [np.random.default_rng([CONF['rng'],seed,int(i)]) for i in ids]
    draws = np.stack([r.gumbel(size=(2,3)) for r in rng])
    first, later = draws[:,0], draws[:,1]
    design = np.stack([r.integers(2,size=6) for r in rng])
    hook, junction, car, order, recent, tile = design.T
    # The two historically separate trips are observed with identifiable port tags.
    entrance = observe(-1, car, car ^ hook)
    before = observe(-1, recent, recent ^ junction)
    initial_left = hook ^ junction
    switched = before ^ 1
    blank = np.full(n,-1)
    report = {k: np.array(v) for k,v in dict(id=ids, rich=p.fertile(), left=initial_left,
                                             tile=tile, arm=[arm]*n, seed=[seed]*n).items()}
    def col(name, value):
        report[name] = np.asarray(value)
        return report[name]

    events = {}
    with np.load(GARDEN/f'events-{key}') as f:
        for k in f.files:
            events[k] = f[k]
    np.testing.assert_array_equal(events['ids'], ids)
    with np.load(GARDEN/f'life-{key}') as f:
        life = f['trace']
    # Six complete previous 06:00-12:00 windows. Estimate next-morning use from
    # the three evenings closest to today's energy; this estimator is supplied.
    act = life[:,:,5]
    morning = np.stack([np.isin(act[:,d*144+132:d*144+168], [11,12]).any(1)
                        for d in range(6)], axis=1)
    evenings = events['energy'][:, 59:6*144:144]
    close = np.argsort(abs(evenings-p.y.energy[:,None]), axis=1)[:,:3]
    need = col('need', (np.take_along_axis(morning,close,axis=1).sum(1)+1)/5)
    for d in (50,51):
        z = life[:,(d-45)*144+59:(d-45)*144+95]
        col(f'home{d}',(z[:,:,0]==12).any(1))
    with np.load(MORN/f'actions-{key}') as f:
        col('home52', f['pre_move']==12)
        np.testing.assert_array_equal(f['ids'],ids)
        actual = f['0_none'][:,:,:16]
    ordinary, no_device = card_day(p, blank, False)
    np.testing.assert_array_equal(no_device, actual)
    slots, neutral_day = card_day(p, blank)
    eligible, again = slots.offer >= 0, slots.second >= 0
    col('offer',slots.offer)
    col('second',slots.second)
    col('eligible',eligible)
    col('again',again)
    col('energy',p.y.energy)

    # Keep the following anatomy of the forecast visible: one trip saved at
    # most, 3 slots from the home test site, anticipated useful fraction.
    def meal_value(estimate, distance=3):
        return np.clip(estimate/28,0,1) * need[:,None] * distance*COST
    def pick(a):
        return choose(a,first,eligible)
    base_value = meal_value(p.belief)
    old_value = compose(entrance,before,base_value)
    new_value = compose(entrance,switched,base_value)
    estimates = []
    directions, cached, recent_only, flip, table = [], [], [], [], []
    for change in (0,1):
        rich = p.fertile() ^ change
        guess = food_memory(p, rich, order)
        estimates.append(guess)
        col(f'taste{change}',guess.argmax(1)==rich)
        values = meal_value(guess)
        for rewired in (0,1):
            marker = car ^ junction ^ rewired
            memory = observe(before,car,marker)
            v = compose(entrance,memory,values)
            target = initial_left ^ rewired ^ rich
            code = f'{change}{rewired}'
            action = col('act'+code,pick(v))
            directions.append(col('dir'+code,score(action,target)))
            cached.append(score(pick(compose(entrance,before,values)),target))
            recent_only.append(score(entrance ^ car,target)*eligible)
            flip.append(score(initial_left ^ p.fertile() ^ (change | rewired),target)*eligible)
            # Reference truth-table strategy. Identical local information.
            lookup = np.where((entrance^memory)[:,None]==0, values, values[:,::-1])
            table.append(score(pick(lookup),target))
    for name,arr in zip(('four','cached','recent','flip','table'),(directions,cached,recent_only,flip,table)):
        col(name,np.mean(arr,axis=0))
    np.testing.assert_array_equal(report['table'],report['four'])

    # Natural nutrition memory at the decision. No taste manipulation here.
    true_target = initial_left ^ 1 ^ p.fertile()
    seen, missed = col('seen',pick(new_value)), col('missed',pick(old_value))
    key_car = observe(before,car,car ^ switched)
    irrelevant_car = observe(before,car,blank)
    for name,current,memory in [('corrected',missed,key_car),('masked',missed,irrelevant_car),
                                ('confirmed',seen,key_car),('unchanged',missed,before)]:
        v = compose(entrance,memory,base_value)
        col(name,choose(v,later,again,current))
    col('correct',true_target)
    col('reveal',score(report['corrected'],true_target)-score(report['masked'],true_target))
    col('misled',score(missed,true_target))
    col('informed',score(seen,true_target))
    col('valid_change',(missed>=0)&(report['corrected']!=missed))
    col('false_change',(missed>=0)&(report['unchanged']!=missed))
    col('free_correct',score(choose(new_value,later,again,missed,cost=0),true_target))
    col('paid_correct',score(report['corrected'],true_target))
    col('paid_masked',score(report['masked'],true_target))
    col('prep',seen>=0)
    col('reserve_prep',pick(meal_value(p.belief,0))>=0)
    col('near_prep',pick(compose(entrance,switched,meal_value(p.belief,1)))>=0)
    # Observed potential outcomes. Only first actions are joined to the single-slot intervention.
    for near in (0,1):
        def field(branch,k):
            return np.array([float(paths[arm,int(i),near,branch][k]) for i in ids])
        np.testing.assert_array_equal(slots.offer, field('none','start_t'))
        for label,action in [('know',seen),('miss',missed),('hint',pick(base_value*0))]:
            for suffix,k in [('time','minutes'),('delay','breakfast'),('sleep','sleep'),('floor','minimum')]:
                result = np.where(action<0,field('none',k),
                                  np.where(action==true_target,field('good',k),field('bad',k)))
                col(f'{label}{near}_{suffix}',field('none',k)-result)
        col('ideal'+str(near),field('none','minutes')-field('good','minutes'))

    # Card marks have no food information during this task.
    pair, mix, never, history = sample_cards(events,seed,ids)
    count = CONF['passive_exposures']
    slow = pair * CONF['slow_decay']**count
    quick = pair * (1-CONF['card_alpha'])**count
    scale = np.maximum(1e-12,slow.max(1,keepdims=True))
    card_target = initial_left ^ 1 ^ tile
    col('card_target',card_target)
    col('strength',slow[:,0])
    col('mix_strength',mix[:,0]-mix[:,1])
    # Use independently assigned pairing labels, never a fixed favourite.
    def results(label,v,route=switched,cost=COST):
        val = v[rows[:,None],tile[:,None]^np.arange(2)]
        a = choose(compose(entrance,route,val),first,eligible,cost=cost)
        b = choose(compose(entrance,route,val[:,::-1]),first,eligible,cost=cost)
        col(label+'_a',a)
        col(label+'_b',b)
        col(label+'_rate',((a>=0).astype(float)+(b>=0))/2)
        col(label+'_effect',(score(a,card_target)-score(b,card_target))/2)
        return a
    card = results('slow',slow)
    results('quick',quick)
    results('neutral',never)
    results('mixed',mix*CONF['slow_decay']**count)
    results('norm',slow/scale*.5)
    results('outdated',slow,before)
    results('double',slow,cost=COST*2)
    results('immediate',slow*0)
    swapped = np.roll(tile,1)
    donor = np.roll(slow,1,axis=0)[rows[:,None],(swapped^tile)[:,None]^np.arange(2)]
    results('swap',donor)
    col('card_direction',score(card,card_target))
    col('donor_direction',score(report['swap_a'],initial_left ^ 1 ^ swapped))
    # Cards occupy the same first and check slots as the sham, whether used or not.
    parcel = np.where(card<0,-1,card ^ initial_left ^ 1)
    actual_card, card_trace = card_day(p,parcel)
    np.testing.assert_array_equal(neutral_day,card_trace)
    col('delivered',actual_card.delivered)
    col('viewed',actual_card.viewed)
    col('view_score',score(actual_card.viewed,tile))
    col('food_change',10*(np.isin(card_trace[:,:,5],[11,12,14,15]).sum(1)-
                          np.isin(no_device[:,:,5],[11,12,14,15]).sum(1)))
    col('sleep_change',10*((card_trace[:,:,5]==13).sum(1)-(no_device[:,:,5]==13).sum(1)))
    col('slot_min',10*(card_trace[:,:,5]==17).sum(1))
    np.savez_compressed(OUT/f'memory-{key}', ids=ids,design=design,draws=draws,
                        nutrition=estimates,pair=pair,mix=mix,never=never,history=history,
                        evening_energy=evenings,breakfast=morning,offer=slots.offer,
                        second=slots.second,matched_trace=card_trace)
    output = [{k:v[i].item() for k,v in report.items()} for i in rows]
    return output


def run(seed):
    OUT.mkdir(exist_ok=True,parents=True)
    with (MORN/f'paths-{seed}.csv').open(encoding='utf-8-sig') as f:
        paths = {(r['arm'],int(r['id']),int(r['near']),r['branch']):r for r in csv.DictReader(f)}
    rows = [row for arm in CONF['arms'] for row in probe(seed,arm,paths)]
    write_csv(OUT/f'paths-{seed}.csv',rows)
    print(seed,len(rows),flush=True)


if __name__=='__main__':
    import sys
    for batch in map(int,sys.argv[1:] or [*CONF['discovery'],CONF['example'],CONF['replication']]):
        run(batch)
