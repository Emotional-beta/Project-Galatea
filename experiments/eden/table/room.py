"""Agents in local coordinates see a common table from opposing sides."""
import json
from pathlib import Path
import sys
from public_floor import BASE, D, DOORS, ENTRY, Floor, old_before
from c_life import (np, f, G, DAY, Relay, SITE, seq, Hands, action, EXAMPLE, readnp)
from motion import dual, choose, scalar_draws

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'config.json').read_text(encoding='utf8'))
T = CFG['days']*DAY
TURN, IDLE, ALONE = 4, 5, 6
# A portal and a lever are different possible uses of the same ten minutes.
CHANCE = CFG['entry']
PORTAL = np.full(BASE+12,-1,'i1')
PORTAL[DOORS] = (0,1)


def probabilities(legal, routine, history):
    """The same start/idle prior as the neutral K1 policy in an empty hand."""
    m = legal.sum(-1)
    assert (m >= 1).all()
    start = 1/(1+np.exp(-4.15*routine))
    base = np.column_stack((legal*(start/m)[:,None],1-start))
    available = np.column_stack((legal,np.ones(len(m),bool)))
    observed = history*available
    w = CFG['condition_weight']
    return (1-w)*base + w*(6*base+observed)/(6+observed.sum(1,keepdims=True))


def choose_room(legal, routine, history, u):
    prob = probabilities(legal,routine,history)
    action_code = (prob[:,:-1].cumsum(1)<u[:,None]).sum(1)
    return action_code,prob[:,TURN]


def orientation(seed, ids, a, mate):
    # A single desk column; opposite signs in the two viewpoints.
    r = np.flatnonzero(a | (mate<0))
    side = np.zeros(len(ids),'i1')
    side[r] = [2*int(np.random.default_rng([CFG['sides_seed'],seed,int(i)]).integers(2))-1
               for i in ids[r]]
    valid = r[mate[r]>=0]
    side[mate[valid]] = -side[valid]
    return side


class House(Floor):
    def play(self,mask,draw):
        t = self.observer
        now = self.tick-t.begin
        here = self.y.pos
        indoor = here>=BASE
        entering = mask & (PORTAL[here]>=0) & (self.y.obj>=0).all(1) & t.gate[:,now] & ~t.flick[:,now]
        t.enter[:,now] = entering
        t.offer[:,now] = mask & (PORTAL[here]>=0) & (self.y.obj>=0).all(1)
        active = mask & indoor
        left = mask & ~indoor & ~entering
        chosen = np.full(len(mask),10,int)
        if left.any():
            # The old gesture lookup covers only the old map. Masked rows take
            # no action there. Restore their true indoor position immediately.
            saved = here[indoor].copy()
            here[indoor] = 12
            try:
                chosen[left] = super().play(left,draw)
            finally:
                self.y.pos[indoor] = saved
        if entering.any():
            self.y.pos[entering] = ENTRY[PORTAL[self.y.pos[entering]]]
            self.routine[entering,0] += .012*(.5-self.routine[entering,0])
        if active.any():
            t.inside_moves(self,np.flatnonzero(active),now,draw)
        return chosen[mask]


class Hall(Relay):
    Actor = House

    def __init__(self,p,steps,state,mode='shared',prior=None):
        super().__init__(p,steps,state)
        assert mode in ('closed','private','shared')
        self.room_mode = mode
        n = len(p.ids)
        self.table_side = orientation(p.seed,p.ids,self.a,self.mate)
        # The old 0.10 lever opportunity takes precedence.
        self.gate = seq(CFG['seed'],p.seed,p.ids,p.tick,steps,CHANCE/.9)
        if mode == 'closed':
            self.gate.fill(False)
        self.lottery = np.zeros((n,steps),bool)
        r = np.flatnonzero(self.a)
        if len(r):
            self.lottery[r] = seq(CFG['tie_seed'],p.seed,p.ids[r],p.tick,steps,.5)
            self.lottery[self.mate[r]] = ~self.lottery[r]
        self.habit = np.zeros((n,6,7,6),'i4')
        self.cool = np.zeros(n,'i1')
        self.last_other = np.zeros(n,bool)
        self.pattern = np.zeros(n,'i1')
        if prior is not None:
            for k in ('habit','cool','last_other','pattern'):
                setattr(self,k,prior[k].copy())
            np.testing.assert_array_equal(self.table_side,prior['table_side'])
        self.habit0 = self.habit.copy()
        for k in ('enter','offer','near','seen','won','release_other','tie'):
            setattr(self,k,np.zeros((n,steps),bool))
        for k in ('slot','cue','shape','remaining','picture','intent','hidden','device','if_open'):
            setattr(self,k,np.full((n,steps),-1,'i1'))
        for k in ('p_turn','p_hidden','p_open'):
            setattr(self,k,np.full((n,steps),-1,'f4'))

    def before(self,p,act):
        old_before(self,p,act)
        t = p.tick-self.begin
        pos = p.y.pos
        self.before_position[:,t] = pos
        self.free[:,t] = act == -1
        awake = (act != 13) & p.alive
        inside = pos>=BASE
        safe = np.where(inside,12,pos)
        self.view[:,t] = dual(safe,safe,awake,self.mate,self.side,self.marks,self.enabled)
        slot = np.where(inside,(pos-BASE)%6,-1)
        self.slot[:,t] = slot
        self.near[:,t] = inside & (slot%3-1 == self.table_side)
        see = inside & awake & (self.mate>=0) & inside[self.mate]
        self.seen[:,t] = see
        self.cue[:,t] = np.where(see,5-slot[self.mate],ALONE)
        self.shape[:,t] = np.where(see,self.marks[self.mate],-1)
        self.remaining[:,t] = self.cool
        self.release_other[:,t] = (self.cool==0) & self.last_other
        self.picture[:,t] = self.pattern

    def inside_moves(self,p,r,t,draw):
        slot = self.slot[r,t]
        cue = self.cue[r,t]
        legal = np.column_stack((D[p.y.pos[r]] != p.y.pos[r,None],
                                 self.near[r,t] & (self.cool[r]==0)))
        old = p.routine[r,0]
        u = draw[r,1]
        hist = self.habit[r,slot,cue]
        actual, turn = choose_room(legal, old, hist, u)
        hidden, alt = choose_room(legal, old, self.habit[r,slot,ALONE], u)
        # A mechanical shape at the same position. Visual coordinates are
        # reconstructed from its pose. Neither curve reads a category label.
        device_slot = np.where(self.seen[r,t],5-self.slot[self.mate[r],t],ALONE)
        device, _ = choose_room(legal,old,self.habit[r,slot,device_slot],u)
        np.testing.assert_array_equal(actual,device)
        opened = legal.copy()
        opened[:,TURN] = self.near[r,t]
        unlocked, p_open = choose_room(opened,old,hist,u)
        self.intent[r,t], self.p_turn[r,t] = actual, turn
        self.hidden[r,t], self.p_hidden[r,t] = hidden, alt
        self.device[r,t] = device
        self.if_open[r,t], self.p_open[r,t] = unlocked, p_open
        self.habit[r,slot,cue,actual] += 1
        moved = actual < TURN
        p.y.pos[r[moved]] = D[p.y.pos[r[moved]],actual[moved]]
        p.routine[r,0] += .012*((actual!=IDLE)-.5-old)

    def record(self,p,z,note):
        t = p.tick-1-self.begin
        ask = self.intent[:,t] == TURN
        assert not (ask & ((self.cool>0) | ~self.near[:,t])).any()
        competing = ask & ask[self.mate] & (self.mate>=0)
        self.tie[:,t] = competing
        shared = self.room_mode == 'shared'
        won = ask & (~competing | self.lottery[:,t]) if shared else ask
        self.won[:,t] = won
        other = won[self.mate] & (self.mate>=0) & shared
        assert not (won & other).any()
        changed = won | other
        self.last_other[self.cool==0] = False
        self.cool = np.maximum(0,self.cool-1)
        self.cool[changed] = CFG['cooldown']
        self.last_other[changed] = other[changed]
        self.pattern[changed] = (self.pattern[changed]+1)%8
        if shared:
            assert (self.pattern[self.a] == self.pattern[self.mate[self.a]]).all()
            assert (self.cool[self.a] == self.cool[self.mate[self.a]]).all()
        super().record(p,z,note)

    def signals(self):
        # A room occupant is absent from both glass windows. The private plants
        # still evolve regardless of who is visiting the public room.
        pos = self.before_position
        self.before_position = np.where(pos>=BASE,12,pos)
        try:
            return super().signals()
        finally:
            self.before_position = pos

    def room_data(self):
        return {k:getattr(self,k) for k in ('enter','offer','near','seen','won','release_other','tie',
              'slot','cue','shape','remaining','picture','intent','hidden','device','if_open',
              'p_turn','p_hidden','p_open','table_side','habit0')}

    def state(self, ids, begin, act, previous=None):
        # Last 96 personally observed indoor slots, no laboratory variables.
        page = np.dtype([('tick','i4'),('slot','i1'),('other_slot','i1'),('mark','i1'),
                         ('available','i1'),('picture','i1'),('action','i1'),('won','i1')])
        pages = np.full((len(ids),96),-1,page) if previous is None else previous['pages'].copy()
        for i in range(len(ids)):
            t = np.flatnonzero((self.slot[i]>=0) & (act[i]!=13))[-96:]
            if not len(t):
                continue
            pages[i] = np.roll(pages[i],-len(t))
            data = pages[i,-len(t):]
            data['tick'] = begin+t
            data['slot'] = self.slot[i,t]
            data['other_slot'] = np.where(self.seen[i,t],self.cue[i,t],-1)
            data['mark'] = self.shape[i,t]
            data['available'] = self.remaining[i,t]==0
            data['picture'] = self.picture[i,t]
            data['action'] = act[i,t]
            data['won'] = self.won[i,t]
        return dict(ids=ids,pages=pages,habit=self.habit,table_side=self.table_side, cool=self.cool,
                    last_other=self.last_other,pattern=self.pattern,tick=begin+act.shape[1])
