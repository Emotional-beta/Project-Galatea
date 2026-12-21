"""003-F extended: rotating desks and two ways to retrieve personal counts."""
from workshop import Workshop, D, mix, np, probabilities
from visits import GuestHall, roster


class VisitingShop(GuestHall, Workshop):
    def __init__(self, p, steps, state, channel, prior=None):
        if channel not in ('texture', 'pooled'):
            raise ValueError('Expected texture or pooled')
        super().__init__(p, steps, state, 'shared', prior)
        self.channel = channel
        home, guest, _ = roster(p.seed, p.ids, self.table_side)
        self.textures = self.marks[np.column_stack((home, guest))]
        self._raw_counts = []
        self._swapped = []

    def before(self, p, act):
        # Transfer the storage flag with the disc, before Workshop records it.
        t = p.tick-self.begin
        incoming = self.switched[:,t] & (self.table_side == -1)
        self.stored[incoming] = self.stored[self.partner[incoming,t]]
        super().before(p, act)

    def distribution(self, r, slot, cue, mark, legal, routine):
        if self.channel == 'texture':
            return super().distribution(r, slot, cue, mark, legal, routine)
        base = probabilities(legal, routine, self.habit[r, slot, cue])
        counts = np.zeros((len(r), 6), 'i4')
        seen = mark >= 0
        counts[seen] = self.texture_habit[r[seen], slot[seen], cue[seen]].sum(axis=1)
        return mix(base, legal, counts), base

    def inside_moves(self, p, r, t, draw):
        # Match Workshop's order before GuestHall temporarily switches mate
        # and Workshop learns the action. Keep switching slots for auditing.
        ask = (self.slot[r,t] == 1) & self.seen[r,t] & self.near[self.partner[r,t],t]
        rows = r[ask]
        if len(rows):
            cue = self.cue[rows,t]
            labels = self.textures[rows]
            current = self.condition[rows,t]
            assert np.array_equal(self.shape[rows,t], labels[np.arange(len(rows)), current])
            self._raw_counts.append(self.texture_habit[rows[:,None], 1, cue[:,None], labels])
            other = labels[np.arange(len(rows)), 1-current]
            pos = p.y.pos[rows]
            legal = np.column_stack((D[pos] != pos[:,None], np.zeros(len(rows), bool)))
            swapped, _ = self.distribution(rows, self.slot[rows,t], cue, other, legal,
                                           p.routine[rows,0])
            self._swapped.append(swapped)
        super().inside_moves(p, r, t, draw)
        if len(rows):
            assert np.array_equal(self._forks[-1][0], rows)

    def fork_log(self):
        log = super().fork_log()
        log['raw_counts'] = (np.concatenate(self._raw_counts) if self._raw_counts
                             else np.empty((0,2,6), 'i4'))
        log['swapped'] = (np.concatenate(self._swapped) if self._swapped
                          else np.empty((0,6)))
        assert len(log['i']) == len(log['raw_counts']) == len(log['swapped'])
        return log
