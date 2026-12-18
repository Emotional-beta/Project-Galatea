"""Personal forward model. Only observe() writes experience."""
from collections import Counter, defaultdict, deque
from functools import lru_cache

# Reach and movement options are visible to the body, including a closed cell.
@lru_cache(maxsize=30000)
def options(s, wall=-2, tie=1):
    p, a, b = s
    def distance(x):
        return -1 if x < 0 else abs(p%5-x%5) + abs(p//5-x//5)
    x, y = distance(a), distance(b)
    item = 1 if x < y else 2 if y < x else tie
    moves = tuple(i for i, q in enumerate((p-1,p+1,p-5,p+5))
                  if 0 <= q < 25 and distance(q)==1 and q!=wall)
    hand = (4,) if min(x,y)<=1 else ()
    return moves + hand + (tuple(i+5 for i in moves) if min(x,y)==0 else ()), item


def key(s, action):
    return action, (-1 in s)


def effect(s, t):
    if s[0]!=t[0]:
        return ('move', t[0]-s[0])
    for j in (1,2):
        if s[j]!=t[j]:
            return ('take',0) if t[j]<0 else ('put', t[j]-s[0])
    return ('stay',0)


def apply(s, change, j):
    kind, delta = change
    q = s[0]+delta
    if kind=='stay' or not 0<=q<25:
        return s
    t = list(s)
    if kind=='move':
        t[0] = q
    elif kind=='take':
        if -1 in s:
            return s
        t[j] = -1
    else:
        t[j] = q
    return tuple(t)


class Model:
    def __init__(self, records=(), mode='memory'):
        self.records = deque(records, maxlen=256)
        self.mode = mode
        self.table = None

    def observe(self, state, action, after):
        self.records.append((state,action,after))
        self.table = None

    def compile(self):
        counts = defaultdict(Counter)
        for s,a,t in self.records:
            k = key(s,a)
            e = effect(s,t)
            counts[None if self.mode=='blind' else k][e] += 1
            if self.mode=='memory':
                # Local context retrieves exceptional outcomes, e.g. a sloping floor.
                counts[k,s[0]][e] += 1
        self.table = {k:v.most_common(1)[0][0] for k,v in counts.items()}

    def predict(self, state, action, tie=1):
        if self.table is None:
            self.compile()
        k = None if self.mode=='blind' else key(state,action)
        change = self.table.get((k,state[0]),self.table.get(k, ('stay',0)))
        return apply(state,change,options(state,tie=tie)[1])


def region(q, bins):
    if q in bins:
        return bins.index(q)
    return 2 if q>=20 else 3 if q in (2,7) else 4


def plan(model, state, bins, values, wall=-2, horizon=6, goal=None, shuffle=None):
    """Return one predicted route. values[j-1,region] is centered at zero."""
    if goal and state[goal[0]]==bins[goal[1]]:
        return (10,)
    queue = deque([(state,())])
    seen = {state}
    routes = []
    while queue:
        s, path = queue.popleft()
        legal, j = options(s,wall)
        for action in legal:
            t = model.predict(s,action)
            if t==s:
                continue
            route = path+(action,)
            if t[j]!=s[j] and t[j]>=0:
                area = region(t[j],bins)
                score = float((j,area)==goal) if goal else values[j-1,area]
                if goal and score and shuffle is None:
                    return route
                routes.append((score,route))
            elif len(route)<horizon and t not in seen:
                seen.add(t)
                queue.append((t,route))
    if not routes:
        return ()
    scores, paths = zip(*routes)
    if shuffle is not None:
        scores = list(scores)
        shuffle.shuffle(scores)
    i = max(range(len(paths)),key=lambda i:scores[i]*.93**len(paths[i]))
    return paths[i] if scores[i]>0 else ()
