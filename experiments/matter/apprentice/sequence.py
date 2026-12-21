"""What an apprentice can do with unnamed buttons and their own sensory history."""
from typing import NamedTuple
from collections import defaultdict
import numpy as np


class View(NamedTuple):
    first:int
    second:int
    turned:int
    warm:int
    light:int
    hand:int


class Command(NamedTuple):
    button:int
    offset:int
    power:int


class Edge(NamedTuple):
    before:View
    move:Command
    after:View


def random_press(n,cut,rng):
    return Command(int(rng.integers(4)),int(rng.integers(n))-cut,int(rng.integers(1,25)))


def fit_row(move,n,cut):
    return Command(move.button,min(n-cut-1,max(-cut,move.offset)),move.power)


class Explorer:
    """Favour keys tried less often in the current visible situation."""
    def __init__(self):
        self.counts=defaultdict(lambda:np.zeros(4,int))

    def see(self,edge):
        self.counts[edge.before][edge.move.button]+=1

    def act(self,view,n,cut,rng):
        weight=(1.+self.counts[view])**(-.65)
        button=int(rng.choice(4,p=weight/weight.sum()))
        return Command(button,int(rng.integers(n))-cut,int(rng.integers(1,25)))


class Routes:
    """Finite-horizon planning on observed transitions. The panel is never consulted."""
    def __init__(self,episodes,*,relevance=None):
        groups=defaultdict(list)
        nodes={}
        for episode in episodes:
            for edge in episode:
                mass=1.
                if relevance is not None:
                    mass=relevance[edge.before[:2]]
                    if mass<=0:
                        continue
                    edge=Edge(anonymous(edge.before),edge.move,anonymous(edge.after))
                nodes.setdefault(edge.before,len(nodes))
                nodes.setdefault(edge.after,len(nodes))
                groups[edge.before,edge.move.button].append((edge,mass))
        self.nodes=nodes
        self.actions=defaultdict(list)
        for (view,button),entries in groups.items():
            edges,mass=zip(*entries)
            x=np.array([[e.move.offset/2.5,e.move.power/6] for e in edges])
            dist=np.square(x[:,None]-x[None,:]).sum(axis=2)
            weight=.15+np.exp(-.5*dist)
            if relevance is not None:
                weight*=np.asarray(mass)[None,:]
            # Each estimate borrows support from nearby settings on the same key.
            transition=weight/weight.sum(axis=1,keepdims=True)
            nxt=np.array([nodes[e.after] for e in edges],int)
            self.actions[view].append(([e.move for e in edges],nxt,transition))

    def plan(self,want,limit):
        finished=np.array([want(s) for s in self.nodes],float)
        value=finished.copy()
        policy={}
        for steps in range(1,limit+1):
            new=finished.copy()
            for view,groups in self.actions.items():
                idx=self.nodes[view]
                if finished[idx]:
                    continue
                options=[]
                for moves,nxt,transition in groups:
                    score=.94*(transition@value[nxt])
                    j=int(np.argmax(score))
                    options.append((float(score[j]),moves[j]))
                best,choice=max(options,key=lambda item:item[0])
                if best>0:
                    policy[view,steps]=choice
                    new[idx]=best
            value=new
        return policy


def anonymous(view):
    """Use a shared pair of placeholders after matching contexts by experience."""
    return View(0,0,*view[2:])


def next_move(policy,state,remaining,n,cut,rng):
    chosen=policy.get((state,remaining))
    return fit_row(chosen,n,cut) if chosen is not None else random_press(n,cut,rng)


def mispair(episodes,rng):
    """Preserve all seen views, action counts and next-view frequencies per view."""
    buckets=defaultdict(list)
    for episode in episodes:
        for e in episode:
            buckets[e.before].append(e.after)
    for options in buckets.values():
        rng.shuffle(options)
    return [[Edge(e.before,e.move,buckets[e.before].pop()) for e in ep] for ep in episodes]
