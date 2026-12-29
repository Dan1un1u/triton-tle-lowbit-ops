"""Recover a binary FP32 addition tree from exact cancellation triples.

A probe places +2**26, -2**26, 1 at a,b,c and zeros elsewhere. Either
large magnitude absorbs a unit under FP32 nearest-even. The answer is 1
iff a and b have a shared ancestor below the one they share with c.
Sources are labelled. Sibling order is immaterial to finite addition.
"""
from itertools import combinations


def triples(n=8):
    return [(a,b,c) for a,b in combinations(range(n),2) for c in range(n) if c not in (a,b)]


def values(a,b,c,n=8):
    assert 0<=a<b<n and 0<=c<n and c not in (a,b)
    return [2**26 if k==a else -2**26 if k==b else 1 if k==c else 0 for k in range(n)]


def evaluate(tree,leaves,combine):
    if isinstance(tree,int): return leaves[tree]
    a,b=tree
    return combine(evaluate(a,leaves,combine),evaluate(b,leaves,combine))


def infer(answers,n=8):
    samples=triples(n)
    if len(samples)!=len(answers) or any(v not in (0,1) for v in answers):
        raise ValueError("expected binary results on all triples")
    evidence={}
    for t,x in zip(samples,answers,strict=True):
        if x:
            k=tuple(sorted(t))
            if k in evidence: raise ValueError("multiple closest pairs")
            evidence[k]=t[:2]
    if len(evidence)!=len(samples)//3: raise ValueError("missing closest pair")

    def rec(leaves):
        if len(leaves)==1: return leaves[0]
        edges={k:set() for k in leaves}
        for t in combinations(leaves,3):
            a,b=evidence[t]
            edges[a].add(b)
            edges[b].add(a)
        side=set()
        frontier={leaves[0]}
        while frontier:
            v=frontier.pop()
            side.add(v)
            frontier.update(edges[v]-side)
        if len(side)==len(leaves): raise ValueError("inconsistent rooted triples")
        other=set(leaves)-side
        # Require a binary split, not merely one connected component.
        for t in combinations(leaves,3):
            e=set(evidence[t])
            a,b=side.intersection(t),other.intersection(t)
            if (len(a)==2 and e!=a) or (len(b)==2 and e!=b):
                raise ValueError("triples disagree on this split")
        return rec(sorted(side)),rec(sorted(other))
    return rec(list(range(n)))
