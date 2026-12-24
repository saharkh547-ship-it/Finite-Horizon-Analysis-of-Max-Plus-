"""Checks for the ordering theorem, both obstructions and Theorem 4.1 with its sharpness examples.
Standard library only; run from any directory."""
import random

def walks(E, K, starts):
    def go(v, p, start):
        yield start, p, v
        if len(p) < K:
            for i, e in enumerate(E):
                if e[0] == v:
                    yield from go(e[1], p + [i], start)
    for s in starts:
        yield from go(s, [], s)

def cycles(E, start, p):
    stack, found = [start], set()
    for i in p:
        v = E[i][1]
        if v in stack:
            k = stack.index(v); c = stack[k:]; m = c.index(min(c))
            found.add(tuple(c[m:] + c[:m])); del stack[k + 1:]
        else:
            stack.append(v)
    return found

def top(c, G):
    return sum(sorted(c, reverse=True)[:G])

def value(E, p, G):  # E[i] = (u, v, nominal, width); TI value of one walk
    m = {}
    for i in p:
        m[i] = m.get(i, 0) + 1
    return sum(E[i][2] for i in p) + top([m[i] * E[i][3] for i in m], G)

def report(name, E, K, starts, G):
    W = list(walks(E, K, starts))
    best = max(value(E, p, G) for _, p, _ in W)
    one = max(value(E, p, G) for s, p, _ in W if len(cycles(E, s, p)) <= 1)
    opt = [(s, [E[i][1] for i in p]) for s, p, _ in W if value(E, p, G) == best]
    print(name, "| value", best, "| best one-cycle", one, "| optimal walks", opt)
    return best, one

# nodes 0..3
nominal = [(0,1,1,0), (1,0,1,0), (1,2,1,0), (2,0,1,0), (0,3,2,0)]
assert report("nominal obstruction", nominal, 6, [0], 0) == (7, 6)
# s,h,t,u,v,z = 0..5
active = [(0,1,1,1), (1,2,1,1), (1,3,1,0), (3,1,1,0), (1,4,1,0), (4,5,1,0), (5,1,1,0)]
assert report("all-active unit weights", active, 7, range(6), 2) == (9, 8)

rng, violations, strict, N = random.Random(1), 0, 0, 4000
for _ in range(N):
    n = rng.randint(2, 5)
    pairs = [(u, v) for u in range(n) for v in range(n)]
    E = [(u, v, rng.randint(0, 5), rng.randint(0, 6))
         for u, v in rng.sample(pairs, rng.randint(1, min(7, n * n)))]
    K, G = rng.randint(1, 7), rng.randint(0, 4)
    P = [p for _, p, _ in walks(E, K, range(n))]
    mu = max([p.count(i) for p in P for i in set(p)] + [0])
    tv = lambda g: max(sum(E[i][2] for i in p) + top([E[i][3] for i in p], g) for p in P)
    ti = max(value(E, p, G) for p in P)
    end = tv(min(mu * G, K))
    add = tv(G) + max(mu - 1, 0) * top([e[3] for e in E], G)
    violations += not (tv(G) <= ti <= end <= add)
    strict += end < add
print("random instances", N, "| violations", violations, "| endpoint strictly tighter", strict)
assert violations == 0

# Theorem 4.1: improved lower bound on random instances (nominal weights >= 0)
def longest(E, K, x0, wt):
    F = dict(x0); best = max(F.values())
    for _ in range(K):
        G = {}
        for i, (u, v) in enumerate(E):
            if u in F:
                G[v] = max(G.get(v, F[u] + wt[i]), F[u] + wt[i])
        F = G
        best = max([best] + list(F.values()))
    return best

from itertools import combinations
rng, checked, bad = random.Random(7), 0, 0
while checked < 3000:
    n = rng.randint(1, 5)
    pairs = [(u, v) for u in range(n) for v in range(n)]
    E = rng.sample(pairs, rng.randint(1, min(8, len(pairs))))
    a = [rng.randint(0, 5) for _ in E]; w = [rng.randint(0, 5) for _ in E]
    x0 = {s: rng.randint(-4, 4) for s in rng.sample(range(n), rng.randint(1, n))}
    G = rng.randint(0, 3)
    idx = {e: i for i, e in enumerate(E)}
    reach = set(x0)
    for _ in range(n):
        reach |= {v for u, v in E if u in reach}
    means = []
    def simple(start, path):
        for u, v in E:
            if u == path[-1]:
                if v == start:
                    C = [idx[(path[k], (path + [start])[k + 1])] for k in range(len(path))]
                    means.append((sum(a[i] for i in C) + top([w[i] for i in C], G)) / len(C))
                elif v > start and v not in path:
                    simple(start, path + [v])
    for s in reach:
        simple(s, [s])
    if not means:
        continue
    lam = max(means)
    # Lemma on computing lambda: closed walks of length <= n with TV-type budget
    closed = []
    def extend(s, v, p):
        if p and v == s:
            closed.append((sum(a[i] for i in p) + top([w[i] for i in p], G)) / len(p))
        if len(p) < n:
            for i, (x, y) in enumerate(E):
                if x == v:
                    extend(s, y, p + [i])
    for s in reach:
        extend(s, s, [])
    assert abs(max(closed) - lam) < 1e-9
    for K in (n - 1, n + 3, 4 * n + 1):
        ti = max(longest(E, K, x0, [a[i] + (w[i] if i in S else 0) for i in range(len(E))])
                 for r in range(G + 1) for S in combinations(range(len(E)), r))
        up = K * lam + max(x0.values()) + (n - 1) * max(a[i] + w[i] for i in range(len(E)))
        low = K * lam + min(x0.values()) - (n - 1) * lam
        bad += not (low - 1e-9 <= ti <= up + 1e-9)
    checked += 1
print("Theorem 4.1 instances", checked, "| violations", bad, "| cycle-time lemma agreed on all")
assert bad == 0

# sharpness examples
for n in range(1, 7):
    E = [(i, i + 1) for i in range(n - 1)] + [(n - 1, n - 1)]
    for K in range(n - 1, n + 6):
        assert longest(E, K, {0: 0}, [1] * (n - 1) + [0]) == n - 1
        assert longest(E, K, {0: 0}, [0] * (n - 1) + [1]) == K - n + 1
print("sharpness examples confirmed")
