"""Brute-force check of the lower-bound construction.

T0: root P (core), alternative groups G_1..G_m of P (leaves).
T_F: T0 + or(P, F), F = all children except one chosen child c_i per group.
Closed target = stated clauses + every implied clause of <= 2 literals + groups.
Partial query e_Y: answer no iff e_Y violates a member of T with scope in Y.
Claim: for each partial query, at most one T_F answers differently from T0.
"""
import itertools, sys

def run(sizes, overlap_or=False):
    groups, names = [], ['P']
    for i, s in enumerate(sizes):
        g = [f'g{i}_{j}' for j in range(s)]
        groups.append(g); names += g
    idx = {v: k for k, v in enumerate(names)}
    n = len(names)
    lit = lambda v, pos: (idx[v], pos)
    stated0 = [[lit('P', True)]]
    for g in groups:
        for c in g:
            stated0.append([lit(c, False), lit('P', True)])
        stated0.append([lit('P', False)] + [lit(c, True) for c in g])
        for a, b in itertools.combinations(g, 2):
            stated0.append([lit(a, False), lit(b, False)])
    allx = list(itertools.product([0, 1], repeat=n))
    sat = lambda cl, e: any(e[v] == (1 if p else 0) for v, p in cl)
    def closed(stated):
        sols = [e for e in allx if all(sat(c, e) for c in stated)]
        imp = []
        for k in (1, 2):
            for vs in itertools.combinations(range(n), k):
                for ps in itertools.product([True, False], repeat=k):
                    cl = list(zip(vs, ps))
                    if all(sat(cl, e) for e in sols):
                        imp.append(cl)
        return stated + imp, sols
    T0, sol0 = closed(stated0)
    Fs = []
    for choice in itertools.product(*groups):
        F = [c for g in groups for c in g if c not in choice]
        TF, solF = closed(stated0 + [[lit('P', False)] + [lit(c, True) for c in F]])
        assert len(solF) == len(sol0) - 1
        Fs.append(TF)
    def ask(T, e):  # e: dict var->val (partial)
        return not any(all(v in e for v, _ in c) and not sat(c, e) for c in T)
    worst = 0
    for assign in itertools.product([None, 0, 1], repeat=n):
        e = {k: a for k, a in enumerate(assign) if a is not None}
        a0 = ask(T0, e)
        diff = sum(ask(TF, e) != a0 for TF in Fs)
        worst = max(worst, diff)
    return worst, len(Fs)

for sizes in [(2, 2), (3, 3), (2, 2, 2), (3, 2, 2), (2, 2, 2, 2)]:
    print(sizes, 'max #T_F separated by one query:', *run(sizes))
