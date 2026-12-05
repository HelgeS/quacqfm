"""(b) Pairs under a core parent, all targets in L_FM:
T0 = root P, m alternative groups {a_i,b_i}.
M_F = root P, optional leaves, CTCs a_i v b_i, ~a_i v ~b_i, one or-group F of P
(one child per pair, disjoint, so M_F is in L_FM).  Closed targets, partial queries.
Checks that each partial query separates at most one M_F from T0
(Proposition prop:lower (b) of paper-featacq/graphbias_uvl.tex)."""
import itertools
def lits_ok(cl, e): return any(e[v] == (1 if p else 0) for v, p in cl)
def closed(stated, n):
    allx = list(itertools.product([0,1], repeat=n))
    sols = [e for e in allx if all(lits_ok(c, e) for c in stated)]
    imp = [list(zip(vs, ps)) for k in (1,2) for vs in itertools.combinations(range(n), k)
           for ps in itertools.product([True,False], repeat=k)
           if all(lits_ok(list(zip(vs, ps)), e) for e in sols)]
    return stated + imp, sols
def ask(T, e): return not any(all(v in e for v,_ in c) and not lits_ok(c, e) for c in T)
for m in (3, 4):
    n = 1 + 2*m; P = 0; A = [1+2*i for i in range(m)]; Bv = [2+2*i for i in range(m)]
    base = [[(P,True)]] + [[(c,False),(P,True)] for c in range(1,n)]
    T0s = base + [[(P,False),(A[i],True),(Bv[i],True)] for i in range(m)] + [[(A[i],False),(Bv[i],False)] for i in range(m)]
    T0, s0 = closed(T0s, n)
    Ts = []
    for ch in itertools.product(*[(A[i],Bv[i]) for i in range(m)]):
        F = [c for c in range(1,n) if c not in ch]
        Ms = base + [[(A[i],True),(Bv[i],True)] for i in range(m)] + [[(A[i],False),(Bv[i],False)] for i in range(m)] + [[(P,False)]+[(c,True) for c in F]]
        TF, sF = closed(Ms, n); assert len(sF) == len(s0)-1; Ts.append(TF)
    worst = 0
    for assign in itertools.product([None,0,1], repeat=n):
        e = {k:a for k,a in enumerate(assign) if a is not None}
        a0 = ask(T0, e); worst = max(worst, sum(ask(T, e) != a0 for T in Ts))
    print(f'pairs m={m}: {len(Ts)} L_FM targets, max separated per query = {worst}')
