"""Is sol(T_F) the solution set of an L_FM model?  Exhaustive in the form the hand
proof reduces to: implied clauses of <=2 literals + a set of pairwise disjoint
or-groups orc(Q,G) (|G|>=2), each implied by sol(T_F), each child implying Q."""
import itertools
def run(sizes):
    n = 1 + sum(sizes); P = 0; groups=[]; k=1
    for s in sizes: groups.append(list(range(k,k+s))); k+=s
    allx = list(itertools.product([0,1], repeat=n))
    def inT0(e): return e[P]==1 and all(sum(e[c] for c in g)==1 for g in groups)
    s0 = [e for e in allx if inT0(e)]
    ch = tuple(g[0] for g in groups); F = [c for g in groups for c in g if c not in ch]
    sF = set(e for e in s0 if any(e[c] for c in F))
    sat = lambda cl,e: any(e[v]==(1 if p else 0) for v,p in cl)
    imp = [list(zip(vs,ps)) for kk in (1,2) for vs in itertools.combinations(range(n),kk)
           for ps in itertools.product([True,False],repeat=kk) if all(sat(list(zip(vs,ps)),e) for e in sF)]
    base = set(e for e in allx if all(sat(c,e) for c in imp))
    # implied or-groups orc(Q,G): every child implies Q (an implied binary), clause implied
    impl = lambda a,b: all(e[a]<=e[b] for e in sF)
    cands=[]
    for Q in range(n):
        kids=[c for c in range(n) if c!=Q and impl(c,Q)]
        for r in range(2,len(kids)+1):
            for G in itertools.combinations(kids,r):
                if all(e[Q]==0 or any(e[c] for c in G) for e in sF): cands.append((Q,set(G)))
    # search disjoint subfamilies (children disjoint) whose conjunction gives sF
    found=False
    def rec(i, used, sol):
        nonlocal found
        if found: return
        if sol==sF: found=True; return
        for j in range(i,len(cands)):
            Q,G=cands[j]
            if G & used: continue
            rec(j+1, used|G, set(e for e in sol if e[Q]==0 or any(e[c] for c in G)))
    rec(0,set(),base)
    print(sizes, 'implied group candidates:',len(cands),' L_FM model with sol(T_F):',found)
for s in [(2,2,2),(3,3,3),(3,2,2),(3,3,2),(4,3,3)]: run(s)
