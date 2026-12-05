"""Corpus shape: root r, mandatory children q1..qm (core), each q_i with an
alternative pair {a_i,b_i}.  T0 = closed target of this model.
M'_F (in L_FM): same features, a_i,b_i moved under r as optional leaves, CTCs
a_i v b_i, ~a_i v ~b_i, or-group orc(r,F), F = one child per pair; q_i keep
mandatory under r.  Check: each partial query separates at most one M'_F from T0."""
import itertools
def sat(cl,e): return any(e[v]==(1 if p else 0) for v,p in cl)
def closed(stated,n):
    allx=list(itertools.product([0,1],repeat=n)); sols=[e for e in allx if all(sat(c,e) for c in stated)]
    imp=[list(zip(vs,ps)) for k in (1,2) for vs in itertools.combinations(range(n),k)
         for ps in itertools.product([True,False],repeat=k) if all(sat(list(zip(vs,ps)),e) for e in sols)]
    return stated+imp, sols
def ask(T,e): return not any(all(v in e for v,_ in c) and not sat(c,e) for c in T)
m=3; r=0; q=[1,2,3]; A=[4,6,8]; B=[5,7,9]; n=10
st0=[[(r,True)]]+[[(qi,False),(r,True)] for qi in q]+[[(r,False),(qi,True)] for qi in q]
for i in range(m):
    st0+=[[(A[i],False),(q[i],True)],[(B[i],False),(q[i],True)],[(q[i],False),(A[i],True),(B[i],True)]]+([[(A[i],False),(B[i],False)]] if i>0 else [])
T0,s0=closed(st0,n); Ts=[]
for ch in itertools.product(*[(A[i],B[i]) for i in range(m)]):
    F=[c for c in A+B if c not in ch]
    st=[[(r,True)]]+[[(qi,False),(r,True)] for qi in q]+[[(r,False),(qi,True)] for qi in q]
    st+=[[(c,False),(r,True)] for c in A+B]+[[(A[i],True),(B[i],True)] for i in range(m)]+[[(A[i],False),(B[i],False)] for i in range(1,m)]
    st+=[[(r,False)]+[(c,True) for c in F]]
    TF,sF=closed(st,n); assert len(sF)==len(s0)-1; Ts.append(TF)
worst=0
for assign in itertools.product([None,0,1],repeat=n):
    e={k:a for k,a in enumerate(assign) if a is not None}; a0=ask(T0,e)
    worst=max(worst,sum(ask(T,e)!=a0 for T in Ts))
print('pair 0 = or-group; pairs under distinct core parents: targets',len(Ts),'max separated per query',worst)
