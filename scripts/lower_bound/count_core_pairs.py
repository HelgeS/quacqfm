"""Count groups under core parents (all ancestors mandatory) by child count."""
import sys, re, collections
for path in sys.argv[1:]:
    lines = open(path).read().split('\n')
    stack = []  # (indent, kind, name, core)
    sizes = collections.Counter(); ctc = 0; in_c = False
    for ln in lines:
        if ln.strip() == 'constraints': in_c = True; continue
        if in_c:
            if ln.strip(): ctc += 1
            continue
        if not ln.strip() or ln.strip()=='features': continue
        ind = len(ln) - len(ln.lstrip('\t')); tok = ln.strip()
        while stack and stack[-1][0] >= ind: stack.pop()
        if tok in ('mandatory','optional','or','alternative') or tok.startswith('['):
            stack.append((ind,'kw',tok,None)); continue
        name = tok.split()[0].strip('"')
        par = stack[-1] if stack else None
        if par is None: core = True
        else:
            pf = stack[-2] if len(stack) >= 2 else None
            core = par[2]=='mandatory' and pf[3]
        stack.append((ind,'f',name,core))
    # second pass: groups and their parent core-ness
    stack=[]; groups=[]
    for ln in lines:
        if ln.strip()=='constraints': break
        if not ln.strip() or ln.strip()=='features': continue
        ind = len(ln)-len(ln.lstrip('\t')); tok=ln.strip()
        while stack and stack[-1][0] >= ind: stack.pop()
        if tok in ('mandatory','optional','or','alternative'):
            if tok in ('or','alternative'): groups.append([tok, stack[-1][3], 0])
            stack.append((ind,'kw',tok,None, groups[-1] if tok in ('or','alternative') else None)); continue
        par = stack[-1] if stack else None
        if par is None: core=True
        else: core = par[2]=='mandatory' and stack[-2][3]
        if par and par[4] is not None: par[4][2]+=1
        stack.append((ind,'f',tok,core,None))
    c = collections.Counter((g[0], g[1], g[2]) for g in groups)
    core2 = sum(v for (k,cr,s),v in c.items() if cr and s==2)
    prod = 1
    for g in groups:
        if g[1]: prod *= g[2]
    print(path.split('/')[-1], 'groups', len(groups), 'core-parent 2-child groups', core2,
          'product over core-parent groups', prod, 'CTCs', ctc)
