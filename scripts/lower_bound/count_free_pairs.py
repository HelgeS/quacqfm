"""Count the groups that meet the general form of Proposition prop:lower (b):
or-/alternative groups of exactly two LEAF children under a CORE parent
(all ancestors mandatory), with neither leaf in the scope of a CTC."""
import sys, re
KW = {'mandatory', 'optional', 'or', 'alternative'}

def free_pairs(path):
    lines = open(path).read().split('\n')
    strip = [l.strip() for l in lines]
    cut = strip.index('constraints') if 'constraints' in strip else len(lines)
    ctc_names = set()
    for l in lines[cut + 1:]:
        ctc_names |= set(re.findall(r'"([^"]+)"', l)) | set(re.findall(r'\b([A-Za-z_][\w.]*)\b', l.replace('"', ' ')))
    toks = [(len(l) - len(l.lstrip('\t')), l.strip().split()[0].strip('"'))
            for l in lines[:cut] if l.strip() and l.strip() != 'features']
    stack, info, children = [], {}, {}
    for d, t in toks:
        while stack and stack[-1][0] >= d:
            stack.pop()
        if t in KW:
            stack.append((d, t)); continue
        kw = stack[-1][1] if stack else None
        par = stack[-2][1] if len(stack) >= 2 else None
        info[t] = (par, kw)
        children.setdefault(par, {}).setdefault(kw, []).append(t)
        stack.append((d, t))
    def core(f):
        while f is not None:
            p, kw = info[f]
            if p is None: return True
            if kw != 'mandatory': return False
            f = p
        return True
    return [g for p, ks in children.items() if p and core(p)
            for k, g in ks.items() if k in ('or', 'alternative') and len(g) == 2
            and all(c not in children and c not in ctc_names for c in g)]

if __name__ == '__main__':
    for path in sys.argv[1:]:
        print(path.split('/')[-1], len(free_pairs(path)))
