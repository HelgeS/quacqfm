"""The fuzz set of Paper A: random UVL models in L_FM (``models/fuzz/``).

Tree: mandatory, optional, or and alternative sections (groups of 2-6
children), also under core parents, and group children with mandatory
descendants.  CTCs: clauses of at most 2 literals, drawn from these shapes:

  requires   a => b
  excludes   !(a & b)
  positive   a | b          (often with a group child)
  equiv      a => b, b => a  (children of two different groups)
  allbut     c => D for all children c of a group but one

With --related, requires and excludes may also join a feature and its
ancestor (dead features: c => !A; forced features: A => c).  With --units,
the draw also holds unit CTCs (f, !f).  Both flags are off for the fuzz set.

Each model is SAT-checked with flamapy's pysat encoding; UNSAT models are
dropped.  Writes fz_<seed>_<i>.uvl and manifest_<seed>.tsv into --out.

The three sets of the paper (800 models):

    uv run python3 scripts/gen_fuzz.py --seed 1 --n 300 --min-features 10 --max-features 30
    uv run python3 scripts/gen_fuzz.py --seed 2 --n 300 --min-features 20 --max-features 40
    uv run python3 scripts/gen_fuzz.py --seed 3 --n 200 --min-features 30 --max-features 60 --max-ctc 15
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pysat.solvers import Minisat22  # noqa: E402

from quacqfm import load_sat_model  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "models" / "fuzz"


def tree(rng, n_max):
    """Returns (lines, parent, group_of, groups)."""
    names = ["f0"]
    kids = {"f0": []}  # parent -> [(kind, [children])]
    parent, group_of, groups = {}, {}, []
    frontier = ["f0"]
    while frontier and len(names) < n_max:
        p = frontier.pop(0)
        for _ in range(rng.choice((1, 1, 2, 3))):
            kind = rng.choice(("mandatory", "optional", "or", "alternative", "or", "alternative"))
            k = rng.randint(1, 2) if kind == "mandatory" else rng.randint(1, 3) if kind == "optional" \
                else rng.randint(2, 6)
            cs = []
            for _ in range(k):
                if len(names) >= n_max:
                    break
                c = f"f{len(names)}"
                names.append(c)
                kids[c] = []
                parent[c] = p
                cs.append(c)
                frontier.append(c)
            if kind in ("or", "alternative") and len(cs) < 2:
                kind = "optional" if not cs else "mandatory"
            if not cs:
                continue
            kids[p].append((kind, cs))
            if kind in ("or", "alternative"):
                groups.append(cs)
                for c in cs:
                    group_of[c] = len(groups) - 1
        rng.shuffle(frontier)
    lines = ["features"]

    def emit(f, d):
        lines.append("\t" * d + f)
        for kind, cs in kids[f]:
            lines.append("\t" * (d + 1) + kind)
            for c in cs:
                emit(c, d + 2)

    emit("f0", 1)
    return names, lines, parent, group_of, groups


def ancestors(f, parent):
    out = set()
    while f in parent:
        f = parent[f]
        out.add(f)
    return out


def ctcs(rng, names, parent, group_of, groups, max_ctc=6, related=False, units=False):
    out = []
    feats = names[1:]
    rel = lambda a, b: a == b or a in ancestors(b, parent) or b in ancestors(a, parent)
    shapes = ("requires", "excludes", "positive", "equiv", "allbut") + (("unit",) if units else ())
    for _ in range(rng.randint(0, max_ctc)):
        shape = rng.choice(shapes)
        if shape == "unit":
            f = rng.choice(feats)
            out.append(f if rng.random() < 0.5 else f"!{f}")
            continue
        if shape == "allbut" and groups:
            g = rng.choice(groups)
            if len(g) >= 3:
                outside = [f for f in feats if f not in g and not rel(f, g[0])]
                if outside:
                    D = rng.choice(outside)
                    keep = rng.choice(g)
                    out += [f"{c} => {D}" for c in g if c != keep]
            continue
        if shape == "equiv" and len(groups) >= 2:
            g, h = rng.sample(groups, 2)
            a, b = rng.choice(g), rng.choice(h)
            if not rel(a, b):
                out += [f"{a} => {b}", f"{b} => {a}"]
            continue
        a, b = rng.sample(feats, 2)
        if shape == "positive" and group_of and rng.random() < 0.7:
            a = rng.choice(list(group_of))
            b = rng.choice([f for f in feats if f != a])
        if rel(a, b) and not (related and shape in ("requires", "excludes")):
            continue
        if shape == "requires":
            out.append(f"{a} => {b}")
        elif shape == "excludes":
            out.append(f"!({a} & {b})")
        else:
            out.append(f"{a} | {b}")
    return out


def sat(path):
    m = load_sat_model(str(path))
    with Minisat22(bootstrap_with=m.get_all_clauses().clauses) as s:
        return s.solve()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-features", type=int, default=10)
    ap.add_argument("--max-features", type=int, default=30)
    ap.add_argument("--max-ctc", type=int, default=6, help="CTC shapes drawn per model, at most")
    ap.add_argument("--related", action="store_true", help="allow requires/excludes between a feature and its ancestor")
    ap.add_argument("--units", action="store_true", help="also draw unit CTCs")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: models/fuzz)")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    made = tries = 0
    manifest = []
    while made < args.n and tries < 20 * args.n:
        tries += 1
        names, lines, parent, group_of, groups = tree(rng, rng.randint(args.min_features, args.max_features))
        if not groups:
            continue
        cs = ctcs(rng, names, parent, group_of, groups, args.max_ctc, args.related, args.units)
        text = "\n".join(lines + (["constraints"] + ["\t" + c for c in cs] if cs else [])) + "\n"
        p = out / f"fz_{args.seed}_{made:03d}.uvl"
        p.write_text(text)
        try:
            ok = sat(p)
        except Exception as e:  # a model flamapy cannot read
            print(f"skip ({type(e).__name__}: {e})", file=sys.stderr)
            ok = False
        if not ok:
            p.unlink()
            continue
        manifest.append(f"{p.name}\t{len(names)}\t{len(groups)}\t{len(cs)}")
        made += 1
    (out / f"manifest_{args.seed}.tsv").write_text("model\tfeatures\tgroups\tctcs\n" + "\n".join(manifest) + "\n")
    print(f"{made} SAT models in {tries} tries -> {out}")


if __name__ == "__main__":
    main()
