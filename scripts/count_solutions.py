"""``|sol(T)|`` of each model of the AcqNogoods comparison (Paper A, ``app:acqnogoods``).

A component counter over flamapy's CNF.  ``--check`` tests it against the enumeration
of ``check_acqnogoods.solutions_of`` on the models with at most 18 features; without it
the script writes ``results/acqnogoods/solutions.csv`` (corpus and fuzz at most 50
features, and the synthetic models, whose counts have a closed form).

    uv run python3 scripts/count_solutions.py --check
    uv run python3 scripts/count_solutions.py
"""

import argparse
import csv
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from check_acqnogoods import paper_models, solutions_of
from quacqfm import load_sat_model

import quacqfm as rotlite

OUT = ROOT / "results" / "acqnogoods" / "solutions.csv"


def assign(clauses, lit):
    """The clauses under ``lit``, or ``None`` if one becomes empty."""
    out = []
    for c in clauses:
        if lit in c:
            continue
        if -lit in c:
            c = c - {-lit}
            if not c:
                return None
        out.append(c)
    return out


def variables_of(clauses):
    return {abs(l) for c in clauses for l in c}


@lru_cache(maxsize=2_000_000)
def count_component(clauses):
    """Solutions of one connected clause set, over the variables that it holds."""
    degree = {}
    for c in clauses:
        for l in c:
            degree[abs(l)] = degree.get(abs(l), 0) + 1
    v = max(degree, key=lambda x: (degree[x], -x))
    total = 0
    for lit in (v, -v):
        rest = assign(clauses, lit)
        if rest is not None:
            total += count(rest, len(degree) - 1)
    return total


def count(clauses, n):
    """Solutions of ``clauses`` over ``n`` variables that include all of theirs."""
    while True:
        unit = next((c for c in clauses if len(c) == 1), None)
        if unit is None:
            break
        clauses = assign(clauses, next(iter(unit)))
        if clauses is None:
            return 0
        n -= 1
    groups = []  # (variables, clauses) of each component
    for c in clauses:
        vs, cs = {abs(l) for l in c}, [c]
        keep = []
        for other_vs, other_cs in groups:
            if vs & other_vs:
                vs |= other_vs
                cs += other_cs
            else:
                keep.append((other_vs, other_cs))
        groups = keep + [(vs, cs)]
    total = 2 ** (n - len(variables_of(clauses)))  # the free variables
    for _, cs in groups:
        total *= count_component(frozenset(cs))
    return total


def solution_count(path, names):
    sat = load_sat_model(str(path))
    assert sorted(sat.variables[f] for f in names) == sorted(sat.variables.values())
    clauses = [frozenset(c) for c in sat.get_all_clauses().clauses]
    clauses = [c for c in clauses if not any(-l in c for l in c)]
    count_component.cache_clear()
    return count(clauses, len(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    corpus_fuzz = paper_models(18 if args.check else 50)
    synth = sorted((ROOT / "models" / "synth").glob("*.uvl"))
    paths = corpus_fuzz + ([] if args.check else synth)
    rows = []
    for path in paths:
        names = rotlite.extract_feature_names(str(path))
        n = solution_count(path, names)
        if args.check:
            assert n == len(solutions_of(path, names)), (path, n)
        kind = ("synth" if path.parent.name == "synth"
                else "fuzz" if path.parent.name == "fuzz" else "corpus")
        rows.append((str(path.relative_to(ROOT)), kind, len(names), n))
    if args.check:
        print(f"{len(rows)} models <= 18 features: the count equals the enumeration")
        return
    # the families of E4 have a closed form
    for path, kind, features, n in rows:
        if kind == "synth":
            stem = Path(path).stem
            size = int(stem.split("_")[1][1:])
            want = (2**size if stem.startswith("leaves")
                    else int(stem[4]) ** int(stem.split("_m")[1]))
            assert n == want, (path, n, want)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("model", "set", "features", "solutions"))
        w.writerows(rows)
    print(f"{len(rows)} models -> {OUT.relative_to(ROOT)}")
    for lo, hi in ((0, 15), (16, 25), (26, 50)):
        ns = sorted(r[3] for r in rows if r[1] != "synth" and lo <= r[2] <= hi)
        big = sum(n > 10**7 for n in ns)
        print(f"  {lo or 1:2}-{hi} features: {len(ns):5} models, |sol(T)| median "
              f"{ns[len(ns) // 2]:,}, max {ns[-1]:,}, above the query limit 10^7: {big}")


if __name__ == "__main__":
    main()
