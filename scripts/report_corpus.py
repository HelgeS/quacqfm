"""The feature models of Paper A (Setup, ``sec:eval-models``), and ``models/models.csv``.

Evaluation only: the script reads the gold models, no learner runs it.

Sets: the corpus (``models/corpus/``, the 1,283 SPLOT models; ``corpus`` = at most 400
features, ``scaling`` = the 2 others) and the fuzz set (``models/fuzz/``, 800 models,
``scripts/gen_fuzz.py``).

For each model: features, depth (root = 1), or-groups, alternative groups, cardinality
groups other than or/alternative, cross-tree constraints (CTC), and the largest arity
of a CTC.  The arity of a CTC is the largest arity of a clause in its shortest CNF.
The test is exact: a CTC ``c`` has arity at most 2 if and only if ``c`` is equivalent
to the set of clauses of at most two literals that ``c`` implies (truth table on
``var(c)``).  A model is outside ``L_FM`` if it has a cardinality group or a CTC of
arity 3 or more.

    uv run python3 scripts/report_corpus.py                       # the sets, plain
    uv run python3 scripts/report_corpus.py --csv models/models.csv   # one row per model
"""

import argparse
import csv
import itertools
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flamapy.core.discover import DiscoverMetamodels  # noqa: E402
from flamapy.core.models.ast import ASTOperation  # noqa: E402

from baselines import extract_features  # noqa: E402

MAX_FEATURES = 400  # the corpus; the larger SPLOT models are the scaling set
MAX_SCOPE = 16  # truth table limit; a larger CTC counts as arity >= 3
GROUP_TYPES = ["mandatory", "optional", "or", "alternative", "cardinality"]

_OPS = {
    ASTOperation.AND: lambda a, b: a and b,
    ASTOperation.OR: lambda a, b: a or b,
    ASTOperation.IMPLIES: lambda a, b: (not a) or b,
    ASTOperation.EQUIVALENCE: lambda a, b: a == b,
    ASTOperation.XOR: lambda a, b: a != b,
}


def _base_type(gtype: str) -> str:
    """Normalise 'cardinality[1..2]' -> 'cardinality'; pass others through."""
    return "cardinality" if gtype.startswith("cardinality") else gtype


def analyze(uvl_path: str) -> dict:
    """Compute size/structure stats for one UVL model."""
    feature_names, tree_info = extract_features(uvl_path)

    # ── Groups: tree_info maps parent -> [(group_type, [children]), ...] ──
    counts = {t: 0 for t in GROUP_TYPES}          # number of relations
    max_size = {t: 0 for t in GROUP_TYPES}        # largest group of this type
    total_children = {t: 0 for t in GROUP_TYPES}  # children across all groups
    children_of = {}                              # parent -> [children] (any type)
    for parent, relations in tree_info.items():
        kids = []
        for gtype, children in relations:
            t = _base_type(gtype)
            counts[t] += 1
            max_size[t] = max(max_size[t], len(children))
            total_children[t] += len(children)
            kids.extend(children)
        children_of[parent] = kids

    # ── Depth: longest root-to-leaf path (root = 1) ──
    all_children = {c for kids in children_of.values() for c in kids}
    roots = [f for f in feature_names if f not in all_children]

    def depth_from(node: str) -> int:
        kids = children_of.get(node, [])
        return 1 + max((depth_from(k) for k in kids), default=0)

    depth = max((depth_from(r) for r in roots), default=0)

    # ── Extra (cross-tree) constraints ──
    fm = DiscoverMetamodels().use_transformation_t2m(uvl_path, "fm")
    n_constraints = len(fm.get_constraints())

    row = {
        "model": Path(uvl_path).name,
        "features": len(feature_names),
        "depth": depth,
        "constraints": n_constraints,
    }
    for t in GROUP_TYPES:
        row[f"n_{t}"] = counts[t]
        row[f"max_{t}_size"] = max_size[t]
    return row


def ev(node, e):
    op = node.data
    if not isinstance(op, ASTOperation):
        return e[str(op)]
    if op == ASTOperation.NOT:
        return not ev(node.left, e)
    return _OPS[op](ev(node.left, e), ev(node.right, e))


def names(node, out):
    op = node.data
    if not isinstance(op, ASTOperation):
        out.add(str(op))
        return out
    names(node.left, out)
    if node.right is not None:
        names(node.right, out)
    return out


def arity(root):
    """Largest clause arity of the shortest CNF of ``root`` (3 means 'at least 3')."""
    xs = sorted(names(root, set()))
    if len(xs) > MAX_SCOPE:
        return 3
    sols, nsols = [], []
    for bits in itertools.product((0, 1), repeat=len(xs)):
        e = dict(zip(xs, bits))
        (sols if ev(root, e) else nsols).append(bits)
    if not nsols:
        return 0
    lits = [(i, v) for i in range(len(xs)) for v in (0, 1)]  # literal: x_i = v
    # implied clauses of at most 2 literals
    implied = []
    for k in (1, 2):
        for cl in itertools.combinations(lits, k):
            if len({i for i, _ in cl}) < k:
                continue
            if all(any(s[i] == v for i, v in cl) for s in sols):
                implied.append(cl)
    # each non-solution must violate an implied short clause
    if all(any(all(n[i] != v for i, v in cl) for cl in implied) for n in nsols):
        return max(len(cl) for cl in implied) if implied else 0
    return 3


def stats(path):
    row = analyze(str(path))
    fm = DiscoverMetamodels().use_transformation_t2m(str(path), "fm")
    ar = [arity(c.ast.root) for c in fm.get_constraints()]
    row["ctc"] = len(ar)
    row["ctc_arity"] = max(ar, default=0)
    row["notin_lfm"] = int(row["n_cardinality"] > 0 or row["ctc_arity"] >= 3)
    return row


def models():
    for p in sorted((ROOT / "models" / "corpus").glob("*.uvl")):
        yield "SPLOT", p
    for p in sorted((ROOT / "models" / "fuzz").glob("fz_[123]_*.uvl")):
        yield "fuzz", p


def summary(rows):
    def mm(k):
        v = [r[k] for r in rows]
        return f"median {st.median(v):g}, max {max(v)}"
    return {"models": len(rows), "features": mm("features"), "depth": mm("depth"),
            "features_range": f"{min(r['features'] for r in rows)}-{max(r['features'] for r in rows)}",
            "or/alt groups": f"{sum(r['n_or'] for r in rows):,} / {sum(r['n_alternative'] for r in rows):,}",
            "cardinality groups": sum(r["n_cardinality"] for r in rows),
            "ctc": sum(r["ctc"] for r in rows),
            "ctc arity >= 3": sum(r["ctc_arity"] >= 3 for r in rows),
            "not in L_FM": sum(r["notin_lfm"] for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", help="write one row per model (models/models.csv)")
    a = ap.parse_args()
    if a.csv:
        rows = []
        for src, p in models():
            r = stats(p)
            r["source"] = src
            rows.append(r)
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:  # from the shipped table
        rows = []
        for r in csv.DictReader(open(ROOT / "models" / "models.csv")):
            rows.append({k: (v if k in ("model", "source") else int(v)) for k, v in r.items()})
    splot = [r for r in rows if r["source"] == "SPLOT"]
    sets = [("corpus (SPLOT)", splot),
            ("  at most 400 features", [r for r in splot if r["features"] <= MAX_FEATURES]),
            ("  scaling", [r for r in splot if r["features"] > MAX_FEATURES]),
            ("  at most 15 features", [r for r in splot if r["features"] <= 15]),
            ("  16 to 50 features", [r for r in splot if 16 <= r["features"] <= 50]),
            ("fuzz", [r for r in rows if r["source"] == "fuzz"])]
    assert [len(x) for _, x in sets] == [1283, 1281, 2, 401, 754, 800], [len(x) for _, x in sets]
    for name, rs in sets:
        print(name, summary(rs))


if __name__ == "__main__":
    main()
