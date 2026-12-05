"""QuAcqFM numbers for the AcqNogoods comparison, from the headline runs (Paper A, ``app:acqnogoods``).

The headline JSONs hold the queries, the learned network ``L`` (in the order of
``add_to_cl``) and the query log, but not ``learn_at``.  So ``queries_to_final`` is
known only between two bounds:

* ``k`` = the length of the shortest prefix of ``L`` with ``sol = sol(T)``
  (SAT checks, exact);
* each *no* of query generation learns at least one constraint, at the end of its
  queries.  FindC2 can learn ``d = |L| - (no answers of generation)`` more on a
  sub-scope.  Thus constraint ``k`` belongs to the negative example ``j`` with
  ``k - d <= j <= k``.
* the last constraint of ``L`` is learned at the end of the last negative
  example.  So for ``k = |L|`` the value is exact.

    uv run python3 scripts/quacqfm_reuse.py results/headline --jobs 4 \
        --out results/acqnogoods/quacqfm_reuse_le50.jsonl
    uv run python3 scripts/quacqfm_reuse.py DIR --truth    # test against learn_at.py
"""

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cpmpy as cp

import layout as L
from quacqfm import extract_feature_names, oracle_target


def parse_constraint(text, var):
    """The CPMpy constraint with ``str(c) == text``, for the forms in ``L``."""

    def literal(s):
        s = s.strip()
        while s.startswith("(") and s.endswith(")"):
            s = s[1:-1]
        return ~var[s[1:]] if s.startswith("~") and s[1:] in var else var[s]

    def total(s):
        m = re.fullmatch(r"sum\(\[?(.*?)\]?\)", s) or re.fullmatch(r"sum\((.*)\)", s)
        if m:
            return cp.sum([literal(p) for p in m[1].split(", ")])
        return cp.sum([literal(p) for p in s.split(" + ")])

    def body(s):
        m = re.fullmatch(r"(.*) (>=|<=|==) (\d+)", s)
        if m:
            lhs = m[1].strip()
            if lhs.startswith("((") and lhs.endswith("))"):  # ((a) + (b))
                lhs = lhs[1:-1]
            t, n = total(lhs), int(m[3])
            return {">=": t >= n, "<=": t <= n, "==": t == n}[m[2]]
        return literal(s)

    if ") -> (" in text:
        head, tail = text.split(") -> (", 1)
        return literal(head[1:]).implies(body(tail[:-1]))
    if ") == (" in text:
        a, b = text.split(") == (", 1)
        return literal(a[1:]) == literal(b[:-1])
    return body(text)


def bounds(path):
    """One row for one headline JSON."""
    d = json.loads(Path(path).read_text())
    row = {"file": str(path), "features": d.get("features"), "error": d.get("error"),
           "sha": d.get("script_sha256"), "time": d.get("time"),
           "queries": d.get("queries", d.get("queries_until_error"))}
    if d.get("error") or not d["verification"]["equivalent"]:
        return row
    model = L.model_path(d["model"])
    names = extract_feature_names(str(model))
    variables = [cp.boolvar(name=n) for n in names]
    var = dict(zip(names, variables))
    learned = [parse_constraint(s, var) for s in d["learned"]]
    differ = [(s, str(c)) for s, c in zip(d["learned"], learned) if s != str(c)]
    assert not differ, (path, differ[:3])  # the parser gives the saved constraint back
    target = oracle_target(d["target_kind"], str(model), variables, names)
    violates_t = cp.any([~c for c in target])
    lo, hi = 0, len(learned)
    assert not cp.Model(learned + [violates_t]).solve(), (path, "parsed L is not within T")
    while lo < hi:
        mid = (lo + hi) // 2
        if cp.Model(learned[:mid] + [violates_t]).solve():
            lo = mid + 1
        else:
            hi = mid
    k = lo
    phase, answer = d["qlog"]["phase"], d["qlog"]["answer"]
    generated = [i for i, p in enumerate(phase) if p == "G"]
    start, end = [], []  # query counts around the queries of each negative example
    for j, i in enumerate(generated):
        if answer[i] == "n":
            start.append(i + 1)
            end.append(generated[j + 1] if j + 1 < len(generated) else len(phase))
    extra = len(learned) - len(end)
    assert extra >= 0, (path, extra)
    if k:
        row["lo"] = start[max(0, k - extra - 1)]
        row["hi"] = end[min(len(end), k) - 1]
        if k == len(learned):
            row["lo"] = row["hi"]
    else:
        row["lo"] = row["hi"] = 0
    row["k"], row["extra"] = k, extra
    if "queries_to_final" in d:
        row["truth"] = d["queries_to_final"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--max-features", type=int, default=50)
    parser.add_argument("--truth", action="store_true", help="Each JSON has queries_to_final")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, help="Write one JSON line for each run")
    args = parser.parse_args()
    paths = [p for p in sorted(args.root.rglob("*.json"))
             if json.loads(p.read_text()).get("features", 0) <= args.max_features]
    with Pool(args.jobs) as pool:
        rows = list(pool.map(bounds, paths, chunksize=4))
    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    done = [r for r in rows if "lo" in r]
    print(f"{len(rows)} runs <= {args.max_features} features, {len(done)} equivalent to T")
    print(f"  errors: {Counter(r['error'] for r in rows if r['error'])}")
    print(f"  script_sha256: {Counter(r['sha'] for r in rows)}")
    print(f"  learning time of all runs: {sum(r['time'] or 0 for r in rows) / 3600:.2f} h, "
          f"max {max(r['time'] or 0 for r in rows):.0f} s")
    ratio = [r["hi"] / r["lo"] for r in done if r["lo"]]
    print(f"  queries_to_final: bounds equal in {sum(r['lo'] == r['hi'] for r in done)} runs; "
          f"hi/lo median {statistics.median(ratio):.3f}, geometric mean "
          f"{statistics.geometric_mean(ratio):.3f}, max {max(ratio):.2f}")
    if args.truth:
        inside = sum(r["lo"] <= r["truth"] <= r["hi"] for r in done)
        print(f"  truth inside the bounds: {inside} of {len(done)}; truth = hi in "
              f"{sum(r['truth'] == r['hi'] for r in done)}")


if __name__ == "__main__":
    main()
