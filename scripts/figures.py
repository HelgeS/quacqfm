"""Data of Figure ``fig:rq3`` of Paper A: queries on the graph bias against the materialised bias ``needed``.

Writes ``rq2_{quacq,mquacq2,growacq}.dat`` (whitespace tables for pgfplots): one row per
corpus model with at most 15 features, the median queries over the seeds on the graph bias
and on ``needed``.  Graph: QuAcqFM (``headline``), MQuAcqFM and GrowAcqFM (``family/*``);
needed: ``bias/needed_*``.  Only the runs equivalent to ``T``.  Then, for each algorithm,
the models below the diagonal (fewer queries on the graph bias) and the ties.

    uv run python3 scripts/figures.py [--out figures/]
"""

import argparse
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout as L  # noqa: E402


def arm_runs(rs, name, set_name=None):
    """``(stem, seed) -> JSON`` of the finished or failed runs of one arm."""
    return {(k[3], k[2]): d for k, d in rs.items()
            if k[0] == name and (set_name is None or k[1] == set_name)
            and L.state(d) not in ("missing", "killed")}


def ok(j):
    return j.get("error") is None and (j.get("verification") or {}).get("equivalent")


def med(xs):
    xs = list(xs)
    return float(st.median(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=L.ROOT / "figures")
    L.add_root_arg(ap)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rs = L.runs(a.root)
    for name, graph, needed in (("quacq", arm_runs(rs, "headline", "corpus"), arm_runs(rs, "bias/needed_quacq")),
                                ("mquacq2", arm_runs(rs, "family/mquacq2"), arm_runs(rs, "bias/needed_mquacq2")),
                                ("growacq", arm_runs(rs, "family/growacq"), arm_runs(rs, "bias/needed_growacq"))):
        per = defaultdict(lambda: ([], []))
        for k, j in needed.items():
            if k in graph and ok(graph[k]) and ok(j):
                per[k[0]][0].append(graph[k]["queries"])
                per[k[0]][1].append(j["queries"])
        rows = [(m, med(gq), med(nq)) for m, (gq, nq) in sorted(per.items())]
        path = a.out / f"rq2_{name}.dat"
        with open(path, "w") as fh:
            fh.write("model graph needed\n")
            for r in rows:
                fh.write(" ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in r) + "\n")
        below = sum(r[1] < r[2] for r in rows)
        ties = sum(r[1] == r[2] for r in rows)
        print(f"wrote {path}: {below} of {len(rows)} models below the diagonal, {ties} ties")


if __name__ == "__main__":
    main()
