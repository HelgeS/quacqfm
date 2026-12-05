"""LaTeX cells of Tables ``tab:acqnogoods`` and ``tab:acqnogoods-cutoff`` of Paper A.

Same data and rules as ``scripts/report_acqnogoods.py`` (seeds 0, 1, 2; ``random``; corpus
and fuzz with at most 50 features).  A ratio is AcqNogoods / QuAcqFM, geometric mean.

    uv run python3 scripts/tex_acqnogoods.py
"""

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from report_acqnogoods import CLASSES, CUTOFFS, RUNS, gmean, quacq_rows, replay

CLASSES = CLASSES + (("all", 0, 50),)


def load(path):
    d = json.loads(path.read_text())
    return {"set": path.parts[-3], "model": path.stem, "seed": int(path.parent.name[4:]),
            "state": d["state"], "queries": d["queries"], "qtf": d["queries_to_final"],
            "features": d["features"], "n_learned": d["n_learned"], "learn_at": d["learn_at"],
            "phase": d["qlog"]["phase"], "answer": d["qlog"]["answer"]}


def fmt(x):
    if isinstance(x, int) or x >= 100:
        return f"{round(x):,}".replace(",", "{,}")
    return f"{x:.2f}"


def main():
    runs = [load(p) for kind in ("corpus", "fuzz")
            for p in sorted((RUNS / "random" / kind).glob("seed*/*.json"))]
    quacq = quacq_rows({r["seed"] for r in runs})
    q = lambda r: quacq[r["set"], r["model"], r["seed"]]
    print("% Table 1: by size class")
    for label, lo, hi in CLASSES:
        s = [r for r in runs if lo <= r["features"] <= hi]
        c = [r for r in s if r["state"] == "converged"]
        f = [r for r in s if r["qtf"] is not None]
        cells = [label.replace("<= ", "$\\leq$ ").replace("-", "--"), fmt(len(s)), fmt(len(c)),
                 fmt(gmean([r["queries"] / q(r)["queries"] for r in c])),
                 fmt(gmean([r["queries"] / q(r)["queries"] for r in s])),
                 fmt(gmean([r["qtf"] / q(r)["qtf"] for r in f])),
                 fmt(st.median(r["queries"] - r["qtf"] for r in f)),
                 fmt(st.median(q(r)["queries"] - q(r)["qtf"] for r in f))]
        print(" & ".join(cells) + r" \\")
    print("% Table 2: cutoffs (end equivalent, ratio of all runs) by size class")
    for k in CUTOFFS:
        cells = [fmt(k)]
        for label, lo, hi in CLASSES:
            s = [r for r in runs if lo <= r["features"] <= hi]
            good, ratios = 0, []
            for r in s:
                _, queries, _ = replay(r, k)
                good += r["qtf"] is not None and r["qtf"] <= queries
                ratios.append(queries / q(r)["queries"])
            cells += [f"{100 * good / len(s):.1f}", fmt(gmean(ratios))]
        print(" & ".join(cells) + r" \\")


if __name__ == "__main__":
    main()
