"""Tables ``tab:correct`` (variants) and ``tab:rq4ci`` of Paper A: the variants of QuAcqFM.

For each variant and part (``le50``: the 1,155 corpus models with at most 50 features;
``fuzz``: the 800 fuzz models; 3 seeds each; layout of ``scripts/layout.py``):

  * the end state of each run: ok (SAT-equivalent to ``T``), wrong ``L``
    (not equivalent), collapse, timeout, crash, killed (placeholder), missing (no JSON);
  * ``open``: ok or wrong runs whose end check leaves a parent with a family that
    is not exact (``rotate.open_after_stop``), i.e. the stop is not certified;
  * queries and time: the median over the ok runs, and the paired ratio to the
    reference on the runs that are ok in both (the median of the per-run ratios, and
    the ratio of the sums).

The part ``le50`` merges two job lists: ``medium`` (16-50 features, ``jobs/main.txt``)
and ``small`` (at most 15 features, ``jobs/ablation_small.txt``).  ``--split`` reports
them apart.

The reference row ``quacqfm`` is the run of the same model and seed in the same batch:
the headline run (``headline/corpus`` for medium, ``headline/fuzz`` for fuzz) and, for
``small``, ``ablation/quacqfm/small``.  So each time ratio pairs runs under the same
conditions.

    uv run python3 scripts/report_variants.py             # plain
    uv run python3 scripts/report_variants.py --errors    # plus the error messages
    uv run python3 scripts/report_variants.py --tex       # the cells of tab:rq4ci (and tab:correct)
    uv run python3 scripts/report_variants.py --wilcoxon  # the paired test of each ratio (Holm)
    uv run python3 scripts/report_variants.py --split     # small and medium apart, not le50
"""

import argparse
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout as L  # noqa: E402

ORDER = ["quacqfm", "graph_only", "nomemory", "noyes", "nodisjoint", "findscope",
         "nogroupfindc", "rep_cpmpy", "qgen_stock"]
REF = {}  # arm -> reference arm; the default is quacqfm
MERGE = {"small": "le50", "medium": "le50", "fuzz": "fuzz"}  # job-list set -> part
PART_ORDER = ("fuzz", "le50", "small", "medium")


def ablation_runs(root=None, split=False):
    """``(arm, part, seed, stem) -> JSON`` of the variants, plus the reference ``quacqfm``.

    The part is ``le50`` for the sets ``small`` and ``medium``, unless ``split``.  The
    reference is looked up with the set of the job list (``L.ref_run``)."""
    rs = L.runs(root)
    out = {}
    for (arm, s, seed, stem), d in rs.items():
        if arm not in ORDER or s not in MERGE:
            continue
        part = s if split else MERGE[s]
        out[(arm, part, seed, stem)] = d
        out[("quacqfm", part, seed, stem)] = L.ref_run(rs, s, seed, stem)
    return rs, out


def parts(runs):
    """The parts that ``runs`` holds, fuzz first."""
    have = {k[1] for k in runs}
    return [p for p in PART_ORDER if p in have]


state = L.state
STATES = L.STATES


def ratio(pairs):
    if not pairs:
        return "-", "-"
    med = st.median(a / b for a, b in pairs if b)
    tot = sum(a for a, _ in pairs) / sum(b for _, b in pairs)
    return f"{med:.2f}", f"{tot:.2f}"


def geo(pairs):
    """Geometric mean of the per-run ratios ``a / b``."""
    pairs = [(a, b) for a, b in pairs if a > 0 and b > 0]
    if not pairs:
        return None
    return math.exp(sum(math.log(a / b) for a, b in pairs) / len(pairs))


TEX_ARMS = ["quacqfm", "graph_only", "nomemory", "noyes", "nodisjoint", "findscope",
            "nogroupfindc", "rep_cpmpy", "qgen_stock"]


def paired(runs, arm, part, metric):
    """(value of arm, value of its reference) on the runs that are ok in both."""
    out = []
    for k, d in runs.items():
        if k[0] != arm or k[1] != part or state(d) != "ok":
            continue
        r = runs.get((REF.get(arm, "quacqfm"), part, k[2], k[3]))
        if state(r) == "ok":
            out.append((d[metric], r[metric]))
    return out


def ci(pairs, models, reps=10000, seed=0):
    """95 % percentile-bootstrap interval of the geometric-mean ratio, resampling
    the models (the seeds of one model stay together); seeded."""
    import random
    by = {}
    for (a, b), m in zip(pairs, models):
        if a > 0 and b > 0:
            by.setdefault(m, []).append(math.log(a / b))
    groups = [by[m] for m in sorted(by)]
    if not groups:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        picked = rng.choices(groups, k=len(groups))
        means.append(sum(sum(g) for g in picked) / sum(len(g) for g in picked))
    means.sort()
    return math.exp(means[int(0.025 * reps)]), math.exp(means[int(0.975 * reps) - 1])


def holm(ps):
    """Holm-adjusted p-values, in the order of ``ps``."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


WILCOXON_ARMS = [a for a in TEX_ARMS if a not in ("quacqfm", "nogroupfindc")]


def wilcoxon(runs):
    """Wilcoxon signed-rank test of log(arm / reference) per row, metric and part.

    Pairs: same model and seed, both runs equivalent to ``T``.  Zero differences
    are dropped (``zero_method="wilcox"``).  Holm correction over all tests of the
    table (the rows with ratios: every arm except quacqfm and nogroupfindc).
    """
    from scipy.stats import wilcoxon as wx
    tests = []
    for arm in WILCOXON_ARMS:
        for part in parts(runs):
            for metric in ("queries", "time"):
                pr = [(a, b) for a, b in paired(runs, arm, part, metric) if a > 0 and b > 0]
                if not pr:  # no finished pair yet (e.g. small before ablation15): no test
                    continue
                d = [math.log(a / b) for a, b in pr]
                nz = sum(1 for x in d if x != 0)
                p = wx(d, zero_method="wilcox").pvalue if nz else 1.0
                tests.append((arm, part, metric, len(pr), nz, geo(pr), p))
    adj = holm([t[-1] for t in tests])
    print(f"{'arm':13} {'part':6} {'metric':7} {'pairs':>5} {'nonzero':>7} {'ratio':>6} "
          f"{'p':>10} {'p_holm':>10}")
    for (arm, part, metric, n, nz, g, p), pa in zip(tests, adj):
        flag = "" if pa < 0.05 else "  n.s."
        gs = "-" if g is None else f"{g:.2f}"
        print(f"{arm:13} {part:6} {metric:7} {n:5} {nz:7} {gs:>6} {p:10.2e} {pa:10.2e}{flag}")
    print(f"{len(tests)} tests, Holm over all; n.s.: p_holm >= 0.05")


def tex(runs):
    """The cells of ``tab:rq4``: counts over both parts, geometric means per part."""
    for arm in TEX_ARMS:
        keys = [k for k in runs if k[0] == arm]
        if not keys:
            continue
        c = Counter(state(runs[k]) for k in keys)
        cells = [f"{c['ok']:,}", f"{c['wrong']}", f"{c['collapse']}", f"{c['crash'] + c['killed']}"]
        for part in parts(runs):
            qp, tp, ms = [], [], []
            for k in keys:
                if k[1] != part or state(runs[k]) != "ok":
                    continue
                r = runs.get((REF.get(arm, "quacqfm"), part, k[2], k[3]))
                if state(r) == "ok":
                    qp.append((runs[k]["queries"], r["queries"]))
                    tp.append((runs[k]["time"], r["time"]))
                    ms.append(k[3])
            for x, pr in ((geo(qp), qp), (geo(tp), tp)):
                if x is None or arm == "quacqfm":
                    cells.append("--" if x is None else f"{x:.2f}")
                else:
                    lo, hi = ci(pr, ms)
                    cells.append(f"{x:.2f} [{lo:.2f}, {hi:.2f}]")
        rest = [c[s] for s in ("timeout", "missing")]
        print(f"% {arm:13} n={len(keys)} timeout={rest[0]} missing={rest[1]}")
        print(" & ".join(cells) + r" \\")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--errors", action="store_true", help="List the error messages too")
    ap.add_argument("--wilcoxon", action="store_true",
                    help="Wilcoxon signed-rank test of each ratio of tab:rq4, Holm-corrected")
    ap.add_argument("--tex", action="store_true",
                    help="Print the cells of tab:rq4: Equiv., FP, Collapse, Crash (both parts), "
                         "then the geometric means of queries and time for fuzz and for le50")
    ap.add_argument("--split", action="store_true",
                    help="report the parts small (<= 15 features) and medium (16-50) apart, "
                         "not merged into le50")
    L.add_root_arg(ap)
    args = ap.parse_args()
    rs, runs = ablation_runs(args.root, args.split)  # (arm, part, seed, stem) -> json or None
    L.provenance(runs, args.allow_mixed)
    print(L.progress(runs))
    if args.tex:
        tex(runs)
        return
    if args.wilcoxon:
        wilcoxon(runs)
        return
    arms = [a for a in ORDER if any(k[0] == a for k in runs)]
    arms += sorted({k[0] for k in runs} - set(arms))
    errs = defaultdict(Counter)
    hdr = (f"{'arm':13} {'part':6} {'n':>4} " + " ".join(f"{s:>8}" for s in STATES)
           + f" {'open':>5} | {'q med':>6} {'q ×med':>6} {'q ×sum':>6} | {'t med':>7}"
           f" {'t ×med':>6} {'t ×sum':>6}")
    print(hdr)
    print("-" * len(hdr))
    for part in parts(runs):
        for arm in arms:
            keys = [k for k in runs if k[0] == arm and k[1] == part]
            if not keys:
                continue
            c = Counter()
            n_open = 0
            q, t, qp, tp = [], [], [], []
            ref = REF.get(arm, "quacqfm")
            for k in keys:
                d = runs[k]
                s = state(d)
                c[s] += 1
                if s in ("collapse", "timeout", "crash", "killed"):
                    errs[arm][d["error"][:100]] += 1
                if s in ("ok", "wrong") and (d.get("rotate") or {}).get("open_after_stop"):
                    n_open += 1
                if s != "ok":
                    continue
                q.append(d["queries"])
                t.append(d["time"])
                r = runs.get((ref, part, k[2], k[3]))
                if arm != ref and state(r) == "ok":
                    qp.append((d["queries"], r["queries"]))
                    tp.append((d["time"], r["time"]))
            qm, qs = ratio(qp)
            tm, ts = ratio(tp)
            print(f"{arm:13} {part:6} {len(keys):4} " + " ".join(f"{c[s]:8}" for s in STATES)
                  + f" {n_open:5} | {st.median(q) if q else '-':>6} {qm:>6} {qs:>6} |"
                  f" {(f'{st.median(t):.1f}' if t else '-'):>7} {tm:>6} {ts:>6}")
        print()
    print("ratios: arm / reference on the runs ok in both; reference = the QuAcqFM run "
          "of the same model and seed; ×med = median of per-run ratios, ×sum = ratio of sums")
    if args.errors:
        print("\nerror messages:")
        for arm in arms:
            for e, n in errs[arm].most_common(5):
                print(f"  {arm:13} {n:5}  {e}")


if __name__ == "__main__":
    main()
