"""Tables ``tab:rq2`` and ``tab:rq3`` of Paper A: the QuAcq family on the graph bias and on the materialised biases.

Data: ``scripts/layout.py``.  The reference of each row is QuAcqFM, the headline run of
the same model and seed:

  * ``tab:rq2`` (the 401 corpus models with at most 15 features, 3 seeds; ``full`` has no
    run at 15 features): QuAcqFM, MQuAcqFM and GrowAcqFM (``family/*`` on these models),
    then ``bias/{needed,upto,full}_{quacq,mquacq2,growacq}`` (GrowAcq on a list with
    ``--sweep local``);
  * ``tab:rq3`` (the corpus, 1,283 models, 3 seeds): QuAcqFM, ``family/mquacq2``,
    ``family/growacq``.  All rows ran in one interleaved batch, so their times are paired.

Each row: runs, equivalent, fail (timeout, collapse, crash, killed, missing), wrong ``L``,
median ``|B|``, queries (median and interquartile range), the geometric mean of the
per-run query ratio against QuAcqFM on the runs equivalent in both, the median time and
peak memory.  ``--tex`` adds the 95 % bootstrap interval and the Wilcoxon signed-rank
test of log(arm / QuAcqFM), zero differences dropped, Holm inside each table.

    uv run python3 scripts/report_family.py [--tex]
"""

import argparse
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout as L  # noqa: E402

RQ1 = [("MQuAcq2", "graph", "family/mquacq2"),
       ("MQuAcq2", "needed", "bias/needed_mquacq2"),
       ("MQuAcq2", "upto", "bias/upto_mquacq2"),
       ("MQuAcq2", "full", "bias/full_mquacq2"),
       ("GrowAcq", "graph", "family/growacq"),
       ("GrowAcq", "needed", "bias/needed_growacq"),
       ("GrowAcq", "upto", "bias/upto_growacq"),
       ("GrowAcq", "full", "bias/full_growacq")]
RQ1_QUACQ = [("QuAcq", "needed", "bias/needed_quacq"),
             ("QuAcq", "upto", "bias/upto_quacq"),
             ("QuAcq", "full", "bias/full_quacq")]
RQ2 = [("MQuAcq2", "family/mquacq2"), ("GrowAcq", "family/growacq")]


def arm(rs, name, keys=None):
    """``(seed, stem) -> JSON`` of one arm, on ``keys`` if given."""
    out = {(k[2], k[3]): d for k, d in rs.items() if k[0] == name}
    return out if keys is None else {k: out.get(k) for k in keys}


def headline(rs, keys):
    return {k: rs.get(("headline", "corpus", k[0], k[1])) or rs.get(("headline", "scaling", k[0], k[1]))
            for k in keys}


state = L.state


def q3(xs):
    xs = sorted(xs)
    if len(xs) < 2:
        return xs[0], xs[0]
    qs = st.quantiles(xs, n=4, method="inclusive")
    return qs[0], qs[2]


def row(runs, ref, keys=None):
    keys = sorted(runs) if keys is None else keys
    s = [state(runs.get(k)) for k in keys]
    ok = [k for k, x in zip(keys, s) if x == "ok"]
    pairs = [(runs[k]["queries"], ref[k]["queries"]) for k in ok
             if state(ref.get(k)) == "ok" and ref[k]["queries"] > 0]
    q = [runs[k]["queries"] for k in ok]
    mem = [runs[k]["peak_rss_mb"] for k in ok if runs[k].get("peak_rss_mb")]
    lq, uq = q3(q) if q else (None, None)
    return {
        "n": len(keys), "ok": len(ok), "wrong": s.count("wrong"),
        "fail": sum(s.count(x) for x in ("timeout", "collapse", "crash", "missing")),
        "B": L.med(runs[k]["bias_size"] for k in ok if runs[k].get("bias_size") is not None),
        "q": L.med(q), "lq": lq, "uq": uq,
        "geo": math.exp(sum(math.log(a / b) for a, b in pairs) / len(pairs)) if pairs else None,
        "logs": [math.log(a / b) for a, b in pairs],
        "models": [k[1] for k in ok if state(ref.get(k)) == "ok" and ref[k]["queries"] > 0],
        "t": L.med(runs[k]["time"] for k in ok),
        "mem": st.median(mem) if mem else None,
    }


def ci(r, reps=10000, seed=0):
    """95 % interval of the geometric-mean ratio: percentile bootstrap over the
    models (the seeds of one model are not independent), seeded."""
    import random
    by = {}
    for m, x in zip(r["models"], r["logs"]):
        by.setdefault(m, []).append(x)
    groups = [by[m] for m in sorted(by)]
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        tot = cnt = 0
        for g in rng.choices(groups, k=len(groups)):
            tot += sum(g)
            cnt += len(g)
        means.append(tot / cnt)
    means.sort()
    return math.exp(means[int(0.025 * reps)]), math.exp(means[int(0.975 * reps) - 1])


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def pvals(rows):
    from scipy.stats import wilcoxon
    ps = []
    for r in rows:
        d = [x for x in r["logs"] if x != 0]
        ps.append(wilcoxon(d).pvalue if len(d) > 1 else 1.0)
    return ps, holm(ps)


def fmt_int(x):
    if x is None:
        return "--"
    return f"{x:,.0f}" if x == int(x) or x >= 100 else f"{x:,.1f}"


def num(x, f):
    return "--" if x is None else format(x, f)


def table(title, rows, tex, with_bias):
    ps, adj = pvals([r for *_, r in rows[1:]])
    ps, adj = [None] + ps, [None] + adj
    print(f"{title} (reference QuAcqFM = headline; Holm over {len(rows) - 1} tests)")
    for (alg, bias, r), p, pa in zip(rows, ps, adj):
        mem = "--" if r["mem"] is None else f"{r['mem']:.0f}"
        sig = "" if pa is None else ("" if pa < 0.05 else r"$^{\circ}$")
        if tex:
            lo, hi = ci(r) if pa is not None and r["logs"] else (1, 1)
            print(f"% {alg} {bias}: n={r['n']} wrong={r['wrong']} p={p} p_holm={pa} ci={lo:.3f}-{hi:.3f}")
            cells = [alg] + ([bias, fmt_int(r["B"])] if with_bias else [])
            cells += [f"{r['ok']:,}", f"{r['fail']}",
                      f"{fmt_int(r['q'])} ({fmt_int(r['lq'])}--{fmt_int(r['uq'])})",
                      f"{num(r['geo'], '.2f')}{sig}", num(r["t"], ".1f")]
            if with_bias:
                cells.append(mem)
            print(" & ".join(cells) + " \\\\")
        else:
            print(f"  {alg:8} {bias:8} n={r['n']:5} ok={r['ok']:5} wrong={r['wrong']} fail={r['fail']} "
                  f"|B|={r['B']} q={r['q']} ({r['lq']}-{r['uq']}) ratio={num(r['geo'], '.3f')} "
                  f"p_holm={pa if pa is None else f'{pa:.1e}'} t={num(r['t'], '.1f')} mem={mem}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex", action="store_true")
    L.add_root_arg(ap)
    args = ap.parse_args()
    rs = L.runs(args.root)
    L.provenance(rs, args.allow_mixed)
    print(L.progress(rs))

    # bias study: keys = the small models x seeds (the jobs of bias/needed_quacq)
    small = sorted(k[2:] for k in rs if k[0] == "bias/needed_quacq")
    ref = headline(rs, small)
    first = row(ref, ref, small)
    rows = [("QuAcq", "graph", first)]
    rows += [(alg, bias, row(arm(rs, name, small) if bias == "graph" else arm(rs, name), ref))
             for alg, bias, name in RQ1_QUACQ + RQ1]
    rows = rows[:1] + rows[1:4] + rows[4:]  # QuAcq block, MQuAcq2 block, GrowAcq block
    table("tab:rq2", rows, args.tex, with_bias=True)

    # algorithms on the corpus
    corpus = sorted(k[2:] for k in rs if k[0] == "headline" and k[1] in ("corpus", "scaling"))
    ref = headline(rs, corpus)
    rows = [("QuAcqFM", "graph", row(ref, ref, corpus))]
    rows += [(alg, "graph", row(arm(rs, name, corpus), ref, corpus)) for alg, name in RQ2]
    print()
    table("tab:rq3", rows, args.tex, with_bias=False)


if __name__ == "__main__":
    main()
