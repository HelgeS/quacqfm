"""Tables ``tab:rq1``, ``tab:stops`` and ``tab:qlog`` of Paper A: QuAcqFM on the corpus and the fuzz set.

Data: the headline runs (``scripts/layout.py``), 3 seeds each: the corpus (1,283 SPLOT
models; ``corpus`` = at most 400 features, ``scaling`` = the 2 models with 451 and 625
features) and the fuzz set (800 models).  Each JSON has the query log (``qlog``: phase,
size and wait of each query) and its summary (``qstats``); a timeout keeps ``qstats`` only.
The runs at the limit again with 24 h: ``scripts/report_long.py``.

``tab:rq1``: runs, equivalent, FP/FN, timeouts, and medians of the queries, the queries
per feature and the time over the finished runs, by number of features.

``tab:stops``: end states.  Normal: no error.  Void: ``rotate.void_parents`` not empty.
Collapse: an error that names a collapse.  Equiv.: equivalent runs among the normal runs
with no void parent.  FN: runs with a false negative among the finished runs.

``tab:qlog``, over the finished runs of the set: medians per run of the queries, of the
mean ``|Y|`` and of the mean ``|Y|/|X|``; the shares of complete queries, of each phase
and of the *yes* answers over all queries of the set; the median, 95th percentile and
maximum wait over all queries of the set (in ms with ``--tex``).  The stop test: ``final_wait_ms``
(the time from the last answer to the end of the run), median per set.  Then the longest
wait inside a run at the limit, per group of models.

    uv run python3 scripts/report_quacqfm.py [--tex]
"""

import argparse
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout as L  # noqa: E402

BUCKETS = [(1, 25), (26, 50), (51, 100), (101, 200), (201, 400)]


def load(rs, arm, set_name):
    """The finished or failed runs of one set (no placeholder, no missing JSON)."""
    out = []
    for (a, s, seed, stem), j in rs.items():
        if a != arm or s != set_name or L.state(j) in ("missing", "killed"):
            continue
        j = dict(j, _stem=stem, _seed=seed)
        j.pop("learned", None)
        out.append(j)
    return out


def fin(r):
    return r.get("error") is None


def state(r):
    e = r.get("error")
    if e is None:
        return "normal"
    if "timeout" in e:
        return "timeout"
    if "ollapse" in e:
        return "collapse"
    return "other"


def ver(r, k):
    return bool((r.get("verification") or {}).get(k))


def fmt(x, d=0):
    return f"{x:,.{d}f}"


def med(xs):
    xs = list(xs)
    return st.median(xs) if xs else None


def rq3_row(rs):
    f = [r for r in rs if fin(r)]
    return {"models": len({r["_stem"] for r in rs}), "runs": len(rs),
            "equiv": sum(ver(r, "equivalent") for r in f),
            "fpfn": sum(ver(r, "has_false_positives") or ver(r, "has_false_negatives") for r in f),
            "timeouts": sum(state(r) == "timeout" for r in rs),
            "queries": med(r["queries"] for r in f),
            "qpf": med(r["queries"] / r["features"] for r in f),
            "time": med(r["time"] for r in f)}


def stops_row(rs):
    f = [r for r in rs if fin(r)]
    clean = [r for r in f if not r["rotate"]["void_parents"]]
    return {"runs": len(rs), "normal": len(f),
            "void": sum(bool(r["rotate"]["void_parents"]) for r in f),
            "open": sum(bool(r["rotate"]["open_after_stop"]) for r in f),
            "collapse": sum(state(r) == "collapse" for r in rs),
            "timeout": sum(state(r) == "timeout" for r in rs),
            "other": sum(state(r) == "other" for r in rs),
            "equiv": sum(ver(r, "equivalent") for r in clean), "clean": len(clean),
            "fn": sum(ver(r, "has_false_negatives") for r in f)}


def qlog_row(rs):
    f = [r for r in rs if fin(r)]
    if not f:
        return None
    qs = [r["qstats"] for r in f]
    nq = sum(q["queries"] for q in qs)
    waits = np.concatenate([np.asarray(r["qlog"]["wait_ms"], float) for r in f]) / 1000
    to = [r["qstats"]["wait_ms"]["max"] / 1000 for r in rs
          if state(r) == "timeout" and r.get("qstats")]
    return {"runs": len(f),
            "queries": st.median(q["queries"] for q in qs),
            "size": st.median(q["mean_size"] for q in qs),
            "rel": st.median(q["mean_rel_size"] for q in qs),
            "complete": 100 * sum(q["complete_queries"] for q in qs) / nq,
            "G": 100 * sum(q["qgen"]["queries"] for q in qs) / nq,
            "S": 100 * sum(q["findscope"]["queries"] for q in qs) / nq,
            "C": 100 * sum(q["findc"]["queries"] for q in qs) / nq,
            "yes": 100 * sum(q[p]["yes"] for q in qs for p in ("qgen", "findscope", "findc")) / nq,
            "w_med": float(np.median(waits)), "w_p95": float(np.percentile(waits, 95)),
            "w_max": float(waits.max()),
            "stop": st.median(r["qstats"]["final_wait_ms"] for r in f) / 1000,
            "stop_max": max(r["qstats"]["final_wait_ms"] for r in f) / 1000,
            "timeout_wait_max": max(to, default=None)}


def nfmt(x, d=0):
    return "--" if x is None else fmt(x, d)


def ms(s):
    v = 1000 * s
    return f"{v:.1f}" if v < 10 else f"{v:,.0f}"


def wfmt(s):
    if s is None:
        return "--"
    return f"{s:.3f}" if s < 0.1 else (f"{s:.2f}" if s < 10 else f"{s:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", action="store_true")
    L.add_root_arg(ap)
    a = ap.parse_args()
    rs = L.runs(a.root)
    rs = {k: d for k, d in rs.items() if k[0] == "headline"}
    L.provenance(rs, a.allow_mixed)
    print(L.progress(rs))
    corpus = load(rs, "headline", "corpus")
    scaling = load(rs, "headline", "scaling")
    fuzz = load(rs, "headline", "fuzz")

    buckets = [(f"{lo}--{hi}", [r for r in corpus if lo <= r["features"] <= hi])
               for lo, hi in BUCKETS]
    assert sum(len(rs_) for _, rs_ in buckets) == len(corpus)

    print("% tab:rq1")
    for name, rs_ in buckets + [("401--625", scaling), ("corpus", corpus + scaling),
                                ("fuzz", fuzz)]:
        x = rq3_row(rs_)
        if a.tex:
            print(f"{name} & {fmt(x['models'])} & {fmt(x['runs'])} & {fmt(x['equiv'])} & "
                  f"{x['fpfn']} & {x['timeouts']} & {nfmt(x['queries'])} & {nfmt(x['qpf'], 1)} & "
                  f"{wfmt(x['time'])} \\\\")
        else:
            print(name, x)

    print("% tab:stops")
    for name, rs_ in [("corpus", corpus + scaling), ("fuzz", fuzz)]:
        x = stops_row(rs_)
        if a.tex:
            print(f"{name} & {fmt(x['runs'])} & {fmt(x['normal'])} & {x['void']} & "
                  f"{x['collapse']} & {x['timeout']} & {x['other']} & "
                  f"{fmt(x['equiv'])} / {fmt(x['clean'])} & {x['fn']} \\\\")
        else:
            print(name, x)

    print("% tab:qlog")
    for name, rs_ in [(f"corpus {n}", rs_) for n, rs_ in buckets] + [("fuzz", fuzz)]:
        x = qlog_row(rs_)
        if x is None:
            print(f"% {name}: no finished run")
            continue
        if a.tex:
            print(f"{name} & {fmt(x['runs'])} & {fmt(x['queries'])} & {x['size']:.1f} & "
                  f"{x['rel']:.2f} & {x['complete']:.1f} & {x['G']:.1f} & {x['S']:.1f} & "
                  f"{x['C']:.1f} & {x['yes']:.1f} & {ms(x['w_med'])} & {ms(x['w_p95'])} & "
                  f"{ms(x['w_max'])} \\\\")
        else:
            print(name, x)
    x = qlog_row(corpus)
    y = qlog_row(fuzz)
    if x and y:
        print(f"% stop test (final wait), median: corpus {x['stop']:.3f} s (max {x['stop_max']:.1f}), "
              f"fuzz {y['stop']:.3f} s (max {y['stop_max']:.1f})")
        print(f"% longest wait inside a run at the limit: corpus <= 400 features "
              f"{wfmt(x['timeout_wait_max'])} s")
        for stem in sorted({r["_stem"] for r in scaling}):
            rs_ = [r for r in scaling if r["_stem"] == stem]
            w = max((r["qstats"]["wait_ms"]["max"] / 1000 for r in rs_ if r.get("qstats")), default=None)
            print(f"%   {stem} ({rs_[0]['features']} features): {wfmt(w)} s")


if __name__ == "__main__":
    main()
