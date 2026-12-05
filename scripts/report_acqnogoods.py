"""Tables of the comparison of AcqNogoods with QuAcqFM (Paper A, ``app:acqnogoods`` and its numbers).

Data (each seed that the AcqNogoods runs have; the cutoff runs have seed 0):

  AcqNogoods  results/acqnogoods/{random,first,cutoff*}/{corpus,fuzz,synth}/seed*
  QuAcqFM     corpus, fuzz: results/acqnogoods/quacqfm_reuse_le50.jsonl
              (``scripts/quacqfm_reuse.py`` on the headline runs);
              synth: results/acqnogoods/quacqfm/synth/seed* (``learn_at.py``)
  |sol(T)|    results/acqnogoods/solutions.csv (``scripts/count_solutions.py``)

A *ratio* is AcqNogoods / QuAcqFM: above 1, QuAcqFM asks fewer queries.  For QuAcqFM,
``queries_to_final`` is the upper bound where the headline run gives only bounds, which
favours AcqNogoods.  The LaTeX cells of the two tables: ``scripts/tex_acqnogoods.py``.

    uv run python3 scripts/report_acqnogoods.py [--jobs 4]
"""

import argparse
import csv
import json
import math
import statistics as st
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import layout as L  # noqa: E402
from count_solutions import count, solution_count  # noqa: E402

RUNS = ROOT / "results" / "acqnogoods"
CLASSES = (("<= 15", 0, 15), ("16-25", 16, 25), ("26-50", 26, 50))
CUTOFFS = (10, 100, 1000)
KEEP = ("state", "queries", "queries_to_final", "main_yes", "main_no", "scope_queries",
        "n_learned", "time", "features", "script_sha256", "max_pos")


def load(path):
    """One AcqNogoods JSON, without the large lists that no table needs."""
    d = json.loads(path.read_text())
    arm, kind, seed = path.relative_to(RUNS).parts[:3]
    row = {k: d.get(k) for k in KEEP}
    row.update(arm=arm, set=kind, seed=int(seed[4:]), model=path.stem)
    row["equivalent"] = bool((d.get("verification") or {}).get("equivalent"))
    row["fn"] = bool((d.get("verification") or {}).get("has_false_negatives"))
    if arm == "random" or arm.startswith("cutoff"):
        row.update(phase=d["qlog"]["phase"], answer=d["qlog"]["answer"],
                   learn_at=d["learn_at"], learned=d["learned"], path=d["model"])
    return row


def quacq_rows(seeds):
    out = {}
    with open(RUNS / "quacqfm_reuse_le50.jsonl") as f:
        for line in f:
            r = json.loads(line)
            parts = Path(r["file"]).parts
            seed = int(parts[-2][4:])
            if seed in seeds:
                assert "hi" in r, r["file"]  # each run is equivalent to T
                out[parts[-3], Path(r["file"]).stem, seed] = {
                    "queries": r["queries"], "qtf": r["hi"], "lo": r["lo"], "time": r["time"],
                    "sha": r["sha"]}
    for p in sorted((RUNS / "quacqfm/synth").glob("seed*/*.json")):
        d = json.loads(p.read_text())
        assert d["state"] == "converged" and d["verification"]["equivalent"], p
        seed = int(p.parent.name[4:])
        if seed in seeds:
            out["synth", p.stem, seed] = {
                "queries": d["queries"], "qtf": d["queries_to_final"],
                "lo": d["queries_to_final"], "time": d["time"], "sha": d["script_sha256"]}
    return out


def gmean(xs):
    return math.exp(st.fmean(math.log(x) for x in xs))


def holm(ps):
    """Holm-adjusted p-values, ``None`` kept."""
    order = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    out, running = [None] * len(ps), 0.0
    for rank, (p, i) in enumerate(order):
        running = max(running, min(1.0, p * (len(order) - rank)))
        out[i] = running
    return out


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def num(x):
    if x is None:
        return "-"
    if isinstance(x, int) or x >= 100:
        return f"{round(x):,}"
    return f"{x:.3g}"


def paired(groups, value_a, value_q):
    """Rows of a paired table.  ``groups``: ``(label, [(a, q), ...], excluded)``."""
    rows, ps = [], []
    for label, pairs, excluded in groups:
        values = [(value_a(a), value_q(q)) for a, q in pairs]
        ratios = [a / q for a, q in values]
        logs = [math.log(r) for r in ratios if r != 1]
        ps.append(wilcoxon(logs).pvalue if len(logs) >= 6 else None)
        rows.append(label + [
            len(values), excluded, num(gmean(ratios)) if ratios else "-",
            num(sum(a for a, _ in values) / sum(q for _, q in values)) if values else "-",
            f"{sum(a > q for a, q in values)} / {sum(a == q for a, q in values)} / "
            f"{sum(a < q for a, q in values)}"])
    for r, p in zip(rows, holm(ps)):
        r.append("-" if p is None else f"{p:.1e}")
    return rows


PAIR_HEAD = ["pairs", "excluded", "geom. mean ratio", "ratio of sums",
             "QuAcqFM fewer / equal / AcqNogoods fewer", "p (Holm)"]


# ---------------------------------------------------------------------------
# Cutoffs
# ---------------------------------------------------------------------------


def replay(run, k):
    """``(state, queries, nogoods)`` of the run with ``--max-pos k``, from its log."""
    streak = 0
    for i, (phase, answer) in enumerate(zip(run["phase"], run["answer"])):
        if phase != "G":
            continue
        streak = streak + 1 if answer == "y" else 0
        if streak >= k:
            return "cutoff", i + 1, sum(at <= i + 1 for at in run["learn_at"])
    return run["state"], run["queries"], run["n_learned"]


def clauses_of(learned, names):
    """The learned nogoods as DIMACS clauses."""
    index = {n: i + 1 for i, n in enumerate(names)}

    def literal(s):
        if s in index:
            return index[s]
        assert s.startswith("~") and s[1:] in index, s
        return -index[s[1:]]

    out = []
    for text in learned:
        # str() of cp.any: "(a) or (b)" for two literals, "or([a, b, c])" for more
        if text.startswith("or([") and text.endswith("])"):
            out.append(frozenset(literal(s) for s in text[4:-2].split(", ")))
        elif text.startswith("(") and ") or (" in text:
            out.append(frozenset(literal(s) for s in text[1:-1].split(") or (")))
        else:
            out.append(frozenset([literal(text)]))
    return out


def extra_solutions(job):
    """``|sol(L)| - |sol(T)|`` for a prefix of the learned nogoods."""
    path, learned, solutions = job
    from quacqfm import extract_feature_names
    names = extract_feature_names(str(L.model_path(path)))
    extra = count(clauses_of(learned, names), len(names)) - solutions
    assert extra > 0, (path, extra)
    return extra


# ---------------------------------------------------------------------------


def build(jobs):
    runs = [load(p) for p in sorted(RUNS.glob("*/*/seed*/*.json"))
            if p.relative_to(RUNS).parts[0] != "quacqfm"]
    by = {(r["arm"], r["set"], r["model"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs})
    # each seed has the same runs, so that no seed is incomplete
    for arm in ("random", "first"):
        have = [{(r["set"], r["model"]) for r in runs if (r["arm"], r["seed"]) == (arm, x)}
                for x in seeds]
        assert all(h == have[0] for h in have), (arm, [len(h) for h in have])
    quacq = quacq_rows(seeds)
    with open(RUNS / "solutions.csv") as f:
        sols = {(r["set"], Path(r["model"]).stem): int(r["solutions"]) for r in csv.DictReader(f)}
    key = lambda r: (r["set"], r["model"], r["seed"])
    model = lambda r: (r["set"], r["model"])
    main = [r for r in runs if r["arm"] == "random" and r["set"] != "synth"]
    first = [r for r in runs if r["arm"] == "first"]
    for r in runs:
        assert r["state"] in ("converged", "cutoff", "timeout"), (r["model"], r["state"])
        assert not r["fn"], r["model"]  # no run rejects a solution of T
        assert r["state"] != "converged" or r["equivalent"], r["model"]
    out = []
    say = out.append

    def select(rs, lo, hi, kind=None):
        return [r for r in rs if lo <= r["features"] <= hi and kind in (None, r["set"])]

    say("Generated by `scripts/report_acqnogoods.py`.  A ratio is AcqNogoods / QuAcqFM: "
        "above 1, QuAcqFM asks fewer queries.  Seeds: " + ", ".join(map(str, seeds)) +
        ".  A *run* is one model with one seed.")
    say(f"\nScripts: AcqNogoods {dict(Counter(r['script_sha256'] for r in runs))}, QuAcqFM "
        f"{dict(Counter(q['sha'] for q in quacq.values()))}.")

    # T1 -----------------------------------------------------------------------
    say("\n### T1. End states by size\n")
    rows = []
    for arm, rs in (("random", main), ("first", first)):
        for kind in ("corpus", "fuzz"):
            for label, lo, hi in CLASSES:
                s = select(rs, lo, hi, kind)
                if not s:
                    continue
                t = [r for r in s if r["state"] == "timeout"]
                rows.append([arm, kind, label, len(s), len(s) - len(t), len(t),
                             sum(r["equivalent"] for r in t),
                             sum(r["equivalent"] for r in s)])
    say(table(["`gen`", "set", "features", "runs", "converged", "timeout",
               "timeouts with `L` equivalent", "all runs with `L` equivalent"], rows))
    say("\nEach QuAcqFM run on these models converged and is equivalent to `T`.")

    # T2, T3 -------------------------------------------------------------------
    def groups(rs, keep, arm_label, kinds=("corpus", "fuzz")):
        out_groups = []
        for kind in kinds:
            for label, lo, hi in CLASSES:
                s = select(rs, lo, hi, kind)
                if not s:
                    continue
                pairs = [(r, quacq[key(r)]) for r in s if keep(r)]
                out_groups.append(([arm_label, kind, label], pairs, len(s) - len(pairs)))
        s = [r for r in rs if r["set"] != "synth"]
        pairs = [(r, quacq[key(r)]) for r in s if keep(r)]
        out_groups.append(([arm_label, "both", "all"], pairs, len(s) - len(pairs)))
        return out_groups

    converged = lambda r: r["state"] == "converged"
    head = ["`gen`", "set", "features"] + PAIR_HEAD
    say("\n### T2. All queries, on the runs where both converge\n")
    say("The excluded runs are the AcqNogoods timeouts.  Thus the pairs are the easy runs "
        "for AcqNogoods.\n")
    say(table(head, paired(groups(main, converged, "random") + groups(first, converged, "first"),
                           lambda a: a["queries"], lambda q: q["queries"])))

    say("\n### T3. All queries, with the timeouts (censored)\n")
    say("A timeout counts the queries at the limit.  This is a lower bound for AcqNogoods, so "
        "the ratio is a lower bound.  *Open*: a timeout with at most as many queries as "
        "QuAcqFM.\n")
    rows = []
    for label, lo, hi in CLASSES + (("all", 0, 50),):
        s = select(main, lo, hi)
        pairs = [(r, quacq[key(r)]) for r in s]
        undecided = [(r, q) for r, q in pairs
                     if r["state"] == "timeout" and r["queries"] <= q["queries"]]
        decided = [(r, q) for r, q in pairs if (r, q) not in undecided]
        rows.append([label, len(pairs), num(gmean([r["queries"] / q["queries"] for r, q in pairs])),
                     sum(r["queries"] > q["queries"] for r, q in decided),
                     sum(r["queries"] == q["queries"] for r, q in decided),
                     sum(r["queries"] < q["queries"] for r, q in decided), len(undecided)])
    say(table(["features", "runs", "ratio at least", "QuAcqFM fewer", "equal",
               "AcqNogoods fewer", "open"], rows))

    # T4 -----------------------------------------------------------------------
    has_final = lambda r: r["queries_to_final"] is not None
    say("\n### T4. `queries_to_final`: the queries until `sol(L) = sol(T)`\n")
    say("The excluded runs never reach an equivalent `L`.  The timeouts with an equivalent "
        "`L` are in the pairs.\n")
    say(table(head, paired(groups(main, has_final, "random")
                           + groups(first, has_final, "first"),
                           lambda a: a["queries_to_final"], lambda q: q["qtf"])))
    say("\n`queries_to_final` on the runs where AcqNogoods converges (the rule of T2):\n")
    say(table(head, paired(groups(main, converged, "random"),
                           lambda a: a["queries_to_final"], lambda q: q["qtf"])))
    say("\nSplit of the queries into *learn* (`queries_to_final`) and *certify* (the rest), "
        "medians over the runs of `random`.  A timeout counts the certify queries until the "
        "limit.\n")
    rows = []
    for label, lo, hi in CLASSES:
        s = [r for r in select(main, lo, hi) if has_final(r)]
        q = [quacq[key(r)] for r in s]
        rows.append([label, len(s),
                     num(st.median(r["queries_to_final"] for r in s)),
                     num(st.median(r["queries"] - r["queries_to_final"] for r in s)),
                     num(st.median(x["qtf"] for x in q)),
                     num(st.median(x["queries"] - x["qtf"] for x in q))])
    say(table(["features", "runs", "AcqNogoods learn", "AcqNogoods certify", "QuAcqFM learn",
               "QuAcqFM certify"], rows))

    # T5 crossover -------------------------------------------------------------
    say("\n### T5. Where the order changes: by size and by `|sol(T)|`\n")
    for title, bins, value in (
            ("features", ((1, 10), (11, 15), (16, 20), (21, 25), (26, 30), (31, 40), (41, 50)),
             lambda r: r["features"]),
            ("`|sol(T)|`", ((1, 10), (11, 100), (101, 1000), (1001, 10**4), (10**4 + 1, 10**5),
                           (10**5 + 1, 10**6), (10**6 + 1, 10**7), (10**7 + 1, 10**18)),
             lambda r: sols[model(r)])):
        rows = []
        for lo, hi in bins:
            s = [r for r in main if lo <= value(r) <= hi]
            if not s:
                continue
            c = [r for r in s if converged(r)]
            f = [r for r in s if has_final(r)]
            hi_text = f"{hi:,}" if hi < 10**18 else "more"
            rows.append([f"{lo:,} - {hi_text}", len(s), len(c),
                         num(gmean([r["queries"] / quacq[key(r)]["queries"] for r in c])) if c else "-",
                         sum(r["queries"] < quacq[key(r)]["queries"] for r in c),
                         num(gmean([r["queries_to_final"] / quacq[key(r)]["qtf"] for r in f])),
                         sum(r["queries_to_final"] < quacq[key(r)]["qtf"] for r in f)])
        say(table([title, "runs", "converged", "ratio, all queries",
                   "AcqNogoods fewer queries", "ratio, `queries_to_final`",
                   "AcqNogoods fewer to final"], rows) + "\n")

    # T6 cutoffs ---------------------------------------------------------------
    real = [r for r in runs if r["arm"].startswith("cutoff")]
    bad = []
    for r in real:
        full = by["random", r["set"], r["model"], r["seed"]]
        state, queries, n = replay(full, r["max_pos"])
        same_log = (r["phase"] == full["phase"][:len(r["phase"])]
                    and r["answer"] == full["answer"][:len(r["answer"])]
                    and r["learned"] == full["learned"][:len(r["learned"])])
        equivalent = full["queries_to_final"] is not None and full["queries_to_final"] <= queries
        if (state, queries, n, equivalent) != (r["state"], r["queries"], r["n_learned"],
                                               r["equivalent"]) or not same_log:
            bad.append((r["arm"], r["model"]))
    say("### T6. Cutoffs: stop after K consecutive complete *yes*\n")
    say(f"Replay check: on {len(real) - len(bad)} of {len(real)} real cutoff runs "
        f"({len({model(r) for r in real})} models, seed 0), the replay of the `random` log gives the same "
        f"queries, nogoods, end state, equivalence and log." + (f"  Differences: {bad}" if bad else ""))
    all_random = [r for r in runs if r["arm"] == "random"]
    rows, work = [], []
    for k in CUTOFFS:
        wrong, ok, states = [], Counter(), Counter()
        for r in all_random:
            state, queries, n = replay(r, k)
            states[r["set"] == "synth", state] += 1
            if r["queries_to_final"] is not None and r["queries_to_final"] <= queries:
                ok[r["set"] == "synth"] += 1
            elif r["set"] != "synth":
                wrong.append((r, n))
        work.append((k, wrong, ok, states))
    with Pool(jobs) as pool:
        for k, wrong, ok, states in work:
            extra = pool.map(extra_solutions,
                             [(r["path"], r["learned"][:n], sols[model(r)]) for r, n in wrong],
                             chunksize=1)
            relative = [e / sols[model(r)] for e, (r, _) in zip(extra, wrong)]
            total = sum(r["set"] != "synth" for r in all_random)
            rows.append([k, total, states[False, "cutoff"], states[False, "converged"],
                         states[False, "timeout"], f"{ok[False]} ({100 * ok[False] / total:.1f} %)",
                         len(wrong), num(st.median(extra)) if extra else "-",
                         num(max(extra)) if extra else "-",
                         num(st.median(relative)) if relative else "-",
                         f"{ok[True]} of {len(all_random) - total}"])
    say("\nCorpus and fuzz.  A *false positive* is a configuration that `L` accepts and `T` "
        "rejects (exact count).  No run has a false negative.\n")
    say(table(["K", "runs", "stop by cutoff", "converge before", "timeout before",
               "end equivalent", "not equivalent", "median false positives",
               "max false positives", "median false positives / `|sol(T)|`",
               "equivalent, synth"], rows))
    say("\n`first` has no cutoff runs.")
    rows = []
    for label, lo, hi in CLASSES:
        s = select(main, lo, hi)
        row = [label, len(s)]
        for k in CUTOFFS:
            good, ratios = 0, []
            for r in s:
                _, queries, _ = replay(r, k)
                good += r["queries_to_final"] is not None and r["queries_to_final"] <= queries
                ratios.append(queries / quacq[key(r)]["queries"])
            row += [f"{100 * good / len(s):.1f} %", num(gmean(ratios))]
        rows.append(row)
    say("\nBy size: the share of runs that end equivalent, and the query ratio of all runs.\n")
    say(table(["features", "runs"] + [f"K={k}: {x}" for k in CUTOFFS
                                      for x in ("equivalent", "ratio")], rows))

    # T7 main_yes --------------------------------------------------------------
    done = [r for r in runs if r["arm"] in ("random", "first") and converged(r)]
    equal = sum(r["main_yes"] == sols[model(r)] for r in done)
    lost = [r for r in all_random if r["state"] == "timeout"]
    shares = [r["main_yes"] / sols[model(r)] for r in lost]
    big = [r for r in main if sols[model(r)] > 10**7]
    say("\n### T7. Complete *yes* answers against `|sol(T)|`\n")
    say(table(["quantity", "value"], [
        ["converged runs with `main_yes = |sol(T)|`", f"{equal} of {len(done)}"],
        ["`random` timeouts (corpus, fuzz, synth)", len(lost)],
        ["median `main_yes / |sol(T)|` of the timeouts", num(st.median(shares))],
        ["median queries of the timeouts", num(st.median(r["queries"] for r in lost))],
        ["median share of complete *yes* in the queries of the timeouts",
         num(st.median(r["main_yes"] / r["queries"] for r in lost))],
        ["models with `|sol(T)| > 10^7`: runs, converged",
         f"{len(big)}, {sum(converged(r) for r in big)}"],
        ["smallest `|sol(T)|` of a timeout", num(min(sols[model(r)] for r in lost))],
        ["largest `|sol(T)|` of a converged run", num(max(sols[model(r)] for r in done))],
        ["smallest model with a timeout (features)", min(r["features"] for r in lost)],
        ["largest converged model (features)", max(r["features"] for r in done)]]))

    # T8 ---------------------------------------------------------------------------
    say("\n### T8. The synthetic families (prop:lower)\n")
    say("Medians over the seeds.\n")
    rows = []
    synth = [r for r in all_random if r["set"] == "synth"]
    for stem in sorted({r["model"] for r in synth}):
        same = [r for r in synth if r["model"] == stem]
        qs = [quacq[key(r)] for r in same]
        r = {k: st.median(x[k] for x in same)
             for k in ("features", "queries", "main_yes", "queries_to_final")}
        states = {x["state"] for x in same}
        r["state"] = (states.pop() if len(states) == 1 else
                      f"{sum(map(converged, same))} of {len(same)} converged")
        q = {k: st.median(x[k] for x in qs) for k in ("queries", "qtf")}
        if stem.startswith("leaves"):
            k = int(stem.split("_k")[1])
            need_a, need_q, family, size = 2**k, None, "root + k optional leaves", k
        else:
            g, m = int(stem[4]), int(stem.split("_m")[1])
            need_a, need_q = g**m, 2**m if g == 2 else None
            family, size = f"M_0, groups of {g}", m
        rows.append([family, size, r["features"], f"{sols['synth', stem]:,}", num(need_a),
                     r["state"], num(r["queries"]), num(r["main_yes"]),
                     num(r["queries_to_final"]), num(need_q), num(q["queries"]), num(q["qtf"]),
                     num(r["queries"] / q["queries"])])
    say(table(["family", "m or k", "features", "`|sol(T)|`", "AcqNogoods bound", "AcqNogoods state",
               "AcqNogoods queries", "complete *yes*", "AcqNogoods to final", "QuAcqFM bound",
               "QuAcqFM queries", "QuAcqFM to final", "ratio"], rows))

    # T9 choice of e -----------------------------------------------------------
    say("\n### T9. The choice of `e`: `first` against `random` (corpus <= 25 features)\n")
    pairs = [(r, by["random", "corpus", r["model"], r["seed"]]) for r in first]
    both = [(a, b) for a, b in pairs if converged(a) and converged(b)]
    rows = [[name, len(both), len(pairs) - len(both),
             num(gmean([a[field] / b[field] for a, b in both])),
             sum(a[field] < b[field] for a, b in both), sum(a[field] == b[field] for a, b in both),
             sum(a[field] > b[field] for a, b in both)]
            for name, field in (("all queries", "queries"), ("`queries_to_final`", "queries_to_final"))]
    say(table(["quantity", "pairs", "excluded", "geom. mean `first` / `random`", "`first` fewer",
               "equal", "`random` fewer"], rows))

    # T10 time -----------------------------------------------------------------
    say("\n### T10. Time\n")
    say("The implementations and the machines differ (AcqNogoods: 1 core, 128 runs in "
        "parallel on one node; QuAcqFM: 8 cores, the headline runs).  Do not make a claim from the time alone.\n")
    rows = []
    for label, lo, hi in CLASSES:
        s = [r for r in select(main, lo, hi) if converged(r)]
        rows.append([label, len(s), num(st.median(r["time"] for r in s)),
                     num(st.median(quacq[key(r)]["time"] for r in s)),
                     num(sum(r["time"] for r in s) / 3600),
                     num(sum(quacq[key(r)]["time"] for r in s) / 3600)])
    say(table(["features", "runs that converge", "AcqNogoods median s", "QuAcqFM median s",
               "AcqNogoods total h", "QuAcqFM total h"], rows))

    # T11 seeds ----------------------------------------------------------------
    say("\n### T11. The ratios by seed (`random`, corpus and fuzz)\n")
    rows = []
    for seed in seeds:
        s = [r for r in main if r["seed"] == seed]
        c = [r for r in s if converged(r)]
        f = [r for r in s if has_final(r)]
        rows.append([seed, len(s), len(c),
                     num(gmean([r["queries"] / quacq[key(r)]["queries"] for r in c])),
                     num(gmean([r["queries"] / quacq[key(r)]["queries"] for r in s])),
                     len(f), num(gmean([r["queries_to_final"] / quacq[key(r)]["qtf"] for r in f]))])
    say(table(["seed", "runs", "converged", "ratio, converged", "ratio at least, all",
               "runs with `L` equivalent", "ratio, `queries_to_final`"], rows))
    say("")
    say(facts())
    return "\n".join(out)


def facts():
    """F3 and F4, from the models and the QuAcqFM runs of the three seeds."""
    from quacqfm import extract_feature_names

    out = ["### T12. F3: |sol(T)| of the two hard models; F4: models without CTC\n"]
    rows = []
    for stem, m in (("model_20221013_1054303307", 14), ("model_20221026_1860047321", 21)):
        path = ROOT / "models" / "corpus" / f"{stem}.uvl"
        names = extract_feature_names(str(path))
        n = solution_count(path, names)
        rows.append([f"`{stem}`", len(names), f"{n:,}", f"{2**m:,}", num(n / 2**m)])
    out.append("F3: `|sol(T)|` of the two hard models against the bound `2^m`.\n")
    out.append(table(["model", "features", "`|sol(T)|`", "`2^m`", "factor"], rows))
    with open(RUNS / "solutions.csv") as f:
        sols = {Path(r["model"]).stem: int(r["solutions"])
                for r in csv.DictReader(f) if r["set"] == "corpus"}
    totals = {}
    with open(RUNS / "quacqfm_reuse_le50.jsonl") as f:
        for line in f:
            r = json.loads(line)
            path = Path(r["file"])
            if path.parts[-3] == "corpus":
                totals.setdefault(path.stem, []).append(r["queries"])
    assert all(len(v) == 3 for v in totals.values())
    with open(ROOT / "models" / "models.csv") as f:
        no_ctc = [r for r in csv.DictReader(f) if r["source"] != "fuzz" and int(r["ctc"]) == 0]
    rows = []
    for label, lo, hi in CLASSES:
        stems = [Path(r["model"]).stem for r in no_ctc if lo <= int(r["features"]) <= hi]
        above = sum(sols[m] > st.median(totals[m]) for m in stems)
        rows.append([label, len(stems), above])
    out.append("\nF4: corpus models without CTC whose `|sol(T)|` is above the median total of "
               "QuAcqFM (three seeds).\n")
    out.append(table(["features", "models", "`|sol(T)|` above the median"], rows))
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    print(build(args.jobs))

if __name__ == "__main__":
    main()
