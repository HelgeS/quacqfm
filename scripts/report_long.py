"""The runs at the limit of 3,600 s, again with 24 h (Paper A: ``tab:correct``, RQ3, ``app:stops``).

For each learner (QuAcqFM: ``headline``; MQuAcqFM and GrowAcqFM: ``family``) on the
corpus (3 seeds): the runs equivalent within 1 h, the runs at the limit, and these runs
again with 24 h (``long/{quacqfm,mquacq2,growacq}``, ``jobs/long.txt``).  The cells of
``tab:correct`` are ``Equiv. (after 24 h)`` and ``Limit (after 24 h)``.  The model with 103
features has no 24 h run of MQuAcqFM and GrowAcqFM: its runs stay at the limit.  Then one
line for each model: the end state, the queries and the time of its 24 h runs.

    uv run python3 scripts/report_long.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout as L  # noqa: E402

ARMS = {"QuAcqFM": ("headline", "long/quacqfm"),
        "MQuAcqFM": ("family/mquacq2", "long/mquacq2"),
        "GrowAcqFM": ("family/growacq", "long/growacq")}
LONG = L.ROOT / "jobs" / "long.txt"
FEATURES = {r["model"].removesuffix(".uvl"): int(r["features"])
            for r in csv.DictReader(open(L.ROOT / "models" / "models.csv"))}


def main():
    rs = L.runs(lists=L.LISTS + [LONG])
    for name, (arm, long_arm) in ARMS.items():
        first = {(seed, stem): d for (a, s, seed, stem), d in rs.items()
                 if a == arm and s in ("corpus", "scaling")}
        again = {(seed, stem): d for (a, s, seed, stem), d in rs.items() if a == long_arm}
        ok1 = sum(L.state(d) == "ok" for d in first.values())
        lim = [k for k, d in first.items() if L.state(d) == "timeout"]
        other = len(first) - ok1 - len(lim)
        ok24 = sum(L.state(again.get(k)) == "ok" for k in lim)
        wrong24 = sum(L.state(again.get(k)) == "wrong" for k in lim)
        print(f"{name}: {len(first):,} runs, 1 h: equivalent {ok1:,}, limit {len(lim)}, other {other}; "
              f"24 h: equivalent {ok1 + ok24:,} ({ok24} more), limit {len(lim) - ok24 - wrong24}, "
              f"wrong {wrong24}")
        by_model = defaultdict(list)
        for k in lim:
            by_model[k[1]].append((k[0], again.get(k)))
        for stem, xs in sorted(by_model.items(), key=lambda kv: FEATURES[kv[0]]):
            n = FEATURES[stem]
            states = sorted("not run" if d is None else L.state(d) for _, d in xs)
            q = [d.get("queries") or d.get("queries_until_error") for _, d in xs if d]
            q = [x for x in q if x]
            t = [d["time"] / 3600 for _, d in xs if d and L.state(d) == "ok"]
            qs = f"{min(q):,}-{max(q):,}" if q else "-"
            ts = f"{min(t):.1f}-{max(t):.1f} h" if t else "-"
            print(f"  {stem} ({n} features): seeds {sorted(s for s, _ in xs)} -> {states}, "
                  f"queries {qs}, time of the equivalent runs {ts}")

if __name__ == "__main__":
    main()
