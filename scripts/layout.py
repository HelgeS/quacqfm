"""The result layout of Paper A, shared by the report scripts.

The job lists in ``jobs/`` are the ground truth of what must exist: a run without a
JSON is *missing*, not absent.  Each line gives ``--out-dir results/{arm...}/{set}/seed{s}``
and the model path:

  headline/{corpus,scaling,fuzz}/seed{s}        QuAcqFM, the reference of each table
  family/{mquacq2,growacq}/seed{s}              MQuAcqFM, GrowAcqFM; set = corpus (and scaling)
  ablation/{variant}/{medium,fuzz}/seed{s}      the variants; reference: headline
  ablation/{quacqfm,variant}/small/seed{s}      the variants on the corpus models with at most
                                                15 features, with their own reference
                                                ``ablation/quacqfm/small`` of the same batch
  bias/{needed,upto,full}_{algo}/seed{s}        the materialised biases; set = small
  long/{quacqfm,mquacq2,growacq}/seed{s}        the runs at the limit again, with 24 h

``corpus``: the corpus models with at most 400 features; ``scaling``: the 2 corpus models
with more features; ``small``: at most 15 features; ``medium``: 16 to 50 features.
``provenance`` checks that every finished JSON comes from one ``quacqfm.py``
(``script_sha256``, or ``rotlite_sha256`` of ``baselines.py``) and one worker setting.
"""

import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = "results"
LISTS = [ROOT / "jobs" / n for n in ("main.txt", "ablation_small.txt")]
STATES = ["ok", "wrong", "collapse", "timeout", "crash", "killed", "missing"]


def add_root_arg(ap):
    ap.add_argument("--root", type=Path, default=ROOT / OUT, help="result root (default: results/)")
    ap.add_argument("--allow-mixed", action="store_true",
                    help="do not stop when the JSONs come from more than one quacqfm.py")


def parse(line):
    """``(arm, set, seed, stem, out)`` of one job line."""
    out = re.search(r"--out-dir (\S+)", line).group(1)
    parts = out.split("/")
    assert parts[0] == OUT, line
    seed = int(parts[-1].removeprefix("seed"))
    head = parts[1]
    if head == "headline":
        arm, set_name = head, parts[2]
    elif head == "family":
        arm, set_name = f"family/{parts[2]}", "corpus"
    elif head == "ablation":
        arm, set_name = parts[2], parts[3]
    elif head == "bias":
        arm, set_name = f"bias/{parts[2]}", "small"
    elif head == "long":
        arm, set_name = f"long/{parts[2]}", "long"
    else:
        raise ValueError(line)
    return arm, set_name, seed, Path(line.split()[-1]).stem, out


def jobs(lists=None):
    for f in (LISTS if lists is None else lists):
        for ln in f.read_text().splitlines():
            if ln.strip():
                yield parse(ln)


def load_json(root, out, stem):
    f = Path(root) / Path(out).relative_to(OUT) / f"{stem}.json"
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    return d[0] if isinstance(d, list) else d


def runs(root=None, lists=None):
    """``(arm, set, seed, stem) -> JSON or None`` for each job of the lists."""
    root = ROOT / OUT if root is None else root
    return {(a, s, seed, stem): load_json(root, out, stem)
            for a, s, seed, stem, out in jobs(lists)}


def state(d):
    if d is None:
        return "missing"
    e = d.get("error")
    if e:
        if "killed before finishing" in e:  # the placeholder: running, or killed
            return "killed"
        if "ollapse" in e:
            return "collapse"
        if re.search(r"time ?out|TimeoutError", e, re.I):
            return "timeout"
        return "crash"
    return "ok" if (d.get("verification") or {}).get("equivalent") else "wrong"


def reference(set_name):
    """The headline set that holds the reference runs of ``set_name``."""
    return {"corpus": "corpus", "medium": "corpus", "scaling": "scaling", "fuzz": "fuzz"}[set_name]


def ref_run(rs, set_name, seed, stem):
    if set_name == "small":  # its own reference, in the same batch
        return rs.get(("quacqfm", "small", seed, stem))
    return rs.get(("headline", reference(set_name), seed, stem))


def provenance(rs, allow_mixed=False):
    """Stop unless the finished JSONs come from one quacqfm.py and one worker setting.

    A run of ``baselines.py`` that ends in an error before its learner starts (for example
    the 1 h limit inside the bias of the 625-feature model) records no hash; it is skipped.
    """
    c = Counter()
    for d in rs.values():
        if d is None or "killed before finishing" in str(d.get("error", "")):
            continue
        sha = d.get("rotlite_sha256") or d.get("script_sha256")
        if sha is None and d.get("error"):
            continue  # a run of baselines.py that ends before the learner starts records no hash
        c[(sha, d.get("ortools_workers"))] += 1
    print("% provenance (quacqfm.py sha, CP-SAT workers): "
          + ", ".join(f"{k} x {n}" for k, n in c.most_common()))
    if len(c) > 1 and not allow_mixed:
        raise SystemExit("JSONs from more than one quacqfm.py or worker setting "
                         "(--allow-mixed to report anyway)")
    return c


def progress(rs):
    """One line: the states of all runs."""
    c = Counter(state(d) for d in rs.values())
    return f"% {len(rs):,} runs: " + ", ".join(f"{s} {c[s]:,}" for s in STATES if c[s])


def med(xs):
    xs = list(xs)
    return st.median(xs) if xs else None


_OLD_MODEL_DIRS = (("eval/exact/fuzz/", "models/fuzz/"), ("eval/acqnogoods_synth/", "models/synth/"),
                   ("models/", "models/corpus/"))


def model_path(p):
    """The file of a model path that a JSON records.

    The runs of the paper ran in the development repository, so their JSONs record the
    paths ``models/X.uvl`` (corpus), ``eval/exact/fuzz/X.uvl`` and
    ``eval/acqnogoods_synth/X.uvl``; a run of this package records ``models/*/X.uvl``.
    """
    p = str(p)
    if (ROOT / p).exists():
        return ROOT / p
    for old, new in _OLD_MODEL_DIRS:
        if p.startswith(old):
            q = ROOT / (new + p[len(old):])
            if q.exists():
                return q
    raise FileNotFoundError(p)
