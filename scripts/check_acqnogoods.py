"""Checks of ``acqnogoods.py`` (Paper A, ``app:acqnogoods``, Implementation).

    uv run python3 scripts/check_acqnogoods.py                 # all checks
    uv run python3 scripts/check_acqnogoods.py hand zebra      # some of them

hand     OneNogood on 3 examples: the scope and the exact query sequence
zebra    the Zebra puzzle of the papers, as pycona states it
models   all models with <= 12 features: nogoods implied by T, converged = equivalent
         to T, and main_yes = |sol(T)|
m0       main_yes = prod |G_i| on M_0
seeds    the same seed and flags give the same queries in two processes
oracle   MaskOracle = ConstraintOracle on random partial queries (18,600 queries)
cutoff   --max-pos stops after K consecutive complete yes answers
final    queries_to_final against a linear scan
wrapper  learn_at.py asks the same queries as quacqfm.py (1 CP-SAT worker)

``models/check/`` holds two small hand-made models for these checks.
"""

import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cpmpy as cp
import numpy as np
from pycona import ConstraintOracle
from pycona.benchmarks import construct_zebra_problem

import acqnogoods as A
from quacqfm import extract_feature_names, load_sat_model, oracle_target

SMALL = ["check/sandwich.uvl", "check/sandwich2.uvl"]


def paper_models(max_features):
    """The models of ``models/models.csv`` (corpus and fuzz) up to a size."""
    with open(ROOT / "models" / "models.csv") as f:
        rows = [r for r in csv.DictReader(f) if int(r["features"]) <= max_features]
    paths = []
    for r in rows:
        path = ROOT / "models" / ("fuzz" if r["source"] == "fuzz" else "corpus") / r["model"]
        assert path.exists(), r["model"]
        paths.append(path)
    return paths


def solutions_of(path, names):
    """``sol(gold model)`` as a Boolean table, columns in the order of ``names``.

    By enumeration of all assignments of flamapy's CNF, without the code under test.
    """
    sat = load_sat_model(str(path))
    n = len(names)
    assert n <= 24 and sorted(sat.variables[f] for f in names) == sorted(sat.variables.values())
    column = {sat.variables[f]: k for k, f in enumerate(names)}
    table = (np.arange(2**n)[:, None] >> np.arange(n)) & 1 == 1
    for clause in sat.get_all_clauses().clauses:
        ok = np.zeros(len(table), dtype=bool)
        for l in clause:
            ok |= table[:, column[abs(l)]] == (l > 0)
        table = table[ok]
    return table


# ---------------------------------------------------------------------------


def check_hand():
    # (n, violated scope, expected queries as (R in the order of the recursion, answer))
    cases = [
        (4, {2}, [([0, 1], True), ([0, 1, 2], False), ([2], False)]),
        (4, {0, 3}, [([0, 1], True), ([0, 1, 2], True), ([0, 1, 3], False),
                     ([3], True), ([3, 0], False)]),
        (5, {1, 2, 4}, [([0, 1, 2], True), ([0, 1, 2, 3], True), ([0, 1, 2, 4], False),
                        ([4], True), ([4, 0, 1], True), ([4, 2], True), ([4, 2, 0], True),
                        ([4, 2, 1], False)]),
    ]
    for n, scope, expected in cases:
        asked = []

        def ask(R):
            answer = not scope <= set(R)
            asked.append((list(R), answer))
            return answer

        S = A.one_nogood(ask, [], list(range(n)), False)
        assert set(S) == scope, (n, scope, S)
        assert asked == expected, (n, scope, asked)
        print(f"  n={n} scope={sorted(scope)}: {len(asked)} queries as expected")


def check_zebra():
    instance, oracle = construct_zebra_problem()
    X = list(instance.variables.flat)
    T = oracle.constraints
    domains = [list(range(v.lb, v.ub + 1)) for v in X]
    n_solutions = cp.Model(T).solveAll()
    print(f"  Zebra: |X| = {len(X)}, |T| = {len(T)}, |sol(T)| = {n_solutions}")

    def ask(Y, e):  # pycona's oracle itself
        for v in X:
            v._value = None
        for i in Y:
            X[i]._value = e[i]
        return oracle.answer_membership_query([X[i] for i in Y])

    for gen, seed in [("random", 0), ("random", 1), ("random", 2), ("first", 0)]:
        learner = A.AcqNogoods(domains, ask, gen=gen, rng=random.Random(seed))
        assert learner.learn() == "converged"
        L = [cp.any([X[i] != a for i, a in ng]) for ng in learner.nogoods]
        # L |= T and T |= L
        assert not cp.Model(L + [cp.any([~c for c in T])]).solve(), "L accepts a non-solution"
        assert not cp.Model(T + [cp.any([~c for c in L])]).solve(), "L rejects a solution"
        assert learner.main_yes == n_solutions
        for ng in learner.nogoods:  # each scope is the scope of one violated constraint at least
            S = {i for i, _ in ng}
            values = dict(ng)
            full = [values.get(i, domains[i][0]) for i in range(len(X))]
            assert not ask(sorted(S), full)
            assert all(ask(sorted(S - {i}), full) for i in S), "scope not minimal"
        arity = {}
        for ng in learner.nogoods:
            arity[len(ng)] = arity.get(len(ng), 0) + 1
        print(f"  gen={gen} seed={seed}: converged, equivalent; queries {learner.queries} "
              f"(main yes {learner.main_yes}, main no {learner.main_no}, scope "
              f"{learner.scope_queries}, repeated {learner.repeated}), |L| {len(learner.nogoods)} "
              f"by arity {dict(sorted(arity.items()))}")


def _one_model(path):
    names = extract_feature_names(str(path))
    if len(names) > 12:
        return None
    solutions = solutions_of(path, names)
    variables = [cp.boolvar(name=f) for f in names]
    oracle = A.MaskOracle(oracle_target("closed", str(path), variables, names), variables)
    out = []
    for gen in ("random", "first"):
        r = A.run_experiment(path, gen=gen, verbose=0, timeout=300, verify=True)
        learner = A.AcqNogoods([[0, 1]] * len(names), oracle, gen=gen,
                               rng=random.Random(f"gen:{r['feature_seed']}"))
        learner.learn()
        # each nogood is implied by T: no solution contains it
        implied = all(
            not np.logical_and.reduce([solutions[:, i] == a for i, a in ng]).any()
            for ng in learner.nogoods)
        v = r["verification"]
        ok = (implied and learner.query_digest() == r["query_digest"]
              and r["state"] == "converged" and v["equivalent"]
              and r["main_yes"] == len(solutions) and r["queries_to_final"] is not None
              and r["main_no"] == r["n_learned"])
        out.append((path.name, gen, ok, r["state"], r["main_yes"], len(solutions),
                    len(learner.nogoods)))
    return out


def check_models():
    paths = paper_models(12)
    with Pool(8) as pool:
        rows = [row for res in pool.map(_one_model, paths, chunksize=1) if res for row in res]
    bad = [r for r in rows if not r[2]]
    for r in bad[:20]:
        print("  FAIL", r)
    print(f"  {sum(r[6] for r in rows)} nogoods, each implied by T")
    print(f"  {len(rows) // 2} models x 2 generators: {len(rows) - len(bad)} of {len(rows)} runs "
          f"converged, equivalent to T, main_yes = |sol(T)| (|sol(T)| from "
          f"{min(r[5] for r in rows)} to {max(r[5] for r in rows)})")
    assert not bad


def m0_uvl(sizes, directory):
    """M_0 of prop:lower: root P with one alternative group of leaves per size."""
    lines = ["features", "    P"]
    for i, size in enumerate(sizes):
        lines.append("        alternative")
        lines += [f"            G{i}_{j}" for j in range(size)]
    path = Path(directory) / f"m0_{'_'.join(map(str, sizes))}.uvl"
    path.write_text("\n".join(lines) + "\n")
    return path


def check_m0():
    with tempfile.TemporaryDirectory() as d:
        for sizes in [(2, 2, 2), (2, 2, 3), (2, 2, 2, 2)]:
            path = m0_uvl(sizes, d)
            want = math.prod(sizes)
            assert len(solutions_of(path, extract_feature_names(str(path)))) == want
            for gen in ("random", "first"):
                for seed in "012":
                    os.environ["UVL_FEATURE_SEED"] = seed
                    r = A.run_experiment(path, gen=gen, verbose=0, verify=True)
                    assert r["features"] == 1 + sum(sizes), r["features"]
                    assert r["state"] == "converged" and r["verification"]["equivalent"]
                    assert r["main_yes"] == want, (sizes, gen, seed, r["main_yes"])
            os.environ.pop("UVL_FEATURE_SEED")
            print(f"  groups {sizes}: main_yes = {want} in 6 runs (queries of the last: "
                  f"{r['queries']})")


def check_seeds():
    for model in SMALL + ["corpus/model_20150120_214372699.uvl"]:
        for gen in ("random", "first"):
            seen = []
            for hashseed in ("1", "2"):
                with tempfile.TemporaryDirectory() as d:
                    env = dict(os.environ, PYTHONHASHSEED=hashseed, UVL_FEATURE_SEED="1")
                    subprocess.run([sys.executable, str(ROOT / "acqnogoods.py"),
                                    str(ROOT / "models" / model), "--gen", gen, "-q",
                                    "--timeout", "120", "--query-limit", "20000",
                                    "--out-dir", d],
                                   env=env, check=True, capture_output=True)
                    r = json.loads((Path(d) / Path(model).with_suffix(".json").name).read_text())
                    seen.append((r["state"], r["queries"], r["query_digest"], r["learned"],
                                 r["learn_at"]))
            assert seen[0] == seen[1], (model, gen, seen[0][:3], seen[1][:3])
            print(f"  {model} gen={gen}: {seen[0][1]} queries, digest {seen[0][2]} in both "
                  f"({seen[0][0]})")


def check_oracle():
    rng = random.Random(0)
    paths = [ROOT / "models" / m for m in SMALL] + rng.sample(paper_models(60), 60)
    total = noes = cards = 0
    for path in paths:
        names = extract_feature_names(str(path))
        variables = [cp.boolvar(name=n) for n in names]
        for kind in ("closed", "cnf"):
            target = oracle_target(kind, str(path), variables, names)
            fast, ref = A.MaskOracle(target, variables), ConstraintOracle(target)
            cards += len(fast.cards)
            solver = cp.Model(oracle_target("cnf", str(path), variables, names))
            solutions = []
            if solver.solve():
                solutions.append([int(v.value()) for v in variables])
            for q in range(150):
                size = rng.choice([1, 2, 3, rng.randint(1, len(names)), len(names)])
                Y = rng.sample(range(len(names)), min(size, len(names)))
                if q % 3 or not solutions:
                    e = [rng.randint(0, 1) for _ in names]
                else:  # a solution with some flips: more *yes* and near misses
                    e = list(solutions[0])
                    for i in rng.sample(range(len(names)), rng.randint(0, 2)):
                        e[i] = 1 - e[i]
                for v, a in zip(variables, e):
                    v._value = None
                for i in Y:
                    variables[i]._value = bool(e[i])
                want = ref.answer_membership_query([variables[i] for i in Y])
                got = fast(Y, e)
                assert got == want, (path.name, kind, [(names[i], e[i]) for i in Y])
                total += 1
                noes += not want
    print(f"  {len(paths)} models, targets closed and cnf: {total} queries agree "
          f"({noes} no, {total - noes} yes; {cards} group constraints)")


def check_cutoff():
    path = ROOT / "models" / "check" / "sandwich.uvl"
    full = A.run_experiment(path, verbose=0)
    answers = "".join(a for a, p in zip(full["qlog"]["answer"], full["qlog"]["phase"]) if p == "G")
    longest = max(map(len, answers.split("n")))
    for k in sorted({1, 2, longest}):
        r = A.run_experiment(path, max_pos=k, verbose=0)
        end = answers.index("y" * k) + k
        assert r["state"] == "cutoff" and r["main_yes"] + r["main_no"] == end, (k, r["state"])
        assert full["qlog"]["answer"].startswith(r["qlog"]["answer"])
        print(f"  K={k}: cutoff after {r['queries']} of {full['queries']} queries")
    r = A.run_experiment(path, query_limit=10, verbose=0)
    assert r["state"] == "query limit" and r["queries"] == 10
    print("  query limit 10: state 'query limit'")


def check_final():
    for m in SMALL:
        path = ROOT / "models" / m
        names = extract_feature_names(str(path))
        variables = [cp.boolvar(name=f) for f in names]
        t = A.dimacs_of(A.compile_target(
            oracle_target("cnf", str(path), variables, names), variables)[0])
        target = oracle_target("closed", str(path), variables, names)
        learner = A.AcqNogoods([[0, 1]] * len(names), A.MaskOracle(target, variables),
                               rng=random.Random(0))
        learner.learn()
        got = A.queries_to_final(learner.nogoods, learner.learn_at, t)
        k = next(k for k in range(len(learner.nogoods) + 1)
                 if A.entails([A.nogood_clause(g) for g in learner.nogoods[:k]], t) is None)
        assert got == (learner.learn_at[k - 1] if k else 0)
        print(f"  {m}: {got} of {learner.queries} queries, as the linear scan")


# One CP-SAT worker for each call, also where quacqfm.py names 8: with 8 workers
# quacqfm.py does not repeat its own queries from run to run.
ONE_WORKER = """
import runpy, sys
from cpmpy.solvers.ortools import CPM_ortools
solve = CPM_ortools.solve
def one_worker(self, *args, **kwargs):
    kwargs.pop("num_search_workers", None)
    kwargs["num_workers"] = 1
    return solve(self, *args, **kwargs)
CPM_ortools.solve = one_worker
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
runpy.run_path(script, run_name="__main__")
"""


def check_wrapper():
    paths = [ROOT / "models" / m for m in SMALL] \
        + [ROOT / "models" / "corpus" / "model_20150120_214372699.uvl"]
    for path in paths:
        seen = []
        for script in ("quacqfm.py", "learn_at.py"):
            for _ in range(2):
                with tempfile.TemporaryDirectory() as d:
                    env = dict(os.environ, PYTHONHASHSEED="0", UVL_FEATURE_SEED="0",
                               CA_ORTOOLS_WORKERS="default")
                    subprocess.run([sys.executable, "-c", ONE_WORKER, str(ROOT / script),
                                    str(path), "-q", "--verify", "--out-dir", d],
                                   env=env, check=True, capture_output=True)
                    seen.append(json.loads((Path(d) / f"{path.stem}.json").read_text()))
        a = seen[0]
        for b in seen[1:]:
            for key in ("queries", "learned", "script_sha256"):
                assert a[key] == b[key], (path.name, key)
            for key in ("phase", "answer", "size"):
                assert a["qlog"][key] == b["qlog"][key], (path.name, key)
        print(f"  {path.name}: 2 runs of quacqfm.py and 2 of learn_at.py ask the same "
              f"{a['queries']} queries; to final {seen[-1]['queries_to_final']}")


CHECKS = {"hand": check_hand, "zebra": check_zebra, "models": check_models, "m0": check_m0,
          "seeds": check_seeds, "oracle": check_oracle, "cutoff": check_cutoff,
          "final": check_final, "wrapper": check_wrapper}


if __name__ == "__main__":
    for name in sys.argv[1:] or CHECKS:
        print(f"== {name}")
        CHECKS[name]()
        print(f"   {name}: OK", flush=True)
