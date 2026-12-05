"""AcqNogoods, a baseline for QuAcqFM (Mechqrane et al., IJCAI 2024; JAIR 85:11).

Written from Algorithms 1 and 2 of the papers; no code of the authors is used::

    AcqNogoods(X, D):                          OneNogood(e, R, Y, ask_query):
      L <- {}; sols <- {}                        if ask_query and ASK(e[R]) = no: return {}
      loop:                                      if |Y| = 1: return Y
        e <- some member of sol(L) \\ sols         split Y into Y1, Y2, |Y1| = ceil(|Y|/2)
        if none: return L   (converged)          S1 <- OneNogood(e, R + Y1, Y2, true)
        if ASK(e) = yes: sols <- sols + {e}      S2 <- OneNogood(e, R + S1, Y1, S1 != {})
        else:                                    return S1 + S2
          S <- OneNogood(e, {}, X, false)
          L <- L + {nogood of e[S]}

The papers leave two choices open:

* The example ``e`` (``--gen``).  ``random``: decide the variables in a random
  order, each with a random value, and keep a value if ``L`` and ``sols`` still
  have a solution with it.  ``first``: the model that the SAT solver returns.
* The order of ``X`` in OneNogood: the feature order of ``UVL_FEATURE_SEED``.

As published, the run does not store answers, so it can repeat a partial query
(JAIR, Section 4.2).  The JSON counts these as ``repeated_queries``.

The run has the conditions of ``quacqfm.py``: the same features,
target and answers.  The learner sees only the number of features and the answers.

    UVL_FEATURE_SEED=0 uv run python3 acqnogoods.py models/corpus/REAL-FM-6.uvl --verify
"""

import argparse
import hashlib
import json
import math
import os
import random
import signal
import time
import traceback
from pathlib import Path

import cpmpy as cp
from cpmpy.expressions.core import Comparison, Operator
from cpmpy.expressions.variables import NegBoolView, _BoolVarImpl
from cpmpy.transformations.normalize import toplevel_list
from pysat.solvers import Solver

from quacqfm import (
    TARGET_KINDS,
    TimeoutError as RunTimeout,
    _timeout_handler,
    collect_uvl_paths,
    extract_feature_names,
    limit_ortools_workers,
    oracle_target,
    query_stats,
    verify_learned,
)

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
SAT_SOLVER = "cd15"  # CaDiCaL 1.5.3
VERIFY_CPMPY_MAX = 2000  # above this |L|, verify with incremental SAT


class Stop(Exception):
    """A limit ends the run; the argument is the state."""


# ---------------------------------------------------------------------------
# The algorithm.  It knows variables as indices 0..n-1 and nothing else.
# ---------------------------------------------------------------------------


def one_nogood(ask, R, Y, ask_query):
    """Algorithm 2.  ``ask(R)`` is the answer to ``ASK(e[R])`` for the current ``e``."""
    if ask_query and not ask(R):
        return []
    if len(Y) == 1:
        return list(Y)
    h = (len(Y) + 1) // 2
    Y1, Y2 = Y[:h], Y[h:]
    S1 = one_nogood(ask, R + Y1, Y2, True)
    S2 = one_nogood(ask, R + S1, Y1, bool(S1))
    return S1 + S2


class Generator:
    """The members of ``sol(L) \\ sols``, from one incremental SAT solver.

    The solver holds one clause for each nogood and one for each member of
    ``sols``.  ``domains[i]`` is the list of values of variable ``i``.  A
    variable with domain {0, 1} is one SAT variable, another variable has one
    SAT variable for each value.
    """

    def __init__(self, domains, mode="random", rng=None):
        if mode not in ("random", "first"):
            raise ValueError(f"unknown generator {mode!r}")
        self.domains = [list(d) for d in domains]
        self.mode = mode
        self.rng = rng or random.Random(0)
        self.solver = Solver(name=SAT_SOLVER)
        self.lit = []
        top = 0
        for d in self.domains:
            if d == [0, 1]:
                top += 1
                self.lit.append({0: -top, 1: top})
                continue
            ids = list(range(top + 1, top + 1 + len(d)))
            top += len(d)
            self.lit.append(dict(zip(d, ids)))
            self.solver.add_clause(ids)
            for j, a in enumerate(ids):
                for b in ids[j + 1:]:
                    self.solver.add_clause([-a, -b])

    def block(self, assignment):
        """Add the clause that rejects ``assignment``, a list of ``(variable, value)``."""
        self.solver.add_clause([-self.lit[i][a] for i, a in assignment])

    def next(self):
        """A complete example (list of values), or ``None`` if there is none."""
        if not self.solver.solve():
            return None
        model = set(self.solver.get_model() or ())
        if self.mode == "first":
            return [self._value(i, model) for i in range(len(self.domains))]
        order = list(range(len(self.domains)))
        self.rng.shuffle(order)
        e = [None] * len(order)
        decided = []
        for i in order:
            values = list(self.domains[i])
            self.rng.shuffle(values)
            for a in values:
                l = self.lit[i][a]
                if l not in model:  # the model is no witness: ask the solver
                    if not self.solver.solve(assumptions=decided + [l]):
                        continue
                    model = set(self.solver.get_model())
                decided.append(l)
                e[i] = a
                break
            assert e[i] is not None, "no value of a variable is consistent"
        return e

    def _value(self, i, model):
        if self.domains[i] == [0, 1]:
            return int(self.lit[i][1] in model)
        return next(a for a, l in self.lit[i].items() if l in model)


class AcqNogoods:
    """Algorithm 1, with a log of the queries.

    ``oracle(Y, e)`` answers ``ASK(e[Y])``: ``Y`` is a list of indices, ``e`` the
    values of all variables.  The run state stays in the object, so a run that a
    limit ends keeps its counts.
    """

    def __init__(self, domains, oracle, gen="random", rng=None, max_pos=0,
                 query_limit=0, mem_limit_mb=0, verbose=0):
        self.n = len(domains)
        self.oracle = oracle
        self.gen = Generator(domains, gen, rng)
        self.max_pos = max_pos
        self.query_limit = query_limit
        self.mem_limit_mb = mem_limit_mb
        self.verbose = verbose
        self.nogoods = []  # L: one tuple of (variable, value) for each nogood
        self.learn_at = []  # query count at each learned nogood
        self.main_yes = self.main_no = self.scope_queries = 0
        self.yes = self.no = self.repeated = 0
        self._asked = set()
        self._digest = hashlib.sha256()
        self.qlog = {"phase": [], "answer": [], "size": [], "wait_ms": []}
        self.t_last = time.monotonic()
        self.state = None

    @property
    def queries(self):
        return self.yes + self.no

    def query_digest(self):
        """A hash of the query sequence: scopes, values and answers."""
        return self._digest.hexdigest()[:16]

    def _ask(self, Y, e, phase):
        if self.query_limit and self.queries >= self.query_limit:
            raise Stop("query limit")
        if self.mem_limit_mb and not self.queries % 1024 and _rss_mb() > self.mem_limit_mb:
            raise Stop("memory")
        start = time.monotonic()
        answer = self.oracle(Y, e)
        part = ",".join(f"{i}={e[i]}" for i in sorted(Y))
        self._digest.update(f"{part}:{int(answer)};".encode())
        if phase == "S":
            self.scope_queries += 1
            key = hash(part)
            self.repeated += key in self._asked
            self._asked.add(key)
        self.yes += answer
        self.no += not answer
        log = self.qlog
        log["phase"].append(phase)
        log["answer"].append("y" if answer else "n")
        log["size"].append(len(Y))
        log["wait_ms"].append(round((start - self.t_last) * 1000, 1))
        self.t_last = time.monotonic()
        if self.verbose >= 3:
            print(f"  Q{self.queries} [{phase}] {part} -> {'yes' if answer else 'no'}")
        return answer

    def learn(self):
        """Run until convergence or a limit; returns the state."""
        X = list(range(self.n))
        run = 0
        self.t_last = time.monotonic()
        try:
            while True:
                e = self.gen.next()
                if e is None:
                    self.state = "converged"
                    break
                if self._ask(X, e, "G"):
                    self.main_yes += 1
                    self.gen.block(list(enumerate(e)))  # sols, not part of L
                    run += 1
                    if self.max_pos and run >= self.max_pos:
                        self.state = "cutoff"
                        break
                    continue
                self.main_no += 1
                run = 0
                S = one_nogood(lambda R: self._ask(R, e, "S"), [], X, False)
                nogood = tuple((i, e[i]) for i in sorted(S))
                self.gen.block(nogood)
                self.nogoods.append(nogood)
                self.learn_at.append(self.queries)
                if self.verbose >= 2:
                    print(f"  learned nogood: {nogood}")
        except Stop as stop:
            self.state = str(stop)
        return self.state


def _rss_mb():
    if not os.path.exists("/proc/self/statm"):  # not Linux (e.g. macOS)
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


# ---------------------------------------------------------------------------
# Oracle side: the target of a feature model.
# ---------------------------------------------------------------------------


def compile_target(target, variables):
    """The constraints of ``T`` as bit masks over ``variables``.

    Returns ``(clauses, cards)``: a clause is ``(pos, neg)``, a card is
    ``(guard, group, lo, hi)`` for ``guard -> lo <= sum(group) <= hi``
    (``guard`` = 0: no guard).  An unknown form is an error.
    """
    index = {v.name: i for i, v in enumerate(variables)}
    clauses, cards = [], []

    def literal(x):
        if isinstance(x, NegBoolView):  # a subclass of _BoolVarImpl: test it first
            return index[x._bv.name], False
        if isinstance(x, _BoolVarImpl):
            return index[x.name], True
        raise ValueError(f"not a literal: {x}")

    def clause(lits):
        pos = neg = 0
        for i, sign in map(literal, lits):
            pos |= sign << i
            neg |= (not sign) << i
        clauses.append((pos, neg))

    def card(x, guard):
        total, bound = x.args
        if not (isinstance(x, Comparison) and isinstance(total, Operator) and total.name == "sum"):
            raise ValueError(f"unknown constraint: {x}")
        group = 0
        for kid in total.args:
            i, sign = literal(kid)
            assert sign and not group >> i & 1, f"not a plain group: {x}"
            group |= 1 << i
        n = group.bit_count()
        lo, hi = {"==": (bound, bound), ">=": (bound, n), "<=": (0, bound)}[x.name]
        cards.append((guard, group, lo, hi))

    def literals_of(x):
        if isinstance(x, Operator) and x.name == "or":
            return list(x.args)
        return [x]

    for c in toplevel_list(target):
        if isinstance(c, _BoolVarImpl) or (isinstance(c, Operator) and c.name == "or"):
            clause(literals_of(c))
        elif isinstance(c, Comparison):
            card(c, 0)
        elif isinstance(c, Operator) and c.name == "->":
            head, body = c.args
            i, sign = literal(head)
            if isinstance(body, Comparison):
                assert sign, f"negative guard of a group: {c}"
                card(body, 1 << i)
            else:
                clause([~head] + literals_of(body))
        else:
            raise ValueError(f"unknown constraint: {c}")
    return clauses, cards


class MaskOracle:
    """The answers of pycona's ``ConstraintOracle``, on bit masks.

    *no* if and only if ``e[Y]`` violates a constraint of ``T`` with its scope
    in ``Y``.
    """

    def __init__(self, target, variables):
        self.clauses, self.cards = compile_target(target, variables)

    def __call__(self, Y, e):
        in_y = true = 0
        for i in Y:
            in_y |= 1 << i
            true |= e[i] << i
        false = in_y & ~true
        for pos, neg in self.clauses:
            if neg & true == neg and pos & false == pos:
                return False
        for guard, group, lo, hi in self.cards:
            if (guard | group) & in_y == guard | group and guard & true == guard:
                if not lo <= (group & true).bit_count() <= hi:
                    return False
        return True


# ---------------------------------------------------------------------------
# After the run: equivalence and the queries to the final network.  The learner
# sees none of this.
# ---------------------------------------------------------------------------


def dimacs_of(clauses):
    """``(pos, neg)`` masks as DIMACS clauses (SAT variable = index + 1)."""
    out = []
    for pos, neg in clauses:
        out.append([i + 1 for i in range(pos.bit_length()) if pos >> i & 1]
                   + [-(i + 1) for i in range(neg.bit_length()) if neg >> i & 1])
    return out


def nogood_clause(nogood):
    """The clause of one nogood on Boolean variables."""
    return [-(i + 1) if a else i + 1 for i, a in nogood]


def entails(premise, conclusion):
    """``premise |= conclusion``, both DIMACS clause lists; a counter-model or ``None``."""
    with Solver(name=SAT_SOLVER, bootstrap_with=premise) as s:
        for clause in conclusion:
            if s.solve(assumptions=[-l for l in clause]):
                return s.get_model()
    return None


def queries_to_final(nogoods, learn_at, t_clauses):
    """The smallest query count after which ``sol(L) = sol(T)``, or ``None``.

    ``t_clauses`` is a CNF of ``T``.  ``L`` only grows and each nogood follows
    from ``T``, so a binary search over the prefixes of ``L`` finds the count.
    """
    learned = [nogood_clause(ng) for ng in nogoods]
    if entails(learned, t_clauses) is not None:
        return None
    if entails(t_clauses, learned) is not None:
        return None
    lo, hi = 0, len(learned)
    while lo < hi:
        mid = (lo + hi) // 2
        if entails(learned[:mid], t_clauses) is None:
            hi = mid
        else:
            lo = mid + 1
    return learn_at[lo - 1] if lo else 0


def as_constraint(nogood, variables):
    lits = [~variables[i] if a else variables[i] for i, a in nogood]
    return lits[0] if len(lits) == 1 else cp.any(lits)


def verify_sat(nogoods, t_clauses, names):
    """The result of ``verify_learned``, from incremental SAT (for a large ``L``)."""
    learned = [nogood_clause(ng) for ng in nogoods]

    def show(model):
        if model is None:
            return None
        true = {l for l in model if l > 0}
        return {n: i + 1 in true for i, n in enumerate(names)}

    fp = show(entails(learned, t_clauses))
    fn = show(entails(t_clauses, learned))
    return {"equivalent": fp is None and fn is None,
            "has_false_positives": fp is not None, "fp_example": fp,
            "has_false_negatives": fn is not None, "fn_example": fn}


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def run_experiment(uvl_path, *, target_kind="closed", gen="random", max_pos=0,
                   query_limit=10**7, mem_limit_mb=8000, timeout=0, verify=False, verbose=1):
    seed = os.environ.get("UVL_FEATURE_SEED", "0")
    result = {"model": str(uvl_path), "algorithm": "acqnogoods", "script_sha256": SCRIPT_SHA256,
              "gen": gen, "max_pos": max_pos, "query_limit": query_limit,
              "mem_limit_mb": mem_limit_mb, "timeout": timeout, "feature_seed": seed,
              "error": None}
    learner = None
    if timeout > 0:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout)
    t0 = time.monotonic()
    try:
        names = extract_feature_names(str(uvl_path))
        variables = [cp.boolvar(name=f) for f in names]
        target = oracle_target(target_kind, str(uvl_path), variables, names)
        result.update(features=len(names), target_kind=target_kind, cnf_clauses=len(target))
        learner = AcqNogoods([[0, 1]] * len(names), MaskOracle(target, variables), gen=gen,
                             rng=random.Random(f"gen:{seed}"), max_pos=max_pos,
                             query_limit=query_limit, mem_limit_mb=mem_limit_mb, verbose=verbose)
        t0 = time.monotonic()
        learner.learn()
        result["state"] = learner.state
    except RunTimeout:
        result["state"] = "timeout"
    except MemoryError:
        result["state"] = "memory"
    except Exception as err:
        result["state"] = "crash"
        result["error"] = f"{type(err).__name__}: {err}"
        print(traceback.format_exc())
    finally:
        if timeout > 0:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    t_end = time.monotonic()
    result["time"] = round(t_end - t0, 3)
    if learner is None:
        return result

    # A limit can end the run between two appends: count the nogoods with a log entry.
    nogoods = learner.nogoods[:len(learner.learn_at)]
    log = learner.qlog
    rows = min(map(len, log.values()))
    log = {k: v[:rows] for k, v in log.items()}
    result.update(
        queries=learner.queries,
        queries_positive=learner.yes,
        queries_negative=learner.no,
        main_yes=learner.main_yes,
        main_no=learner.main_no,
        scope_queries=learner.scope_queries,
        repeated_queries=learner.repeated,
        query_digest=learner.query_digest(),
        n_learned=len(nogoods),
        learned=[str(as_constraint(ng, variables)) for ng in nogoods],
        learn_at=learner.learn_at[:len(nogoods)],
        qlog={"phase": "".join(log["phase"]), "answer": "".join(log["answer"]),
              "size": log["size"], "wait_ms": log["wait_ms"]},
        qstats=query_stats(log, len(names), round((t_end - learner.t_last) * 1000, 1)),
    )

    # T for the SAT checks: flamapy's CNF, equivalent to each target kind
    # and not used by the oracle of a closed run.
    t_clauses = dimacs_of(compile_target(
        oracle_target("cnf", str(uvl_path), variables, names), variables)[0])
    result["queries_to_final"] = queries_to_final(nogoods, learner.learn_at, t_clauses)
    if verify:
        if len(nogoods) <= VERIFY_CPMPY_MAX:
            result["verifier"] = "verify_learned"
            result["verification"] = verify_learned(
                [as_constraint(ng, variables) for ng in nogoods], target, variables)
        else:
            result["verifier"] = "sat"
            result["verification"] = verify_sat(nogoods, t_clauses, names)
    return result


def save_json(result, path):
    """Compact JSON: a run can have millions of queries."""
    with open(path, "w") as f:
        json.dump(result, f, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", default=["models/sandwich.uvl"],
                        help="UVL model(s) or directories")
    parser.add_argument("--verify", action="store_true", help="SAT equivalence check after the run")
    parser.add_argument("--target", choices=TARGET_KINDS, default="closed",
                        help="Oracle target (default closed)")
    parser.add_argument("--gen", choices=("random", "first"), default="random",
                        help="Choice of the example (default random)")
    parser.add_argument("--max-pos", type=int, default=0,
                        help="Stop after K consecutive complete yes answers (0 = off)")
    parser.add_argument("--query-limit", type=int, default=10**7, help="0 = none")
    parser.add_argument("--mem-limit", type=int, default=8000, help="Resident MB; 0 = none")
    parser.add_argument("--timeout", type=int, default=0, help="Per-model timeout in s (0 = none)")
    parser.add_argument("--out-dir", metavar="DIR", help="Write one {model}.json per model")
    parser.add_argument("-q", "--quiet", action="store_true", help="Only print the summary")
    args = parser.parse_args()
    limit_ortools_workers()

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in collect_uvl_paths(args.paths):
        if out_dir:
            # Placeholder: a job killed from the outside still leaves a record.
            save_json({"model": str(path), "state": "crash", "error": "killed before finishing"},
                      out_dir / f"{path.stem}.json")
        r = run_experiment(path, target_kind=args.target, gen=args.gen, max_pos=args.max_pos,
                           query_limit=args.query_limit, mem_limit_mb=args.mem_limit,
                           timeout=args.timeout, verify=args.verify,
                           verbose=1 if args.quiet else 2)
        if out_dir:
            save_json(r, out_dir / f"{path.stem}.json")
        print(f"{path}: {r['state']}, |X| {r.get('features')}, queries {r.get('queries')} "
              f"(main yes {r.get('main_yes')}, main no {r.get('main_no')}, "
              f"scope {r.get('scope_queries')}), |L| {r.get('n_learned')}, "
              f"to final {r.get('queries_to_final')}, {r['time']} s"
              + (f", equivalent {r['verification']['equivalent']}" if "verification" in r else ""))
        v = r.get("verification")
        if r["state"] == "crash" or (v and (v["has_false_negatives"]
                                            or (r["state"] == "converged" and not v["equivalent"]))):
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
