"""QuAcqFM (rotlite): learn a UVL feature model with a graph bias.  One file.

This file is the reference implementation of the learner of Paper A.  It imports
no module of this repository: only Python, pycona, CPMpy (with OR-Tools),
flamapy, PySAT and networkx.  It holds:

  * the input: the feature names of a UVL file in a seeded order (section 1);
  * the oracle: the target ``closed`` of the gold model (section 2);
  * the learner: stock QuAcq of pycona with the four components below
    (sections 3--7);
  * the output: the learned network ``L``, the SAT check against ``T``, and a
    log of each query (sections 8--9).

The learner is stock QuAcq of pycona with four components.  ``build_env`` builds
them explicitly, and this file changes no module global of pycona.

  * **Bias** ``RepSatBias`` on ``RotGraphBias`` on ``GraphBias``.  The graph bias:
    the binary candidates as typed edges, the group candidates on demand.  Plus
    the sets that each *yes* blocks, one representative ``or(P, F)`` per parent,
    and disjointness; the representatives come from one incremental SAT solver.
  * **Query generation** ``LazyQGen``.  PQGen of pycona in CPMpy with the
    objective ``obj_max_viol`` (``GroupAwareQGen``), the stop test of rotate
    (``RotQGen``), and lazy representatives.
  * **FindScope** ``FamScope2``.  FindScope2 of pycona (AIJ 2023) on a ``κ`` that
    holds the or-family (``FamilyKappa``).
  * **FindC** ``FamFindC2``.  FindC2 of pycona with the group candidates of the
    scope and the current ``L[S]`` (``GraphFindC2``, ``RotFindC2``).  A collapse
    replaces an ``IndexError`` or a false constraint.

The environment is ``RotEnv``: the stock membership query, and after each *yes*
it blocks the false children of each true parent.  The oracle is the stock
``ConstraintOracle`` on the target ``closed``.

Premises.  Under (O) and (R), each query that FindScope2 skips has the answer of
the oracle (Lemma F7 of ``eval/rotate_speed.md`` §6).  Thus ``FamScope2`` returns a
minimal rejection, and Theorem F2 holds.  ``--check`` tests each skip and each
returned scope against the oracle (no query is counted).

Origin.  The code comes from these files of the repository, without a change of
behaviour (``ca_uvl_simple_rotlite.py`` before the merge, commit 030e09a, asks the
same queries; see the check in the commit message):

  * ``ca_common.py``: the feature order, the timeout, the output helpers;
  * ``uvl_target.py``: ``cnf_target``, ``closed_target``;
  * ``uvl_export.py``: ``verify_learned``;
  * ``ca_uvl_simple.py``: ``build_pairwise_bias``, ``GraphBias``, ``GraphFindC2``,
    ``GroupAwareQGen``, the environment, ``EmptyDeltaGuard``;
  * ``ca_uvl_simple_rotate.py``: ``RotGraphBias``, ``RotEnv``, ``RotFindC2``,
    ``RotQGen``;
  * ``rotate_repsat.py``: ``RepSat``, ``RepSatBias``;
  * ``pqgen_patterns.py``: ``PatternQGen``, ``ProtoQGen``.

Parts of those files that this learner does not reach are not copied: FindC and
``_weakest``, the entailment helpers, tree inference and UVL export, the MQuAcq2
and GrowAcq integration, and the targets ``structural`` and ``nopos``.

Query generation (``--qgen``).  Stock PQGen builds and transforms ``~all(B)``
and ``obj_max_viol`` over each candidate at each call.  That takes about 90 % of
the time, and CP-SAT often does not reach the optimum in its 1 s.  The default
``proto`` changes only these two lines of PQGen.  The same queries exist, and the
stop test is the same complete solve:

  * ``proto`` (default): one weighted Boolean per violating assignment of a
    small candidate, written into the CP-SAT proto of the CPMpy solver;
  * ``pattern``: the same model in CPMpy;
  * ``stock``: ``GroupAwareQGen``.

On the 20 models of ``models_small/`` (seed 0, one batch, 4 jobs in parallel),
the time against rotfs2 is 2.7 for ``stock``, 1.26 for ``pattern`` and 0.84 for
``proto`` (geometric means).  The queries do not change.

Representatives (``--rep``, default ``sat``).  With ``--rep rotate``, each change
of ``L`` starts a new CPMpy solve for each parent.  On models with many *yes*
answers this is most of the time (``1862491910``, 80 features: 820 of 900 s,
timeout).  ``--rep sat`` uses one incremental SAT solver and keeps a
representative while its set can still be false (Lemma F4 of
``eval/rotate_speed.md``).  Seed 0, time against rotfs2: ``models_small/`` 0.73
(``--rep rotate`` 0.87).  The queries do not change.

Query log.  Each query ``ASK(e[Y])`` gets one record in ``qlog``: the phase
(``G`` = QuAcq on the query of PQGen, ``S`` = FindScope2, ``C`` = FindC2), the
size ``|Y|``, the answer, and the wait in ms from the previous answer (or from
the start) to this query.  ``qstats`` summarises it.  A run that ends in a
timeout or an error keeps the log up to that point.

Usage:
    uv run python3 ca_uvl_simple_rotlite.py --verify models/sandwich.uvl
    uv run python3 ca_uvl_simple_rotlite.py --verify --check -q models_small/
    UVL_FEATURE_SEED=1 uv run python3 ca_uvl_simple_rotlite.py --verify -q \\
        --timeout 3600 --out-dir results/seed1 models/
"""

import argparse
import hashlib
import itertools
import json
import os
import signal
import statistics
import time
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import cpmpy as cp
import networkx as nx
from cpmpy.expressions.core import Expression, Operator
from cpmpy.expressions.variables import NegBoolView, _BoolVarImpl
from cpmpy.solvers.solver_interface import ExitStatus
from cpmpy.transformations.get_variables import get_variables
from cpmpy.transformations.normalize import toplevel_list
from flamapy.core.discover import DiscoverMetamodels
from pycona import ActiveCAEnv, ConstraintOracle, Metrics, ProblemInstance, QuAcq
from pycona.find_constraint import FindC2
from pycona.find_constraint.utils import join_con_net, unravel_conjunctions
from pycona.find_scope import FindScope, FindScope2
from pycona.query_generation import PQGen
from pycona.query_generation.qgen_obj import obj_max_viol
from pycona.utils import check_value, get_con_subset, get_kappa, get_scope, restore_scope_values
from pysat.solvers import Solver

CHECK = False  # --check: test each skip and each scope of FamScope2 against the oracle
QGEN = "proto"  # --qgen: stock, pattern or proto
QGEN_TIME = 1.0  # --qgen-time: CP-SAT limit of one PQGen call, in s
REP = "sat"  # --rep: sat (RepSatBias) or rotate (CPMpy solve of RotGraphBias)
REP_TIME = 1.0  # --rep-time: limit of one CPMpy representative solve (--rep rotate)
REP_TIME_FINAL = 120.0  # --rep-time-final: the same, for the void parents and the end check
DISJOINT = True  # --no-disjoint: K'(P) keeps the children of learned groups
TARGET_KINDS = ("closed", "cnf")
SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
# Workers of each CP-SAT call that does not name its own (``CA_ORTOOLS_WORKERS``;
# ``default`` = the OR-Tools default).  See ``limit_ortools_workers``.
ORTOOLS_WORKERS = os.environ.get("CA_ORTOOLS_WORKERS", "8")


def limit_ortools_workers():
    """Give each CP-SAT call without ``num_workers`` the value ``ORTOOLS_WORKERS``.

    PQGen and FindC2 pass ``num_workers=8``, but other calls do not (the join of
    FindC2, the CPMpy representatives, the entailment tests of the baselines).
    Without a value, OR-Tools 9.14 starts one worker per CPU of the machine and
    ignores the CPU affinity: under ``taskset`` on a lane of 16 CPUs of a 96-CPU
    node, each such call starts 96 threads on the 16 CPUs.  Added 2026-11-20 for
    the full rerun of Paper A; the runs before it used the OR-Tools default.
    """
    if ORTOOLS_WORKERS == "default":
        return
    from cpmpy.solvers.ortools import CPM_ortools
    if getattr(CPM_ortools.solve, "_workers", None) is not None:
        return
    n, solve = int(ORTOOLS_WORKERS), CPM_ortools.solve

    def solve_with_workers(self, *args, **kwargs):
        if "num_workers" not in kwargs and "num_search_workers" not in kwargs:
            kwargs["num_workers"] = n
        return solve(self, *args, **kwargs)

    solve_with_workers._workers = n
    CPM_ortools.solve = solve_with_workers


# ---------------------------------------------------------------------------
# 1. Input and output (from ca_common.py)
# ---------------------------------------------------------------------------

# The order of the feature list is the order of the variables, and therefore of
# the bias and of the tie-breaks in FindC (``delta[0]``).  A UVL file lists the
# features in pre-order of the gold tree, so the file order gives the learner the
# tree that it must learn.  Thus the features are ranked by a hash of the name:
# arbitrary for the tree, but a pure function of (seed, name).
# ``UVL_FEATURE_SEED`` selects the permutation (default 0); ``off`` keeps the
# file order, only to reproduce results from before the shuffle.
DEFAULT_FEATURE_SEED = "0"


def order_features(names):
    """``names`` in the tree-independent, seeded order (see above)."""
    seed = os.environ.get("UVL_FEATURE_SEED", DEFAULT_FEATURE_SEED)
    if seed.lower() == "off":
        return list(names)
    return sorted(names, key=lambda n: hashlib.sha256(f"{seed}:{n}".encode()).digest())


def load_fm(uvl_path):
    return DiscoverMetamodels().use_transformation_t2m(uvl_path, "fm")


def extract_feature_names(uvl_path):
    """The feature names of a UVL file, in the seeded order.  The tree is discarded."""
    fm = load_fm(uvl_path)
    feature_names = []

    def walk(feature):
        feature_names.append(feature.name)
        for rel in feature.get_relations():
            for child in rel.children:
                walk(child)

    walk(fm.root)
    return order_features(feature_names)


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("Timed out")


def save_result(result, path):
    """Write one result dict as JSON."""
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote result to {path}")


def collect_uvl_paths(paths):
    """Expand the CLI arguments: files are kept, directories are searched for *.uvl."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_file() and p.suffix == ".uvl":
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(p.rglob("*.uvl")))
        else:
            print(f"Skipping {p} (not a .uvl file or directory)")
    return out


# ---------------------------------------------------------------------------
# 2. Oracle target (from uvl_target.py)
# ---------------------------------------------------------------------------
#
# PyCONA's ``ConstraintOracle`` answers a partial query on ``Y`` from the target
# constraints whose scope lies inside ``Y``.  Both targets have exactly the
# solutions of the gold model; they differ in how the model is decomposed, which
# decides each partial answer.
#
# ``cnf``    flamapy's SAT encoding, clause by clause.  Complete but not closed:
#            ``child -> grandparent`` is implied but not stated, so a partial
#            query that violates it gets a *yes*.
# ``closed`` the default: the CNF plus each implied clause of at most 2 literals
#            plus the stated group constraints, dangling disjunctions
#            root-guarded.  Defined from the gold model alone.


def load_sat_model(uvl_path):
    """flamapy's PySAT model of a UVL file, through the transformation API."""
    discover = DiscoverMetamodels()
    fm = discover.use_transformation_t2m(uvl_path, "fm")
    return discover.use_transformation_m2m(fm, "pysat")


def oracle_target(kind, uvl_path, variables, feature_names):
    """The target named ``kind`` (one of ``TARGET_KINDS``)."""
    builders = {"closed": closed_target, "cnf": cnf_target}
    if kind not in builders:
        raise ValueError(f"unknown target kind {kind!r}, expected one of {TARGET_KINDS}")
    return builders[kind](uvl_path, variables, feature_names)


def cnf_target(uvl_path, variables, feature_names):
    """flamapy's SAT/CNF encoding of the UVL model, as CPMpy constraints.

    A clause with a variable that is not a feature is skipped; flamapy 2.6
    introduces none.  Duplicates are dropped; the order has no meaning.
    """
    sat = load_sat_model(uvl_path)
    var_by_name = {name: v for name, v in zip(feature_names, variables)}
    id_to_var = {}
    for name, sat_id in sat.variables.items():
        if name in var_by_name:
            id_to_var[sat_id] = var_by_name[name]

    constraints = []
    for clause in sat.get_all_clauses().clauses:
        literals = []
        for lit in clause:
            var_id = abs(lit)
            if var_id not in id_to_var:
                break
            literals.append(id_to_var[var_id] if lit > 0 else ~id_to_var[var_id])
        else:
            if len(literals) == 1:
                constraints.append(literals[0])
            else:
                constraints.append(cp.any(literals))
    return list(set(toplevel_list(constraints)))


def _implied_short_clauses(clauses, ids):
    """Prime implicates of at most 2 literals, as sets of pysat literals.

    Units are the backbone.  A binary ``-x | y`` is implied if and only if ``y``
    is in the backbone of ``clauses & x``.  Each backbone comes from one model:
    keep its literals as candidates, test each one, and drop each candidate that
    a counter-model falsifies.
    """
    with Solver(name="g4", bootstrap_with=clauses) as s:
        lits = [v for i in ids for v in (i, -i)]
        units = {l for l in lits if not s.solve(assumptions=[-l])}
        fixed = {abs(l) for l in units}
        free = [l for l in lits if abs(l) not in fixed]
        binaries = set()
        for x in free:
            if not s.solve(assumptions=[x]):
                continue  # -x is a unit, handled above
            model = set(s.get_model())
            cand = {l for l in free if l in model and abs(l) != abs(x)}
            while cand:
                y = cand.pop()
                if s.solve(assumptions=[x, -y]):
                    m = set(s.get_model())
                    cand = {c for c in cand if c in m}
                else:
                    binaries.add(frozenset((-x, y)))
    return units, binaries


def _stated_groups(fm, var):
    """``P -> sum >= lo`` / ``P -> sum <= hi`` / ``P -> sum == 1`` per group.

    Bounds that reduce to binary constraints (``lo >= n``: all mandatory;
    ``hi == 0``: all dead) are in the CNF already.  flamapy reports UVL's open
    bound ``[k..*]`` as ``card_max == -1``, hence the range check on ``hi``.
    """
    out = []

    def walk(feature):
        parent = var[feature.name]
        for rel in feature.get_relations():
            kids = [var[c.name] for c in rel.children]
            n, lo, hi = len(kids), rel.card_min, rel.card_max
            if n >= 2:
                total = cp.sum(kids)
                if lo == hi == 1:
                    out.append(parent.implies(total == 1))
                else:
                    if 1 <= lo < n:
                        out.append(parent.implies(total >= lo))
                    if 1 <= hi < n:
                        out.append(parent.implies(total <= hi))
            for child in rel.children:
                walk(child)

    walk(fm.root)
    return out


def closed_target(uvl_path, variables, feature_names, root_guard=True):
    """flamapy CNF + implied clauses of at most 2 literals + stated groups.

    A CNF clause of 3 or more literals, all positive, without the root (a
    dangling disjunction, e.g. a flattened kconfig ``choice``) is replaced by
    ``root -> clause``.  Implied units stay bare.  Only prime implicates are
    added.  Implied clauses of 3 or more literals are not added: the full
    closure is the extendability oracle, which a guarded-group bias cannot
    represent.  Nothing here depends on the bias of a learner.
    """
    fm = load_fm(uvl_path)
    sat = load_sat_model(uvl_path)
    var = dict(zip(feature_names, variables))
    by_id = {sat.variables[n]: var[n] for n in feature_names}
    root_id = sat.variables[fm.root.name]
    root = var[fm.root.name]
    clauses = sat.get_all_clauses().clauses
    assert all(abs(l) in by_id for c in clauses for l in c), (
        "flamapy CNF uses auxiliary variables; the closed target assumes it does not"
    )

    def lit(l):
        return by_id[l] if l > 0 else ~by_id[-l]

    def clause(c):
        ls = [lit(l) for l in sorted(c, key=lambda l: (abs(l), l))]
        return ls[0] if len(ls) == 1 else cp.any(ls)

    def state(c):
        dangling = len(c) >= 3 and all(l > 0 for l in c) and root_id not in c
        return root.implies(clause(c)) if root_guard and dangling else clause(c)

    target = [state(c) for c in clauses]
    units, binaries = _implied_short_clauses(clauses, sorted(by_id))
    target += [lit(l) for l in sorted(units, key=abs)]
    target += [clause(b) for b in sorted(binaries, key=lambda b: sorted(map(abs, b)))]
    target += _stated_groups(fm, var)

    seen, out = set(), []
    for c in toplevel_list(target):
        if str(c) not in seen:
            seen.add(str(c))
            out.append(c)
    return out


def verify_learned(learned_cl, target_cl, variables):
    """SAT check of ``L`` against ``T`` (from uvl_export.py).

    False positive: a solution of ``L`` that violates a target constraint.
    False negative: a solution of ``T`` that violates a learned constraint.
    """
    has_fp = has_fn = False
    fp_example = fn_example = None
    for t in target_cl:
        if cp.Model(learned_cl + [~t]).solve():
            has_fp = True
            fp_example = {v.name: bool(v.value()) for v in variables}
            break
    for ell in learned_cl:
        if cp.Model(target_cl + [~ell]).solve():
            has_fn = True
            fn_example = {v.name: bool(v.value()) for v in variables}
            break
    return {
        "equivalent": not has_fp and not has_fn,
        "has_false_positives": has_fp,
        "fp_example": fp_example,
        "has_false_negatives": has_fn,
        "fn_example": fn_example,
    }


# ---------------------------------------------------------------------------
# 3. Graph bias (from ca_uvl_simple.py)
# ---------------------------------------------------------------------------

# Status of a binary candidate in the graph.  An edge is deleted only when a
# positive example violates it.
OPEN = "open"  # active candidate
LEARNED = "learned"  # in L

# Relation type of an edge, from the shape of the CPMpy expression.
# "!" marks a negated argument: "!->" is (~a) -> b, "->!" is a -> (~b).
KEYMAP = {
    "->": "implies",
    "->!": "implies_not",
    "!->!": "not_implies_not",
    "!->": "not_implies",
    "==": "equals",
}


def build_pairwise_bias(variables):
    """The binary bias: five candidates per pair, two self-loops per variable.

    Per pair: requires (both directions), the exclusion ``a -> (~b)`` once,
    equivalence, and ``(~a) -> b`` (= ``a | b``) once per unordered pair.  Per
    variable: core ``(~v) -> v`` and dead ``v -> (~v)``.  ``(~a) -> (~b)`` equals
    ``b -> a``, and ``b -> (~a)`` equals ``a -> (~b)``, so neither is generated.
    The total is ``5 C(n, 2) + 2 n``.

    Override 2026-11-20 (full rerun of Paper A): until then both exclusion
    directions were in the bias (``6 C(n, 2) + 2 n``).  The duplicate changed no
    guarantee, but the pattern PQGen weighted ``a = b = 1`` with 2.
    """
    bias = []
    for vi, vj in itertools.combinations(variables, 2):
        bias.append(vi.implies(vj))
        bias.append(vj.implies(vi))
        bias.append(vi.implies(~vj))
        bias.append(vi == vj)
        bias.append((~vi).implies(vj))
    for v in variables:
        bias.append((~v).implies(v))
        bias.append(v.implies(~v))
    return bias


class GraphBias:
    """Binary candidates in a graph, group candidates on demand.

    The iteration yields the binary candidates that are still open, plus one
    or-group candidate per parent (``or_groups``, set by ``refresh_or_groups``),
    plus the candidates of an ``offering`` block.  That is all the pycona helpers
    ``get_con_subset`` and ``get_kappa`` need, so stock QuAcq, FindScope and PQGen
    work on it unchanged.

    The other group candidates (a subset of the children, and the alternative
    group ``P -> exactly-one(children)``) are never materialised: there are
    exponentially many.  ``group_candidates`` derives them for one scope when
    FindC2 asks about it.
    """

    def __init__(self, bias, verbose=0):
        self.G = self._build_graph(bias)
        self.verbose = verbose
        self._offered = []  # candidates of the open ``offering`` blocks
        self.dead_groups = set()  # ids of group candidates that are refuted or learned
        # parent -> child sets seen all false while the parent was true in a
        # positive example.  Each or-group over a subset of such a set is refuted.
        self.blocked_or = defaultdict(list)
        self.or_groups = []  # one or-group candidate per parent
        self.initial_size = len(self)

    # ---------------- construction ----------------

    @staticmethod
    def _relation(c):
        """``(u_var, v_var, rel_type)`` of a binary candidate; ``None`` for another shape."""
        args = getattr(c, "args", None)
        if not args or len(args) != 2:
            return None
        a0, a1 = args
        if not all(isinstance(a, (_BoolVarImpl, NegBoolView)) for a in (a0, a1)):
            return None
        expr_name = c.name
        if isinstance(a0, NegBoolView):
            expr_name = "!" + expr_name
            a0 = a0._bv
        if isinstance(a1, NegBoolView):
            expr_name = expr_name + "!"
            a1 = a1._bv
        if expr_name not in KEYMAP:
            return None
        return a0, a1, KEYMAP[expr_name]

    def _build_graph(self, bias):
        G = nx.MultiDiGraph()
        for c in bias:
            rel = self._relation(c)
            assert rel is not None, f"GraphBias needs binary candidates, got {c}"
            u, v, rel_type = rel
            G.add_node(u.name, var=u)
            G.add_node(v.name, var=v)
            G.add_edge(u.name, v.name, key=rel_type, expr=c, status=OPEN)
        return G

    # ---------------- the view of pycona ----------------

    def __iter__(self):
        for _, _, e in self.G.edges(data=True):
            if e["status"] == OPEN:
                yield e["expr"]
        for cid in self.or_groups:
            if self._group_alive(cid):
                yield self._materialize(cid)
        for extra in self._offered:
            yield from extra

    @contextmanager
    def offering(self, extra):
        """Show ``extra`` in the iteration view during the block (nests).

        A stock pycona component reads the bias through ``get_con_subset``, so it
        cannot see the group candidates of its scope otherwise.
        """
        self._offered.append(list(extra))
        try:
            yield
        finally:
            self._offered.pop()

    def __len__(self):
        return sum(1 for _ in self)

    def status_counts(self):
        counts = defaultdict(int)
        for _, _, e in self.G.edges(data=True):
            counts[e["status"]] += 1
        return dict(counts)

    # ---------------- group candidates ----------------

    def _children_of(self, parent):
        """``K(P)``: the features that still have the edge ``child -> parent``.

        The status does not matter: a learned edge still gives the shape of a group.
        """
        return tuple(sorted(u for u, _, k in self.G.in_edges(parent, keys=True)
                            if k == "implies" and u != parent))

    def _group_alive(self, cid):
        kind, parent, children = cid
        if cid in self.dead_groups:
            return False
        if kind == "or":
            kids = set(children)
            return not any(kids.issubset(b) for b in self.blocked_or[parent])
        return True

    def group_candidates(self, scope):
        """The group candidates on exactly the variables of ``scope``.

        A feature can be the parent only if each other feature of the scope still
        has its edge ``child -> parent``.
        """
        names = [v.name for v in scope]
        out = []
        for parent in names:
            children = tuple(sorted(n for n in names if n != parent))
            if len(children) < 2:
                continue
            if not all(self.G.has_edge(c, parent, key="implies") for c in children):
                continue
            for kind in ("or", "alt"):
                cid = (kind, parent, children)
                if self._group_alive(cid):
                    out.append(self._materialize(cid))
        return out

    def _materialize(self, cid):
        kind, parent, children = cid
        pvar = self.G.nodes[parent]["var"]
        total = cp.sum([self.G.nodes[n]["var"] for n in children])
        return pvar.implies(total >= 1) if kind == "or" else pvar.implies(total == 1)

    @staticmethod
    def _group_id(c):
        """``(kind, parent, children)`` of a materialised group candidate, else ``None``."""
        if c.name != "->" or len(c.args) != 2:
            return None
        parent, body = c.args
        if not isinstance(parent, _BoolVarImpl) or isinstance(parent, NegBoolView):
            return None
        if getattr(body, "name", None) not in (">=", "=="):
            return None
        total, k = body.args
        if not hasattr(total, "args") or int(k) != 1:
            return None
        children = list(total.args)
        if not all(isinstance(v, _BoolVarImpl) and not isinstance(v, NegBoolView)
                   for v in children):
            return None
        kind = "or" if body.name == ">=" else "alt"
        return kind, parent.name, tuple(sorted(v.name for v in children))

    # ---------------- changes ----------------

    def remove_from_bias(self, C):
        """Delete the candidates that a positive example refutes."""
        if isinstance(C, Expression):
            C = [C]
        if self.verbose >= 3 and C:
            print(f"    - bias: removing {[str(c) for c in C]}")
        for c in C:
            cid = self._group_id(c)
            if cid is not None:
                self._kill_group(cid)
                continue
            rel = self._relation(c)
            if rel is None:
                continue
            u, v, rel_type = rel
            if self.G.has_edge(u.name, v.name, key=rel_type):
                self.G.remove_edge(u.name, v.name, key=rel_type)

    def _kill_group(self, cid):
        """Refute a group candidate; for an or-group, its whole family.

        If ``P -> any(S)`` is refuted, each ``P -> any(S')`` with ``S' ⊆ S`` is
        refuted too: the example that sets all of ``S`` false sets ``S'`` false.
        """
        kind, parent, children = cid
        self.dead_groups.add(cid)
        if kind != "or":
            return
        kids = set(children)
        blocked = self.blocked_or[parent]
        if any(kids.issubset(b) for b in blocked):
            return
        blocked[:] = [b for b in blocked if not b.issubset(kids)]
        blocked.append(frozenset(kids))

    def mark_as_learned(self, C):
        """Take candidates out of the bias because they are in ``L``."""
        if isinstance(C, Expression):
            C = [C]
        for c in C:
            cid = self._group_id(c)
            if cid is not None:
                # A group constraint does not imply its child -> parent edges,
                # so those stay in the bias.
                self.dead_groups.add(cid)
                continue
            rel = self._relation(c)
            if rel is None:
                continue
            u, v, rel_type = rel
            if self.G.has_edge(u.name, v.name, key=rel_type):
                self.G.edges[u.name, v.name, rel_type]["status"] = LEARNED

    def copy(self):
        # pycona copies the bias in ``init_state`` (``ProblemInstance.copy``);
        # the learner works on the copy.
        new = object.__new__(GraphBias)
        new.G = self.G.copy()
        new.verbose = self.verbose
        new._offered = []
        new.initial_size = self.initial_size
        new.dead_groups = set(self.dead_groups)
        new.blocked_or = defaultdict(list, {k: list(v) for k, v in self.blocked_or.items()})
        new.or_groups = list(self.or_groups)
        return new


# ---------------------------------------------------------------------------
# 4. Memory and representatives (from ca_uvl_simple_rotate.py, rotate_repsat.py)
# ---------------------------------------------------------------------------


class RotGraphBias(GraphBias):
    """GraphBias whose one or-candidate per parent avoids the blocked sets.

    * **Blocked sets from each yes** (``block_positive``).  After each *yes* to
      ``ASK(e[Y])``, for each parent ``P`` in ``Y`` with ``e[P] = 1``, the set
      ``F_e`` of children of ``P`` in ``Y`` that ``e`` sets false is blocked.
    * **The representative uses the blocked sets** (``refresh_or_groups``).  A
      solve of ``L ∧ P ∧ |F| ≥ 2 ∧ (F ⊄ b for each blocked b)`` gives ``F``.  If
      the solve is UNSAT, each ``or(P, S)`` with ``S ⊆ K(P)``, ``|S| ≥ 2`` is
      implied by ``L`` or refuted: the family of ``P`` is exact (``_done``).
    * **Time limit** (``REP_TIME``).  On a timeout without a model, the parent is
      *void* for this refresh.  ``RotQGen`` solves the void parents again with
      ``REP_TIME_FINAL``; a parent that is still void makes the certificate void.
    * **Disjointness** (``DISJOINT``).  ``K'(P)`` is ``K(P)`` without each child
      of a learned group (UVL puts each feature in at most one group).
    """

    def __init__(self, *args, **kwargs):
        self._init_rot()
        super().__init__(*args, **kwargs)

    def _init_rot(self):
        self._rep = {}  # parent -> cid of the current representative
        self._done = set()  # parents whose family is exact (UNSAT, stays UNSAT)
        self._excl = defaultdict(list)  # parent -> false sets excluded by name
        self._cl_len = -1
        self.void = set()  # parents whose last solve timed out without a model
        self.grouped = set()  # children of learned groups (for DISJOINT)
        self.n_solves = 0
        self.n_reps = 0  # representatives offered (a new one each time)
        self.n_excluded = 0
        self.n_blocked_yes = 0  # sets blocked from yes answers

    # -------- memory of yes answers --------

    def block_positive(self, Y):
        """Block ``F_e`` of each parent that ``e[Y]`` sets true (after a yes)."""
        names = {v.name for v in Y}
        V = self.G.nodes
        for parent in names:
            if parent not in V or V[parent]["var"].value() is not True:
                continue
            F = tuple(sorted(c for c in self._children_of(parent)
                             if c in names and V[c]["var"].value() is False))
            if len(F) < 2:
                continue
            before = list(self.blocked_or[parent])
            self._kill_group(("or", parent, F))
            if self.blocked_or[parent] != before:
                self.n_blocked_yes += 1

    def mark_as_learned(self, C):
        super().mark_as_learned(C)
        for c in ([C] if isinstance(C, cp.expressions.core.Expression) else C):
            cid = self._group_id(c)
            if cid is not None:
                self.grouped.update(cid[2])

    # -------- the representative --------

    def _kids(self, parent):
        K = self._children_of(parent)
        if DISJOINT:
            K = tuple(c for c in K if c not in self.grouped)
        return K

    def _solve_rep(self, parent, K, cl, time_limit):
        """``("ok", cid)``, ``("done", None)`` or ``("void", None)``."""
        V = self.G.nodes
        kset = set(K)
        blocked = self.blocked_or[parent]
        if any(kset <= b for b in blocked):
            return "done", None
        kv = [V[c]["var"] for c in K]
        base = list(cl) + [V[parent]["var"], cp.sum(kv) <= len(K) - 2]
        # F ⊄ b: some child outside b is false
        base += [cp.any([~V[c]["var"] for c in K if c not in b]) for b in blocked]
        while True:
            # F ≠ x: some child of x is true, or some child outside x is false
            excl = [cp.any([V[c]["var"] for c in x] + [~V[c]["var"] for c in K if c not in x])
                    for x in self._excl[parent] if x <= kset]
            m = cp.Model(base + excl)
            m.minimize(cp.sum(kv))
            self.n_solves += 1
            found = m.solve(time_limit=time_limit)
            if not found:
                st = m.status().exitstatus
                return ("done", None) if st == ExitStatus.UNSATISFIABLE else ("void", None)
            F = tuple(sorted(c for c, v in zip(K, kv) if v.value() is not True))
            cid = ("or", parent, F)
            if self._group_alive(cid):
                return "ok", cid
            # dead by name, but not blocked: exclude this exact set
            self._excl[parent].append(set(F))
            self.n_excluded += 1

    def refresh_or_groups(self, cl, time_limit=None, only=None):
        if len(cl) != self._cl_len:
            self._rep = {}  # L changed: a representative can be implied now
            self._cl_len = len(cl)
        time_limit = REP_TIME if time_limit is None else time_limit
        self.or_groups = []
        void = set()
        for parent in sorted(self.G.nodes()):
            if parent in self._done:
                continue
            rep = self._rep.get(parent)
            if rep is not None and self._group_alive(rep):
                self.or_groups.append(rep)
                continue
            if only is not None and parent not in only:
                continue
            K = self._kids(parent)
            if len(K) < 2:
                continue
            status, cid = self._solve_rep(parent, K, cl, time_limit)
            if status == "done":
                self._done.add(parent)
                self._rep.pop(parent, None)
            elif status == "void":
                void.add(parent)
                self._rep.pop(parent, None)
            else:
                if cid != rep:
                    self.n_reps += 1
                self._rep[parent] = cid
                self.or_groups.append(cid)
        self.void = void

    def open_after_stop(self, cl, time_limit):
        """Parents whose family is not exact on the final ``L`` (end check)."""
        out = []
        for parent in sorted(self.G.nodes()):
            if parent in self._done:
                continue
            K = self._kids(parent)
            if len(K) < 2:
                continue
            status, cid = self._solve_rep(parent, K, cl, time_limit)
            if status != "done":
                out.append((parent, status, list(cid[2]) if cid else None))
        return out

    def copy(self):
        new = super().copy()
        new.__class__ = RotGraphBias
        for k in ("_rep", "_done", "_excl", "_cl_len", "void", "grouped", "n_solves",
                  "n_reps", "n_excluded", "n_blocked_yes"):
            v = getattr(self, k)
            setattr(new, k, v.copy() if hasattr(v, "copy") else v)
        return new


def _lit(x):
    """``(name, sign)`` of a literal, ``None`` for another expression."""
    if isinstance(x, NegBoolView):
        return x._bv.name, False
    if isinstance(x, _BoolVarImpl):
        return x.name, True
    return None


def clauses_of(c):
    """The clauses of ``c`` as lists of ``(name, sign)``; ``None`` without a known clause form.

    A group candidate gives its or-clause (and the pairwise excludes of an
    alternative group).  A constraint on at most 2 Boolean variables gives one
    clause per assignment that violates it (its truth table).  ``and`` and ``or``
    of such parts are taken apart.
    """
    if not isinstance(c, Expression):
        return None
    cid = GraphBias._group_id(c) if c.name == "->" else None
    if cid is not None:
        kind, parent, kids = cid
        out = [[(parent, False)] + [(k, True) for k in kids]]
        if kind == "alt":
            out += [[(parent, False), (a, False), (b, False)]
                    for a, b in itertools.combinations(kids, 2)]
        return out
    vs = sorted(get_variables(c), key=lambda v: v.name)
    if len(vs) <= 2 and all(isinstance(v, _BoolVarImpl) and not isinstance(v, NegBoolView)
                            for v in vs):
        old = [v._value for v in vs]
        out = []
        for bits in itertools.product((False, True), repeat=len(vs)):
            for v, x in zip(vs, bits):
                v._value = x
            if not c.value():
                out.append([(v.name, not x) for v, x in zip(vs, bits)])
        for v, x in zip(vs, old):
            v._value = x
        return out
    if c.name == "and":
        out = []
        for a in c.args:
            sub = clauses_of(a)
            if sub is None:
                return None
            out += sub
        return out
    if c.name == "or":
        lits = [_lit(a) for a in c.args]
        return None if None in lits else [lits]
    return None


class RepSat:
    """One incremental SAT solver over ``L``, with a selector for each parent."""

    def __init__(self, names):
        self.s = Solver(name="g4")
        self.idx = {n: i + 1 for i, n in enumerate(sorted(names))}
        self.name = {i: n for n, i in self.idx.items()}
        self.top = len(self.idx)
        self.s.set_phases([-i for i in range(1, self.top + 1)])  # prefer false: larger sets
        self.n_cl = 0
        self.ok = True
        self.sel = {}  # parent -> (K, selector, blocked sets with a clause)

    def lit(self, name, sign=True):
        return self.idx[name] if sign else -self.idx[name]

    def sync(self, cl):
        """Add the clauses of the constraints of ``L`` that are new since the last call."""
        if not self.ok:
            return False
        for c in cl[self.n_cl:]:
            cls = clauses_of(c)
            if cls is None:
                self.ok = False
                return False
            for x in cls:
                self.s.add_clause([self.lit(n, sign) for n, sign in x])
        self.n_cl = len(cl)
        return True

    def selector(self, parent, K, blocked):
        """The selector of ``parent`` on ``K``; each blocked set gets its clause once."""
        st = self.sel.get(parent)
        if st is None or st[0] != K:
            self.top += 1
            st = self.sel[parent] = (K, self.top, set())
        for b in blocked:
            if b not in st[2]:
                self.s.add_clause([-st[1]] + [-self.idx[c] for c in K if c not in b])
                st[2].add(b)
        return st[1]

    def extend(self, base, lits, model, forced):
        """Extend the false set of ``model`` to an inclusion-maximal one (one solve per child)."""
        false = [x for x in lits if model[x - 1] < 0]
        rest = [x for x in lits if model[x - 1] > 0 and x not in forced]
        n = 0
        while rest:
            x = rest.pop()
            n += 1
            if self.s.solve(assumptions=base + [-y for y in false] + [-x]):
                m = self.s.get_model()
                false.append(x)
                false += [y for y in rest if m[y - 1] < 0]
                rest = [y for y in rest if m[y - 1] > 0]
        return false, n


class RepSatBias(RotGraphBias):
    """``RotGraphBias`` whose representatives come from ``RepSat`` (``--rep sat``).

    * **One incremental SAT solver.**  It holds the clauses of ``L``; a new
      constraint of ``L`` adds its clauses.  The blocked sets of a parent are
      clauses behind a selector literal of the parent.  A solve assumes ``P`` and
      the selector.
    * **A maximal false set.**  The extension of a model adds each child that can
      also be false: an inclusion-maximal false set, not one of maximum size.
    * **A representative stays** when ``L`` changes, if ``L ∧ P`` still has a model
      that sets its set false (one SAT call).

    The solves have no time limit, so no parent is *void*.  A constraint of ``L``
    without a clause form turns the SAT path off, and the CPMpy solve of
    ``RotGraphBias`` runs.  So does a parent with a set that is excluded by name.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._init_repsat()

    def _init_repsat(self):
        self._sat = None
        self.n_sat = 0  # SAT calls
        self.n_kept = 0  # representatives kept after a change of L
        self.n_fallback = 0  # solves by the CPMpy code of RotGraphBias

    def copy(self):
        new = super().copy()
        new.__class__ = RepSatBias
        new._init_repsat()  # the solver is built again from L on the first refresh
        return new

    def _repsat(self, cl):
        if self._sat is None:
            self._sat = RepSat(self.G.nodes())
        return self._sat if self._sat.sync(cl) else None

    def _still_free(self, parent, rep, sat):
        """``L ∧ P`` has a model that sets the set of ``rep`` false, and the set is in ``K'(P)``."""
        if not set(rep[2]) <= set(self._kids(parent)):
            return False
        self.n_sat += 1
        return sat.s.solve(assumptions=[sat.lit(parent)] + [sat.lit(c, False) for c in rep[2]])

    def _solve_rep(self, parent, K, cl, time_limit):
        """``("ok", cid)`` or ``("done", None)``, as ``RotGraphBias._solve_rep``."""
        sat = self._repsat(cl)
        if sat is None or self._excl[parent]:
            self.n_fallback += 1
            return super()._solve_rep(parent, K, cl, time_limit)
        blocked = self.blocked_or[parent]
        kset = set(K)
        if any(kset <= b for b in blocked):
            return "done", None
        s = sat.s
        base = [sat.lit(parent), sat.selector(parent, tuple(K), blocked)]
        self.n_sat += 1
        if not s.solve(assumptions=base):
            return "done", None  # no model of L ∧ P avoids the blocked sets
        lits = sorted(sat.lit(c) for c in K)
        _, forced = s.propagate(assumptions=base)
        forced = set(forced)
        F, n = sat.extend(base, lits, s.get_model(), forced)
        self.n_sat += n
        if len(F) < 2:
            # |F| = 1 is maximal, and another maximal set can be larger: a pass from
            # each other child finds it if it exists.
            tried = set(F)
            for x in lits:
                if len(F) >= 2:
                    break
                if x in tried or x in forced:
                    continue
                self.n_sat += 1
                if not s.solve(assumptions=base + [-x]):
                    continue
                F, n = sat.extend(base, lits, s.get_model(), forced)
                self.n_sat += n
                tried.update(F)
            if len(F) < 2:
                return "done", None
        cid = ("or", parent, tuple(sorted(sat.name[x] for x in F)))
        if self._group_alive(cid):
            return "ok", cid
        self.n_fallback += 1
        return super()._solve_rep(parent, K, cl, time_limit)  # dead by name

    def refresh_or_groups(self, cl, time_limit=None, only=None):
        """``RotGraphBias.refresh_or_groups``; a representative that is still free stays."""
        sat = self._repsat(cl)
        if sat is None:
            return super().refresh_or_groups(cl, time_limit, only)
        changed = len(cl) != self._cl_len
        self._cl_len = len(cl)
        self.or_groups = []
        void = set()
        for parent in sorted(self.G.nodes()):
            if parent in self._done:
                continue
            rep = self._rep.get(parent)
            if rep is not None and self._group_alive(rep) and (
                    not changed or self._still_free(parent, rep, sat)):
                self.n_kept += changed
                self.or_groups.append(rep)
                continue
            if only is not None and parent not in only:
                continue
            K = self._kids(parent)
            if len(K) < 2:
                continue
            status, cid = self._solve_rep(parent, K, cl, time_limit)
            if status == "done":
                self._done.add(parent)
                self._rep.pop(parent, None)
            elif status == "void":  # only from the CPMpy solve
                void.add(parent)
                self._rep.pop(parent, None)
            else:
                if cid != rep:
                    self.n_reps += 1
                self._rep[parent] = cid
                self.or_groups.append(cid)
        self.void = void

    def open_after_stop_reference(self, cl, time_limit):
        """``open_after_stop`` with the CPMpy solve of ``RotGraphBias`` (for ``--check``)."""
        out = []
        for parent in sorted(self.G.nodes()):
            if parent in self._done:
                continue
            K = self._kids(parent)
            if len(K) < 2:
                continue
            status, cid = RotGraphBias._solve_rep(self, parent, K, cl, time_limit)
            if status != "done":
                out.append((parent, status, list(cid[2]) if cid else None))
        return out


# ---------------------------------------------------------------------------
# 5. Environment (from ca_uvl_simple.py, ca_uvl_simple_rotate.py) and query log
# ---------------------------------------------------------------------------


class RotEnv(ActiveCAEnv):
    """The active CA environment of pycona on the graph bias.

    * The stock membership query, with a count of *yes* and *no*.
    * After each *yes*, the bias blocks the false children of each true parent
      (``RotGraphBias.block_positive``).
    * ``add_to_cl`` also marks the constraints as learned in the graph.
    * The query log: each query gets its phase (the innermost ``phase`` block;
      ``G`` outside of one), ``|Y|``, the answer and the wait before it.
    """

    def __init__(self, qgen, find_scope, findc):
        super().__init__(qgen=qgen, find_scope=find_scope, findc=findc)
        self.n_positive = 0
        self.n_negative = 0
        self._phase = []
        self.qlog = {"phase": [], "answer": [], "size": [], "wait_ms": []}
        self.t_last = time.monotonic()

    def init_state(self, instance, oracle, verbose, metrics=None):
        super().init_state(instance, oracle, verbose, metrics)
        self.t_last = time.monotonic()  # the first wait starts with the run

    @contextmanager
    def phase(self, name):
        """The queries of this block belong to phase ``name`` (``S``, ``C``); nests."""
        self._phase.append(name)
        try:
            yield
        finally:
            self._phase.pop()

    def ask_membership_query(self, Y=None):
        Y = list(self.instance.X if Y is None else Y)
        start = time.monotonic()
        if self.verbose >= 3:
            shown = " ".join(f"{v.name}={int(bool(v.value()))}" for v in Y)
            print(f"  Q{self.metrics.membership_queries_count}: {shown}", end=" -> ")

        old, self.verbose = self.verbose, 0  # keep the printing of pycona quiet
        answer = super().ask_membership_query(Y)
        self.verbose = old

        if answer:
            self.n_positive += 1
        else:
            self.n_negative += 1
        if self.verbose >= 3:
            print("YES" if answer else "NO")
        log = self.qlog
        log["phase"].append(self._phase[-1] if self._phase else "G")
        log["answer"].append("y" if answer else "n")
        log["size"].append(len(Y))
        log["wait_ms"].append(round((start - self.t_last) * 1000, 1))
        self.t_last = time.monotonic()
        if answer:
            self.instance.bias.block_positive(Y)
        return answer

    def remove_from_bias(self, C):
        if isinstance(C, Expression):
            C = [C]
        self.instance.bias.remove_from_bias(C)

    def add_to_cl(self, C):
        if isinstance(C, Expression):
            C = [C]
        if self.verbose >= 2:
            print(f"  learned: {[str(c) for c in C]}")
        self.instance.cl.extend(C)
        self.instance.bias.mark_as_learned(C)
        self.metrics.cl += len(C)


def _quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def query_stats(qlog, n_features, final_wait_ms):
    """``qstats`` of one run: per phase and over all queries."""
    sizes, waits, phases, answers = qlog["size"], qlog["wait_ms"], qlog["phase"], qlog["answer"]
    stats = {"queries": len(sizes)}
    for p, name in (("G", "qgen"), ("S", "findscope"), ("C", "findc")):
        idx = [i for i, x in enumerate(phases) if x == p]
        stats[name] = {
            "queries": len(idx),
            "yes": sum(answers[i] == "y" for i in idx),
            "no": sum(answers[i] == "n" for i in idx),
            "mean_size": round(statistics.mean(sizes[i] for i in idx), 3) if idx else None,
        }
    if sizes:
        stats["mean_size"] = round(statistics.mean(sizes), 3)
        stats["median_size"] = statistics.median(sizes)
        stats["mean_rel_size"] = round(statistics.mean(s / n_features for s in sizes), 4)
        stats["complete_queries"] = sum(s == n_features for s in sizes)
        stats["wait_ms"] = {"mean": round(statistics.mean(waits), 1),
                            "median": statistics.median(waits),
                            "p95": _quantile(waits, 0.95),
                            "max": max(waits)}
    stats["final_wait_ms"] = final_wait_ms
    return stats


def log_fields(env, n_features, t_end):
    """``qlog`` (strings and lists) and ``qstats`` of ``env``."""
    q = env.qlog
    qlog = {"phase": "".join(q["phase"]), "answer": "".join(q["answer"]),
            "size": q["size"], "wait_ms": q["wait_ms"]}
    final = round((t_end - env.t_last) * 1000, 1)
    return qlog, query_stats(q, n_features, final)


# ---------------------------------------------------------------------------
# 6. Query generation (from ca_uvl_simple.py, ca_uvl_simple_rotate.py, pqgen_patterns.py)
# ---------------------------------------------------------------------------


class GroupAwareQGen(PQGen):
    """Stock PQGen, with the group candidates refreshed against ``L`` first."""

    def generate(self, X=None):
        self.env.instance.bias.refresh_or_groups(self.env.instance.cl)
        return self._pqgen_generate(X)

    def _pqgen_generate(self, X=None):
        """``PQGen.generate`` of pycona 0.4.1 with two changes, marked ``FIX`` and ``TIMEOUT``.

        ``FIX``: the large-bias branch (``len(B) > blimit``) solved a model with
        only ``L``, so each variable outside the scope of ``L`` stayed unassigned,
        and ``ask_membership_query`` crashed on ``int(None)``.  Each variable of
        the query is now in the solver model.

        ``TIMEOUT``: the SIGALRM timeout often fires inside the objective, and
        ``except Exception`` turned the ``TimeoutError`` into
        ``NotImplementedError``.  It is raised again now.
        """
        if X is None:
            X = self.env.instance.X
        B = get_con_subset(self.env.instance.bias, X)
        t0 = time.time()
        lY = list(frozenset(get_variables(B)))
        Cl = get_con_subset(self.env.instance.cl, lY)
        if len(B) == 0:
            return set()
        if len(Cl) == 0:
            Cl = [cp.sum(lY) >= 1]

        s = cp.SolverLookup.get("ortools", cp.Model(Cl + [cp.sum(lY) >= 0]))  # FIX

        if not self.partial and len(B) > self.blimit:
            flag = s.solve(num_workers=8)  # no time limit, to ensure convergence
            if flag and not all([c.value() for c in B]):
                return lY
            self.partial = True

        # at least one violated candidate, so every answer is informative
        s += ~cp.all(B)
        flag = s.solve(num_workers=8)
        t1 = time.time() - t0
        if not flag or t1 > self.time_limit:
            return lY if flag else set()

        # the optimising solve overwrites the values; keep these in case it fails
        values = [x.value() for x in lY]
        s.solution_hint(lY, values)
        try:
            objective = self.obj(B=B, ca_env=self.env)
        except TimeoutError:  # TIMEOUT
            raise
        except Exception:
            raise NotImplementedError(f"Objective not implemented in PQGen: {self.obj}")
        s.maximize(objective)
        if not s.solve(time_limit=(self.time_limit - t1), num_workers=8):
            restore_scope_values(lY, values)
        return lY


class PatternQGen:
    """Mixin: ``_pqgen_generate`` of ``GroupAwareQGen`` with the pattern model (``--qgen pattern``).

    A candidate ``c`` on at most 2 Boolean variables has a truth table.  For each
    scope ``S`` and each assignment ``α`` of ``S`` that violates a member of ``B``,
    the model gets one Boolean ``q_{S,α}`` and ``q_{S,α} → e[S] = α``.  Its weight
    is the number of members of ``B`` on ``S`` that ``α`` violates.  Each other
    candidate gets ``q_c → ¬c`` with the weight 1.  Then ``~all(B)`` becomes
    ``any(q)``, and ``obj_max_viol`` becomes ``Σ w·q``.  The models have the same
    solutions on ``Y``, so PQGen returns a query if and only if stock PQGen does.
    ``check = True`` runs the stock test next to each call.
    """

    check = False

    def _pat_init(self):
        self._key = {}  # id(c) -> (c, key); holding c keeps the id valid
        self._scope = {}  # key -> frozenset of variables
        self._tab = {}  # key -> (S, assignments of S that violate c), or None
        self._q = {}  # (names of S, α), or the key of c -> its Boolean
        self.n_calls = 0
        self.n_patterns = 0  # pattern Booleans over all calls
        self.n_other = 0  # other candidates over all calls

    def _k(self, c):
        hit = self._key.get(id(c))
        if hit is None:
            # str: a group candidate is a new expression at each read of the bias
            hit = self._key[id(c)] = (c, str(c))
            self._scope.setdefault(hit[1], frozenset(get_variables(c)))
        return hit[1]

    def _scope_of(self, c):
        return self._scope[self._k(c)]

    def _table(self, c):
        """``(S, assignments of S that violate c)``; ``None`` for a larger ``c``."""
        k = self._k(c)
        hit = self._tab.get(k, False)
        if hit is False:
            vs = sorted(self._scope[k], key=lambda v: v.name)
            hit = None
            if len(vs) <= 2 and all(isinstance(v, _BoolVarImpl)
                                    and not isinstance(v, NegBoolView) for v in vs):
                old = [v._value for v in vs]
                viol = []
                for bits in itertools.product((False, True), repeat=len(vs)):
                    for v, x in zip(vs, bits):
                        v._value = x
                    if not c.value():
                        viol.append(bits)
                for v, x in zip(vs, old):
                    v._value = x
                hit = (tuple(vs), tuple(viol))
            self._tab[k] = hit
        return hit

    def _qvar(self, key):
        q = self._q.get(key)
        if q is None:
            q = self._q[key] = cp.boolvar(name=f"_viol{len(self._q)}")
        return q

    def _violation(self, B):
        """``(weights, Booleans, definitions)`` of the members of ``B``."""
        w, defs = Counter(), {}
        for c in B:
            t = self._table(c)
            if t is None:
                q = self._qvar(self._k(c))
                if q not in defs:
                    defs[q] = ~c
                    self.n_other += 1
                w[q] += 1
                continue
            vs, viol = t
            for bits in viol:
                q = self._qvar((tuple(v.name for v in vs), bits))
                if q not in defs:
                    defs[q] = cp.all([v if x else ~v for v, x in zip(vs, bits)])
                    self.n_patterns += 1
                w[q] += 1
        qs = list(w)
        return [w[q] for q in qs], qs, [q.implies(defs[q]) for q in qs]

    def _post_violation(self, s, B):
        """Post "``e[Y]`` violates a member of ``B``"; return the objective terms."""
        ws, qs, defs = self._violation(B)
        s += defs
        s += cp.any(qs)
        return ws, qs

    def _post_objective(self, s, obj):
        s.maximize(Operator("wsum", list(obj)))

    def _pqgen_generate(self, X=None):
        """``GroupAwareQGen._pqgen_generate``; the two changes are marked ``PATTERN``."""
        if not hasattr(self, "_key"):
            self._pat_init()
        self.n_calls += 1
        if X is None:
            X = self.env.instance.X
        X = frozenset(X)
        B = [c for c in self.env.instance.bias if self._scope_of(c) <= X]
        t0 = time.time()
        if len(B) == 0:
            return set()
        Y = frozenset().union(*(self._scope_of(c) for c in B))
        lY = list(Y)
        Cl = [c for c in self.env.instance.cl if self._scope_of(c) <= Y]
        if len(Cl) == 0:
            Cl = [cp.sum(lY) >= 1]

        s = cp.SolverLookup.get("ortools", cp.Model(Cl + [cp.sum(lY) >= 0]))

        if not self.partial and len(B) > self.blimit:
            flag = s.solve(num_workers=8)  # no time limit, to ensure convergence
            if flag and not all([c.value() for c in B]):
                return self._done(B, Cl, lY, True)
            self.partial = True

        # at least one violated candidate, so every answer is informative
        obj = self._post_violation(s, B)  # PATTERN: in place of s += ~cp.all(B)
        flag = s.solve(num_workers=8)
        t1 = time.time() - t0
        if not flag or t1 > self.time_limit:
            return self._done(B, Cl, lY, flag)

        # the optimising solve overwrites the values; keep these in case it fails
        values = [x.value() for x in lY]
        s.solution_hint(lY, values)
        self._post_objective(s, obj)  # PATTERN: in place of s.maximize(obj_max_viol(B))
        if not s.solve(time_limit=(self.time_limit - t1), num_workers=8):
            restore_scope_values(lY, values)
        return self._done(B, Cl, lY, True)

    def _done(self, B, Cl, lY, found):
        if self.check:
            self._check(B, Cl, lY, found)
        return lY if found else set()

    def _check(self, B, Cl, lY, found):
        """The stock test of PQGen on a new model; the values stay as they are."""
        if found:
            assert all(c.value() for c in Cl), "query violates L[Y]"
            assert not all(c.value() for c in B), "query violates no member of B"
        values = [v.value() for v in lY]
        stock = cp.Model(Cl + [cp.sum(lY) >= 0, ~cp.all(B)]).solve()
        for v, x in zip(lY, values):
            v._value = x
        assert bool(stock) == bool(found), f"stop test differs: stock {stock}, pattern {found}"


class ProtoQGen(PatternQGen):
    """``PatternQGen`` that writes the pattern part straight into the CP-SAT proto (``--qgen proto``).

    CPMpy still builds ``L[Y]``, the variables of ``Y`` and the line ``Σ Y ≥ 1``,
    sets the time limit, and copies the solution back.  The patterns, ``bool_or``
    of all ``q`` (in place of ``~all(B)``) and the objective ``Σ w·q`` go into the
    proto of the same solver (``s.ort_model.Proto()``).  A candidate without a
    small truth table (an or-group of the view) keeps the CPMpy constraint
    ``q_c → ¬c``.  The model is that of ``PatternQGen``.
    """

    def _post_violation(self, s, B):
        pats, other = Counter(), {}
        for c in B:
            t = self._table(c)
            if t is None:
                k = self._k(c)
                other.setdefault(k, [c, 0])[1] += 1
                continue
            vs, viol = t
            for bits in viol:
                pats[vs, bits] += 1
        # First the CPMpy side: it can create solver variables.  ortools keeps a
        # Python list of the variables in step with the proto, so the raw proto
        # variables below must come after the last variable that CPMpy creates.
        terms = []
        for k, (c, w) in other.items():
            qc = self._qvar(k)
            s += qc.implies(~c)
            terms.append((s.solver_var(qc).Index(), w))
        index = {v.name: s.solver_var(v).Index() for vs, _ in pats for v in vs}
        p = s.ort_model.Proto()
        for (vs, bits), w in pats.items():
            q = len(p.variables)
            p.variables.add().domain.extend((0, 1))
            ct = p.constraints.add()
            ct.enforcement_literal.append(q)
            ct.bool_and.literals.extend([index[v.name] if x else -index[v.name] - 1
                                         for v, x in zip(vs, bits)])
            terms.append((q, w))
        p.constraints.add().bool_or.literals.extend([q for q, _ in terms])
        self.n_patterns += len(pats)
        self.n_other += len(other)
        return terms

    def _post_objective(self, s, terms):
        p = s.ort_model.Proto()
        p.objective.vars.extend([q for q, _ in terms])
        p.objective.coeffs.extend([-w for _, w in terms])


class RotQGen(GroupAwareQGen):
    """``GroupAwareQGen`` with the stop test of rotate.

    * If PQGen finds no query but some parent is void (its representative solve
      timed out), the void parents are solved again with ``REP_TIME_FINAL``.  A
      parent that is still void goes into ``void_certificate``.
    * Stop test without ``Σ Y ≥ 1`` (``_stop_without_sum1``): when PQGen finds no
      query and ``L[Y] = ∅``, the stop test runs once more without that line
      (deviation X3 of ``eval/learner_proofs.md`` §4.4).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.void_certificate = set()
        self.n_sum1_stop = 0  # stop checks that found a query (premise (Q) would fail)

    def generate(self, X=None):
        bias, cl = self.env.instance.bias, self.env.instance.cl
        bias.refresh_or_groups(cl)
        Y = self._pqgen_generate(X)
        if not Y and bias.void:
            # PQGen found no query, but some parent has no representative
            # because its solve timed out: solve those again, longer.
            void = set(bias.void)
            bias.refresh_or_groups(cl, time_limit=REP_TIME_FINAL, only=void)
            self.void_certificate = set(bias.void)
            Y = self._pqgen_generate(X)
        if not Y:
            Y = self._stop_without_sum1(X)
        return Y

    def _stop_without_sum1(self, X=None):
        """The stop test once more, without the line ``Σ Y ≥ 1`` (deviation X3).

        PQGen adds ``Σ Y ≥ 1`` when ``L[Y] = ∅`` (``Y = vars(B)``), so the stop test
        never sees the all-zero assignment of ``Y``.  Here, at the stop only, a
        constraint on ``Y`` that each assignment satisfies keeps ``L[Y]``
        nonempty, and the line does not fire.  Premise (Q) of
        ``eval/learner_proofs.md`` holds by construction.
        """
        inst = self.env.instance
        B = get_con_subset(inst.bias, inst.X if X is None else X)
        lY = list(frozenset(get_variables(B)))
        if not B or get_con_subset(inst.cl, lY):
            return set()  # the line did not fire
        cl = inst.cl
        inst.cl = list(cl) + [cp.sum(lY) >= 0]
        try:
            Y = self._pqgen_generate(X)
        finally:
            inst.cl = cl
        if Y:
            self.n_sum1_stop += 1
        return Y


class LazyQGen(RotQGen):
    """``RotQGen`` with lazy representatives.

    PQGen runs first on the binary layer, with no representative in the view.
    Only if it finds no query there does ``RotQGen.generate`` refresh the
    representatives and run PQGen on the full view and the stop test.  Thus
    QuAcq stops at the same test as rotate.  Each *yes* still blocks its false
    sets (``RotEnv``), FamScope2 reads the whole family, and FindC2 still gets
    the groups of its scope.  The number of queries does not change (Table 3 of
    ``eval/rotate_speed.md``: 0.843 against 0.839).  Fewer refresh solves save
    time.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_binary = 0  # queries from the binary layer alone

    def generate(self, X=None):
        self.env.instance.bias.or_groups = []
        Y = self._pqgen_generate(X)
        if Y:
            self.n_binary += 1
            return Y
        return super().generate(X)


class PatternLazyQGen(PatternQGen, LazyQGen):
    """``LazyQGen`` with PQGen on violation patterns."""


class ProtoLazyQGen(ProtoQGen, LazyQGen):
    """``LazyQGen`` with the pattern part of PQGen in the CP-SAT proto."""


# ---------------------------------------------------------------------------
# 7. FindScope2 on the or-family, and FindC2
# ---------------------------------------------------------------------------


class FamilyKappa:
    """``κ_B(e[Y])`` with the or-family, for FindScope2.

    FindScope2 reads ``κ_B(e[Y])`` once, and filters it on each scope ``R``.  The
    view of the bias shows one representative per parent, but ``or(P, S)`` is
    alive for many sets ``S``.  A ``κ`` from the view can thus miss an alive
    member, and a skip can then be wrong (``graphbias/PROOFS.md`` §8.4).

    This ``κ`` holds two parts:

      * ``binaries``: the OPEN binary edges that ``e[Y]`` violates;
      * ``fam``: for each parent ``P`` in ``Y`` with ``e[P] = 1``, the set ``F`` of
        children in ``K(P)`` that ``e[Y]`` sets false.  Each parent counts, also
        a parent whose family is exact: ``L ⊨ or(P, S)`` does not stop a partial
        ``e[Y]`` from violating ``or(P, S)``.

    On a scope ``R`` (``within``), a binary is a candidate if it is still OPEN and
    its scope is in ``R``.  ``G = F ∩ R`` is a candidate if ``P ∈ R``, ``|G| ≥ 2``
    and no blocked set of ``P`` holds ``G``.  ``within`` reads the current bias, so
    a *yes* inside the recursion removes candidates without a list difference.
    The size is the number of binaries plus ``Σ |G|``.  Thus a star with a child
    outside ``R ∪ Y1`` makes ``R ∪ Y1`` smaller than ``R ∪ Y``.
    """

    def __init__(self, bias, binaries, fam):
        self.bias = bias
        self.binaries = binaries  # [(u, v, key)] of the violated OPEN edges
        self.fam = fam  # parent -> frozenset of its false children

    @classmethod
    def of(cls, bias, Y):
        """``κ`` of the current assignment of ``Y``."""
        names = {v.name for v in Y}
        binaries = [(u, v, key) for u, v, key, e in
                    bias.G.subgraph(names).edges(keys=True, data=True)
                    if e["status"] == OPEN and check_value(e["expr"]) is False]
        value = {v.name: bool(v.value()) for v in Y}
        fam = {p: frozenset(c for c in bias._children_of(p) if c in names and not value[c])
               for p in names if value[p]}
        return cls(bias, binaries, fam).within(Y)

    def within(self, R):
        """The candidates with a scope inside ``R``, on the current bias."""
        names = {v.name for v in R}
        G = self.bias.G
        binaries = [(u, v, key) for u, v, key in self.binaries
                    if u in names and v in names and G.has_edge(u, v, key=key)
                    and G.edges[u, v, key]["status"] == OPEN]
        fam = {}
        for p, F in self.fam.items():
            if p in names:
                S = F & names
                if len(S) >= 2 and not any(S <= b for b in self.bias.blocked_or[p]):
                    fam[p] = S
        return FamilyKappa(self.bias, binaries, fam)

    def __len__(self):
        return len(self.binaries) + sum(len(S) for S in self.fam.values())

    def members(self):
        """The binaries.  ``RotEnv`` blocks the family on each *yes*."""
        return [self.bias.G.edges[u, v, key]["expr"] for u, v, key in self.binaries]


class FamScope2(FindScope2):
    """``FindScope2`` of pycona 0.4.1 on ``FamilyKappa``.

    ``_find_scope`` is a copy of the pycona code, line by line.  Each change is
    marked ``FAMILY``.  FindScope2 skips a query in two cases.  Under (R), both
    give the oracle answer (Lemma F7 of ``eval/rotate_speed.md``):

      * no candidate inside ``R``: ``ASK(e[R]) = yes``;
      * each candidate of ``R ∪ Y`` lies inside ``R ∪ Y1``: ``ASK(e[R ∪ Y1]) = no``.

    An empty ``κ`` or an empty scope goes to stock FindScope (``n_fallback``).
    Under (R), this does not occur.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_skip_yes = 0  # queries with no candidate inside R
        self.n_skip_no = 0  # branches with each candidate inside R ∪ Y1, or R ∪ S1
        self.n_fallback = 0

    def _check(self, R, expected):
        if CHECK and R:
            got = bool(self.ca.oracle.answer_membership_query(list(R)))
            assert got == expected, f"FindScope2 skip: {sorted(v.name for v in R)} {expected}"

    def run(self, Y, kappa=None):
        assert self.ca is not None
        with self.ca.phase("S"):  # query log
            Y = list(Y)
            # FAMILY: FamilyKappa in place of get_kappa(bias, Y)
            self._kappaB = FamilyKappa.of(self.ca.instance.bias, Y)
            scope = self._find_scope(set(), Y) if len(self._kappaB) else set()
            if not scope:
                self.n_fallback += 1
                stock = FindScope()
                stock.ca = self.ca
                return stock.run(Y)
            if CHECK:
                self._check(scope, False)
                for y in scope:
                    self._check(scope - {y}, True)
            return scope

    def _find_scope(self, R, Y):
        """``FindScope2._find_scope`` of pycona 0.4.1; each change is marked ``FAMILY``."""
        RY = R.union(Y)
        kappaBRY = self._kappaB.within(RY)  # FAMILY

        kappaBR = kappaBRY.within(R)  # FAMILY
        if len(kappaBR) > 0:

            self.ca.metrics.increase_findscope_queries()
            if self.ca.ask_membership_query(R):
                self.ca.remove_from_bias(kappaBR.members())  # FAMILY
                kappaBRY = self._kappaB.within(RY)  # FAMILY: within reads the current bias

            else:
                return set()
        elif R:  # FAMILY: count and test the skip
            self.n_skip_yes += 1
            self._check(R, True)

        if len(Y) == 1:
            return set(Y)

        # Create Y1, Y2 -------------------------
        proba = self.ca.bias_proba if hasattr(self.ca, 'bias_proba') else []
        Y1, Y2 = self.split_func(Y=Y, R=R, kappaB=kappaBRY, P_c=proba)

        S1 = set()
        S2 = set()

        # R U Y1
        RY1 = R.union(Y1)
        kappaBRY1 = kappaBRY.within(RY1)  # FAMILY

        if len(kappaBRY1) < len(kappaBRY):
            S1 = self._find_scope(RY1, Y2)
            kappaBRY = self._kappaB.within(RY)  # update in case constraints were removed
        else:  # FAMILY: count and test the skip
            self.n_skip_no += 1
            self._check(RY1, False)

        # R U S1
        RS1 = R.union(S1)

        kappaBRS1 = kappaBRY.within(RS1)  # FAMILY

        if len(kappaBRS1) < len(kappaBRY):
            S2 = self._find_scope(RS1, Y1)
        else:  # FAMILY: count and test the skip
            self.n_skip_no += 1
            self._check(RS1, False)

        return S1.union(S2)


class GraphFindC2(FindC2):
    """Stock FindC2 (AIJ 2023), fed the group candidates of the scope.

    FindC2 keeps conjunctions of candidates, and on a *no* it runs FindScope
    again: if a smaller scope explains the answer, it learns that scope first.
    The group candidates come through ``offering``, because ``get_con_subset``
    cannot see group candidates that are derived on demand.  FindC2 keeps only
    the candidates on the whole scope, so on a group scope these are the group
    candidates alone.

    ``_run`` is a copy of ``pycona.find_constraint.findc2``, changed in one
    place (``FIX``): the positive branch prunes the bias, as Algorithm 3 line 11
    says (``FINDC2_BUG.md``).
    """

    def run(self, scope):
        assert self.ca is not None
        bias = self.ca.instance.bias
        with bias.offering(bias.group_candidates(list(scope))):
            return self._run(scope)

    def _run(self, scope):
        """``FindC2.run`` of pycona 0.4.1, with Algorithm 3 line 11 restored (``FIX``).

        Upstream rebinds ``delta`` to the candidates that the example satisfies
        and only then filters that list for the ones that it violates, so no
        *yes* inside FindC2 prunes the bias.  Line 11 of the paper is
        ``Δ ← Δ \\ κ_Δ(e'_Y); B ← B \\ κ_B(e'_Y)``.
        """
        scope_values = [x.value() for x in scope]

        # Initialize delta with constraints from bias that match the scope
        delta = get_con_subset(self.ca.instance.bias, scope)
        delta = [c for c in delta if len(get_scope(c)) == len(scope)]

        # Join the constraints in delta with the violated constraints in kappaD
        kappaD = [c for c in delta if check_value(c) is False]
        delta = join_con_net(delta, kappaD)

        # Get subset of learned constraints in the current scope
        sub_cl = get_con_subset(self.ca.instance.cl, scope)

        while True:
            # Generate a query to distinguish between candidate constraints
            if self.generate_findc_query(sub_cl, delta) is False:
                # If no example could be generated
                # Check if delta is the empty set, and if yes then collapse
                if len(delta) == 0:
                    raise Exception("Collapse, the constraint we seek is not in B")

                restore_scope_values(scope, scope_values)

                # Unravel nested AND constraints
                delta_unraveled = unravel_conjunctions(delta)

                # Return the smallest equivalent conjunction
                # (if more than one, they are equivalent w.r.t. C_l)
                delta_unraveled = sorted(delta_unraveled, key=lambda x: len(x))
                return delta_unraveled[0]

            self.ca.metrics.increase_findc_queries()

            if self.ca.ask_membership_query(scope):
                # FIX: delta <- delta \ K_delta(e'); B <- B \ K_B(e')
                kappa_b = get_kappa(self.ca.instance.bias, scope)
                if kappa_b:
                    self.ca.remove_from_bias(kappa_b)
                delta = [c for c in delta if check_value(c) is not False]

            else:  # user says UNSAT
                # delta <- joint(delta,K_{delta}(e))

                kappaD = [c for c in delta if check_value(c) is False]
                scope2 = self.ca.run_find_scope(list(scope))
                if len(scope2) < len(scope):
                    # Recursively learn constraint in sub-scope
                    c = self.run(scope2)
                    self.ca.add_to_cl(c)
                    sub_cl.append(c)
                else:
                    delta = join_con_net(delta, kappaD)


class RotFindC2(GraphFindC2):
    """GraphFindC2 whose split queries satisfy the current ``L[S]`` (premise (F)).

    ``GraphFindC2._run`` passes ``sub_cl``, computed once per call; this reads
    ``L[S]`` again (the fix of deviation X1 in ``eval/learner_proofs.md`` §4.4).
    Each member of ``delta`` has the scope ``S`` exactly, so
    ``get_scope(delta[0])`` is ``S``.
    """

    def generate_findc_query(self, L, delta):
        if delta:
            L = get_con_subset(self.ca.instance.cl, get_scope(delta[0]))
        return super().generate_findc_query(L, delta)


class EmptyDeltaGuard:
    """Make an empty FindC2 ``delta`` mean "no query", not ``IndexError``.

    ``FindC2.generate_findc_query`` reads ``get_scope(delta[0])`` before it checks
    that ``delta`` is not empty.  ``FindC2.run`` already handles a ``False``
    return with a collapse, which is the intended path.
    """

    def generate_findc_query(self, L, delta):
        if not delta:
            return False
        return super().generate_findc_query(L, delta)


class FamFindC2(EmptyDeltaGuard, RotFindC2):
    """``RotFindC2`` with two collapses.

    * An empty ``delta`` means "no query" (``EmptyDeltaGuard``), so FindC2 raises
      its collapse in place of an ``IndexError``.
    * Under (R), a minimal rejection on 3 or more features violates an or-member,
      so exactly one feature of it is true.  Another shape shows that (R) fails:
      a collapse replaces a constraint that can be false.  Under (R), this does
      not occur (0 of 3,390 rotfs2 runs).
    """

    def run(self, scope):
        with self.ca.phase("C"):  # query log
            if len(scope) >= 3 and sum(bool(v.value()) for v in scope) != 1:
                raise Exception(f"Collapse, premise (R) fails on {sorted(v.name for v in scope)}")
            return super().run(scope)


def build_env():
    """The CA environment: stock QuAcq runs on these four components."""
    qgen = {"stock": LazyQGen, "pattern": PatternLazyQGen, "proto": ProtoLazyQGen}[QGEN]
    # Without lazy representatives (the order of rotate):
    # qgen = RotQGen
    return RotEnv(qgen=qgen(objective_function=obj_max_viol, time_limit=QGEN_TIME),
                  find_scope=FamScope2(), findc=FamFindC2(time_limit=1))


def build_bias(variables, verbose=0):
    """The graph bias of ``--rep`` on the binary bias of ``variables``."""
    bias_cls = RepSatBias if REP == "sat" else RotGraphBias
    return bias_cls(build_pairwise_bias(variables), verbose=verbose)


# ---------------------------------------------------------------------------
# 8. One run
# ---------------------------------------------------------------------------

_CURRENT = {}  # the env of the run in progress, for the log after a timeout


def learn(uvl_path, verify, verbose, target_kind):
    print(f"Model: {uvl_path}")
    feature_names = extract_feature_names(uvl_path)
    variables = [cp.boolvar(name=f) for f in feature_names]
    target = oracle_target(target_kind, uvl_path, variables, feature_names)
    print(f"  features:    {len(feature_names)}")
    print(f"  target:      {len(target)} constraints ({target_kind})")

    bias = build_bias(variables, verbose=verbose)
    print(f"  bias:        {len(bias)} binary candidates")
    instance = ProblemInstance(variables=variables, bias=bias)
    env = build_env()
    _CURRENT.update(env=env, features=len(feature_names))
    metrics = Metrics()

    t0 = time.monotonic()
    learned_instance = QuAcq(ca_env=env).learn(
        instance=instance, oracle=ConstraintOracle(target), verbose=verbose, metrics=metrics)
    t_end = time.monotonic()
    elapsed = t_end - t0
    learned = learned_instance.cl
    lbias = learned_instance.bias

    print(f"\n  learned {len(learned)} constraints in {elapsed:.2f}s")
    for c in learned:
        print(f"    {c}")
    print(f"  queries: {metrics.membership_queries_count}"
          f" ({env.n_positive} yes / {env.n_negative} no)")

    scope = env.find_scope
    result = {
        "model": uvl_path,
        "algorithm": "quacq_rotlite",
        "script_sha256": SCRIPT_SHA256,
        "features": len(feature_names),
        "target_kind": target_kind,
        "cnf_clauses": len(target),
        "bias_size": bias.initial_size,
        "queries": metrics.membership_queries_count,
        "queries_positive": env.n_positive,
        "queries_negative": env.n_negative,
        "n_learned": len(learned),
        "learned": [str(c) for c in learned],
        "bias_status": lbias.status_counts(),
        "time": round(elapsed, 3),
        "rotate": {
            "sum1_stop": env.qgen.n_sum1_stop,
            "solves": lbias.n_solves,
            "representatives": lbias.n_reps,
            "excluded": lbias.n_excluded,
            "blocked_from_yes": lbias.n_blocked_yes,
            "exact_parents": len(lbias._done),
            "void_parents": sorted(env.qgen.void_certificate),
            "open_after_stop": lbias.open_after_stop(learned, REP_TIME_FINAL),
        },
        "fs2": {"skip_yes": scope.n_skip_yes, "skip_no": scope.n_skip_no,
                "fallback": scope.n_fallback},
        "lazy": {"binary_queries": env.qgen.n_binary},
    }
    result["qgen"] = QGEN
    result["rep"] = REP
    if REP == "sat":
        result["repsat"] = {"sat_calls": lbias.n_sat, "kept": lbias.n_kept,
                            "cpmpy_fallback": lbias.n_fallback}
        if CHECK:
            ref = lbias.open_after_stop_reference(learned, REP_TIME_FINAL)
            result["repsat"]["open_after_stop_reference"] = ref
            assert [p for p, *_ in ref] == [p for p, *_ in result["rotate"]["open_after_stop"]], \
                f"end check differs: SAT {result['rotate']['open_after_stop']}, CPMpy {ref}"
        print(f"  repsat: {result['repsat']}")
    if QGEN != "stock":
        q = env.qgen
        result["pattern_pqgen"] = {"calls": q.n_calls, "patterns": q.n_patterns,
                                   "other": q.n_other}
        print(f"  pattern_pqgen: {result['pattern_pqgen']}")
    print(f"  rotate: {result['rotate']}")
    print(f"  fs2: {result['fs2']}")
    result["qlog"], result["qstats"] = log_fields(env, len(feature_names), t_end)
    qs = result["qstats"]
    print(f"  qstats: mean |Y| {qs.get('mean_size')}, complete {qs.get('complete_queries')}, "
          f"G/S/C {qs['qgen']['queries']}/{qs['findscope']['queries']}/{qs['findc']['queries']}, "
          f"max wait {qs.get('wait_ms', {}).get('max')} ms")
    assert qs["queries"] == result["queries"], "the query log misses a query"

    if verify:
        v = verify_learned(learned, target, variables)
        result["verification"] = v
        print(f"  equivalent to target: {v['equivalent']}")
        if v["has_false_positives"]:
            print(f"    missing constraint, example allowed: {v['fp_example']}")
        if v["has_false_negatives"]:
            print(f"    over-constrained, example rejected: {v['fn_example']}")
    return result


def run_experiment(uvl_path, verify, verbose, timeout, target_kind):
    """``learn`` with a timeout; an error goes into ``result["error"]``, with the log so far."""
    result = {"model": uvl_path, "algorithm": "quacq_rotlite", "script_sha256": SCRIPT_SHA256,
              "ortools_workers": ORTOOLS_WORKERS,
              "error": None}
    _CURRENT.clear()
    if timeout > 0:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout)
    try:
        result.update(learn(uvl_path, verify, verbose, target_kind))
    except TimeoutError:
        result["error"] = f"timeout ({timeout}s)"
        print(f"  TIMEOUT after {timeout}s")
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        print(f"  ERROR: {result['error']}")
        print(traceback.format_exc())
    finally:
        if timeout > 0:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    if result["error"] is not None and "env" in _CURRENT:
        env, n = _CURRENT["env"], _CURRENT["features"]
        result["features"] = n
        result["queries_until_error"] = len(env.qlog["size"])
        result["qlog"], result["qstats"] = log_fields(env, n, time.monotonic())
    return result


# ---------------------------------------------------------------------------
# 9. Command line
# ---------------------------------------------------------------------------


def main():
    global CHECK, QGEN, QGEN_TIME, REP, REP_TIME, REP_TIME_FINAL, DISJOINT
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", default=["models/sandwich.uvl"],
                        help="UVL model(s) or directories to learn")
    parser.add_argument("--verify", action="store_true", help="SAT equivalence check after learning")
    parser.add_argument("--target", choices=TARGET_KINDS, default="closed",
                        help="Oracle target (section 2; default closed)")
    parser.add_argument("-q", "--quiet", action="store_true", help="Only print the final summary")
    parser.add_argument("--timeout", type=int, default=0, help="Per-model timeout in s (0 = none)")
    parser.add_argument("--out-dir", metavar="DIR", help="Write one {model}.json per model")
    parser.add_argument("--check", action="store_true",
                        help="Test each FindScope2 skip, each PQGen stop test and the end check")
    parser.add_argument("--rep", choices=("rotate", "sat"), default="sat",
                        help="Representatives: 'sat' = one incremental SAT solver, kept "
                        "while still free (default); 'rotate' = a new CPMpy solve")
    parser.add_argument("--qgen", choices=("stock", "pattern", "proto"), default="proto",
                        help="PQGen: 'proto' (default) / 'pattern' = one weighted Boolean per "
                        "violating assignment of each small candidate, in the CP-SAT proto "
                        "or in CPMpy; 'stock' = GroupAwareQGen")
    parser.add_argument("--qgen-time", type=float, default=QGEN_TIME,
                        help="CP-SAT limit of one PQGen call in s (default 1)")
    parser.add_argument("--rep-time", type=float, default=REP_TIME,
                        help="Limit of one CPMpy representative solve in s (--rep rotate)")
    parser.add_argument("--rep-time-final", type=float, default=REP_TIME_FINAL,
                        help="The same for the void parents and the end check")
    parser.add_argument("--no-disjoint", action="store_true",
                        help="K'(P) keeps the children of learned groups (ablation)")
    args = parser.parse_args()
    CHECK = args.check
    QGEN = args.qgen
    REP = args.rep
    QGEN_TIME = args.qgen_time
    REP_TIME = args.rep_time
    REP_TIME_FINAL = args.rep_time_final
    DISJOINT = not args.no_disjoint
    PatternQGen.check = args.check
    limit_ortools_workers()

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in collect_uvl_paths(args.paths):
        if out_dir:
            # Placeholder: a job killed from the outside still leaves a record.
            save_result({"model": str(path), "error": "killed before finishing"},
                        out_dir / f"{path.stem}.json")
        result = run_experiment(str(path), args.verify, 1 if args.quiet else 3,
                                args.timeout, args.target)
        if out_dir:
            save_result(result, out_dir / f"{path.stem}.json")
        if result["error"] is not None:
            failed = True
        elif args.verify and not result["verification"]["equivalent"]:
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
