"""Baselines of Paper A on the same oracle, target and feature order as ``quacqfm.py``.

Each arm runs a stock PyConA algorithm (QuAcq, MQuAcq-2 or GrowAcq) with the
query semantics of QuAcqFM: the target ``closed``, the seeded feature order, and
these fixes in every arm:

  * PQ-Gen and the stop test once more without ``Σ Y ≥ 1`` (``RotQGen._stop_without_sum1``,
    Appendix ``app:impl``);
  * FindC2 that reads the current ``L[S]`` in each split query (``RotFindC2``) and
    raises a collapse on an empty ``Δ`` (``EmptyDeltaGuard``);
  * GrowAcq that keeps the bias object and moves into ``L`` only the candidates
    that ``L`` entails (``BiasPreservingGrowAcq``).

The bias (``--bias``):

  rot           the bias and the components of ``quacqfm.py``; with ``--algo mquacq2``
                this is MQuAcqFM, with ``--algo growacq`` GrowAcqFM (Table ``tab:rq3``);
  graph         "QuAcq on the graph bias only" (Table ``tab:correct``): the binary
                candidates as typed edges and one or-candidate per parent from one
                minimum model of ``L ∧ P``, no blocked sets, no PQ-Gen of QuAcqFM and
                stock FindScope (``PlainGraphBias``);
  materialised  the pairwise layer of ``quacqfm.py`` as a plain list, plus each
                or-group and alternative-group candidate of the sizes of ``--groups``,
                with the PQ-Gen of ``quacqfm.py`` and stock FindScope2 (Table ``tab:rq2``):
                  needed  the group sizes of the gold model
                  upto    each size from 2 to the largest size of the gold model
                  full    each size from 2 to n - 1 (no knowledge of the model)

``needed`` and ``upto`` read the group sizes of the gold model, so they are
baselines with extra knowledge.  ``full`` has ``2 n Σ_k C(n-1, k)`` group
candidates; ``--max-bias`` refuses a larger bias before it is built.
MQuAcq-2 runs without analyse-and-learn.  GrowAcq on a list runs with
``--sweep local`` in the paper (``LocalDropGrowAcq``).

Usage:
    uv run python3 baselines.py models/corpus/REAL-FM-6.uvl --bias rot --algo growacq --verify
    uv run python3 baselines.py models/corpus/REAL-FM-6.uvl --bias materialised --groups full \\
        --algo growacq --sweep local --verify
"""

import argparse
import copy
import signal
import time
import traceback
from collections import defaultdict
from contextlib import contextmanager
from itertools import combinations
from math import comb
from pathlib import Path

import cpmpy as cp
import networkx as nx
import psutil
from cpmpy.expressions.core import Expression
from cpmpy.expressions.variables import NegBoolView, _BoolVarImpl
from flamapy.core.discover import DiscoverMetamodels
from pycona import ActiveCAEnv, ConstraintOracle, GrowAcq, Metrics, MQuAcq2, ProblemInstance, QuAcq
from pycona.find_scope import FindScope, FindScope2
from pycona.query_generation.qgen_obj import obj_max_viol
from pycona.utils import get_con_subset, get_scope

import quacqfm as lite
from quacqfm import (
    ORTOOLS_WORKERS,
    SCRIPT_SHA256 as QUACQFM_SHA256,
    TARGET_KINDS,
    EmptyDeltaGuard,
    GroupAwareQGen,
    ProtoQGen,
    RotFindC2,
    RotQGen,
    TimeoutError,
    _timeout_handler,
    build_pairwise_bias,
    collect_uvl_paths,
    limit_ortools_workers,
    oracle_target,
    order_features,
    save_result,
    verify_learned,
)

_PROC = psutil.Process()


def rss_mb():
    return round(_PROC.memory_info().rss / 2**20, 1)


def extract_features(uvl_path: str) -> tuple[list[str], dict]:
    """Return (feature_names, tree_info) from a UVL file.

    tree_info maps parent_name -> [(group_type, [child_names]), ...].
    """
    dm = DiscoverMetamodels()
    fm = dm.use_transformation_t2m(uvl_path, "fm")

    feature_names = []
    tree_info = {}

    def walk(feature):
        feature_names.append(feature.name)
        for rel in feature.get_relations():
            children = [c.name for c in rel.children]
            if rel.is_mandatory():
                gtype = "mandatory"
            elif rel.is_optional():
                gtype = "optional"
            elif rel.is_or():
                gtype = "or"
            elif rel.is_alternative():
                gtype = "alternative"
            else:
                gtype = f"cardinality[{rel.card_min}..{rel.card_max}]"
            tree_info.setdefault(feature.name, []).append((gtype, children))
            for child in rel.children:
                walk(child)

    walk(fm.root)
    return order_features(feature_names), tree_info


# ---------------------------------------------------------------------------
# The graph bias of the variant "QuAcq on the graph bias only"
# ---------------------------------------------------------------------------


OPEN = "open"
LEARNED = "learned"
IMPLICIT = "implicit"
KEYMAP = {
    "->": "implies",
    "->!": "implies_not",
    "!->!": "not_implies_not",
    "!->": "not_implies",
    "==": "equals",
}


class PlainGraphBias:
    """Binary candidates in a graph + higher-arity candidates on demand.

    Iterating the bias yields the surviving binary candidates plus one
    or-group candidate per parent (see ``refresh_or_groups``).  That is all
    PyCONA's ``get_con_subset`` / ``get_kappa`` helpers need — so stock QuAcq,
    FindScope and PQGen work on it unchanged.  The or-groups have to be in
    that view: QuAcq stops once nothing in B can be violated any more, so a
    clause with no candidate in B would simply never be asked about.

    The narrower group candidates (a sub-bunch of children, and the
    alternative-group ``parent -> exactly-one(children)``) are never
    materialized up front — there are exponentially many.  They are derived
    from the graph when FindC asks about one specific scope.
    """

    def __init__(self, bias, verbose=0, hide_implicit=True):
        self.G = self._build_graph(bias)
        self.verbose = verbose
        # Whether mark_as_implicit actually sets anything aside — see there.
        self.hide_implicit = hide_implicit
        # Candidates temporarily added to the iteration view, so that a
        # stock PyCONA component reading the bias sees the group patterns of
        # the scope it is working on.  See ``offering``.
        self._offered = []
        # Canonical ids of group candidates that are eliminated or learned.
        self.dead_groups = set()
        # parent -> list of child sets seen all-false while the parent was
        # true in a positive example.  Any or-group over a subset of such a
        # set is disproven as well, so this blocks whole families at once.
        self.blocked_or = defaultdict(list)
        # Group candidates FindC set aside; unlike blocked_or this says
        # nothing about their sub-groups.
        self.implicit_groups = set()
        # One or-group candidate per parent, refreshed before each query
        # generation — see refresh_or_groups.
        self.or_groups = []
        self.initial_size = len(self)

    # ---------------- construction ----------------

    @staticmethod
    def _relation(c):
        """Return ``(u_var, v_var, rel_type)`` for a binary candidate.

        None for unary expressions (bare ``BoolVar`` core / ``NegBoolView``
        dead) and n-ary shapes.  Defensive: ``mark_as_learned`` walks every
        candidate through here, and a unary expression would otherwise crash
        on ``len(c.args)`` (a bare ``BoolVar`` has no ``args``).
        """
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
            assert rel is not None, f"PlainGraphBias needs binary candidates, got {c}"
            u, v, rel_type = rel
            G.add_node(u.name, var=u)
            G.add_node(v.name, var=v)
            G.add_edge(u.name, v.name, key=rel_type, expr=c, status=OPEN)
        return G

    # ---------------- pairwise layer ----------------

    def __iter__(self):
        """Open candidates — the view PyCONA's helpers use."""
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
        """Show ``extra`` in the iteration view for the duration of the block.

        Group patterns are derived on demand, so a stock PyCONA component
        that reads the bias through ``get_con_subset`` cannot see the ones
        spanning the scope it happens to be working on.  Handing them to it
        this way keeps the component itself unmodified.  Nests.
        """
        self._offered.append(list(extra))
        try:
            yield
        finally:
            self._offered.pop()

    def __len__(self):
        return sum(1 for _ in self)

    def pairwise_in(self, Y, include_implicit=False):
        """Binary candidates whose scope is a subset of Y.

        ``include_implicit`` widens the result from the active candidates to
        the *unrefuted* ones — see ``candidates_in``.
        """
        alive = {OPEN, IMPLICIT} if include_implicit else {OPEN}
        names = frozenset(v.name for v in Y)
        return [
            e["expr"]
            for _, _, e in self.G.subgraph(names).edges(data=True)
            if e["status"] in alive
        ]

    def status_counts(self):
        counts = defaultdict(int)
        for _, _, e in self.G.edges(data=True):
            counts[e["status"]] += 1
        return dict(counts)

    # ---------------- higher-arity layer ----------------

    def _children_of(self, parent):
        """Features that may sit under ``parent``: those still implying it.

        Deliberately status-blind — a learned or implicit ``child -> parent``
        edge still tells us the group's shape.
        """
        return tuple(
            sorted(
                u
                for u, _, k in self.G.in_edges(parent, keys=True)
                if k == "implies" and u != parent
            )
        )

    def _group_alive(self, cid, include_implicit=False):
        kind, parent, children = cid
        if cid in self.dead_groups:
            return False
        if cid in self.implicit_groups and not include_implicit:
            return False
        if kind == "or":
            kids = set(children)
            return not any(kids.issubset(b) for b in self.blocked_or[parent])
        return True

    def refresh_or_groups(self, cl):
        """Recompute the one or-group candidate offered per parent.

        Taking *all* of a parent's children is useless in a hierarchy: every
        descendant implies its ancestor, so ``Wing -> any(descendants)`` is
        already entailed by the real ``Wing -> High | Shoulder | Low`` — and a
        candidate C_L entails can never be violated, so the query exposing the
        real clause is never generated.  Worse, a feature that is always on
        (the root, or anything mandatory below it) is a child of everything
        and satisfies the group single-handedly.

        So we ask for the *largest child set C_L does not already force*: solve
        ``C_L and parent`` while minimising the number of true children, and
        keep the children left false.  That set is by construction violable
        under C_L, which is what makes the query generator go after it.
        """
        self.or_groups = []
        for parent in self.G.nodes():
            children = self._children_of(parent)
            if len(children) < 2:
                continue
            free = self._unforced_children(parent, children, cl)
            if free is None or len(free) < 2:
                continue
            cid = ("or", parent, free)
            if self._group_alive(cid):
                self.or_groups.append(cid)

    def _unforced_children(self, parent, children, cl):
        """Children that can all be false while ``parent`` is true under C_L.

        ``None`` when the parent cannot be true at all under C_L.  Note this
        solves, so it changes variable values — only call it right before
        query generation, which assigns them again anyway.
        """
        pvar = self.G.nodes[parent]["var"]
        kvars = [self.G.nodes[n]["var"] for n in children]
        m = cp.Model(list(cl) + [pvar])
        m.minimize(cp.sum(kvars))
        if not m.solve():
            return None
        return tuple(sorted(n for n, v in zip(children, kvars) if v.value() is not True))

    def group_candidates(self, scope, include_implicit=False):
        """Group candidates spanning *exactly* the variables in ``scope``.

        A feature can play the parent only if every other feature of the scope
        still has a surviving ``child -> parent`` edge in the graph, i.e. the
        binary layer has not already ruled out the group's shape.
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
                if self._group_alive(cid, include_implicit):
                    out.append(self._materialize(cid))
        return out

    def candidates_in(self, Y, include_implicit=False):
        """Every candidate whose scope is a subset of Y, both layers.

        By default these are the *active* candidates.  With
        ``include_implicit`` the result also holds the ones an earlier FindC
        set aside: only a positive example refutes a candidate, so being set
        aside leaves it a possible constraint (see ``mark_as_implicit``), and
        the two pools are exactly "may still be asked about" versus "may
        still be true".
        """
        return self.pairwise_in(Y, include_implicit) + self.group_candidates(
            Y, include_implicit
        )

    def _materialize(self, cid):
        kind, parent, children = cid
        pvar = self.G.nodes[parent]["var"]
        total = cp.sum([self.G.nodes[n]["var"] for n in children])
        return pvar.implies(total >= 1) if kind == "or" else pvar.implies(total == 1)

    @staticmethod
    def _group_id(c):
        """Recognize a materialized group candidate; ``None`` if it isn't one."""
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
        if not all(
            isinstance(v, _BoolVarImpl) and not isinstance(v, NegBoolView)
            for v in children
        ):
            return None
        kind = "or" if body.name == ">=" else "alt"
        return kind, parent.name, tuple(sorted(v.name for v in children))

    # ---------------- mutation ----------------

    def remove_from_bias(self, C):
        """Delete candidates a *positive* example has just disproven.

        This is the only justified deletion: the example is a solution and the
        candidate rejects it, so the candidate is not a constraint.
        """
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
        """Eliminate a group candidate, and for or-groups its whole family.

        ``parent -> any(S)`` being disproven means every ``parent -> any(S')``
        with ``S' subset of S`` is disproven too: the counter-example that had
        all of S false had all of S' false as well.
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

    def mark_as_implicit(self, C):
        """Set candidates aside without deleting them.

        FindC hits a negative example on a scope and concludes that the
        candidates *satisfied* by it are not the culprit.  For a normalised
        network that means they are not constraints at all — but this bias is
        not normalised (six relations per pair, plus groups), so a satisfied
        candidate may well be a true constraint that simply is not the one
        being violated here.

        Deleting the edge would also destroy the shape the group candidates
        are read off: one dropped ``child -> parent`` edge and the group over
        that scope can never be proposed again.  So the edge stays in the
        graph, marked, and only leaves the active candidate pool.

        Leaving the active pool is itself a choice, and ``hide_implicit=False``
        turns it off.  A marked candidate is invisible to query generation, so
        nothing ever goes looking for it again — it can no longer be refuted
        by a positive example either, it is simply frozen.  Keeping it visible
        costs queries but leaves every candidate refutable and learnable.
        """
        if not self.hide_implicit:
            return
        if isinstance(C, Expression):
            C = [C]
        if self.verbose >= 3 and C:
            print(f"    ~ bias: implicit {[str(c) for c in C]}")
        for c in C:
            cid = self._group_id(c)
            if cid is not None:
                self.implicit_groups.add(cid)
                continue
            rel = self._relation(c)
            if rel is None:
                continue
            u, v, rel_type = rel
            if self.G.has_edge(u.name, v.name, key=rel_type):
                edge = self.G.edges[u.name, v.name, rel_type]
                if edge["status"] == OPEN:
                    edge["status"] = IMPLICIT

    def mark_as_learned(self, C):
        """Take candidates out of the bias because they moved into C_L."""
        if isinstance(C, Expression):
            C = [C]
        for c in C:
            cid = self._group_id(c)
            if cid is not None:
                # A group constraint does not entail its child -> parent
                # edges, so those stay in the bias to be learned on their own.
                self.dead_groups.add(cid)
                continue
            rel = self._relation(c)
            if rel is None:
                continue
            u, v, rel_type = rel
            if self.G.has_edge(u.name, v.name, key=rel_type):
                self.G.edges[u.name, v.name, rel_type]["status"] = LEARNED

    def copy(self):
        new = object.__new__(PlainGraphBias)
        new.G = self.G.copy()
        new.verbose = self.verbose
        new.hide_implicit = self.hide_implicit
        new._offered = []
        new.initial_size = self.initial_size
        new.dead_groups = set(self.dead_groups)
        new.blocked_or = defaultdict(
            list, {k: list(v) for k, v in self.blocked_or.items()}
        )
        new.implicit_groups = set(self.implicit_groups)
        new.or_groups = list(self.or_groups)
        return new


class CountingOracle(ConstraintOracle):
    """Count answers at the oracle rather than at the environment.

    GrowAcq hands its inner algorithm ``copy.copy(self.env)``, so the env that
    answers queries is not the object the caller built — counters kept on the
    env are silently split between the two copies.  The oracle instance is
    passed straight through, so counting here sees every query.
    """

    def __init__(self, constraints):
        super().__init__(constraints)
        self.n_positive = 0
        self.n_negative = 0

    def answer_membership_query(self, Y):
        answer = super().answer_membership_query(Y)
        if answer:
            self.n_positive += 1
        else:
            self.n_negative += 1
        return answer

# ---------------------------------------------------------------------------
# Components with the fixes of QuAcqFM
# ---------------------------------------------------------------------------


class StopQGen(GroupAwareQGen):
    """``GroupAwareQGen`` and the stop test without ``Σ Y ≥ 1``.

    ``refresh`` is True for the graph bias (one or-candidate per parent) and False
    for a plain list.
    """

    refresh = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_sum1_stop = 0  # stop checks that found a query

    def generate(self, X=None):
        if self.refresh:
            self.env.instance.bias.refresh_or_groups(self.env.instance.cl)
        Y = self._pqgen_generate(X)
        if not Y:
            Y = RotQGen._stop_without_sum1(self, X)
        return Y


class ListQGen(StopQGen):
    refresh = False


class ProtoListQGen(ProtoQGen, ListQGen):
    """``ListQGen`` with the PQ-Gen of ``quacqfm.py`` (the pattern model, ``ProtoQGen``).

    The same queries exist and the stop test is the same; only the choice among
    the queries and the time differ.  An n-ary candidate keeps ``q_c → ¬c``.
    """


class FreshFindC2(EmptyDeltaGuard, RotFindC2):
    """FindC2 with the group candidates of the graph bias, the current ``L[S]`` and the guard."""


class ListFindC2(FreshFindC2):
    """As ``FreshFindC2``, without the group candidates: a list bias holds its groups."""

    def run(self, scope):
        return self._run(scope)


class GraphCAEnv(ActiveCAEnv):
    """The stock environment on ``PlainGraphBias``: stock FindScope, ``StopQGen``, ``FreshFindC2``."""

    def __init__(self):
        super().__init__(qgen=StopQGen(objective_function=obj_max_viol, time_limit=1),
                         find_scope=FindScope(), findc=FreshFindC2(time_limit=1))
        self.n_positive = 0
        self.n_negative = 0

    def ask_membership_query(self, Y=None):
        Y = list(self.instance.X if Y is None else Y)
        old, self.verbose = self.verbose, 0  # keep PyConA's own printing quiet
        answer = super().ask_membership_query(Y)
        self.verbose = old
        if answer:
            self.n_positive += 1
        else:
            self.n_negative += 1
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


def list_env():
    """Stock components on a plain list: the PQ-Gen of ``quacqfm.py``, FindScope2, FindC2.

    On the list, ``κ`` holds each group candidate, so stock FindScope2 is the
    FindScope2 that ``FamilyKappa`` of ``quacqfm.py`` stands in for.
    """
    return ActiveCAEnv(qgen=ProtoListQGen(objective_function=obj_max_viol, time_limit=1),
                       find_scope=FindScope2(), findc=ListFindC2(time_limit=1))




# ---------------------------------------------------------------------------
# GrowAcq on the graph bias and on a list
# ---------------------------------------------------------------------------


class BiasPreservingGrowAcq(GrowAcq):
    """``GrowAcq.learn`` from pycona 0.4.1, keeping the bias object alive.

    Upstream ends each round with

        implied = get_con_subset(self.env.instance.bias, Y)
        self.env.instance.cl.extend(implied)
        self.env.instance.bias = [c for c in self.env.instance.bias
                                  if c not in set(implied)]

    The rebuild is fine for a list bias but replaces a ``GraphBias`` with a plain
    list, taking ``group_candidates``/``refresh_or_groups`` — and therefore every
    n-ary candidate — with it.  The one edit, marked ``KEEP`` below, routes the
    same removal through the bias object's own ``mark_as_learned``.

    Moving candidates into C_L after a round is GrowAcq's own bookkeeping, and
    upstream justifies it by convergence: the inner algorithm has converged on
    ``Y``, so nothing left in B|Y can be violated while C_L holds, i.e. C_L
    entails all of it.  That premise is false here.  Stock PQGen adds
    ``sum(Y) >= 1`` whenever no learned constraint lies inside the query scope,
    so it never generates the all-false assignment, and a round can end
    "converged" with candidates that only that assignment refutes — the unary
    ``(~v) -> v`` ("v is always selected") above all — still unrefuted and
    unasked.  Sweeping those into C_L over-constrains the model.  The
    root-first file order hid this (the root *is* core); any other growth
    order exposes it.

    So the sweep takes only what C_L actually entails (``_entailed_candidates``,
    one SAT check per candidate).  The rest stays in B and is asked about in a
    later round, when a query over more variables can set ``v`` false with
    another variable true.  ``n_implied`` records how many arrived this way,
    since they inflate the learned set without being anything the learner had
    to ask about.
    """

    def __init__(self, ca_env=None, inner_algorithm=None):
        super().__init__(ca_env=ca_env, inner_algorithm=inner_algorithm)
        self.n_implied = 0

    @staticmethod
    def _entailed_candidates(instance, Y):
        """Candidates of B|Y that the learned constraints inside ``Y`` entail.

        Only these are safe to move into C_L without a query: they cannot be
        violated by any solution of C_L, so they are implied whatever the
        target is.  Restricting C_L to the constraints inside ``Y`` can only
        miss an entailment, never invent one.
        """
        cl = list(get_con_subset(instance.cl, Y))
        candidates = get_con_subset(instance.bias, Y)
        if not candidates:
            return []
        if cl and not cp.Model(cl).solve():
            return list(candidates)  # C_L inconsistent: entails everything
        return [c for c in candidates if not cp.Model(cl + [~c]).solve()]

    def learn(self, instance, oracle=None, verbose=0, X=None, metrics=None):
        if X is None:
            X = instance.X
        assert isinstance(X, list), f"X must be a list of variables, got {X}"
        assert set(X).issubset(set(instance.X)), "X must be a subset of instance.X"

        self.env.init_state(instance, oracle, verbose, metrics)
        if verbose >= 1:
            print(f"Running growacq with {self.inner_algorithm} as inner algorithm")

        self.inner_algorithm.env = copy.copy(self.env)

        Y = []
        n_vars = len(X)
        for x in X:
            Y.append(x)
            if len(self.env.instance.bias) == 0:
                self.env.instance.construct_bias_for_vars(x, Y)
            if verbose >= 2:
                print(f"\nGrowAcq: inner algorithm on {len(Y)}/{n_vars} variables")

            self.env.instance = self.inner_algorithm.learn(
                self.env.instance, oracle, verbose=verbose, X=Y,
                metrics=self.env.metrics,
            )

            implied = self._entailed_candidates(self.env.instance, Y)
            self.env.instance.cl.extend(implied)
            self.n_implied += len(implied)
            # KEEP: upstream rebuilds instance.bias as a list here, which works
            # for a list bias but would flatten a GraphBias.
            bias = self.env.instance.bias
            if hasattr(bias, "mark_as_learned"):
                bias.mark_as_learned(implied)
            else:
                self.env.instance.bias = [c for c in bias if c not in set(implied)]

        self.env.metrics.finalize_statistics()
        return self.env.instance


class LocalDropGrowAcq(BiasPreservingGrowAcq):
    """GrowAcq on a list that removes from ``B`` only the candidates that ``L[scope(c)]``
    entails, and does not learn them (``--sweep local``).

    If ``L[scope(c)] ⊨ c``, each query ``e[Y]`` with ``scope(c) ⊆ Y`` satisfies
    ``L[Y] ⊇ L[scope(c)]``, so no query violates ``c``: the removal is safe.  The
    other entailed candidates stay in ``B``; a query that violates one gets *no*,
    and FindC2 learns it.  ``n_dropped`` counts the removed candidates.

    Removing each ``c`` that ``L`` entails is not sound: a partial query ``e[Y]``
    satisfies only ``L[Y]``, so it can violate a ``c`` that ``L`` entails through a
    variable outside ``Y``.
    """

    def __init__(self, ca_env=None, inner_algorithm=None):
        super().__init__(ca_env=ca_env, inner_algorithm=inner_algorithm)
        self.n_dropped = 0

    @staticmethod
    def _entailed_candidates(instance, Y):
        out = []
        for c in get_con_subset(instance.bias, Y):
            local = list(get_con_subset(instance.cl, get_scope(c)))
            if local and not cp.Model(local + [~c]).solve():
                out.append(c)
        return out

    def learn(self, instance, oracle=None, verbose=0, X=None, metrics=None):
        if X is None:
            X = instance.X
        assert not hasattr(instance.bias, "mark_as_learned"), "--sweep local needs a list bias"
        self.env.init_state(instance, oracle, verbose, metrics)
        self.inner_algorithm.env = copy.copy(self.env)
        Y = []
        for x in X:
            Y.append(x)
            self.env.instance = self.inner_algorithm.learn(
                self.env.instance, oracle, verbose=verbose, X=Y, metrics=self.env.metrics)
            implied = self._entailed_candidates(self.env.instance, Y)
            self.n_dropped += len(implied)
            gone = {id(c) for c in implied}  # remove from B, do not learn
            self.env.instance.bias = [c for c in self.env.instance.bias if id(c) not in gone]
        self.env.metrics.finalize_statistics()
        return self.env.instance




# ---------------------------------------------------------------------------
# Materialised bias
# ---------------------------------------------------------------------------


def add_group_bias(variables, group_size: int, constraint_base: list) -> list:
    bias = []
    n = len(variables)

    for parent_idx in range(n):
        parent = variables[parent_idx]
        others = [variables[j] for j in range(n) if j != parent_idx]

        valid_children = [c for c in others if c.implies(parent) in constraint_base]
        valid_exclusions = {
            (c1, c2)
            for c1, c2 in combinations(valid_children, 2)
            if c1.implies(~c2) in constraint_base or c2.implies(~c1) in constraint_base
        }

        for children in combinations(valid_children, group_size):
            bias.append(parent.implies(cp.any(children)))

            # Fast alternative group check:
            # Are all pairs within this specific combination in our exclusions set?
            # This is an instant O(1) hash lookup per pair.
            if all(
                (c1, c2) in valid_exclusions for c1, c2 in combinations(children, 2)
            ):
                bias.append(parent.implies(sum(children) == 1))

    return bias


def group_sizes_of(tree_info):
    """Sizes of the or, alternative and cardinality groups of the gold model."""
    return sorted({len(ch) for rels in tree_info.values() for gtype, ch in rels
                   if (gtype in ("or", "alternative") or gtype.startswith("cardinality"))
                   and len(ch) >= 2})


def sizes_for_mode(mode, n, needed):
    if mode == "needed":
        return list(needed)
    if mode == "upto":
        return list(range(2, max(needed) + 1)) if needed else []
    if mode == "full":
        return list(range(2, n))
    raise ValueError(mode)


def projected_groups(n, sizes):
    """``add_group_bias`` on the full pairwise layer: an or- and an alt-candidate
    for each parent and each k-subset of the other features."""
    return sum(2 * n * comb(n - 1, k) for k in sizes)




# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def build_learner(algo, env, sweep="learn"):
    """MQuAcq-2 without analyse-and-learn; GrowAcq with QuAcq as the inner algorithm."""
    if algo == "mquacq2":
        return MQuAcq2(ca_env=env, perform_analyzeAndLearn=False)
    if algo == "growacq":
        cls = LocalDropGrowAcq if sweep == "local" else BiasPreservingGrowAcq
        return cls(ca_env=env, inner_algorithm=QuAcq(ca_env=env))
    return QuAcq(ca_env=env)


def learn(path, bias_mode, groups_mode, algo, target_kind, max_bias, verify, verbose, sweep="learn"):
    print(f"Model: {path}")
    names, tree_info = extract_features(path)
    X = [cp.boolvar(name=f) for f in names]
    T = oracle_target(target_kind, path, X, names)
    n = len(names)
    r = {"model": path, "algorithm": algo if algo != "growacq" else "growacq_quacq",
         "bias_mode": bias_mode, "groups_mode": groups_mode if bias_mode == "materialised" else None,
         "features": n, "target_kind": target_kind, "target_size": len(T),
         "analyze_learn": False, "rotlite_sha256": QUACQFM_SHA256,
         "ortools_workers": ORTOOLS_WORKERS}
    if bias_mode == "materialised":
        r.update(qgen="proto", scope="fs2")
    rss0 = rss_mb()
    t0 = time.monotonic()
    pairwise = build_pairwise_bias(X)
    if bias_mode == "graph":
        bias, env = PlainGraphBias(pairwise, verbose=verbose), GraphCAEnv()
    elif bias_mode == "rot":
        bias, env = lite.build_bias(X, verbose=verbose), lite.build_env()
        r.update(qgen=lite.QGEN, rep=lite.REP)
    else:
        needed = group_sizes_of(tree_info)
        sizes = sizes_for_mode(groups_mode, n, needed)
        projected = len(pairwise) + projected_groups(n, sizes)
        r.update(group_sizes=needed, group_sizes_materialised=sizes, projected_bias=projected)
        print(f"  materialising sizes {sizes or 'none'} -> {projected:,} candidates")
        if projected > max_bias:
            r["error"] = f"bias too large: {projected:,} candidates > --max-bias {max_bias:,}"
            print(f"  SKIP: {r['error']}")
            return r
        bias = list(pairwise)
        for k in sizes:
            bias.extend(add_group_bias(X, group_size=k, constraint_base=pairwise))
        assert len(bias) == projected, f"projection {projected} != built {len(bias)}"
        env = list_env()
    r["bias_size"] = len(bias)
    r["bias_build_s"] = round(time.monotonic() - t0, 2)
    r["bias_rss_mb"] = round(rss_mb() - rss0, 1)
    print(f"  features {n}, target {len(T)} ({target_kind}), bias {len(bias):,}")

    oracle = CountingOracle(T)
    metrics = Metrics()
    learner = build_learner(algo, env, sweep)
    t0 = time.monotonic()
    out = learner.learn(instance=ProblemInstance(variables=X, bias=bias), oracle=oracle,
                        verbose=verbose, metrics=metrics)
    L = out.cl
    r.update(queries=metrics.membership_queries_count, queries_positive=oracle.n_positive,
             queries_negative=oracle.n_negative, n_learned=len(L),
             n_implied=getattr(learner, "n_implied", 0),
             n_dropped=getattr(learner, "n_dropped", None), sweep=sweep if algo == "growacq" else None,
             learned=[str(c) for c in L],
             time=round(time.monotonic() - t0, 3), peak_rss_mb=rss_mb(),
             sum1_stop=env.qgen.n_sum1_stop)
    if bias_mode == "rot":
        r["void_parents"] = sorted(env.qgen.void_certificate)
        r["fs2_fallback"] = getattr(env.find_scope, "n_fallback", None)
    print(f"  learned {len(L)} in {r['time']}s, {r['queries']} queries "
          f"({oracle.n_positive} yes / {oracle.n_negative} no)")
    if verify:
        v = verify_learned(L, T, X)
        r["verification"] = v
        print(f"  equivalent to target: {v['equivalent']}")
        if v["has_false_positives"]:
            print(f"    missing constraint, example allowed: {v['fp_example']}")
        if v["has_false_negatives"]:
            print(f"    over-constrained, example rejected: {v['fn_example']}")
    return r


def run_experiment(path, timeout, **kw):
    r = {"model": path, "error": None}
    if timeout > 0:
        old = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout)
    try:
        r.update(learn(path, **kw))
    except TimeoutError:
        r["error"] = f"timeout ({timeout}s)"
        print(f"  TIMEOUT after {timeout}s")
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"
        print(f"  ERROR: {r['error']}")
        print(traceback.format_exc())
    finally:
        if timeout > 0:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    r.setdefault("error", None)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("paths", nargs="+", help="UVL files or directories")
    p.add_argument("--bias", choices=["rot", "graph", "materialised"], default="materialised")
    p.add_argument("--groups", choices=["needed", "upto", "full"], default="needed",
                   help="materialised only: the group sizes")
    p.add_argument("--algo", choices=["quacq", "mquacq2", "growacq"], default="quacq")
    p.add_argument("--sweep", choices=["learn", "local"], default="learn",
                   help="GrowAcq: learn the candidates that L entails (learn), or remove from B "
                   "only those that L[scope(c)] entails (local; materialised only)")
    p.add_argument("--target", choices=TARGET_KINDS, default="closed")
    p.add_argument("--max-bias", type=int, default=2_000_000)
    p.add_argument("--verify", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("--timeout", type=int, default=0)
    p.add_argument("--out-dir", metavar="DIR")
    a = p.parse_args()
    limit_ortools_workers()  # the CP-SAT worker default of quacqfm.py (CA_ORTOOLS_WORKERS)
    out = Path(a.out_dir) if a.out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in collect_uvl_paths(a.paths):
        if out:
            save_result({"model": str(path), "error": "killed before finishing"},
                        out / f"{path.stem}.json")
        r = run_experiment(str(path), a.timeout, bias_mode=a.bias, groups_mode=a.groups,
                           algo=a.algo, target_kind=a.target, max_bias=a.max_bias,
                           verify=a.verify, verbose=1 if a.quiet else 2, sweep=a.sweep)
        if out:
            save_result(r, out / f"{path.stem}.json")
        if r["error"] or (a.verify and not r.get("verification", {}).get("equivalent")):
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
