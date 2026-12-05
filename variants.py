#!/usr/bin/env python3
"""Variants of QuAcqFM (Tables ``tab:correct`` and ``tab:rq4ci``): one component off per variant.

This wrapper imports ``quacqfm.py`` unchanged and replaces one component in
``build_bias`` or ``build_env``.  Everything else (the oracle, the target, the stop
test, the output, the query log) is the code of ``quacqfm.py``.

    uv run python3 variants.py --variant nomemory --verify models/corpus/REAL-FM-6.uvl

Variants (``--variant``):

  * ``none``: QuAcqFM as it is (for the check that the wrapper changes nothing).
  * ``nomemory``: no memory of *yes* answers.  ``block_positive`` does nothing, and
    the representative of a parent is one maximal false set of ``L ∧ P`` without
    the blocked sets and without the exclusion loop.  If that set is refuted or
    learned, the parent gets no or-candidate in this refresh (as V1).  The family
    kill of a refuted or-candidate stays: V1 has it too.  This variant is not
    complete: a parent can stop with open members (``open_after_stop``).
  * ``noyes``: only ``block_positive`` does nothing.  The representative still
    avoids the sets of the family kill and keeps the exclusion loop, so a
    parent is *done* only if its family is exact: the variant stays complete.
  * ``findscope``: stock FindScope (IJCAI'13) of pycona in place of ``FamScope2``.
  * ``nogroupfindc``: FindC2 without the group candidates of the scope.  It sees
    only the iteration view of ``B``: the binary candidates and one or-representative
    per parent.  The other rows of ``tab:rq4ci`` are flags of ``quacqfm.py``
    (``--no-disjoint``, ``--rep rotate``, ``--qgen stock``) or ``baselines.py --bias graph``.

The other arguments go to ``quacqfm.py``.  Each JSON gets ``ablation``: the variant and
the SHA-256 of this file (``script_sha256`` stays the one of ``quacqfm.py``).
"""

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import cpmpy as cp
from cpmpy.solvers.solver_interface import ExitStatus
from pycona.find_scope import FindScope

import quacqfm as lite

VARIANTS = ("none", "nomemory", "noyes", "findscope", "nogroupfindc")
WRAPPER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# nomemory
# ---------------------------------------------------------------------------


class NoYesBias(lite.RepSatBias):
    """``RepSatBias`` without ``block_positive`` (row "no memory", complete version)."""

    def block_positive(self, Y):
        return  # no blocked sets from yes answers; the family kill still blocks

    def copy(self):
        new = super().copy()
        new.__class__ = NoYesBias
        return new


class NoMemoryBias(lite.RepSatBias):
    """``RepSatBias`` without the memory of *yes* answers (row "no memory")."""

    def block_positive(self, Y):
        return  # no blocked sets from yes answers

    def copy(self):
        new = super().copy()
        new.__class__ = NoMemoryBias
        return new

    def _solve_rep(self, parent, K, cl, time_limit):
        """``("ok", cid)``, ``("done", None)``, ``("void", None)`` or ``("skip", None)``.

        One false set of ``L ∧ P ∧ |F| ≥ 2``, with no blocked set and no exclusion.
        ``skip``: the set is refuted or learned, so this refresh offers nothing.
        """
        sat = self._repsat(cl)
        if sat is None:  # a constraint of L without a clause form: the CPMpy solve
            self.n_fallback += 1
            V = self.G.nodes
            kv = [V[c]["var"] for c in K]
            m = cp.Model(list(cl) + [V[parent]["var"], cp.sum(kv) <= len(K) - 2])
            m.minimize(cp.sum(kv))
            self.n_solves += 1
            if not m.solve(time_limit=time_limit):
                st = m.status().exitstatus
                return ("done", None) if st == ExitStatus.UNSATISFIABLE else ("void", None)
            F = tuple(sorted(c for c, v in zip(K, kv) if v.value() is not True))
        else:
            s = sat.s
            base = [sat.lit(parent)]
            self.n_sat += 1
            if not s.solve(assumptions=base):
                return "done", None  # L ∧ P has no model
            lits = sorted(sat.lit(c) for c in K)
            _, forced = s.propagate(assumptions=base)
            forced = set(forced)
            Fl, n = sat.extend(base, lits, s.get_model(), forced)
            self.n_sat += n
            if len(Fl) < 2:  # as RepSatBias: a pass from each other child
                tried = set(Fl)
                for x in lits:
                    if len(Fl) >= 2:
                        break
                    if x in tried or x in forced:
                        continue
                    self.n_sat += 1
                    if not s.solve(assumptions=base + [-x]):
                        continue
                    Fl, n = sat.extend(base, lits, s.get_model(), forced)
                    self.n_sat += n
                    tried.update(Fl)
                if len(Fl) < 2:
                    return "done", None
            F = tuple(sorted(sat.name[x] for x in Fl))
        cid = ("or", parent, F)
        return ("ok", cid) if self._group_alive(cid) else ("skip", None)

    def refresh_or_groups(self, cl, time_limit=None, only=None):
        """``RepSatBias.refresh_or_groups``, plus the status ``skip``."""
        sat = self._repsat(cl)
        changed = len(cl) != self._cl_len
        self._cl_len = len(cl)
        time_limit = lite.REP_TIME if time_limit is None else time_limit
        self.or_groups = []
        void = set()
        for parent in sorted(self.G.nodes()):
            if parent in self._done:
                continue
            rep = self._rep.get(parent)
            if rep is not None and self._group_alive(rep) and sat is not None and (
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
            elif status in ("void", "skip"):
                if status == "void":
                    void.add(parent)
                self._rep.pop(parent, None)
            else:
                if cid != rep:
                    self.n_reps += 1
                self._rep[parent] = cid
                self.or_groups.append(cid)
        self.void = void


# ---------------------------------------------------------------------------
# findscope, nogroupfindc
# ---------------------------------------------------------------------------


class StockScope(FindScope):
    """Stock FindScope (IJCAI'13) of pycona, with the phase of the query log."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_skip_yes = self.n_skip_no = self.n_fallback = 0  # read by lite.learn

    def run(self, Y):
        with self.ca.phase("S"):
            return super().run(Y)


class NoGroupFindC2(lite.FamFindC2):
    """``FamFindC2`` without ``offering``: no group candidates of the scope."""

    def run(self, scope):
        with self.ca.phase("C"):
            if len(scope) >= 3 and sum(bool(v.value()) for v in scope) != 1:
                raise Exception(f"Collapse, premise (R) fails on {sorted(v.name for v in scope)}")
            return self._run(scope)  # GraphFindC2.run without bias.offering(...)


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def install(variant):
    """Replace the component of ``variant`` in the builders of ``quacqfm.py``."""
    build_env, build_bias, run_experiment = lite.build_env, lite.build_bias, lite.run_experiment

    if variant in ("nomemory", "noyes"):
        cls = NoMemoryBias if variant == "nomemory" else NoYesBias

        def build_bias(variables, verbose=0):
            assert lite.REP == "sat", f"{variant} is defined on --rep sat"
            return cls(lite.build_pairwise_bias(variables), verbose=verbose)
        lite.build_bias = build_bias
    elif variant in ("findscope", "nogroupfindc"):
        def build_env_variant():
            env = build_env()
            if variant == "findscope":
                env.find_scope = StockScope()
            else:
                env.findc = NoGroupFindC2(time_limit=1)
            return env
        lite.build_env = build_env_variant

    def run_with_tag(*args, **kwargs):
        result = run_experiment(*args, **kwargs)
        result["ablation"] = {"variant": variant, "wrapper_sha256": WRAPPER_SHA256}
        return result
    lite.run_experiment = run_with_tag


def main():
    argv = sys.argv[1:]
    variant = "none"
    if "--variant" in argv:
        i = argv.index("--variant")
        variant = argv[i + 1]
        del argv[i:i + 2]
    if variant not in VARIANTS:
        raise SystemExit(f"--variant must be one of {VARIANTS}")
    sys.argv = [sys.argv[0]] + argv
    install(variant)
    lite.main()


if __name__ == "__main__":
    main()
