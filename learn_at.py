"""QuAcqFM (``quacqfm.py``) with ``learn_at`` and ``queries_to_final`` (the M0 runs of App. C).

The wrapper subclasses the environment of ``quacqfm.py`` and records the query count in
``add_to_cl``.  It changes no query and does not edit ``quacqfm.py``, so each JSON keeps
its ``script_sha256``.  ``scripts/check_acqnogoods.py`` tests that the
queries are the same.  ``queries_to_final`` is computed after the run; the learner
does not see it.

    UVL_FEATURE_SEED=0 uv run python3 learn_at.py models/synth/m0_g2_m03.uvl --verify
"""

import argparse
import hashlib
import os
from pathlib import Path

import cpmpy as cp

import quacqfm as rotlite

WRAPPER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


class LearnAtEnv(rotlite.RotEnv):
    def init_state(self, instance, oracle, verbose, metrics=None):
        super().init_state(instance, oracle, verbose, metrics)
        self.learn_at = []  # query count at each learned constraint

    def add_to_cl(self, C):
        before = len(self.instance.cl)
        super().add_to_cl(C)
        self.learn_at += [self.metrics.membership_queries_count] * (len(self.instance.cl) - before)


rotlite.RotEnv = LearnAtEnv  # build_env takes the class from the module


def queries_to_final(learned, learn_at, target):
    """The smallest query count after which ``sol(L) = sol(T)``, or ``None``.

    ``L`` only grows, so a binary search over its prefixes finds the count.
    """
    violates_t = cp.any([~c for c in target])

    def entails_t(k):
        return not cp.Model(learned[:k] + [violates_t]).solve()

    if not entails_t(len(learned)):
        return None
    if any(cp.Model(target + [~c]).solve() for c in learned):
        return None  # L rejects a solution of T
    lo, hi = 0, len(learned)
    while lo < hi:
        mid = (lo + hi) // 2
        if entails_t(mid):
            hi = mid
        else:
            lo = mid + 1
    return learn_at[lo - 1] if lo else 0


def run_experiment(uvl_path, verify=False, verbose=1, timeout=0, target_kind="closed"):
    """``quacqfm.run_experiment`` with the extra fields."""
    result = rotlite.run_experiment(str(uvl_path), verify, verbose, timeout, target_kind)
    result["wrapper_sha256"] = WRAPPER_SHA256
    result["feature_seed"] = os.environ.get("UVL_FEATURE_SEED", "0")
    error = result["error"]
    result["state"] = ("converged" if error is None
                       else "timeout" if error.startswith("timeout") else "crash")
    env = rotlite._CURRENT.get("env")
    if env is None or not hasattr(env, "learn_at"):
        return result
    learned = list(env.instance.cl)
    assert len(env.learn_at) == len(learned), "learn_at misses a constraint"
    result["learn_at"] = env.learn_at
    names = rotlite.extract_feature_names(str(uvl_path))
    # the variables of the run, by name; a feature in no constraint of L gets a new one
    known = {v.name: v for v in env.instance.X}
    variables = [known[n] for n in names]
    target = rotlite.oracle_target(target_kind, str(uvl_path), variables, names)
    result["queries_to_final"] = queries_to_final(learned, env.learn_at, target)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", default=["models/sandwich.uvl"])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--target", choices=rotlite.TARGET_KINDS, default="closed")
    parser.add_argument("-q", "--quiet", action="store_true")
    parser.add_argument("--timeout", type=int, default=0)
    parser.add_argument("--out-dir", metavar="DIR")
    args = parser.parse_args()
    rotlite.limit_ortools_workers()
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in rotlite.collect_uvl_paths(args.paths):
        if out_dir:
            rotlite.save_result({"model": str(path), "error": "killed before finishing"},
                                out_dir / f"{path.stem}.json")
        r = run_experiment(path, args.verify, 1 if args.quiet else 3, args.timeout, args.target)
        if out_dir:
            rotlite.save_result(r, out_dir / f"{path.stem}.json")
        print(f"{path}: {r['state']}, queries {r.get('queries')}, "
              f"to final {r.get('queries_to_final')}")
        failed |= r["error"] is not None
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
