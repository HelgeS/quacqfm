"""The synthetic models of the AcqNogoods comparison (Paper A, ``app:acqnogoods``, Lower bound).

``m0_g{2,3}_m{m}``: M_0 of Proposition ``prop:lower``, a root with m = 3..12 alternative
groups of 2 or 3 leaves.  ``leaves_k{k}``: a root with k = 4..16 optional leaves.

    uv run python3 scripts/gen_synth.py [--out models/synth]
"""

import argparse
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "models" / "synth"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    def write(name, body):
        (out / f"{name}.uvl").write_text("\n".join(["features", "    P"] + body) + "\n")

    for size in (2, 3):
        for m in range(3, 13):
            body = []
            for i in range(m):
                body.append("        alternative")
                body += [f"            G{i}_{j}" for j in range(size)]
            write(f"m0_g{size}_m{m:02d}", body)
    for k in range(4, 17):
        write(f"leaves_k{k:02d}", ["        optional"] + [f"            L{i}" for i in range(k)])
    print(f"wrote 33 models -> {out}")


if __name__ == "__main__":
    main()
