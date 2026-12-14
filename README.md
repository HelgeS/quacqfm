# QuAcqFM: replication package

> **Active Constraint Acquisition of Feature Models with Constraints of Unknown Arity**
> A. Boukhari, S. Djebour, Y. M. Jourdan, N. Lazaar, H. Spieker
>
> 📄 **Paper: [paper.pdf](paper.pdf)**  ·  📎 **Supplementary material: [supplementary.pdf](supplementary.pdf)**
> (proofs, comparison with AcqNogoods, implementation details, further tables)

This package reproduces the tables, the figure and the numbers of the paper on
QuAcqFM, the constraint acquisition of feature models with partial queries.  It holds
the learners, the models, the job lists of each experiment, the results of the paper
(one JSON for each run) and the scripts that compute each table from the results.

## Contents

| Path | What |
|---|---|
| `paper.pdf` | The paper (Sections 1–8, Table 1, Figures 1–2) |
| `supplementary.pdf` | The supplementary material (Sections A–G, Tables 2–8, Figure 3) |
| `quacqfm.py` | QuAcqFM, one self-contained file |
| `variants.py` | The variants of QuAcqFM that `quacqfm.py` has no option for (Tables 1 and 4) |
| `baselines.py` | QuAcq, MQuAcq2 and GrowAcq of PyConA on the graph bias (MQuAcqFM, GrowAcqFM) and on a materialised bias |
| `acqnogoods.py` | AcqNogoods (our implementation), for Supplement B |
| `learn_at.py` | `quacqfm.py` that also records the query count of each learned constraint |
| `models/` | The corpus, the fuzz set and the synthetic models (see `models/README.md`) |
| `jobs/` | One line for each run of the paper |
| `results/` | The results of the paper, as `tar.xz` archives |
| `scripts/` | One report for each table, the model generators and the checks |

## Setup

The package needs [uv](https://docs.astral.sh/uv/) and Python 3.12.  `uv.lock` pins
the versions of the paper: PyConA 0.4.1, CPMpy 0.10.0, OR-Tools 9.14, flamapy 2.6.0
and python-sat 0.1.8.dev17.

```bash
uv sync
uv run python3 scripts/patch_cpmpy.py      # optional: the runs of the paper used it; it changes only the time
for f in results/*.tar.xz; do tar -xJf "$f" -C results; done   # about 1.8 GB
```

## Quick check

One model, with the SAT equivalence check of the learned network `L` against the
target `T` (a few seconds):

```bash
uv run python3 quacqfm.py --verify models/corpus/REAL-FM-6.uvl
uv run python3 baselines.py --bias rot --algo growacq --verify models/corpus/REAL-FM-6.uvl
uv run python3 baselines.py --bias materialised --groups needed --algo quacq --verify models/corpus/REAL-FM-6.uvl
uv run python3 variants.py --variant nomemory --verify models/corpus/REAL-FM-6.uvl
uv run python3 acqnogoods.py --verify models/corpus/REAL-FM-6.uvl
```

Each run ends with `equivalent to target: True` (`acqnogoods.py`: `converged, ...,
equivalent True`).  The run of `variants.py` and the runs of QuAcqFM print the
queries further up.

## Tables and figures

Each report reads `results/` and prints the cells of its tables (`--tex`: LaTeX rows).
Tables 2–8 and Figure 3 are in the supplementary material.  The reports also print
the LaTeX label of each table (in parentheses below).

| Paper | Learner | Jobs | Results | Report |
|---|---|---|---|---|
| Table 1 (`tab:correct`; QuAcqFM, MQuAcqFM, GrowAcqFM rows), RQ3 (Section 6.2) | `quacqfm.py`, `baselines.py --bias rot` | `main.txt` | `headline/`, `family/` | `report_quacqfm.py --tex`, `report_family.py --tex` |
| Table 1 (in parentheses: after 24 h), RQ3 (Section 6.2) | the same | `long.txt` | `long/` | `report_long.py` |
| Table 1 (variants), Table 4 (`tab:rq4ci`, Supplement D) | `variants.py`, `quacqfm.py` with an option, `baselines.py --bias graph` | `main.txt`, `ablation_small.txt` | `ablation/`, `headline/` | `report_variants.py --tex` |
| Table 7 (`tab:rq1`, Supplement F), Table 8 (`tab:qlog`, Supplement G) | `quacqfm.py` | `main.txt` | `headline/` | `report_quacqfm.py --tex` |
| Table 5 (`tab:rq2`), Figure 3 (`fig:rq3`), Supplement E | `baselines.py` | `main.txt` | `bias/`, `family/`, `headline/` | `report_family.py --tex`, `figures.py` |
| Table 6 (`tab:rq3`, Supplement E) | `baselines.py --bias rot` | `main.txt` | `family/`, `headline/` | `report_family.py --tex` |
| Models (Section 6.1) | | | `models/models.csv` | `report_corpus.py` |
| Supplement B: Table 2 (`tab:acqnogoods`), Table 3 (`tab:acqnogoods-cutoff`) | `acqnogoods.py`, `learn_at.py` | `acqnogoods.txt` | `acqnogoods/` | `tex_acqnogoods.py`; the numbers of the text: `report_acqnogoods.py --jobs 4` |
| Proposition 2 (`prop:lower`, proof in Supplement A.3; brute-force check) | | | | `scripts/lower_bound/check_*.py`; `count_free_pairs.py models/corpus/model_20221026_1860047321.uvl` gives the 21 groups |

`report_quacqfm.py` also prints a table of the end states (`tab:stops`).  This table
is not in the paper.
All scripts are in `scripts/`; all job lists are in `jobs/`; all results are in
`results/`.  Run each script from the root of the package, for example
`uv run python3 scripts/report_quacqfm.py --tex`.

### Experiments

- `headline`: QuAcqFM on the corpus (1,283 models) and the fuzz set (800 models),
  seeds 0, 1 and 2, 3,600 s.
- `family`: MQuAcqFM and GrowAcqFM (`baselines.py --bias rot`) on the corpus.
- `bias`: QuAcq, MQuAcq2 and GrowAcq on the materialised biases `needed`, `upto` and
  `full`, on the 401 corpus models with at most 15 features.
- `ablation`: the eight variants on the fuzz set and the 1,155 corpus models with at
  most 50 features.  The models with at most 15 features ran in a batch of their own
  (`ablation_small.txt`), with a QuAcqFM run as the reference of each time ratio.
- `long`: the corpus runs at the limit, again with 24 h.
- `acqnogoods`: AcqNogoods on the 1,889 corpus and fuzz models with at most 50
  features (1,155 + 734) and on the 33 synthetic models, seeds 0, 1 and 2, one core,
  4 GB.  `random` and `first` are the two example generators; `cutoff*` stop after
  `K` consecutive complete *yes* answers.  QuAcqFM on the synthetic models:
  `acqnogoods/quacqfm` (`learn_at.py`).  QuAcqFM on the other models: the headline
  runs, through `results/acqnogoods/quacqfm_reuse_le50.jsonl`
  (`scripts/quacqfm_reuse.py`).
  The AcqNogoods records hold no `qlog.wait_ms` (the wait before each query): no
  report reads it, and as timing noise it made up most of the archive.  A rerun of
  `acqnogoods.py` writes it.

### Checks

- `scripts/check_acqnogoods.py`: the checks of the implementation of AcqNogoods
  (Implementation in Supplement B).  Run it on a machine with no other load:
  its last check (`wrapper`) keeps the 1 s solver limits of QuAcqFM.  One check:
  `scripts/check_acqnogoods.py wrapper`.
- `scripts/count_solutions.py --check`: the count of `|sol(T)|` against an
  enumeration; without `--check` it writes `results/acqnogoods/solutions.csv`.
- `scripts/gen_fuzz.py` and `scripts/gen_synth.py` write the models of
  `models/fuzz/` and `models/synth/` again, byte for byte (commands in
  `models/README.md`).

## Run the experiments again

Each line of a job list is one run.  Run a list from the root of the package, for
example with GNU parallel (on macOS, `timeout` is `gtimeout` of coreutils):

```bash
parallel -j 4 --joblog jobs.log :::: jobs/main.txt
```

The job lists write into `results/`, so run them in a second copy of the package,
not in the copy that holds the results of the paper.  Always give a model path:
the default path of `quacqfm.py`, `learn_at.py` and `acqnogoods.py` names a model of
the development repository (`models/check/sandwich.uvl` is the same model).

Each run of `main.txt`, `ablation_small.txt` and `long.txt` uses 8 OR-Tools workers;
the runs of the paper had 8 physical cores of two AMD EPYC 7413 CPUs for each run.
The runs of `acqnogoods.txt` had one core each.  The learning time of the runs of
the paper, with the limit for each run at the limit:

| Jobs | Runs | Hours |
|---|---:|---:|
| `main.txt` | 61,665 | 4,644 |
| `ablation_small.txt` | 10,827 | 621 |
| `long.txt` | 64 | 430 |
| `acqnogoods.txt` | 8,283 | 804 |

A new run writes the same JSON fields, so the reports read new results as they read
the results of the paper.  The runs of the paper ran in the development repository:
their JSONs record the model paths `models/X.uvl` (now `models/corpus/X.uvl`),
`eval/exact/fuzz/` (now `models/fuzz/`) and `eval/acqnogoods_synth/` (now
`models/synth/`); `scripts/layout.py` maps them.

### Determinism

The query generation of QuAcqFM calls CP-SAT with 8 workers and a time limit of 1 s,
so the queries of a run depend on the load of the machine.  A new run asks other
queries than the run of the paper.  It ends with a network that is equivalent to `T`
again, but its query count and time differ a little.  The tables of the paper come
from the results in this package.

### Provenance

- `quacqfm.py` is byte-identical to the file of the runs.  Each JSON of QuAcqFM and
  its variants records `script_sha256` = `b55d64864eb5`, the first 12 hex digits of
  the SHA-256 of `quacqfm.py`; the JSONs of `baselines.py` record it as
  `rotlite_sha256`.  The comments of `quacqfm.py` name documents of the development
  repository that are not part of this package.
- `variants.py`, `acqnogoods.py` and `learn_at.py` are the files of the runs, with only
  the imports and the comments changed (the syntax trees are equal without the
  docstrings).  One exception: where `/proc` does not exist (macOS), the memory
  limit of `acqnogoods.py` reads the memory of the process from psutil.  So the JSONs of AcqNogoods record `script_sha256` = `91fa9b1c3081`
  and those of `learn_at.py` `wrapper_sha256` = `b61b8d6f0c34`, the hashes of the
  files before this change.
- `baselines.py` merges the modules of the development repository that the
  baselines used into one file, and drops the options that no run of the paper used.
  We ran both versions on 6 small corpus models, 6 baseline configurations and 2
  seeds, with one OR-Tools worker and no solver time limits, so that each run is
  deterministic.  70 of the 72 pairs of runs end within 15 minutes; in the other 2
  (MQuAcq2 on the full bias of `REAL-FM-7`), neither version ends.  In each of the 70
  pairs, the two versions ask the same queries and learn the same network, which is
  equivalent to `T`.

## License

MIT (see `LICENSE`).  The models of `models/corpus/` are from UVLHub, CC-BY-4.0 (see
`models/README.md`).
