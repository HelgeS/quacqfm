# Models

| Folder | Files | What |
|---|---:|---|
| `corpus/` | 1,283 | The SPLOT models of UVLHub (the corpus of the paper) |
| `fuzz/` | 800 | Random models in `L_FM` (`scripts/gen_fuzz.py`), with one manifest for each set |
| `synth/` | 33 | `M_0` and a root with optional leaves (`scripts/gen_synth.py`) |
| `check/` | 2 | Two small hand-made models for `scripts/check_acqnogoods.py` |

`models.csv` has one row for each model of `corpus/` and `fuzz/`
(`scripts/report_corpus.py --csv models/models.csv`): features, depth, groups by
type, cross-tree constraints (CTC), the largest arity of a CTC, and whether the model
is outside `L_FM` (no model is).

## Corpus

`corpus/` holds the SPLOT models of the UVLHub dataset
[Complete SPLOT dataset](https://www.uvlhub.io/doi/10.5281/zenodo.12697473/)
(doi:10.5281/zenodo.12697473), licensed CC-BY-4.0.  The SPLOT models were extracted
on 24 July 2023 and converted to UVL by the dataset authors: D. Romero-Organvidez,
J. A. Galindo, C. Sundermann, J.-M. Horcas and D. Benavides.  On 2026-11-04 we
compared the file hashes with the hub files: 1,256 files match a hub file, and 27
files have no confirmed match.

We removed the 8 models whose gold model is unsatisfiable:

```
model_20110207_1623721536  model_20151123_702303189   model_20160226_1944186213
model_20160519_1846923063  model_20161118_228131771   model_20170514_1578942718
model_20190411_1457420991  model_20221031_379205114
```

The corpus of the paper is the 1,281 models with at most 400 features; the 2 models
with 451 and 625 features are the scaling set.

## Fuzz set

`fuzz/fz_<set>_<i>.uvl`, three sets, 800 models in all.  Each model is SAT-checked.
The CTCs are clauses of at most 2 literals.  The generator is deterministic; these
commands write the same files:

```bash
uv run python3 scripts/gen_fuzz.py --seed 1 --n 300 --min-features 10 --max-features 30
uv run python3 scripts/gen_fuzz.py --seed 2 --n 300 --min-features 20 --max-features 40
uv run python3 scripts/gen_fuzz.py --seed 3 --n 200 --min-features 30 --max-features 60 --max-ctc 15
```

## Citation

- UVLHub: D. Romero-Organvidez, J. A. Galindo, C. Sundermann, J.-M. Horcas,
  D. Benavides.  "UVLHub: A feature model data repository using UVL and open
  science principles."  Journal of Systems and Software 216, 2024.
  doi:10.1016/j.jss.2024.112150
- UVL: C. Sundermann, K. Feichtinger, D. Engelhardt, R. Rabiser, T. Thüm.
  "Yet Another Textual Variability Language? A Community Effort towards a
  Unified Language."  SPLC 2021 (Volume A), pp. 136-147.
  doi:10.1145/3461001.3471145
- SPLOT: M. Mendonça, M. Branco, D. Cowan.  "S.P.L.O.T.: Software Product Lines
  Online Tools."  OOPSLA 2009 Companion, pp. 761-762.
  doi:10.1145/1639950.1640002
