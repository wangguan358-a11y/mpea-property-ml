# Design decisions

Each row records a design decision and why it was made. The README keeps only the short version ("Why this is different").

## Validation and selection

| Decision | Why |
|---|---|
| Split by composition groups | The same composition in training and validation inflates the score |
| Use the test set once, at the end | Re-selecting on the test set turns it into a validation set |
| Fit preprocessing and rare-element filtering inside training folds | Keeps validation information out of preprocessing |
| Tune with Optuna inside nested CV | Tuning and scoring on the same folds is optimistic |
| 1-SE rule toward stronger regularization | CV error itself is noisy; the "best" trial may be luck |
| No early stopping | Choosing the number of trees on validation folds leaks |
| Require beating a baseline (the mean, or a physics / room-temperature reference value) | A model that cannot beat a trivial prediction is not useful |
| Physics baselines with residual (`delta`) and ratio (`ratio`) target modes | Combines physical models with data-driven ones and measures the gain |
| Repeated GroupKFold and selection agreement | Checks that conclusions do not hinge on one partition |
| CV stability is descriptive only | Selection criteria are not extended after the fact |
| No measured phases as inputs | Outcomes unknown at design time are not used as causes |
| Input coverage status | Extrapolated predictions are labeled as such |
| Reproducibility checks before saving, on reload and in a separate process | Published models give the same predictions everywhere |

## Reporting and interpretation

| Decision | Why |
|---|---|
| R² is reported (CV: mean ± SD of the per-fold R²; test: one value) but never used for selection | Readers expect R²; selection stays on MAE as fixed before the results |
| The parity figure is drawn from saved predictions only | No model is refitted or reselected to make a figure |
| Permutation importance on the development folds, families first | Correlated columns share importance; family importance is the robust reading |
| Physical reasons only from a hypothesis library written in advance, and only when the effect direction agrees | Prevents inventing a mechanism for whatever ranks high |
| "Indicative only" note below a 20% improvement, without changing the check | The baseline check, fixed before testing, stays as it was; the note only tells readers how far to trust a weak pass |
| Published results shown next to this project's, with each study's split method and this data's recorded split ratios | Readers compare with the literature anyway; showing how much a random split flatters each property here keeps that comparison honest |
| Reports, model cards and notebooks in English; the README in English and Japanese (`README.md`, `README-日本語.md`) | One language for everything a reviewer opens, plus a Japanese entry page; both READMEs take their numbers from the same generated blocks, so they cannot drift apart |
| `report --update-readme` refuses uncommitted code or an unrecorded commit | Every number in the README can be traced to one committed code state |
| CSV mode is the default; PostgreSQL mode is optional | A db test proves both modes prepare identical files, so the database is a design showcase, not a requirement |
| Database packages are an optional `db` extra, imported only in PostgreSQL mode | Follows from the row above: a reader who only wants to reproduce the results should not need a database driver |
| Python 3.11 or newer; committed results made with 3.14 and exact pins | Ranges keep the code usable on the Python a reader has; CI tests the oldest supported version, while the pins keep the committed numbers reproducible |

## Retrospective Bayesian optimization

| Decision | Why |
|---|---|
| Evaluate BO by retrospective simulation against random selection, checked with its analytic expectation | Without comparing to the simplest way of choosing, there is no telling whether BO helps |
| Fix the BO settings in the config before seeing results and log every later change | Adjusting settings to the results amounts to tuning on the test set |
