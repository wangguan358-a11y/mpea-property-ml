# MPEA Property ML — leakage-aware small-data models for high-entropy alloy properties

**English** · [日本語](README-日本語.md) · [![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

My background is in polymer formulation development, where data sets are small, measurements are noisy and every trial batch takes time. This project works through the same questions on public data for alloys.

The thing I most want to show is that the way you split the data for evaluation changes how good a model looks. A random split puts the same composition on both the training and the evaluation side, so the error tends to look small and understates the error you will get when predicting a new alloy. That is why everything here is scored on compositions the model has not seen.

As a result, hardness and yield strength are accurate enough to screen candidates. Tensile strength and elongation, on the other hand, are hard to predict without grain size and heat-treatment information. That is my honest conclusion.

The models predict six mechanical properties of multi-principal element alloys from composition, processing route and test conditions (about 1,500 public literature records) and are compared against the best trivial prediction. A personal project on public data, not affiliated with any employer.

## Findings

- **Finding 1: the split decides what you believe.** Random folds flatter some properties (CV error ×0.77–1.00 of composition-grouped CV), and alloys from publications the model has not seen are harder still (×1.03–1.60 when grouping by composition and publication, 6 of 6 properties), so a random-split score from the literature can understate the error on a new alloy ([Figure 1](#1-how-the-split-choice-changes-the-estimate)).
- **Finding 2: hardness and yield strength are usable, tensile properties not yet.** Hardness and yield strength cut the error of the best trivial prediction by more than half on unseen compositions and keep the ranking (test Spearman ρ 0.88 and 0.87); high-temperature yield strength does too, but only extrapolated from a measured room-temperature value. Tensile strength and elongation stay indicative (the inputs lack grain size and heat treatment), and Young's modulus is read from CV only, because one alloy fills 81% of its test set.
<!-- bo_finding:start -->
- **Finding 3: Ranking candidates with a surrogate model beats random picking; against a one-line metallurgical rule the gain is small.** In a retrospective simulation on cast-alloy hardness (226 literature compositions, the top 12 as targets, 50 experiments, 30 seeds), always testing the GP's highest prediction found 9.37 targets on average, random selection 2.80 and the highest-Al-first rule 6.40. By source publication the lead over the Al rule shrinks to 1.1 or less (GP mean 6.17, Al-first rule 5.10, of 8), in the median seed only the Al rule reached the hardest alloy (1183 HV, by experiment 19), and qLogNEI's exploration added nothing over the plain ranking (8.43 targets), so this supports a small closed-loop test, not a claim that Bayesian optimization pays off ([figure](figures/readme/fig3_selection_simulation.png), [details](reports/05_bo.md)).
<!-- bo_finding:end -->

## Results

<!-- results:start -->
| Property | Task (unit) | Final model | CV MAE ± SD | CV R² | Test MAE | Strongest control (MAE) | Gain over strongest control (test) | Reading |
|---|---|---|---|---|---|---|---|---|
| Vickers hardness | `hv` (HV) | Extra Trees | 72.0 ± 14.0 | 0.70 | 69.1 | mean 163 | +57.6% | usable |
| Yield strength | `ys` (MPa) | Extra Trees | 230 ± 30.5 | 0.69 | 182 | mean 415 | +56.1% | usable |
| Tensile strength | `uts_t` (MPa) | GP | 223 ± 27.2 | 0.18 | 218 | mean 252 | +13.4% | indicative |
| Elongation | `elong_t` (%) | LightGBM untuned | 16.8 ± 3.11 | 0.16 | 12.5 | mean 18.7 | +33.1% | indicative |
| High-temperature yield strength | `ys_ht` (MPa) | Extra Trees (ratio) | 109 ± 19.4 | 0.78 | 136 | scaled room-temperature value 281 | +51.5% | usable* |
| Young’s modulus | `e_exp` (GPa) | Extra Trees (residual) | 23.2 ± 7.35 | 0.45 | — | rule of mixtures 35.8 (CV) | +35.2% (CV) | exploratory, CV only |

**Final model**: chosen by composition-grouped CV (5 repeats × 5 outer folds); the test set, an internal hold-out, was used once. **Strongest control**: the best trivial prediction (the mean; the scaled room-temperature value for `ys_ht`; the rule of mixtures for `e_exp`).

**Reading**: CV only if one composition group holds over 40% of the test records; indicative if the gain is below 20% or the CV R² below 0.3; added after the first results (logged in [docs/audit.md](docs/audit.md)). The check fixed before testing was passed by 6 of 6 tasks and could not tell them apart.

\* `ys_ht` needs a measured room-temperature value of the same alloy state. Test MAE below CV MAE (`hv`, `ys`, `uts_t`, `elong_t`): the final model is trained on all development records, and for `ys`, `uts_t`, `elong_t` the test set is easier for the mean too.

_Generated from run `20261207T114830Z` (code `c5bdc1d`, config `default`, [spec_version](docs/development.md#spec_version) `2.2`), 2026-12-07; identifiers in [reports/summary.md](reports/summary.md)._
<!-- results:end -->

## Figures

<!-- figures:start -->
### 1. How the split choice changes the estimate

![CV MAE of each split method relative to composition-grouped CV](figures/readme/fig1_split_sensitivity.png)

CV MAE of each split divided by that of the composition-grouped CV used for selection (line at 1.0); random KFold, which puts records of one composition on both sides, is a counterexample, never used for selection.

### 2. Predicted vs measured

![Predicted vs measured for the 6 final models](figures/readme/fig2_parity.png)

Filled: held-out test set; hollow: development out-of-fold; dashed: y = x. What stands out: `hv`: the 1183 HV test point (predicted 478) is Al1 Co1 Cr1 Ni1 (CAST, a single record, the hardest of the selection pool). `uts_t`: predictions span 527–1121 MPa, measurements 400–1400 (5th–95th percentiles). `e_exp`: the band near 81.7 GPa is Hf-Nb-Ta-Ti-Zr (52 of 64 test records), read from CV only. `e_exp`: 6 points (16.6–55.0 GPa) are recorded below half the rule-of-mixtures modulus.
<!-- figures:end -->

## What the models learned

<!-- learned:start -->
Permutation importance on the 5 development folds (families first) and ALE directions of the final model; a reason is given only where the direction matches the hypothesis library written before the results were read.

| Task | Column families, largest first | Top columns and effect (possible reason where the direction is as expected) |
|---|---|---|
| `hv` | descriptors > element fractions > category fractions > processing | `d_vec` (peak near 6.26, non-monotonic; library direction not adopted); `d_dchi` (↑): ordered phases and intermetallics; `processing` (POWDER > OTHER > WROUGHT > ANNEAL > CAST): cold work, fine grains, oxide dispersions |
| `ys` | test conditions > element fractions > processing | `test_temperature` (↓, no library entry); `test_type` (C > T): marks the refractory BCC family, not the test method; `processing` (POWDER > WROUGHT > OTHER > ANNEAL > CAST): cold work, fine grains, precipitates |
| `uts_t` | element fractions | `x_Ni` (↓, no library entry) |
| `elong_t` | descriptors > category fractions > element fractions | `x_Fe` (peak near 0.55, no library entry) |
| `ys_ht` | test conditions > descriptors > category fractions > processing | `d_homologous_t` (↓), `test_temperature` (↓): thermally activated glide; diffusion above about 0.5 Tm; `processing` (CAST > ANNEAL > OTHER > POWDER > WROUGHT): cold-worked and fine-grained states soften more |
| `e_exp` | element fractions > processing > the reference value base_y | `processing` (WROUGHT > POWDER > CAST): texture and porosity |

Reasons are hypotheses, not conclusions. Values, other columns, the SHAP cross-check and caveats: [reports/03_evaluation.md](reports/03_evaluation.md).
<!-- learned:end -->

**Author's reading:**

- **Act on first: a small closed loop on cast hardness, GP ranking against the Al-first rule.** As-cast alloys carry the least processing history the inputs cannot describe, and an arc-melted button can be Vickers-tested within a day. The simulation does not show that the GP beats a metallurgist's rule: it found more targets, mostly neighbours from the same papers, while the Al rule reached the hardest alloy first. About ten alloys, half picked by the GP and half by the Al rule, would settle that in a week of melting and indentation.
- **Test next: what VEC and Δχ stand for in hardness.** VEC ranks first but acts non-monotonically: median cast hardness peaks at VEC 6–7 (655 HV, 3d-transition-metal alloys recorded mostly as BCC/B2, some with Laves or other secondary phases), against 396 HV at VEC ≤ 5 (mainly BCC refractory alloys) and 231 HV above 8 (FCC where a single phase is recorded), an observation from the recorded phases made after the results, not in the hypothesis library. Δχ, VEC and δ move together across these alloys, so pairs at near-constant VEC and δ but different Δχ, with phase fractions from XRD and SEM-BSE/EDS, would tell whether hardness tracks ordered and intermetallic phases (B2, L1₂, σ, Laves) rather than solid-solution strengthening.
- **The largest errors point at the data.** Al0.3CoCrFeNi appears cast, annealed and cold-rolled-and-annealed under one processing label, so grain size and ageing are the first inputs to add for tensile strength. A Ni-rich FCC group is recorded below the modulus of every constituent element (likely a tensile-curve slope without an extensometer), and the hardest record, Al1Co1Cr1Ni1 at 1183 HV labelled as cast, is to be checked against its paper. These records stay as published because the test set was fixed before any result was read ([data-quality list](docs/audit.md#data-quality-questions-raised-by-the-results)).

## How this carries over to polymer formulation

- An alloy's **composition group** → a formulation's **raw-material lot**: if the same lot is in both training and evaluation, accuracy is overestimated, just as here.
- **Processing route** (CAST / WROUGHT, …) → **processing conditions** such as extrusion and molding.
- **Residual and ratio models** against the rule of mixtures or the room-temperature value → models that predict the **change from a reference formulation**.
- The **candidate-selection simulation** → deciding **which formulation to try next** with a limited number of trial batches.

## Compared with published work

<!-- literature:start -->
| Study | Data | Validation | Reported | This project (composition-grouped CV) |
|---|---|---|---|---|
| [Berry et al. 2024](https://doi.org/10.1002/adem.202302064) | Gorsse et al. compilation, 370 alloys (missing hardness converted or set to the mean) | random 5-fold CV | random forest: MAE 66.1 HV, R² 0.74 | `hv`: CV MAE 72.0 ± 14.0 HV, R² 0.70 ± 0.09 |
| [Giles et al. 2022](https://doi.org/10.1038/s41524-022-00926-0) | Couzinié et al. refractory alloys, 284 compression yield strengths | random 5-fold CV ×1,000, also used to choose descriptors and settings | random forest: MAE 118 MPa, R² 0.895 | `ys`: CV MAE 230 ± 30.5 MPa, R² 0.69 ± 0.06; compression records only: MAE 217 MPa (582 records) |

Data, scope and splits differ, so this is context, not a ranking. Here a random split gives `hv` ×1.00, `ys` ×0.79 of the grouped-CV error, so published random-split errors are optimistic for `ys` and close to fair for `hv`; holding out whole publications gives `hv` ×1.50, `ys` ×1.29.
<!-- literature:end -->

## Limitations

- **Literature data:** lab-to-lab differences; processing reduced to five categories without grain size or heat treatment; 3d-transition-metal and refractory families dominate.
- **Internal hold-out only:** the test set comes from the same dataset; a prediction's input-coverage status is a risk flag, not a confidence level.
- **Retrospective selection:** the simulation picks among alloys already reported, for one property and route, and its targets cluster in a few publications.
<!-- limitations:start -->
- **Group hold-out:** a random fifth of the composition groups form the test set; in `e_exp` one Hf-Nb-Ta-Ti-Zr group fills 81.2% of its 64 test records, so `e_exp` is read from CV only (protocol 2.3 turns such splits into exploratory CV).
- **`uts_t` and `elong_t` are indicative only:** `uts_t` only +13.4% better than the strongest control (mean), CV R² 0.18; `elong_t` CV R² 0.16.
<!-- limitations:end -->

## Quick start

Python 3.11 or newer, from the repository root (CSV mode, no database needed). The first line installs the exact versions pinned for Python 3.14, the environment of the committed results; on another Python version, install from the version ranges instead: `pip install -e ".[bo]" -r requirements-dev.txt`.

```bash
pip install -r requirements-bo.txt -r requirements-dev.txt && pip install -e ".[bo]"
python -m mpeaml.run_all --config configs/fast.yaml --tasks e_exp     # smoke test, a few minutes
python -m mpeaml.run_all --notebooks                                  # full pipeline, about 2 hours
python -m mpeaml.predict --input examples/new_alloys.csv              # predictions with input-coverage status
```

Docker, the environment of the committed results: `docker compose build && docker compose run --rm app`. Some BO and diagnostic values can differ between machines, even in this image; so far, the selected models and their metrics have not ([details](docs/development.md#environment-of-the-committed-results)). Tests, PostgreSQL mode and how results are produced: [docs/development.md](docs/development.md); why each rule exists: [docs/design_decisions.md](docs/design_decisions.md).

## How this was built

I set the problem, the validation method and the hypothesis library myself, and wrote the code and the text of this repository together with Claude Code. I checked every output myself and also asked Claude to criticize the results and this README. Which criticism to act on was my call, and every change I made after seeing results is logged in [docs/audit.md](docs/audit.md). The history starts with a staged import on 2026-12-02, and the repository was re-created on 2026-12-07, so the commits show the order in which I recorded rules and results after the import, not independent proof of when each was written ([details](docs/audit.md#fixed-before-testing)).

## Data, license and citation

Data: Borg, C. K. H. et al. *Expanded dataset of mechanical properties and observed phases of multi-principal element alloys.* Scientific Data 7, 430 (2020), https://doi.org/10.1038/s41597-020-00768-9. `python -m mpeaml.fetch` downloads `MPEA_dataset.csv` from [CitrineInformatics/MPEA_dataset](https://github.com/CitrineInformatics/MPEA_dataset) (Apache-2.0) at a pinned commit and checks its sha256; the data is not redistributed here. Code: MIT ([LICENSE](LICENSE)); reports, figures and model cards are derived from the data and cite it. Please cite the dataset paper when you use the data, and this repository as in [CITATION.cff](CITATION.cff).
