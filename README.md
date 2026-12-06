# MPEA Property ML — leakage-aware small-data models for high-entropy alloy properties

**English** · [日本語](README-日本語.md) · [![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Predicts six mechanical properties of multi-principal element alloys from composition, processing route and test conditions (about 1,500 public literature records), scored only on compositions the models never saw, against the best trivial prediction. A personal project on public data, not affiliated with any employer.

## Findings

- **Finding 1: the split decides what you believe.** Random folds flatter some properties (CV error ×0.77–1.00 of composition-grouped CV), and alloys from publications the model has not seen are harder still (×1.03–1.60 when grouping by composition and publication, 6 of 6 properties), so a random-split score from the literature can understate the error on a new alloy ([Figure 1](#1-how-the-split-choice-changes-the-estimate)).
- **Finding 2: hardness and yield strength are usable, tensile properties not yet.** Hardness and yield strength cut the error of the best trivial prediction by more than half on unseen compositions and keep the ranking (test Spearman ρ RHO_HV and RHO_YS); high-temperature yield strength does too, but only extrapolated from a measured room-temperature value. Tensile strength and elongation stay indicative (the inputs lack grain size and heat treatment), and Young's modulus is read from CV only, because one alloy fills 81% of its test set.
<!-- bo_finding:start -->
- **Finding 3: A GP surrogate pays off here; exploration is not shown.** In a retrospective simulation on cast-alloy hardness (226 literature compositions, the top 5% as targets), a GP surrogate found on average 8.50 targets within 50 experiments with qLogNEI and 9.33 by always picking the highest prediction, against 2.80 for random selection; paired by seed (30 seeds), GP + qLogNEI found more than random selection for 30. Of the domain rules added after the results had been seen, the Al-first rule found 6.40, and GP + qLogNEI found more than it for 28 seeds; the low-VEC rule found 0.73, fewer than random selection, so it is no real comparison ([Limitations](#limitations)). Exploration added nothing on top: picking the highest prediction found more than qLogNEI for 17 seeds and fewer for 6 ([Figure 4](#4-retrospective-bayesian-optimization)). A check added after the results had been seen: an untuned Extra Trees, refitted at each step and picking its highest prediction, found 7.17 against 9.33 for the GP mean; the GP mean found more for 26 seeds and fewer for 2, so the gain is specific to the GP. A second check: the 12 targets come from 8 publications: GP + qLogNEI found targets in 4.97 of them on average, random selection in 2.50, and GP + qLogNEI reached more than random selection for 28 seeds, so its advantage reaches beyond neighbours from the same publication. Added after these results had been seen: GP + qLogNEI reached fewer target publications (4.97 on average) than GP mean 6.13, Extra Trees mean (post-hoc) 5.50, Al-first rule (post-hoc) 5.10, so this verdict compares it with random selection only.
<!-- bo_finding:end -->

## Results

<!-- results:start -->
| Property | Task (unit) | Records / groups | Final model | CV MAE ± SD | CV R² | Test MAE | Test R² | Baseline MAE | Improvement | Beats baseline (check fixed before testing) | Reading (post-hoc) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Vickers hardness | `hv` (HV) | 365 / 286 | Extra Trees (direct, engineered features) | 72.0 ± 14.0 | 0.70 ± 0.09 | 69.1 | 0.67 | 163 (mean) | +57.6% | yes | usable |
| Yield strength | `ys` (MPa) | 1034 / 388 | Extra Trees (direct, original features) | 230 ± 30.5 | 0.69 ± 0.06 | 182 | 0.76 | 415 (mean) | +56.1% | yes | usable |
| Tensile strength | `uts_t` (MPa) | 288 / 98 | GP (direct, original features) | 223 ± 27.2 | 0.18 ± 0.15 | 218 | -0.29 | 252 (mean) | +13.4% | yes | indicative |
| Elongation | `elong_t` (%) | 284 / 83 | LightGBM untuned (direct, engineered features) | 16.8 ± 3.11 | 0.16 ± 0.24 | 12.5 | 0.13 | 18.7 (mean) | +33.1% | yes | indicative |
| High-temperature yield strength | `ys_ht` (MPa) | 285 / 83 | Extra Trees (ratio to room-temperature value, grouped features) | 109 ± 19.4 | 0.78 ± 0.09 | 136 | 0.70 | 690 (room-temperature value) | +80.3% | yes | usable |
| Young’s modulus | `e_exp` (GPa) | 109 / 50 | Extra Trees (residual on physics baseline, original features) | 23.2 ± 7.35 | 0.45 ± 0.43 | 16.2 | -1.28 | 35.0 (physics baseline) | +53.6% | yes | CV only |

**Final model**: model, target mode and feature set fixed by composition-grouped CV before the test set was opened. **Baseline**: the development mean, or a reference value (the room-temperature yield strength of the same alloy state for `ys_ht`; the rule-of-mixtures modulus for `e_exp`). **CV**: mean ± SD over composition-grouped outer folds (5 repeats × 5 folds); R² is descriptive, selection uses MAE. **Beats baseline (check fixed before testing)**: more than 2% better than the baseline in CV, test MAE below the baseline's, every reproducibility check passed. **Reading (post-hoc)**: a report rule added on 2026-12-05 after the results had been seen; it does not change the check (see Post-hoc additions below). A negative test R² (`uts_t`, `e_exp`) means the squared error exceeds the spread of that test set's values, although the MAE beats the baseline. Units differ by task; the test set is an internal hold-out used once, not prospective validation.

**Test MAE below CV MAE**: `hv` (test 69.1 vs CV 72.0; baseline MAE 163 on the test set vs 161 in CV), `ys` (test 182 vs CV 230; baseline MAE 415 on the test set vs 484 in CV), `uts_t` (test 218 vs CV 223; baseline MAE 252 on the test set vs 258 in CV), `elong_t` (test 12.5 vs CV 16.8; baseline MAE 18.7 on the test set vs 21.3 in CV), `e_exp` (test 16.2 vs CV 23.2; baseline MAE 35.0 on the test set vs 35.8 in CV). For `ys`, `uts_t`, `elong_t`, `e_exp` the test set is easier for the baseline too (its baseline MAE is smaller there), and the final model is trained on all development records, while each CV fit sees 4/5 of them.

**Retrospective Bayesian optimization**: among 226 literature compositions (`hv`, processing = CAST), the top 5% (12) are the targets. Found within 50 experiments, mean of 30 seeds: random 2.80, GP mean 9.33, GP + qLogNEI 8.50, Al-first rule (post-hoc) 6.40, low-VEC rule (post-hoc) 0.73, Extra Trees mean (post-hoc) 7.17 (analytic expectation for random 2.65). GP + qLogNEI matched random selection's 50-experiment yield after 19.

_Generated by `python -m mpeaml.report --update-readme` from run `20261205T132844Z` (code `8a1cde1`, config `default`, [spec_version](docs/development.md#spec_version) `2.2`), 2026-12-06. All identifiers: [reports/summary.md](reports/summary.md)._
<!-- results:end -->

## Figures

<!-- figures:start -->
### 1. Predicted vs measured

![Predicted vs measured for the six final models](figures/readme/fig5_parity.png)

Filled points: held-out test set; hollow points: development out-of-fold predictions; dashed line: y = x. Extreme alloys are pulled towards the middle.

### 2. How the split choice changes the estimate

![CV MAE of each split method relative to composition-grouped CV](figures/readme/fig1_split_sensitivity.png)

CV MAE of each alternative split divided by that of the composition-grouped CV used for selection (line at 1.0). Random KFold, which lets records of one composition sit on both sides, gives 0.77–1.00× (`ys_ht` 0.77, `ys` 0.79, `uts_t` 0.83, `elong_t` 0.88, `e_exp` 1.00, `hv` 1.00): the leak flatters some tasks and hardly others. Alloys from unseen publications are harder: grouping by publication (`doi`) 0.97–1.52× (5 of 6 tasks above 1); by composition and publication (`comp_key+doi`) 1.03–1.60× (6 of 6). Random KFold is a counterexample only, never used for selection.

### 3. Physics baseline (Young's modulus)

![Young's modulus: rule of mixtures vs the final model](figures/readme/fig3_physics_baseline.png)

`e_exp` test records against the rule of mixtures (a) and the final model (b); (c) CV MAE of the physics baseline, the best `direct` model and the best models that learn the residual or ratio to it.

### 4. Retrospective Bayesian optimization

![Targets found and best value so far by selection strategy](figures/readme/fig4_bo_retrospective.png)

Cast-alloy hardness records as a fixed candidate pool: from the same random start, each campaign picks one composition at a time — at random, by the highest GP prediction, by qLogNEI (the expected improvement over the best so far), or by one of two domain rules added post-hoc (highest Al fraction first, lowest VEC first) — and counts the hardest compositions found (a; dashed: analytic expectation for random) and the best value so far (b).

Outer-fold box plots of every compared configuration: [reports/02_model_selection.md](reports/02_model_selection.md).
<!-- figures:end -->

## What the models learned

<!-- learned:start -->
Permutation importance on the development folds (MAE increase when a column or a family of columns is shuffled; 5 folds × 10 shuffles) and effect directions (ALE) of the final model. Only families and columns with mean − SD > 0 count, and a physical reason is given only when the direction matches the effect expected from the literature, written down before the results were read.

| Task | Column families that matter, largest first | Top columns in the expected direction: possible reason (hypothesis) |
|---|---|---|
| `hv` | descriptors > element fractions > category fractions > processing | `d_dchi` (↑): ordered phases and intermetallics; `processing` (POWDER > OTHER > WROUGHT > ANNEAL > CAST): cold work, fine grains, oxide dispersions |
| `ys` | test conditions > element fractions > processing | `test_type` (C > T): marks the refractory BCC family, not the test method; `processing` (POWDER > WROUGHT > OTHER > ANNEAL > CAST): cold work, fine grains, precipitates |
| `uts_t` | element fractions | none of the top columns |
| `elong_t` | descriptors > category fractions > element fractions | none of the top columns |
| `ys_ht` | test conditions > descriptors > category fractions > processing | `d_homologous_t` (↓), `test_temperature` (↓): thermally activated glide; diffusion above about 0.5 Tm; `processing` (CAST > ANNEAL > OTHER > POWDER > WROUGHT): cold-worked and fine-grained states soften more |
| `e_exp` | element fractions > processing > the reference value base_y | `processing` (WROUGHT > POWDER > CAST): texture and porosity |

All reasons are hypotheses, not conclusions; testing them would need phase or microstructure data, or experiments. Values, the remaining columns and the caveats per task: [reports/03_evaluation.md](reports/03_evaluation.md).
<!-- learned:end -->

**Author's reading:**

- **Act on first: a small closed loop on cast hardness that tests the GP ranking against the Al-first rule.** As-cast alloys carry the least processing history the inputs cannot describe, and an arc-melted button can be Vickers-tested within a day. The simulation does not show that the GP beats a metallurgist's rule: it found more targets, mostly neighbours from the same papers, and the Al rule reached the hardest alloys first. A first round of about ten alloys, half picked by the GP's highest prediction and half by the Al rule, would settle exactly that in about a week of melting and indentation.
- **Test next: what VEC and Δχ stand for in hardness.** VEC ranks first but acts non-monotonically: the median hardness of cast alloys peaks at VEC 6–7 (655 HV), mostly 3d-transition-metal alloys recorded as BCC/B2 with Laves or other secondary phases, against 396 HV at VEC ≤ 5 (mainly BCC refractory alloys) and 231 HV above 8 (FCC wherever a single phase is recorded); an observation from the recorded phases, made after the results and not in the hypothesis library. Δχ, VEC and δ move together across the literature alloys, so alloy pairs at near-constant VEC and δ but different Δχ, with phase fractions from XRD and SEM-BSE/EDS, would tell whether hardness tracks ordered and intermetallic phases (B2, L1₂, σ, Laves) rather than solid-solution strengthening.
- **The largest errors point at the data.** Tensile strength: Al0.3CoCrFeNi appears in cast, annealed and cold-rolled-and-annealed states that one processing label covers, so grain size and ageing conditions are the inputs to add first. Young's modulus: a Ni-rich FCC group is recorded below the modulus of every constituent element (likely a tensile-curve slope taken without an extensometer), and the hardest hardness record, Al1Co1Cr1Ni1 at 1183 HV labelled as cast, is to be checked against its paper. These records stay as published because the test set was fixed before any result was read ([data-quality list](docs/audit.md#data-quality-questions-raised-by-the-results)).

## Compared with published work

<!-- literature:start -->
| Study | Data | Validation | Reported | This project, same property (composition-grouped CV) |
|---|---|---|---|---|
| [Berry et al. 2024](https://doi.org/10.1002/adem.202302064) | Gorsse et al. compilation, 370 alloys; missing hardness converted from yield strength where possible, the rest set to the dataset mean | random 5-fold CV | random forest: MAE 66.1 HV, R² 0.74 | `hv`: CV MAE 72.0 ± 14.0 HV, R² 0.70 ± 0.09; random KFold ×1.00 |
| [Giles et al. 2022](https://doi.org/10.1038/s41524-022-00926-0) | Couzinié et al. refractory alloys, compression only: 284 yield strengths across test temperatures | random 5-fold CV repeated 1,000×; descriptors and hyperparameters chosen on the same CV | random forest: MAE 118 MPa, R² 0.895 | `ys`: CV MAE 230 ± 30.5 MPa, R² 0.69 ± 0.06; compression records only: MAE 217 MPa (582 out-of-fold predictions); random KFold ×0.79 |

Data, scope and splits differ, so this is context, not a ranking. Random folds put records of one alloy (a temperature series, or repeats from several papers) on both sides of a split. On this data, the CV MAE with random KFold relative to composition-grouped CV is `hv` ×1.00, `ys` ×0.79, so a published random-split error is optimistic for `ys` and close to fair for `hv`. Neither study held out whole publications; here that ratio is `hv` ×1.50, `ys` ×1.29 (Figure 2).
<!-- literature:end -->

## Limitations

- **Literature data:** systematic differences between laboratories; processing reduced to five categories without grain size or heat treatment; 3d-transition-metal and refractory families dominate, and test type tracks the family.
- **Internal hold-out only:** the test set comes from the same dataset, and the input-coverage status of a prediction is a risk flag, not a confidence level.
- **Retrospective selection:** the simulation chooses among alloys already reported, a small and selectively reported pool, for one property and processing route; its targets cluster in a few publications.
<!-- limitations:start -->
- **Hold-out by groups, not records.** The test set takes a fifth of the composition groups at random, by the same rule for every task. Group sizes are uneven, so one group can dominate a small test set. `e_exp` has 45 development / 64 test records, and its largest composition group (Hf-Nb-Ta-Ti-Zr, 52 records) fell into the test set, 81.2% of it: the test R² there describes that group more than the property, so read `e_exp` from the grouped CV. The split was fixed before any model was trained and is left as drawn; a later protocol version will draw the hold-out stratified by group size.
- **Indicative (post-hoc reading).** `uts_t` beats its baseline, but its test MAE (218 MPa) is only +13.4% better than the strongest control (mean, 252 MPa), short of 20%; and its CV R² (0.18) is below 0.3: treat its predictions as indicative only. This does not change the check.
- **Indicative (post-hoc reading).** `elong_t` beats its baseline, but its CV R² (0.16) is below 0.3: treat its predictions as indicative only. This does not change the check.
<!-- limitations:end -->

## Quick start

Python 3.11 or newer, from the repository root; CSV mode, the default, needs no database.

```bash
pip install -r requirements-bo.txt -r requirements-dev.txt && pip install -e ".[bo]"
python -m mpeaml.run_all --config configs/fast.yaml --tasks e_exp     # smoke test, a few minutes
python -m mpeaml.run_all --notebooks                                  # full pipeline, hours (train dominates)
python -m mpeaml.predict --input examples/new_alloys.csv              # predictions with input-coverage status
```

Without local Python: `docker compose build && docker compose run --rm app` (fast pipeline in Docker, the environment of the committed results). Numbers of the GP strategies can differ in the last digits across platforms. Tests, PostgreSQL mode and how committed results are produced: [docs/development.md](docs/development.md); why each rule exists: [docs/design_decisions.md](docs/design_decisions.md).

## How this was built

I defined the question, the validation protocol and the hypothesis library, and wrote the specification the code follows; the code was written with an AI coding assistant (Claude Code), and I checked it, ran the pipeline and verified the outputs. I also used the assistant as a critical reviewer of the results and the README; which criticism to act on was my decision, and every change made after results had been seen is logged with that fact ([docs/audit.md](docs/audit.md)). The public history starts with a staged import on 2026-12-02, so the commits show the order of rules and results for every later addition, but not for the original protocol.

## Data and license

- **Data:** Borg, C. K. H. et al. *Expanded dataset of mechanical properties and observed phases of multi-principal element alloys.* Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9
- **Source and license:** `MPEA_dataset.csv` from [CitrineInformatics/MPEA_dataset](https://github.com/CitrineInformatics/MPEA_dataset), Apache-2.0, pinned to commit `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e` and verified by sha256. The data is not redistributed here; `python -m mpeaml.fetch` downloads it.
- **Code:** MIT (see [LICENSE](LICENSE)). Reports, figures and model cards are derived from the data and cite the source.

## Citation

Please cite the dataset paper above when you use the data. To cite this repository:

```bibtex
@misc{mpeaml,
  title        = {MPEA Property ML: leakage-aware small-data modeling of mechanical properties of multi-principal element alloys},
  author       = {Wang, Guan},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/wangguan358-a11y/mpea-property-ml}
}
```
