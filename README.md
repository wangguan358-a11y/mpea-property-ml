# MPEA Property ML — leakage-aware small-data models for high-entropy alloy properties

**English** · [日本語](README-日本語.md)

Predicts six mechanical properties of multi-principal element alloys from composition, processing route and test conditions, and scores every model the way a new alloy would meet it: compositions never seen in training, a test set opened once, and a simple baseline to beat.

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

> Personal technical project using public data only. Not affiliated with any employer. Code, reports and notebooks are in English; this page also has a [Japanese version](README-日本語.md).

## Summary

- **What:** six mechanical properties of high-entropy alloys, predicted from composition, processing route and test conditions: about 1,500 public literature records, scored only on compositions the models never saw.
- **Finding 1: the split decides what you believe.** Random folds flatter some properties, and alloys from publications the model has not seen are harder: grouping by publication raises the CV error above composition grouping for 5 of 6 properties, grouping by composition and publication for 6 of 6 ([Figure 2](#2-how-the-split-choice-changes-the-estimate)). The ratios are single estimates without an uncertainty interval. Published random-split scores need reading with that in mind.
- **Finding 2: what is usable and what is not.** Hardness and yield strength are usable: their errors sit well below the mean baseline in CV and on the test set (no ranking metric is reported, so this is an error estimate, not a ranking guarantee); high-temperature yield strength is usable too, but only from a measured room-temperature value of the same alloy state. Tensile strength and elongation beat the baseline but stay indicative: the inputs lack grain size and heat treatment, so the gap points at the data more than at the model. Young's modulus beats the rule of mixtures in cross-validation, but on few development records, and one composition group makes up most of its test set, so only the CV estimate is read, with caution (Reading column of [Key results](#key-results); [Limitations](#limitations)).
<!-- bo_finding:start -->
- **Finding 3: A GP surrogate pays off here; exploration is not shown.** In a retrospective simulation on cast-alloy hardness (226 literature compositions, the top 5% as targets), a GP surrogate found on average 8.50 targets within 50 experiments with qLogNEI and 9.33 by always picking the highest prediction, against 2.80 for random selection; paired by seed (30 seeds), GP + qLogNEI found more than random selection for 30. Of the domain rules added after the results had been seen, the Al-first rule found 6.40, and GP + qLogNEI found more than it for 28 seeds; the low-VEC rule found 0.73, fewer than random selection, so it is no real comparison ([Limitations](#limitations)). Exploration added nothing on top: picking the highest prediction found more than qLogNEI for 17 seeds and fewer for 6 ([Figure 4](#4-retrospective-bayesian-optimization)). A check added after the results had been seen: an untuned Extra Trees, refitted at each step and picking its highest prediction, found 7.17 against 9.33 for the GP mean; the GP mean found more for 26 seeds and fewer for 2, so the gain is specific to the GP. A second check: the 12 targets come from 8 publications: GP + qLogNEI found targets in 4.97 of them on average, random selection in 2.50, and GP + qLogNEI reached more than random selection for 28 seeds, so its advantage reaches beyond neighbours from the same publication. Added after these results had been seen: GP + qLogNEI reached fewer target publications (4.97 on average) than GP mean 6.13, Extra Trees mean (post-hoc) 5.50, Al-first rule (post-hoc) 5.10, so this verdict compares it with random selection only.
<!-- bo_finding:end -->
- **Why it carries over:** group by whatever repeats (composition, batch, formulation), beat a physics or reference baseline, fix the rules before the test set, flag every prediction's input coverage. Industrial materials and formulation data are just as small and clustered, and the same workflow applies to them directly.
- **Start here:** [Key results](#key-results) → [Figure 2](#2-how-the-split-choice-changes-the-estimate) → the author's reading at the end of [What the models learned](#what-the-models-learned).

## Why this much process for about 1,500 records

Small, clustered literature data make it easy to fool yourself; each rule below closes one specific way of doing so.

- **Composition-grouped validation.** One alloy appears in many records (temperature series, repeats across papers), so random folds reward memorizing alloys. Records of one composition never sit on both sides of a split, so the scores estimate accuracy on unseen compositions; [Figure 2](#2-how-the-split-choice-changes-the-estimate) shows how much a random split would flatter some tasks.
- **Rules fixed before the test set.** Dozens of model × target × feature-set combinations are compared on a few hundred composition groups, so the best CV score is partly luck. Nested grouped CV picks one configuration, the pass/fail check was written down beforehand, and the test set scores that single choice once.
- **A baseline to beat, with physics inside.** An R² of 0.7 means little until a model beats the mean or a reference value, so every score is shown next to its baseline. Young's modulus is learned as the residual on the rule of mixtures, high-temperature yield strength as the ratio to the room-temperature value.
- **Reasons only where expected in advance.** Importance plots invite after-the-fact stories; a physical reason is offered only when an effect's direction matches what the literature predicts, written down before the results were read.
- **No measured phases as inputs.** The observed FCC/BCC phase is an outcome unknown at design time, so it only describes the data.
- **Traceable outputs.** The README, reports and notebooks are regenerated from saved results and name the run they came from; a step refuses to mix results from different runs or rule versions.

## Key results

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

For `ys_ht`, the baseline in the table is the room-temperature value itself, which any model of the ratio beats easily; the stronger control, the room-temperature value scaled by the mean development ratio, and the improvement over it are in [Post-hoc additions](#post-hoc-additions-after-review). The Reading column uses that stronger control.

## Compared with published work

<!-- literature:start -->
| Study | Data | Validation | Reported | This project, same property (composition-grouped CV) |
|---|---|---|---|---|
| [Berry et al. 2024](https://doi.org/10.1002/adem.202302064) | Gorsse et al. compilation, 370 alloys; missing hardness converted from yield strength where possible, the rest set to the dataset mean | random 5-fold CV | random forest: MAE 66.1 HV, R² 0.74 | `hv`: CV MAE 72.0 ± 14.0 HV, R² 0.70 ± 0.09; random KFold ×1.00 |
| [Giles et al. 2022](https://doi.org/10.1038/s41524-022-00926-0) | Couzinié et al. refractory alloys, compression only: 284 yield strengths across test temperatures | random 5-fold CV repeated 1,000×; descriptors and hyperparameters chosen on the same CV | random forest: MAE 118 MPa, R² 0.895 | `ys`: CV MAE 230 ± 30.5 MPa, R² 0.69 ± 0.06; compression records only: MAE 217 MPa (582 out-of-fold predictions); random KFold ×0.79 |

Data, scope and splits differ, so this is context, not a ranking. Random folds put records of one alloy (a temperature series, or repeats from several papers) on both sides of a split. On this data, the CV MAE with random KFold relative to composition-grouped CV is `hv` ×1.00, `ys` ×0.79, so a published random-split error is optimistic for `ys` and close to fair for `hv`. Neither study held out whole publications; here that ratio is `hv` ×1.50, `ys` ×1.29 (Figure 2).
<!-- literature:end -->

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

**Author's reading** (numbers live in the generated blocks above):

- **Act on first: cast hardness with a GP-guided experiment loop.** As-cast alloys carry the least processing history that the inputs cannot describe, an arc-melted button can be Vickers-tested within a day, and the BO surrogate leans on VEC and melting temperature, the descriptors that also carry the hardness model. In the simulation the GP beat random selection and the Al-first rule (the low-VEC rule is no real comparison; see [Limitations](#limitations)). Picking by the GP mean did at least as well as qLogNEI, so a loop that tests the highest prediction next is the place to start.
- **Test next: does the Δχ signal in hardness come from ordered and intermetallic phases (B2, L1₂, σ, Laves) rather than solid-solution strengthening?** Δχ, VEC and δ move together across the literature alloys, so importance cannot separate them. Alloy pairs at near-constant VEC and δ but different Δχ, with phase fractions from XRD and SEM-BSE/EDS and superlattice reflections in TEM-SAED, would separate them: hardness tracking the ordered-phase fraction supports the hypothesis, hardness rising in a single-phase solid solution refutes it.
- **The largest errors point at the data.** Tensile strength: Al0.3CoCrFeNi appears in cast, annealed and cold-rolled-and-annealed states whose strength differs through Hall–Petch and L1₂/B2 precipitation, yet one processing label covers them, so grain size and ageing conditions are the inputs to add first. Young's modulus: one Ni-rich FCC group is recorded below the modulus of every constituent element (likely a tensile-curve slope taken without an extensometer, which picks up machine compliance) and drives the negative test R² on a test set otherwise made of one alloy's temperature series. These records stay as published because the test set was fixed before any result was read; they are the first candidates for a data-quality check.

## Post-hoc additions (after review)

<!-- posthoc:start -->
Added on 2026-12-05 after a review, with every result above already seen. The rules were written first in [docs/design_decisions.md](docs/design_decisions.md#post-hoc-additions-2026-12-05); details in [reports/06_posthoc.md](reports/06_posthoc.md). None of it changes the split, the selection or the check.

- **Reading column.** Did not pass the check → not shown; the largest composition group holds more than 40% of the test records → CV only; the test MAE beats the strongest control by less than 20%, or the CV R² is below 0.3 → indicative; otherwise → usable.
- **`ys_ht` against a scaled reference.** The room-temperature value × the mean development ratio (0.462) gives CV MAE 291 ± 49.2 and test MAE 281 MPa; the selected model improves on it by +62.5% in CV and +51.5% on the test set; the best `direct` model, which does not learn the ratio (the room-temperature value is still one of its inputs), has CV MAE 137 ± 24.5.
- **BO against domain rules.** Two rules start from the same initial designs and then pick the highest Al atomic fraction or the lowest VEC first; the mean numbers found are in the results above. Paired by seed: Al-first rule (post-hoc) minus GP + qLogNEI: d > 0 / = 0 / < 0 for 0 / 2 / 28 seeds; low-VEC rule (post-hoc) minus GP + qLogNEI: d > 0 / = 0 / < 0 for 0 / 0 / 30 seeds. Seeds whose initial design already held a target: 16/30.
- **Two checks of the BO result.** After a second review the same day, an untuned Extra Trees, refitted at each step, picks its highest prediction from the same initial designs, and each campaign also counts the publications in which it found targets; the verdicts are in Finding 3. Targets found from a publication in which a target had already been found, on average: GP + qLogNEI 3.47, random 0.23, Extra Trees mean (post-hoc) 1.60.
- **`hv` records without a test temperature.** 60 records (15 publications) are excluded only because their test temperature is blank. Added as room temperature after removing those whose composition is in a test group (55 added), the locked scheme gives CV MAE 72.7 ± 13.9 (main result 72.0 ± 14.0). The default (`missing_temperature_as_rt: {}`) stays until the sources are checked.
<!-- posthoc:end -->

## Quick start

Python 3.11 or newer, from the repository root; CSV mode, the default, needs no database. With the pinned requirements on Python 3.14, the committed results come out exactly on Windows, where they were made; on Linux, Docker included, every number comes out the same except those of the BO step that depend on the GP (its GP strategies and the comparisons with them), which differ in the last digits ([details](docs/development.md#environment-of-the-committed-results)). Elsewhere use `pip install -e ".[bo]" -r requirements-dev.txt`.

```bash
pip install -r requirements-bo.txt -r requirements-dev.txt && pip install -e ".[bo]"
python -m mpeaml.run_all --notebooks                                  # full pipeline, 2–10 h (train dominates)
python -m mpeaml.run_all --config configs/fast.yaml --tasks e_exp     # smoke test, a few minutes
pytest -m "not db"                                                    # unit tests and a fast end-to-end run
python -m mpeaml.predict --input examples/new_alloys.csv              # predictions with input-coverage status
```

**With Docker** (no local Python; outputs go to `docker-out/`, apart from the committed results):

```bash
docker compose build                                    # once
docker compose run --rm app                             # fast pipeline (configs/fast.yaml), every task, about 8 min in CI
docker compose run --rm app python -m mpeaml.run_all    # production config, hours; then diff -r docker-out/reports reports
```

PostgreSQL mode exists to show a schema-first data layer (constraints, quality-check views, the queries `prepare` reads through); it feeds the models byte-identical inputs to CSV mode. Optional extras, PostgreSQL mode, Docker and how committed results are produced: [docs/development.md](docs/development.md); design decisions: [docs/design_decisions.md](docs/design_decisions.md). `rt_ys` in `examples/new_alloys.csv` is illustrative, not measured.

## Limitations

- **Literature data.** Systematic differences between laboratories; processing reduced to five categories without grain size or heat treatment; 3d-transition-metal and refractory families dominate, and test type tracks the family (refractory alloys are mostly compression-tested).
- **Internal hold-out only.** The test set comes from the same dataset; predictions are not measurements, and the input-coverage status is a risk flag, not a confidence level.
- **`ys_ht` needs a measured room-temperature value.** High-temperature yield strength takes the measured room-temperature yield strength of the same alloy state as an input: it extrapolates a known room-temperature value to high temperature and is not a design-stage prediction.
- **Importance is not causation.** Effect directions describe the fitted models; the reasons offered are hypotheses.
- **Retrospective BO.** It chooses among alloys already reported, a small and selectively reported pool rather than continuous compositions, for one dataset, property and processing route. The targets cluster in a few publications, several from the same one, so a surrogate that has found one target finds its neighbours from the same paper easily; Finding 3 therefore also counts the publications in which targets were found. Of the two domain rules, only the Al-first rule is a real comparison: the low-VEC rule, a relation from the 3d transition-metal alloys, points at soft alloys built mainly from Ti, Zr, Hf, Nb, Ta, Sc and Y, while the hardest cast alloys of the pool sit at intermediate VEC.
<!-- limitations:start -->
- **Hold-out by groups, not records.** The test set takes a fifth of the composition groups at random, by the same rule for every task. Group sizes are uneven, so one group can dominate a small test set. `e_exp` has 45 development / 64 test records, and its largest composition group (Hf-Nb-Ta-Ti-Zr, 52 records) fell into the test set, 81.2% of it: the test R² there describes that group more than the property, so read `e_exp` from the grouped CV. The split was fixed before any model was trained and is left as drawn; a later protocol version will draw the hold-out stratified by group size.
- **Indicative (post-hoc reading).** `uts_t` beats its baseline, but its test MAE (218 MPa) is only +13.4% better than the strongest control (mean, 252 MPa), short of 20%; and its CV R² (0.18) is below 0.3: treat its predictions as indicative only. This does not change the check.
- **Indicative (post-hoc reading).** `elong_t` beats its baseline, but its CV R² (0.16) is below 0.3: treat its predictions as indicative only. This does not change the check.
<!-- limitations:end -->

## How this was built

I defined the question, the validation protocol (composition grouping, nested CV, the baseline check fixed before testing), the hypothesis library and the reading of the results, and wrote the specification the code follows. The code was written with an AI coding assistant (Claude Code) from that specification; I reviewed it, ran the pipeline and checked the outputs. The public history starts with a staged import on 2026-12-02, so the commits alone do not show that the protocol came before the test results: the settings fixed in advance are in configs/default.yaml, and later additions are logged (bo.change_log, reports/06_posthoc.md).

## Repository layout

`src/mpeaml/` pipeline steps (`python -m mpeaml.<step>`) · `configs/` production and smoke-test settings · `reports/`, `figures/`, `notebooks/` generated outputs · `docs/` design decisions and development notes · `tests/`, `db/`, `examples/`. Run-time folders (`data/`, `runs/`, `models/`, `predictions/`, `docker-out/`) are never committed; full tree: [docs/development.md](docs/development.md#repository-layout).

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
