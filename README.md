# MPEA Property ML — leakage-aware small-data models for high-entropy alloy properties

**English** · [日本語](README-日本語.md) · [![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

**In short**

- **Realistic error estimates.** Models are scored on compositions they have never seen. Holding out whole publications as well raises the error by a further 11–45%, so random-split scores in the literature can be optimistic.
- **What is usable.** For hardness and yield strength the models cut the error of the best simple baseline by more than half; tensile strength and elongation are not yet reliable (the data lack grain size and heat treatment).
- **Choosing the next experiment.** In a retrospective simulation, a Gaussian-process ranking found over three times as many of the hardest alloys as random picking, but counted by source paper it beat a one-line rule ("highest Al first") by only about one paper.
- **Blind test on another laboratory's alloys (spec 2.2 model).** On 39 new refractory alloys the hardness error was 2.8× the cross-validation estimate, and the model beat copying the nearest known alloy by only 11%.

**Stack:** Python (pandas, scikit-learn, LightGBM, Optuna, BoTorch, pymatgen), optional PostgreSQL, Docker, pytest with GitHub Actions; written with Claude Code ([how](#how-this-was-built-and-checked)).

My background is in polymer formulation development, where data sets are small, measurements are noisy and every trial batch takes time. This project asks the same questions on public alloy data (about 1,500 literature records; six mechanical properties from composition, processing route and test conditions): how far can a model be trusted on a new composition or a new laboratory, and can it pick the next experiment better than a simple rule? A personal project, not affiliated with any employer.

## How this carries over to polymer formulation

| Here, for alloys | In formulation development |
|---|---|
| Records of one **composition** kept on one side of the split | Repeat batches of **one formulation**: on both sides, accuracy is overestimated |
| A **source publication** (one laboratory's materials and methods) | A **raw-material lot, production line or test laboratory**: a deployed model meets new ones (Finding 1) |
| **Processing route** (cast, wrought, …) | **Processing conditions** such as extrusion and molding |
| Residual and ratio models against the **rule of mixtures** or the **room-temperature value** | Models of the **change from a reference formulation** |
| Retrospective **candidate selection** | Deciding **which formulation to try next** with few trial batches |

## Findings

- **Finding 1: A new source costs more than a new composition.** A random split makes the error look up to 66% smaller than composition-grouped CV (×0.34–0.96; ×0.34 for Young's modulus, where one alloy holds almost half the records); holding out whole publications as well makes it 11–45% larger (×1.11–1.45, all six properties). Random-split scores from the literature can therefore understate the error on a new alloy ([Figure 1](#1-how-the-split-choice-changes-the-estimate)).
- **Finding 2: Within this database, hardness and yield strength are usable; tensile properties are not yet.** On unseen compositions both cut the error of the best simple baseline by more than half, and hardness keeps the ranking (Spearman ρ 0.87). Tensile strength and elongation stay indicative: the inputs lack grain size and heat treatment. Per-property numbers and caveats: [Results](#results).
- **Finding 3: A surrogate model beats random picking; counted by source paper, its lead over a simple rule is small.** Retrospective simulation: find the 12 hardest of 226 cast alloys within 50 experiments. GP ranking found 9.4 on average (30 seeds), a "highest Al first" rule 6.4, random picking 2.8; counted by source paper, 6.2 against the rule's 5.1. Exploration (qLogNEI) added nothing ([Figure 3](#3-retrospective-candidate-selection-finding-3)).
- **Finding 4: Another laboratory's alloys are much harder.** On 39 new as-cast refractory alloys from one independent laboratory (Detor et al. 2022), the unchanged spec 2.2 hardness model's error was 204 HV, 2.8× its CV error (72 HV). It still orders the alloys within the family (Spearman ρ 0.50) but beats copying the nearest known cast alloy by only 11%. Rules committed before the data were opened ([Figure 4](#4-external-validation-finding-4)). Not repeated for spec 2.3, which retrains the model.


<details>
<summary>Findings 3 and 4 in full: every number, interval and verdict, generated from the results</summary>

<!-- bo_finding:start -->
- **Finding 3: Ranking candidates with a surrogate model beats random picking; counted by source publication, its lead over a one-line metallurgical rule is small.** Retrospective simulation on cast-alloy hardness: 226 literature compositions, the top 12 as targets, 50 experiments, 30 seeds.
  - Targets found on average: always testing the GP's highest prediction 9.37, the highest-Al-first rule 6.40, random selection 2.80.
  - By source publication the lead over the Al rule shrinks to 1.0 or less (GP mean 6.13, Al-first rule 5.10, of 8). Judged by the median of the 30 seeds' best values, the Al-first rule reached the second-hardest alloy (1084 HV, a single record) first, by experiment 15 (GP + qLogNEI by experiment 24); the hardest value (1183 HV) was measured by nanoindentation, not Vickers, so it is left out of this comparison.
  - qLogNEI's exploration added nothing over the plain ranking (8.43 targets), so this supports a small closed-loop test, not a claim that Bayesian optimization pays off ([figure](figures/readme/fig3_selection_simulation.png), [details](reports/05_bo.md)).
<!-- bo_finding:end -->
<!-- external_finding:start -->
- **Finding 4: An independent laboratory, with the rules committed before the data were read.** 39 as-cast refractory alloys from one laboratory (Detor et al. 2022), predicted by the locked hardness model without retraining: MAE 204 HV (95% interval 152–258; composition-grouped CV 72.0 HV). The error is larger than the composition-grouped CV error, as Finding 1 predicts; it is above the error registered in advance from composition-and-publication grouping (107 HV).
  - The strongest trivial prediction was the value of the nearest known cast alloy (MAE 230 HV; model gain +11.3%, 95% interval +3.8% to +19.7%); the model improves on the strongest trivial prediction by less than 20%: indicative only.
  - The model ranks alloys within this one family (Spearman ρ 0.50, 95% interval 0.16–0.76; below the internal test's 0.88). Coverage flags marked the larger errors (Partial 249 HV, n=48; Strong 431 HV, n=26). [Figure](figures/readme/fig4_external_validation.png), [details](reports/07_external.md).

<!-- external_finding:end -->

</details>


## Results

<!-- results:start -->
| Property | Task (unit) | Final model | CV MAE ± SD | CV R² | Test MAE | Best simple baseline (MAE): CV / test | Gain over baseline: CV / test | Verdict |
|---|---|---|---|---|---|---|---|---|
| Vickers hardness | `hv` (HV) | Extra Trees | 78.5 ± 14.0 | 0.67 | 71.6 | mean 164 / mean 154 | +52.0% / +53.5% | usable |
| Yield strength | `ys` (MPa) | Extra Trees | 227 ± 28.3 | 0.67 | 192 | mean 470 / mean 472 | +51.7% / +59.2% | usable |
| Tensile strength | `uts_t` (MPa) | Extra Trees | 201 ± 32.3 | 0.13 | 262 | mean 242 / mean 308 | +16.9% / +15.0% | indicative |
| Elongation | `elong_t` (%) | RF | 16.6 ± 2.88 | 0.03 | 16.0 | mean 20.3 / mean 22.1 | +18.3% / +27.5% | indicative |
| High-temperature yield strength | `ys_ht` (MPa) | Extra Trees (ratio) | 125 ± 24.2 | 0.74 | 119 | scaled room-temperature value 302 / mean 233 | +58.7% / +49.2% | usable* |
| Young's modulus | `e_exp` (GPa) | LightGBM untuned (residual) | 29.5 ± 15.6 | -0.31 | 31.6 | rule of mixtures 40.1 / rule of mixtures 35.7 | +26.5% / +11.5% | indicative |

**Final model**: chosen by composition-grouped CV (5 repeats × 5 outer folds); the test set, an internal hold-out, was used once. **Best simple baseline**: the trivial prediction with the lowest error (the mean; the scaled room-temperature value for `ys_ht`; the rule of mixtures for `e_exp`), chosen separately in CV and on the test set; the gain is how far the model's MAE falls below it.

**Verdict** (spec 2.3; both parts fixed before the 2.3 run): the lower of the development and the test reading. Development: usable if the CV gain is at least 20%, indicative if above 0, otherwise not better than a simple baseline († the paired interval of the CV MAE difference holds 0). Test: CV only if one composition group holds over 40% of the test records (the development reading alone), indicative if the test gain is below 20% or the CV R² below 0.3, usable otherwise. Rules and record: [docs/audit.md](docs/audit.md).

\* `ys_ht` needs a measured room-temperature value of the same alloy state. Test MAE below CV MAE (`hv`, `ys`, `elong_t`, `ys_ht`): the final model is trained on all development records, and for `hv` the test set is easier for the mean too.

_Generated from run `20261216T061419Z` (code `f87b529`, config `default`, [spec_version](docs/development.md#spec_version) `2.3`), 2026-12-16; identifiers in [reports/summary.md](reports/summary.md)._
<!-- results:end -->

`LightGBM untuned`: fixed settings (`modeling.lgbm_untuned` in `configs/default.yaml`); tuning with Optuna inside nested CV improved on it by more than 2% only for `elong_t` (final model: RF), not for `e_exp`, so the simpler version was kept ([details](reports/02_model_selection.md)).

## Figures

<!-- figures:start -->
### 1. How the split choice changes the estimate

![CV MAE of each split method relative to composition-grouped CV](figures/readme/fig1_split_sensitivity.png)

CV MAE of each split divided by that of the composition-grouped CV used for selection (line at 1.0); random KFold, which puts records of one composition on both sides, is a counterexample, never used for selection.

### 2. Predicted vs measured

![Predicted vs measured for the 6 final models](figures/readme/fig2_parity.png)

Filled: held-out test set; hollow: development out-of-fold; dashed: y = x. What stands out: `hv`: the 905 HV test point (predicted 834) is Al1Cr1Fe1Mo1Ni1 (CAST, a single record).
<!-- figures:end -->

### 3. Retrospective candidate selection (Finding 3)

![Retrospective candidate selection: targets found and best value so far](figures/readme/fig3_selection_simulation.png)

(a) Top compositions found, mean over the 30 seeds; (b) best value found so far, median over the seeds. The dotted line is the pool maximum, 1183 HV, a nanoindentation value. Numbers: [reports/05_bo.md](reports/05_bo.md).

### 4. External validation (Finding 4)

![External validation: the hardness model on one laboratory's refractory alloys](figures/readme/fig4_external_validation.png)

(a) Filled: the 39 new compositions; hollow: the 42 that contain Ru, an element absent from the training data; cross: one composition already in the training data. The predictions stay in a narrow band: they order the alloys but miss the hardest. (b) MAE of the model and three simple baselines on the 39 (95% bootstrap intervals); dashed: composition-grouped CV; dotted: the 107 HV expected from composition-and-publication-grouped CV. Details: [reports/07_external.md](reports/07_external.md).

## What the models learned

Hardness depends most on composition descriptors: it peaks at an intermediate valence electron concentration (VEC near 6.2), rises with the electronegativity difference Δχ (possibly through ordered and intermetallic phases), and is higher for powder and wrought than for cast alloys. Yield strength falls with test temperature. A physical reason is given only where the direction matches what I wrote down before reading the results, and reasons are hypotheses, not conclusions.

<details>
<summary>Per-property table: column families, top columns and their effects</summary>

<!-- learned:start -->
Permutation importance on the 5 development folds (families first) and ALE directions of the final model; a reason is given only where the direction matches the hypothesis library written before the results were read.

| Task | Column families, largest first | Top columns and effect (possible reason where the direction is as expected) |
|---|---|---|
| `hv` | descriptors > element fractions > category fractions > processing | `d_vec` (peak near 6.15, non-monotonic; library direction not adopted); `d_dchi` (↑): ordered phases and intermetallics; `processing` (POWDER > OTHER > WROUGHT > ANNEAL > CAST): cold work, fine grains, oxide dispersions |
| `ys` | test conditions > descriptors > category fractions > processing | `d_homologous_t` (↓), `test_temperature` (↓): thermally activated glide; diffusion above about 0.5 Tm; `test_type` (C > T): marks the refractory BCC family, not the test method |
| `uts_t` | none clears mean − SD > 0 | `d_smix` (peak near 1.49, no library entry) |
| `elong_t` | category fractions > descriptors | `xcat_tm_3d` (↑, no library entry) |
| `ys_ht` | test conditions > descriptors > category fractions | `test_temperature` (↓), `d_homologous_t` (↓): thermally activated glide; diffusion above about 0.5 Tm |
| `e_exp` | element fractions | `x_Co` (↓, no library entry) |

Reasons are hypotheses, not conclusions. Values, other columns, the SHAP cross-check and caveats: [reports/03_evaluation.md](reports/03_evaluation.md).
<!-- learned:end -->

For `ys` the entry for test temperature was added before the 2.3 run, after its omission was noticed in the 2.2 results ([audit](docs/audit.md#protocol-23)).

</details>

## What I would test next

- **A small closed loop on cast hardness, GP ranking against the Al-first rule.** As-cast alloys carry the least processing history the inputs cannot describe, and about ten arc-melted alloys, half picked by each, can be melted and Vickers-tested in about a week. That gives a first answer, not a settled one, and it should start inside the alloy families the data already cover, not in new refractory systems (Finding 4).
- **What VEC and Δχ stand for in hardness.** Δχ, VEC and atomic-size mismatch move together across these alloys. Pairs at near-constant VEC and size mismatch but different Δχ, with phase fractions from XRD and SEM-BSE/EDS, would show whether hardness follows ordered and intermetallic phases (B2, L1₂, σ, Laves) rather than solid-solution strengthening.
- **The data before the model.** The largest errors of spec 2.2 pointed at records: Al0.3CoCrFeNi appears cast, annealed and cold-rolled-and-annealed under one processing label (grain size and heat treatment are the first inputs to add), a Ni-rich FCC group is recorded below the modulus of every constituent element, and the hardest record (1183 HV) is a nanoindentation value, not Vickers. They stay as published ([data-quality list](docs/audit.md#data-quality-questions-raised-by-the-results)).

## Compared with published work

Two published models report lower errors with random splits: Berry et al. 2024 for hardness (MAE 66.1 HV) and Giles et al. 2022 for yield strength (118 MPa). Data and scope differ, so this is context, not a ranking; here a random split alone makes the yield-strength error about a quarter smaller (×0.76) and the hardness error slightly smaller (×0.96).

<details>
<summary>Comparison table</summary>

<!-- literature:start -->
| Study | Data | Validation | Reported | This project (composition-grouped CV) |
|---|---|---|---|---|
| [Berry et al. 2024](https://doi.org/10.1002/adem.202302064) | Gorsse et al. compilation, 370 alloys (missing hardness converted or set to the mean) | random 5-fold CV | random forest: MAE 66.1 HV, R² 0.74 | `hv`: CV MAE 78.5 ± 14.0 HV, R² 0.67 ± 0.08 |
| [Giles et al. 2022](https://doi.org/10.1038/s41524-022-00926-0) | Couzinié et al. refractory alloys, 284 compression yield strengths | random 5-fold CV ×1,000, also used to choose descriptors and settings | random forest: MAE 118 MPa, R² 0.895 | `ys`: CV MAE 227 ± 28.3 MPa, R² 0.67 ± 0.09; compression records only: MAE 224 MPa (578 records) |

Data, scope and splits differ, so this is context, not a ranking. Here a random split gives `hv` ×0.96, `ys` ×0.76 of the grouped-CV error, so published random-split errors are optimistic for `ys` and close to fair for `hv`; holding out whole publications (grouping by publication alone) gives `hv` ×1.37, `ys` ×1.16.
<!-- literature:end -->

</details>

## Limitations

- **Literature data:** lab-to-lab differences; processing reduced to five categories without grain size or heat treatment; 3d-transition-metal and refractory families dominate.
- **Mostly an internal test:** the test set comes from the same database, and many test records share a publication with training records (`hv` 62 of 67, `ys` 148 of 192; [reports/01_data.md](reports/01_data.md)). Only hardness has an external test (Finding 4).
- **Retrospective selection:** the simulation picks among alloys already reported, for one property and route, and its targets cluster in a few publications.
<!-- joint_limitation:start -->
- **One model per property:** the predictions for one alloy are made separately. On 67 development compositions the errors of yield strength and elongation move in opposite directions (Spearman ρ -0.61): multiplying the two probabilities puts the chance of both reaching their medians at 27.1%; 13.1% did. In 14 of 220 pairs the predicted yield strength is above the predicted tensile strength, which is physically impossible ([reports/08_joint.md](reports/08_joint.md)).
<!-- joint_limitation:end -->
- **Coverage flags are warnings, not error bars:** on the internal test sets they did not consistently go with larger errors ([reports/03_evaluation.md](reports/03_evaluation.md)); on the external data they did (Finding 4).
<!-- limitations:start -->
- **Shared test list, drawn again:** every task uses one list of test composition groups, one group in five drawn from the record counts alone; alloys holding more than 8% of a task's records stay in development, so the most-studied alloys are not tested and the test scores describe less-studied ones. The list was drawn for spec 2.3 after the 2.2 results had been seen: 169 of its 192 test compositions (counted per task) were development data under 2.2, whose results shaped the rules and the feature hypotheses. The models are retrained, so nothing leaks directly, but it is not a new independent test. Only 14 (`yield_elongation`) and 15 (`yield_tensile`) compositions have both properties of a joint pair on the test side, so the joint evaluation rests mainly on its development side. The list separates compositions only, so alloys of one publication can still sit on both sides (Finding 1).
- **`uts_t`, `elong_t` and `e_exp` are indicative only:** `uts_t`: a CV gain of +16.9% over the best simple baseline (mean), a test gain of +15.0% over the best simple baseline (mean), CV R² 0.13; `elong_t`: a CV gain of +18.3% over the best simple baseline (mean), CV R² 0.03; `e_exp`: a test gain of +11.5% over the best simple baseline (rule of mixtures), CV R² -0.31.
<!-- limitations:end -->
<!-- external_limitation:start -->
- **External validation, one laboratory:** 82 as-cast refractory alloys and their hardness only, from one laboratory (Detor et al. 2022), so the intervals reflect the sampling of alloys, not the spread between laboratories; the file states no license on Figshare, so it is downloaded and checked by its hash here, not redistributed.
<!-- external_limitation:end -->

## How this was built and checked

- **Built with Claude Code.** I set the problem, the validation scheme and the hypotheses, and checked every output; the code and the text were written together with Claude Code, which I also asked to criticize the results and this README.
- **Fixed before testing:** the test set (a fifth of the composition groups, one list for every property, used once; drawn again for spec 2.3 after the 2.2 results), composition-grouped CV for every model choice, and the expected direction of each effect.
- **The main lesson:** the baseline check fixed in advance (beat the mean, or a physics reference, in CV and on the test set) was passed by all six tasks, so it could not tell a strong model from a weak one. In spec 2.2 the verdicts were added after the first results; for spec 2.3 the bar (20% better than the strongest simple prediction) went in before the run.
- **The external test was fixed in advance:** the model, the baselines and the verdict wording were committed before the external data were opened ([pull request #7](../../pull/7)).
- Every change made after results were seen is logged in [docs/audit.md](docs/audit.md), together with what the git history can and cannot show.
- **Earlier version:** the spec 2.2 results (a separate test draw for each property) stay at the tag [`spec-2.2`](../../tree/spec-2.2).

## Quick start

Python 3.11 or newer, from the repository root; CSV mode, no database needed.

```bash
pip install -e ".[bo]" -r requirements-dev.txt
python -m mpeaml.fetch && pytest -m slow                    # smoke test: the main steps end to end in a temporary folder, a few minutes
python -m mpeaml.run_all --notebooks                        # full pipeline, about 2 hours; replaces the committed reports/ and figures/
python -m mpeaml.predict --input examples/new_alloys.csv    # after the full pipeline: predictions with input-coverage status
```

`git checkout -- . && git clean -fd reports figures` restores the committed outputs. The exact environment of the committed results: `pip install -r requirements-bo.txt -r requirements-dev.txt && pip install -e ".[bo]"` on Python 3.14, or Docker (`docker compose build`, then `docker compose run --rm app python -m mpeaml.run_all`; outputs in `docker-out/`). Tests, PostgreSQL mode and differences between machines: [docs/development.md](docs/development.md); why each rule exists: [docs/design_decisions.md](docs/design_decisions.md).

## Data, license and citation

- **Data:** Borg, C. K. H. et al. *Expanded dataset of mechanical properties and observed phases of multi-principal element alloys.* Scientific Data 7, 430 (2020), https://doi.org/10.1038/s41597-020-00768-9. `python -m mpeaml.fetch` downloads `MPEA_dataset.csv` from [CitrineInformatics/MPEA_dataset](https://github.com/CitrineInformatics/MPEA_dataset) (Apache-2.0) at a pinned commit and checks its hash; the data is not redistributed here.
- **External test data**, used only to test the finished hardness model: Detor, A., Oppenheimer, S., Casey, R., Crawford, C. *Refractory high entropy alloy dataset with room temperature ductility screening.* Data in Brief (2022), https://doi.org/10.1016/j.dib.2022.108582 (article CC BY 4.0); data file https://doi.org/10.6084/m9.figshare.17032760.v1, downloaded and checked by `python -m mpeaml.external`. No license is stated for the file, so only summary metrics, figures and a table of at most five large errors are committed.
- **Code:** MIT ([LICENSE](LICENSE)); reports, figures and model cards are derived from the data and cite it. Please cite the dataset paper when you use the data, and this repository as in [CITATION.cff](CITATION.cff).
