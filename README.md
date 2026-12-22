# MPEA Property ML — leakage-aware small-data models for high-entropy alloy properties

**English** · [日本語](README-日本語.md) · [![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

This project uses the public MPEA dataset: 1,525 literature records of multi-principal element (high-entropy) alloys, covering 630 compositions from 265 publications. It predicts six mechanical properties from composition, processing route and test conditions, comparing linear models, Gaussian processes, Random Forest, Extra Trees and LightGBM by cross-validation on compositions they have never seen. It answers two questions that small, noisy data sets raise: how far can a model be trusted on a new composition or a new laboratory, and can it pick the next experiment better than a simple rule? A personal project on public data, not affiliated with any employer.

## Overview

**Data**

- **Training and internal test.** The public MPEA dataset (Borg et al. 2020), compiled from the literature. Each property has between 109 (Young's modulus) and 1,034 (yield strength) usable records.
- **External test.** Hardness of 39 new refractory alloys from another laboratory (Detor et al. 2022), used only to test the finished hardness model.

**Methods and models**

- **Validation.** Cross-validation grouped by composition, so records of one composition never sit on both sides of a split; a test set used once. Whole publications are also held out as a stricter check.
- **Models.** Linear regression, Ridge, Gaussian process (GP), Random Forest, Extra Trees and LightGBM (with and without Optuna tuning), each compared with simple baselines. Extra Trees was selected for four of the six properties. Young's modulus is predicted as the difference from the rule of mixtures, high-temperature yield strength as the ratio to the room-temperature value.
- **Candidate-selection simulation.** On past data, GP ranking and Bayesian optimization (qLogNEI) are compared with simple rules and random picking.
- **Stack.** Python (pandas, scikit-learn, LightGBM, Optuna, BoTorch, pymatgen), optional PostgreSQL, Docker, pytest with GitHub Actions; written with Claude Code ([how](#how-this-was-built-and-checked)).

**What it solves**

- **Realistic error estimates.** Models are scored on compositions they have never seen. Holding out whole publications as well raises the error by a further 3–60%, so random-split scores in the literature can be optimistic.
- **What is usable.** For hardness and yield strength the models cut the error of predicting the mean by more than half; tensile strength and elongation are not yet reliable (the model inputs lack grain size and heat treatment).
- **Choosing the next experiment.** In a retrospective simulation, a Gaussian-process ranking found over three times as many of the hardest alloys as random picking, but counted by source paper it beat a one-line rule ("highest Al first") by only about one paper.
- **Blind test on another laboratory's alloys.** On 39 new refractory alloys the hardness error was 2.8× the cross-validation estimate, and the model beat copying the nearest known alloy by only 11%.

## How this carries over to polymer formulation

My background is in polymer formulation development, where data sets are small, measurements are noisy and every trial batch takes time. The same two questions arise there; the table shows which part of this project corresponds to what.

| Here, for alloys | In formulation development |
|---|---|
| Records of one **composition** kept on one side of the split | Repeat batches of **one formulation**: on both sides, accuracy is overestimated |
| A **source publication** (one laboratory's materials and methods) | A **raw-material lot, production line or test laboratory**: a deployed model meets new ones (Finding 1) |
| **Processing route** (cast, wrought, …) | **Processing conditions** such as extrusion and molding |
| Residual and ratio models against the **rule of mixtures** or the **room-temperature value** | Models of the **change from a reference formulation** |
| Retrospective **candidate selection** | Deciding **which formulation to try next** with few trial batches |

## Findings

- **Finding 1: A new source costs more than a new composition.** A random split makes the error look up to 23% smaller than composition-grouped CV (×0.77–1.00); holding out whole publications as well makes it 3–60% larger (×1.03–1.60, all six properties). Random-split scores from the literature can therefore understate the error on a new alloy ([Figure 1](#1-how-the-split-choice-changes-the-estimate)).
- **Finding 2: Within this database, hardness and yield strength are usable; tensile properties are not yet.** On unseen compositions both cut the error of predicting the mean by more than half, and hardness keeps the ranking (Spearman ρ 0.88). Tensile strength and elongation stay indicative: the inputs lack grain size and heat treatment. Per-property numbers and caveats: [Results](#results).
- **Finding 3: A surrogate model beats random picking; counted by source paper, its lead over a simple rule is small.** Retrospective simulation: find the 12 hardest of 226 cast alloys within 50 experiments. GP ranking found 9.4 on average (30 seeds), a "highest Al first" rule 6.4, random picking 2.8; counted by source paper, 6.2 against the rule's 5.1. Exploration (qLogNEI) added nothing ([Figure 3](#3-retrospective-candidate-selection-finding-3)).
- **Finding 4: Another laboratory's alloys are much harder.** On 39 new as-cast refractory alloys from one independent laboratory (Detor et al. 2022), the unchanged hardness model's error was 204 HV, 2.8× its CV error (72 HV). It still orders the alloys within the family (Spearman ρ 0.50) but beats copying the nearest known cast alloy by only 11%. Rules committed before the data were opened ([Figure 4](#4-external-validation-finding-4)).


<details>
<summary>Findings 3 and 4 in full: every number, interval and verdict, generated from the results</summary>

<!-- bo_finding:start -->
- **Finding 3: Ranking candidates with a surrogate model beats random picking; counted by source publication, its lead over a one-line metallurgical rule is small.** Retrospective simulation on cast-alloy hardness: 226 literature compositions, the top 12 as targets, 50 experiments, 30 seeds.
  - Targets found on average: always testing the GP's highest prediction 9.37, the highest-Al-first rule 6.40, random selection 2.80.
  - By source publication the lead over the Al rule shrinks to 1.1 or less (GP mean 6.17, Al-first rule 5.10, of 8). Judged by the median of the 30 seeds' best values, the Al-first rule reached the second-hardest alloy (1084 HV, a single record) first, by experiment 15 (GP + qLogNEI by experiment 24); the hardest value (1183 HV) was measured by nanoindentation, not Vickers, so it is left out of this comparison.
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
| Property | Task (unit) | Final model | CV MAE ± SD | CV R² | Test MAE | Best simple baseline (MAE) | Gain over baseline (test) | Verdict |
|---|---|---|---|---|---|---|---|---|
| Vickers hardness | `hv` (HV) | Extra Trees | 72.0 ± 14.0 | 0.70 | 69.1 | mean 163 | +57.6% | usable |
| Yield strength | `ys` (MPa) | Extra Trees | 230 ± 30.5 | 0.69 | 182 | mean 415 | +56.1% | usable |
| Tensile strength | `uts_t` (MPa) | GP | 223 ± 27.2 | 0.18 | 218 | mean 252 | +13.4% | indicative |
| Elongation | `elong_t` (%) | LightGBM untuned | 16.8 ± 3.11 | 0.16 | 12.5 | mean 18.7 | +33.1% | indicative |
| High-temperature yield strength | `ys_ht` (MPa) | Extra Trees (ratio) | 109 ± 19.4 | 0.78 | 136 | scaled room-temperature value 281 | +51.5% | usable* |
| Young's modulus | `e_exp` (GPa) | Extra Trees (residual) | 23.2 ± 7.35 | 0.45 | — | rule of mixtures 35.8 (CV) | +35.2% (CV) | exploratory, CV only |

**Final model**: chosen by composition-grouped CV (5 repeats × 5 outer folds); the test set, an internal hold-out, was used once. **Best simple baseline**: the trivial prediction with the lowest error (the mean; the scaled room-temperature value for `ys_ht`; the rule of mixtures for `e_exp`); the gain is how far the model's MAE falls below it.

**Verdict**: CV only if one composition group holds over 40% of the test records; indicative if the gain is below 20% or the CV R² below 0.3; usable otherwise; added after the first results (logged in [docs/audit.md](docs/audit.md)).

\* `ys_ht` needs a measured room-temperature value of the same alloy state. Test MAE below CV MAE (`hv`, `ys`, `uts_t`, `elong_t`): the final model is trained on all development records, and for `ys`, `uts_t`, `elong_t` the test set is easier for the mean too.

_Generated from run `20261207T114830Z` (code `c5bdc1d`, config `default`, [spec_version](docs/development.md#spec_version) `2.2`), 2026-12-07; identifiers in [reports/summary.md](reports/summary.md)._
<!-- results:end -->

`LightGBM untuned`: fixed settings (`modeling.lgbm_untuned` in `configs/default.yaml`); tuning with Optuna inside nested CV improved none of the six tasks by more than 2%, so the simpler version was kept ([details](reports/02_model_selection.md)).

## Figures

<!-- figures:start -->
### 1. How the split choice changes the estimate

![CV MAE of each split method relative to composition-grouped CV](figures/readme/fig1_split_sensitivity.png)

CV MAE of each split divided by that of the composition-grouped CV used for selection (line at 1.0); random KFold, which puts records of one composition on both sides, is a counterexample, never used for selection.

### 2. Predicted vs measured

![Predicted vs measured for the 6 final models](figures/readme/fig2_parity.png)

Filled: held-out test set; hollow: development out-of-fold; dashed: y = x. What stands out: `hv`: the 1183 HV test point (predicted 478) is Al1Co1Cr1Ni1 (CAST, a single record, the hardest of the selection pool; measured by nanoindentation, not Vickers).
<!-- figures:end -->

### 3. Retrospective candidate selection (Finding 3)

![Retrospective candidate selection: targets found and best value so far](figures/readme/fig3_selection_simulation.png)

(a) Top compositions found, mean over the 30 seeds; (b) best value found so far, median over the seeds. The dotted line is the pool maximum, 1183 HV, a nanoindentation value. Numbers: [reports/05_bo.md](reports/05_bo.md).

### 4. External validation (Finding 4)

![External validation: the hardness model on one laboratory's refractory alloys](figures/readme/fig4_external_validation.png)

(a) Filled: the 39 new compositions; hollow: the 42 that contain Ru, an element absent from the training data; cross: one composition already in the training data. The predictions stay in a narrow band: they order the alloys but miss the hardest. (b) MAE of the model and three simple baselines on the 39 (95% bootstrap intervals); dashed: composition-grouped CV; dotted: the 107 HV expected from composition-and-publication-grouped CV. Details: [reports/07_external.md](reports/07_external.md).

## What the models learned

- **Hardness depends most on composition: which elements, and how much of each.** Two values matter a lot:
  - **Valence electron concentration (VEC):** bonding electrons per atom. Alloys are hardest near 6.3.
  - **Electronegativity difference (Δχ):** how differently the elements attract electrons. Larger means harder.
- **How the alloy is made matters too.** At the same composition, powder, rolled or forged alloys are harder than cast ones.
- **Heat weakens alloys.** The hotter the test, the less force it takes to deform them permanently.

These are patterns in the data, not proof of a cause. Details for each property: [reports/03_evaluation.md](reports/03_evaluation.md#permutation-importance-and-physical-interpretation-hypotheses).

## What I would test next

- **Does the model really choose better than a simple rule?** On past data, its lead over "most aluminum first" was small when counted by source paper (Finding 3). Each method would pick about five alloys, avoiding new families, where the model is weak (Finding 4). Making and testing them takes about a week and gives a first answer.
- **What really makes these alloys hard?** The two values above may only be markers of the cause. Plastic filled with talc powder is heavier and stiffer, but the powder makes it stiff, not the weight. In alloys, hard crystals that form inside (ordered and intermetallic phases) may play that part. Alloys that differ mainly in Δχ would show whether more of these crystals means higher hardness.
- **Review the data before improving the model.** Checking the largest errors turned up problems: alloys with different heat treatments share one label, and the highest hardness (1183 HV) comes from a different test method ([full list](docs/audit.md#data-quality-questions-raised-by-the-results)). Heat treatment and grain size are the first inputs to add. The data stay as published.

## Compared with published work

Two published models report lower errors with random splits: Berry et al. 2024 for hardness (MAE 66.1 HV) and Giles et al. 2022 for yield strength (118 MPa). Data and scope differ, so this is context, not a ranking; here a random split alone makes the yield-strength error about a fifth smaller (×0.79) and leaves hardness unchanged (×1.00).

<details>
<summary>Comparison table</summary>

<!-- literature:start -->
| Study | Data | Validation | Reported | This project (composition-grouped CV) |
|---|---|---|---|---|
| [Berry et al. 2024](https://doi.org/10.1002/adem.202302064) | Gorsse et al. compilation, 370 alloys (missing hardness converted or set to the mean) | random 5-fold CV | random forest: MAE 66.1 HV, R² 0.74 | `hv`: CV MAE 72.0 ± 14.0 HV, R² 0.70 ± 0.09 |
| [Giles et al. 2022](https://doi.org/10.1038/s41524-022-00926-0) | Couzinié et al. refractory alloys, 284 compression yield strengths | random 5-fold CV ×1,000, also used to choose descriptors and settings | random forest: MAE 118 MPa, R² 0.895 | `ys`: CV MAE 230 ± 30.5 MPa, R² 0.69 ± 0.06; compression records only: MAE 217 MPa (582 records) |

Data, scope and splits differ, so this is context, not a ranking. Here a random split gives `hv` ×1.00, `ys` ×0.79 of the grouped-CV error, so published random-split errors are optimistic for `ys` and close to fair for `hv`; holding out whole publications (grouping by publication alone) gives `hv` ×1.50, `ys` ×1.29.
<!-- literature:end -->

</details>

## Limitations

The three main ones come first; the detailed notes are folded below them.

- **Only one other laboratory so far.** As a first check, the hardness model was tested on 39 new alloys from one laboratory (Finding 4). Next: try it on a second laboratory's data and see whether the pattern holds.
- **The public data used here do not record heat-treatment temperature or time.** Heat treatment changes tensile strength and elongation a lot, so these two predictions are indicative only, and the focus is on hardness and yield strength, which have more data. Next: add the conditions from the original papers.
- **Choosing alloys has only been simulated on past data.** This is a personal project on public data, so none of the chosen alloys has been made and tested. Next: make about ten and measure their hardness ([What I would test next](#what-i-would-test-next)).

<details>
<summary>Detailed notes (9 items): data coverage, test design, how to use the predictions</summary>

- **Literature data:** lab-to-lab differences; processing reduced to five categories without grain size or heat treatment; 3d-transition-metal and refractory families dominate.
- **Mostly an internal test:** the test set comes from the same database, and many test records share a publication with training records: 56 of 76 for hardness (`hv`), 137 of 193 for yield strength (`ys`) ([reports/01_data.md](reports/01_data.md)). Only hardness has an external test (Finding 4).
- **Retrospective selection:** the simulation picks among alloys already reported, for one property and route, and its targets cluster in a few publications.
<!-- joint_limitation:start -->
- **One model per property:** the predictions for one alloy are made separately. On 53 development compositions the errors of yield strength and elongation move in opposite directions (Spearman ρ -0.54): multiplying the two probabilities puts the chance of both reaching their medians at 23.1%; 11.1% did. In 15 of 194 pairs the predicted yield strength is above the predicted tensile strength, which is physically impossible ([reports/08_joint.md](reports/08_joint.md)).
<!-- joint_limitation:end -->
- **Coverage flags are warnings, not error bars:** on the internal test sets they did not consistently go with larger errors ([reports/03_evaluation.md](reports/03_evaluation.md)); on the external data they did (Finding 4).
<!-- limitations:start -->
- **Group hold-out:** a random fifth of the composition groups form the test set; for Young's modulus (`e_exp`) the hold-out drew one Hf-Nb-Ta-Ti-Zr group of 52 records into the test set, which then held 64 of the 109 records (58.7%; the group fills 81.2% of them) and left 45 for development, so Young's modulus is read from CV only.
- **Tensile strength (`uts_t`) and elongation (`elong_t`) are indicative only:** tensile strength only +13.4% better than the best simple baseline (mean), CV R² 0.18; elongation CV R² 0.16.
<!-- limitations:end -->
- **Test list redrawn in spec 2.3:** on the branch [`spec-2.3`](../../tree/spec-2.3), I use one shared list of test composition groups for every property, drawn from the record counts alone: one group in five, with alloys that could dominate a test set (as one did for Young's modulus, `e_exp`) kept in development. I drew it after seeing these results, so it is not a new independent test; its rules were committed before the 2.3 run ([docs/audit.md on that branch](../../blob/spec-2.3/docs/audit.md#protocol-23)). The numbers on this page are still from spec 2.2.
<!-- external_limitation:start -->
- **External validation, one laboratory:** 82 as-cast refractory alloys and their hardness only, from one laboratory (Detor et al. 2022), so the intervals reflect the sampling of alloys, not the spread between laboratories; the file states no license on Figshare, so it is downloaded and checked by its hash here, not redistributed.
<!-- external_limitation:end -->

</details>

## How this was built and checked

- **Built with Claude Code.** I set the problem, the validation scheme and the hypotheses, and checked every output; the code and the text were written together with Claude Code, which I also asked to criticize the results and this README.
- **Fixed before testing:** the test set (a random fifth of the composition groups, used once), composition-grouped CV for every model choice, and the expected direction of each effect.
- **The main lesson:** the baseline check fixed in advance (beat the mean, or a physics reference, in CV and on the test set) was passed by all six tasks, so it could not tell a strong model from a weak one. The verdicts in the results table were added after the first results; next time the bar goes in before testing.
- **The external test was fixed in advance:** the model, the baselines and the verdict wording were committed before the external data were opened ([pull request #7](../../pull/7)).
- Every change made after results were seen is logged in [docs/audit.md](docs/audit.md), together with what the git history can and cannot show.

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
