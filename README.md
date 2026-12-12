# MPEA Property ML — leakage-aware small-data models for high-entropy alloy properties

**English** · [日本語](README-日本語.md) · [![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

**In short**

- Models are scored on compositions they have not seen; alloys from unseen publications are 1.03–1.60× harder still, so random-split scores in the literature can be optimistic.
- Hardness and yield strength cut the error of the best trivial prediction by more than half; tensile strength and elongation stay indicative.
- Candidate selection: a GP ranking found over three times as many top alloys as random picking and more than a one-line metallurgical rule, but counted by source publication its lead over the rule is about one paper.
- An independent laboratory, with the evaluation rules committed to this repository before its data were read: on 39 new refractory alloys the hardness error was 204 HV, 2.8× the grouped CV error and above the expected 107 HV, and only 11% better than taking the value of the nearest known alloy.

My background is in polymer formulation development, where data sets are small, measurements are noisy and every trial batch takes time. This project works through the same questions on public data for alloys.

The thing I most want to show is that the evaluation split changes how good a model looks, and which split matters most. Keeping each composition on one side is the minimum: for yield strength, where one alloy is often measured at several temperatures, a random split makes the error look about a fifth smaller. The larger effect is the source: for alloys whose composition and publication are both new to the model, the error is 1.5× (hardness) and 1.4× (yield strength) the composition-grouped CV error (CV grouped by composition and publication together). A model that meets a new laboratory, or in formulation work a new raw-material lot or production line, should be expected to do worse than its grouped CV score. For hardness, one independent laboratory's refractory alloys gave 2.8× (Finding 4).

The models predict six mechanical properties of multi-principal element alloys from composition, processing route and test conditions (about 1,500 public literature records) and are compared against the best trivial prediction. A personal project on public data, not affiliated with any employer.

## Findings

- **Finding 1: A new source costs more than composition leakage.** Random folds flatter some properties (CV error ×0.77–1.00 of composition-grouped CV), and alloys from publications the model has not seen are harder still (×1.03–1.60 when grouping by composition and publication, 6 of 6 properties), so a random-split score from the literature can understate the error on a new alloy ([Figure 1](#1-how-the-split-choice-changes-the-estimate)).
- **Finding 2: Hardness and yield strength are usable on the internal test, tensile properties not yet.** Hardness and yield strength cut the error of the best trivial prediction by more than half on unseen compositions, and hardness keeps the ranking (test Spearman ρ 0.88), though on one independent laboratory's refractory alloys it was only indicative (Finding 4); high-temperature yield strength cuts it by more than half too, but only extrapolated from a measured room-temperature value. Tensile strength and elongation stay indicative (the inputs lack grain size and heat treatment; on the test set the tensile-strength model beats the mean in MAE, but its R² is −0.29), and Young's modulus is read from CV only: the random group hold-out drew one alloy with 52 records into the test set, which then held 64 of the 109 records and left 45 for development, so its test R² (−1.28) is not read.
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

How the counts of Finding 4 fit together: of the 82 compositions in the file, 42 contain Ru, an element the model never saw, and 1 is already in the development data, so the main set is the remaining 39. The coverage counts above (n=48, n=26) are counted over all 81 new compositions, and every Strong one contains Ru (the only flag any of the 39 raised was an element fraction outside the development range). The coverage verdict compares Strong with Partial (MAE difference 182 HV, 95% interval 103–263), so it mainly shows that alloys with an element the model never saw are predicted worse; it does not test the flags within the 39. On the 39 the predictions stay in a narrow band (R² −0.37; [figure](figures/readme/fig4_external_validation.png), left panel): they order the alloys within the family but do not reach the hardest ones.

## Results

<!-- results:start -->
| Property | Task (unit) | Final model | CV MAE ± SD | CV R² | Test MAE | Strongest control (MAE) | Gain over strongest control (test) | Reading |
|---|---|---|---|---|---|---|---|---|
| Vickers hardness | `hv` (HV) | Extra Trees | 72.0 ± 14.0 | 0.70 | 69.1 | mean 163 | +57.6% | usable |
| Yield strength | `ys` (MPa) | Extra Trees | 230 ± 30.5 | 0.69 | 182 | mean 415 | +56.1% | usable |
| Tensile strength | `uts_t` (MPa) | GP | 223 ± 27.2 | 0.18 | 218 | mean 252 | +13.4% | indicative |
| Elongation | `elong_t` (%) | LightGBM untuned | 16.8 ± 3.11 | 0.16 | 12.5 | mean 18.7 | +33.1% | indicative |
| High-temperature yield strength | `ys_ht` (MPa) | Extra Trees (ratio) | 109 ± 19.4 | 0.78 | 136 | scaled room-temperature value 281 | +51.5% | usable* |
| Young's modulus | `e_exp` (GPa) | Extra Trees (residual) | 23.2 ± 7.35 | 0.45 | — | rule of mixtures 35.8 (CV) | +35.2% (CV) | exploratory, CV only |

**Final model**: chosen by composition-grouped CV (5 repeats × 5 outer folds); the test set, an internal hold-out, was used once. **Strongest control**: the best trivial prediction (the mean; the scaled room-temperature value for `ys_ht`; the rule of mixtures for `e_exp`).

**Reading**: CV only if one composition group holds over 40% of the test records; indicative if the gain is below 20% or the CV R² below 0.3; added after the first results (logged in [docs/audit.md](docs/audit.md)). The check fixed before testing was passed by 6 of 6 tasks and could not tell them apart.

\* `ys_ht` needs a measured room-temperature value of the same alloy state. Test MAE below CV MAE (`hv`, `ys`, `uts_t`, `elong_t`): the final model is trained on all development records, and for `ys`, `uts_t`, `elong_t` the test set is easier for the mean too.

_Generated from run `20261207T114830Z` (code `c5bdc1d`, config `default`, [spec_version](docs/development.md#spec_version) `2.2`), 2026-12-07; identifiers in [reports/summary.md](reports/summary.md)._
<!-- results:end -->

`LightGBM untuned`: LightGBM with the fixed settings of `modeling.lgbm_untuned` in `configs/default.yaml`; tuning it with Optuna inside nested CV improved on it by more than 2% for none of the six tasks, so the fixed version was kept ([reports/02_model_selection.md](reports/02_model_selection.md)).

## Figures

<!-- figures:start -->
### 1. How the split choice changes the estimate

![CV MAE of each split method relative to composition-grouped CV](figures/readme/fig1_split_sensitivity.png)

CV MAE of each split divided by that of the composition-grouped CV used for selection (line at 1.0); random KFold, which puts records of one composition on both sides, is a counterexample, never used for selection.

### 2. Predicted vs measured

![Predicted vs measured for the 6 final models](figures/readme/fig2_parity.png)

Filled: held-out test set; hollow: development out-of-fold; dashed: y = x. What stands out: `hv`: the 1183 HV test point (predicted 478) is Al1Co1Cr1Ni1 (CAST, a single record, the hardest of the selection pool; measured by nanoindentation, not Vickers). `uts_t`: predictions span 527–1121 MPa, measurements 400–1400 (5th–95th percentiles). `e_exp`: the band near 81.7 GPa is Hf-Nb-Ta-Ti-Zr (52 of 64 test records), read from CV only. `e_exp`: 6 points (16.6–55.0 GPa) are recorded below half the rule-of-mixtures modulus.
<!-- figures:end -->

### 3. Retrospective candidate selection (Finding 3)

![Retrospective candidate selection: targets found and best value so far](figures/readme/fig3_selection_simulation.png)

(a) Top compositions found, mean over the 30 seeds; (b) best value found so far, median over the seeds. The dotted line is the pool maximum, 1183 HV, a nanoindentation value. Numbers: Finding 3 and [reports/05_bo.md](reports/05_bo.md).

### 4. External validation (Finding 4)

![External validation: the locked hardness model on one laboratory's refractory alloys](figures/readme/fig4_external_validation.png)

(a) Predicted vs measured: filled, the 39 new compositions of the main set; hollow, the 42 that contain Ru; cross, the composition already in the development data. (b) MAE on the 39 for the locked model and the three trivial predictions, with 95% bootstrap intervals; dashed, the composition-grouped CV MAE; dotted, the expectation registered in advance. Details: [reports/07_external.md](reports/07_external.md).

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

For `ys` the hypothesis library has no entry for test temperature (it has one for `ys_ht` only), an omission noticed after the results. Strength falling with temperature is the expected direction; protocol 2.3 adds the entry ([audit](docs/audit.md#next-protocol-version-23-not-applied-to-these-results)).

**Author's reading:**

- **Act on first: a small closed loop on cast hardness, GP ranking against the Al-first rule.** As-cast alloys carry the least processing history the inputs cannot describe, and an arc-melted button can be Vickers-tested within a day. The simulation does not show that the GP beats a metallurgist's rule: it found more targets (9.4 against 6.4), but counted by source publication its lead is about one paper (6.2 against 5.1), and the Al rule reached the second-hardest alloy first (1084 HV, by experiment 15 against 24 for GP + qLogNEI; the hardest, 1183 HV, is a nanoindentation value, see below). About ten alloys, half picked by the GP and half by the Al rule, can be melted and indented in about a week; that gives a first answer, not a settled one. Finding 4 does not decide this choice: it tested the locked model on another laboratory's refractory alloys, while the loop refits a GP on the alloys measured so far. It does argue for a first loop inside the alloy families the data already cover, not in new refractory systems.
- **Test next: what VEC and Δχ stand for in hardness.** VEC ranks first but acts non-monotonically: median cast hardness peaks at VEC 6–7 (655 HV, 3d-transition-metal alloys recorded mostly as BCC/B2, some with Laves or other secondary phases), against 396 HV at VEC ≤ 5 (mainly BCC refractory alloys) and 231 HV above 8 (FCC where a single phase is recorded), an observation from the recorded phases made after the results, not in the hypothesis library. Δχ, VEC and δ move together across these alloys, so pairs at near-constant VEC and δ but different Δχ, with phase fractions from XRD and SEM-BSE/EDS, would tell whether hardness tracks ordered and intermetallic phases (B2, L1₂, σ, Laves) rather than solid-solution strengthening.
- **The largest errors point at the data.** Al0.3CoCrFeNi appears cast, annealed and cold-rolled-and-annealed under one processing label, so grain size and ageing are the first inputs to add for tensile strength. A Ni-rich FCC group is recorded below the modulus of every constituent element (likely a tensile-curve slope without an extensometer), and the hardest record (Al1Co1Cr1Ni1, 1183 HV) was, according to its paper, measured by nanoindentation, not Vickers, so it is not comparable with the other records. These records stay as published because the test set was fixed before any result was read ([data-quality list](docs/audit.md#data-quality-questions-raised-by-the-results)).

## How this carries over to polymer formulation

- An alloy's **composition group** → repeated batches of **the same formulation**: if repeats of one recipe sit on both sides of the split, accuracy is overestimated, just as here.
- A **source publication** (one laboratory's materials and methods) → a **raw-material lot, production line or test laboratory**: a deployed model meets new lots, and Finding 1 shows how much harder that is.
- **Processing route** (CAST / WROUGHT, …) → **processing conditions** such as extrusion and molding.
- **Residual and ratio models** against the rule of mixtures or the room-temperature value → models that predict the **change from a reference formulation**.
- The **candidate-selection simulation** → deciding **which formulation to try next** with a limited number of trial batches.

## Compared with published work

<!-- literature:start -->
| Study | Data | Validation | Reported | This project (composition-grouped CV) |
|---|---|---|---|---|
| [Berry et al. 2024](https://doi.org/10.1002/adem.202302064) | Gorsse et al. compilation, 370 alloys (missing hardness converted or set to the mean) | random 5-fold CV | random forest: MAE 66.1 HV, R² 0.74 | `hv`: CV MAE 72.0 ± 14.0 HV, R² 0.70 ± 0.09 |
| [Giles et al. 2022](https://doi.org/10.1038/s41524-022-00926-0) | Couzinié et al. refractory alloys, 284 compression yield strengths | random 5-fold CV ×1,000, also used to choose descriptors and settings | random forest: MAE 118 MPa, R² 0.895 | `ys`: CV MAE 230 ± 30.5 MPa, R² 0.69 ± 0.06; compression records only: MAE 217 MPa (582 records) |

Data, scope and splits differ, so this is context, not a ranking. Here a random split gives `hv` ×1.00, `ys` ×0.79 of the grouped-CV error, so published random-split errors are optimistic for `ys` and close to fair for `hv`; holding out whole publications (grouping by publication alone) gives `hv` ×1.50, `ys` ×1.29.
<!-- literature:end -->

## Limitations

- **Literature data:** lab-to-lab differences; processing reduced to five categories without grain size or heat treatment; 3d-transition-metal and refractory families dominate.
- **Mostly internal hold-out:** the test set comes from the same dataset, and many test records come from publications that also supply development records (`hv` 56 of 76, `ys` 137 of 193; [reports/01_data.md](reports/01_data.md)). The one external test, hardness on one laboratory's refractory alloys (Finding 4), gave larger errors than Finding 1 predicts; the other properties have no external test. A prediction's input-coverage status is a risk flag, not a confidence level.
- **Retrospective selection:** the simulation picks among alloys already reported, for one property and route, and its targets cluster in a few publications.
- **One model per property:** the predictions for one alloy are not checked against each other. For as-cast Al0.3CoCrFeNi the example gives a yield strength of 184 MPa but a tensile strength of 842 MPa, close to the mean of the development records ([reports/04_prediction.md](reports/04_prediction.md)).
- **Coverage flags:** on the internal test sets they did not consistently go with larger errors: larger only for `ys` Partial (301 against 167 MPa In-domain); smaller for `uts_t`, `elong_t`, `ys_ht` and `e_exp`; for `hv` Partial about equal and Strong only 2 records ([reports/03_evaluation.md](reports/03_evaluation.md)). On the external data they did (Finding 4). They are warnings, not error estimates.
<!-- limitations:start -->
- **Group hold-out:** a random fifth of the composition groups form the test set; in `e_exp` the hold-out drew one Hf-Nb-Ta-Ti-Zr group of 52 records into the test set, which then held 64 of the 109 records (58.7%; the group fills 81.2% of them) and left 45 for development, so `e_exp` is read from CV only (protocol 2.3 turns such splits into exploratory CV).
- **`uts_t` and `elong_t` are indicative only:** `uts_t` only +13.4% better than the strongest control (mean), CV R² 0.18; `elong_t` CV R² 0.16.
<!-- limitations:end -->
<!-- external_limitation:start -->
- **External validation, one laboratory:** 82 as-cast refractory alloys and their hardness only, from one laboratory (Detor et al. 2022), so the intervals reflect the sampling of alloys, not the spread between laboratories; the file states no license on Figshare, so it is downloaded and checked by its hash here, not redistributed.
<!-- external_limitation:end -->

## Quick start

Python 3.11 or newer, from the repository root (CSV mode, no database needed). The first line installs the exact versions pinned for Python 3.14, the environment of the committed results; on another Python version, install from the version ranges instead: `pip install -e ".[bo]" -r requirements-dev.txt`.

```bash
pip install -r requirements-bo.txt -r requirements-dev.txt && pip install -e ".[bo]"
python -m mpeaml.fetch && pytest -m slow                    # smoke test: the main steps end to end in a temporary folder, a few minutes
python -m mpeaml.run_all --notebooks                        # full pipeline, about 2 hours
python -m mpeaml.predict --input examples/new_alloys.csv    # after the full pipeline: predictions with input-coverage status
```

`run_all` writes into this checkout and replaces the committed `reports/` and `figures/` (with another config, such as `configs/fast.yaml`, by that config's results); `git checkout -- . && git clean -fd reports figures` restores them. The smoke test leaves the checkout unchanged.

Docker, the environment of the committed results: `docker compose build`, then `docker compose run --rm app python -m mpeaml.run_all` for the production config of the committed results (`docker compose run --rm app` alone runs the fast pipeline of `configs/fast.yaml`); outputs go to `docker-out/`. Some BO and diagnostic values can differ between machines, even in this image; so far, the selected models and their metrics have not ([details](docs/development.md#environment-of-the-committed-results)). Tests, PostgreSQL mode and how results are produced: [docs/development.md](docs/development.md); why each rule exists: [docs/design_decisions.md](docs/design_decisions.md).

## How this was built

I set the problem, the validation method and the hypothesis library myself, and wrote the code and the text of this repository together with Claude Code. I checked every output myself and also asked Claude to criticize the results and this README. Which criticism to act on was my call, and every change I made after seeing results is logged in [docs/audit.md](docs/audit.md). The public history starts with a staged import on 2026-12-02 and was re-created once, on 2026-12-07 ([details](docs/audit.md#fixed-before-testing)).

## Data, license and citation

Data: Borg, C. K. H. et al. *Expanded dataset of mechanical properties and observed phases of multi-principal element alloys.* Scientific Data 7, 430 (2020), https://doi.org/10.1038/s41597-020-00768-9. `python -m mpeaml.fetch` downloads `MPEA_dataset.csv` from [CitrineInformatics/MPEA_dataset](https://github.com/CitrineInformatics/MPEA_dataset) (Apache-2.0) at a pinned commit and checks its sha256; the data is not redistributed here. Code: MIT ([LICENSE](LICENSE)); reports, figures and model cards are derived from the data and cite it. Please cite the dataset paper when you use the data, and this repository as in [CITATION.cff](CITATION.cff).

External validation data (used only to test the locked hardness model; never for training, selection or tuning): Detor, A., Oppenheimer, S., Casey, R., Crawford, C. *Refractory high entropy alloy dataset with room temperature ductility screening.* Data in Brief (2022), https://doi.org/10.1016/j.dib.2022.108582 (article CC BY 4.0); data file https://doi.org/10.6084/m9.figshare.17032760.v1. `python -m mpeaml.external` downloads it from Figshare and checks its md5 and sha256. License not stated on Figshare; not redistributed: only summary metrics, figures and a table of at most five large errors (with this citation) are committed, and the per-alloy table stays in `runs/`.
