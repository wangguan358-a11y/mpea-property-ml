# Summary

- [spec_version](../docs/development.md#spec_version): `2.2`
- Config: `default`
- code_commit (code that made the results): `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (evaluate): `20261207T114830Z`
- Results created (UTC): 2026-12-07T11:48:30+00:00
- Report created (UTC): 2026-12-09T13:18:32+00:00 (code_commit `981cb55b1fa2a7e46d9a568b38d119161c7f963a`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## All steps at a glance

| task_id | evaluation_scope | records / groups | selected scheme | CV MAE ± SD | CV R² ± SD | CV improvement vs baseline | test MAE | test R² | baseline (test MAE) | test improvement vs baseline | CV Spearman ρ | test Spearman ρ | beats baseline (check fixed before testing) | Reading (post-hoc) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | `internal_holdout` | 365 / 286 | Extra Trees (direct, engineered) | 72.0 ± 14.0 | 0.70 ± 0.09 | +55.3% | 69.1 | 0.67 | Mean 163 | +57.6% | 0.86 ± 0.06 | 0.88 | yes | usable |
| `ys` | `internal_holdout` | 1034 / 388 | Extra Trees (direct, original) | 230 ± 30.5 | 0.69 ± 0.06 | +52.6% | 182 | 0.76 | Mean 415 | +56.1% | 0.84 ± 0.04 | 0.87 | yes | usable |
| `uts_t` | `internal_holdout` | 288 / 98 | GP (direct, original) | 223 ± 27.2 | 0.18 ± 0.15 | +13.6% | 218 | -0.29 | Mean 252 | +13.4% | 0.44 ± 0.15 | 0.38 | yes | indicative |
| `elong_t` | `internal_holdout` | 284 / 83 | LightGBM untuned (direct, engineered) | 16.8 ± 3.11 | 0.16 ± 0.24 | +21.1% | 12.5 | 0.13 | Mean 18.7 | +33.1% | 0.56 ± 0.23 | 0.58 | yes | indicative |
| `ys_ht` | `internal_holdout` | 285 / 83 | Extra Trees (ratio, grouped) | 109 ± 19.4 | 0.78 ± 0.09 | +85.7% | 136 | 0.70 | Base 690 | +80.3% | 0.89 ± 0.06 | 0.88 | yes | usable |
| `e_exp` | `internal_holdout` | 109 / 50 | Extra Trees (delta, original) | 23.2 ± 7.35 | 0.45 ± 0.43 | +35.2% | 16.2 | -1.28 | Base 35.0 | +53.6% | 0.73 ± 0.17 | -0.05 | yes | CV only |

_Records / groups: eligible records and their validation groups. Baseline: the floor control of selection (mean, or the reference value where the task has one); the README's strongest control can be stronger (`reports/06_posthoc.md`). Spearman ρ: descriptive, added after the first results (`reports/03_evaluation.md`). Units differ by task and are never averaged across tasks._

- Test R² is negative for `uts_t` (-0.29), `e_exp` (-1.28): the squared error exceeds the spread of those test values, although the MAE beats the baseline.
- Test MAE is below CV MAE for `hv`, `ys`, `uts_t`, `elong_t`: the final model is trained on all development records (each CV fit sees 4/5 of them), and for `ys`, `uts_t`, `elong_t` the test set is easier for the baseline too.

## README figures

![Figure 1 How the split method changes the estimate (ratio to composition-grouped CV)](../figures/readme/fig1_split_sensitivity.png)

![Figure 2 Predicted vs measured (parity; filled: test, hollow: development OOF)](../figures/readme/fig2_parity.png)

![Linked from Finding 3: retrospective candidate-selection simulation](../figures/readme/fig3_selection_simulation.png)

Box plots of the outer-fold MAE (models vs the floor) are in `02_model_selection.md`.


## Conclusions and limitations

- 5 tasks read on the test set (`hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`), 1 exploratory (CV only: `e_exp`).
- A model more than 2% better than the floor was selected for 6/6 tasks (`hv` Extra Trees (direct, engineered), CV MAE 72.0 HV against 161 for the Mean control, +55.3%, `ys` Extra Trees (direct, original), CV MAE 230 MPa against 484 for the Mean control, +52.6%, `uts_t` GP (direct, original), CV MAE 223 MPa against 258 for the Mean control, +13.6%, `elong_t` LightGBM untuned (direct, engineered), CV MAE 16.8 % against 21.3 for the Mean control, +21.1%, `ys_ht` Extra Trees (ratio, grouped), CV MAE 109 MPa against 766 for the Base control, +85.7%, `e_exp` Extra Trees (delta, original), CV MAE 23.2 GPa against 35.8 for the Base control, +35.2%). The selected scheme of `e_exp` reached a CV MAE of 23.2 GPa, better than the rule of mixtures (Base control) at 35.8 GPa. The selected scheme of `ys_ht` reached a CV MAE of 109 MPa, better than the Base control that uses the room-temperature value as it is at 766 MPa.
- Effect of the split method (README figure 1): The CV MAE of random KFold (the counterexample) was 0.77–1.00× that of composition-grouped CV (`ys_ht` 0.77, `ys` 0.79, `uts_t` 0.83, `elong_t` 0.88, `e_exp` 1.00, `hv` 1.00). The further below 1, the more an ungrouped split flatters the score; how much depends on the task, and for some it is close to 1. The clearer finding is that alloys from publications the model has not seen are harder to predict: grouping by publication (doi) gives 0.97–1.52× (above 1 for 5/6 tasks); the strict version grouping by composition and publication (comp_key+doi) gives 1.03–1.60× (above 1 for 6/6 tasks). This is an approximation with the final parameters fixed and is not used for selection.
- Beat the baseline (check fixed before testing): 6/6: `hv` Extra Trees (direct, engineered), `ys` Extra Trees (direct, original), `uts_t` GP (direct, original), `elong_t` LightGBM untuned (direct, engineered), `ys_ht` Extra Trees (ratio, grouped), `e_exp` Extra Trees (delta, original).
- **Tensile strength (`uts_t`) and elongation (`elong_t`) are indicative only:** tensile strength only +13.4% better than the best simple baseline (mean), CV R² 0.18; elongation CV R² 0.16.
- **Group hold-out:** a random fifth of the composition groups form the test set; for Young's modulus (`e_exp`) the hold-out drew one Hf-Nb-Ta-Ti-Zr group of 52 records into the test set, which then held 64 of the 109 records (58.7%; the group fills 81.2% of them) and left 45 for development, so Young's modulus is read from CV only.
- Limits: the data are compiled from the literature, with systematic differences between publications and a bias in alloy families (mainly 3d transition-metal and refractory systems). The test set is an internal hold-out from the same data, not prospective validation. Development-side CV scores are not independent test scores.

## Candidate-selection simulation (retrospective)

- Ranking candidates with a surrogate model beats random picking; counted by source publication, its lead over a one-line metallurgical rule is small. Retrospective simulation on cast-alloy hardness: 226 literature compositions, the top 12 as targets, 50 experiments, 30 seeds.
- Targets found on average: always testing the GP's highest prediction 9.37, the highest-Al-first rule 6.40, random selection 2.80.
- By source publication the lead over the Al rule shrinks to 1.1 or less (GP mean 6.17, Al-first rule 5.10, of 8). Judged by the median of the 30 seeds' best values, the Al-first rule reached the second-hardest alloy (1084 HV, a single record) first, by experiment 15 (GP + qLogNEI by experiment 24); the hardest value (1183 HV) was measured by nanoindentation, not Vickers, so it is left out of this comparison.
- qLogNEI's exploration added nothing over the plain ranking (8.43 targets), so this supports a small closed-loop test, not a claim that Bayesian optimization pays off.

## External validation (EV1)

- Locked `hv` model on 39 compositions of one laboratory (main set P): MAE 204 HV (95% interval 152–258) against composition-grouped CV 72.0 HV (H1 `larger`) and the registered expectation 107 HV (H2 `above`).
- Strongest trivial prediction: nearest alloy (gain +11.3%, 95% interval +3.8% to +19.7%), H3 `indicative`; H4 `ranks` (ρ 0.50); H5 `tracks_error`.
- One laboratory, one alloy family, one property; 0 change(s) logged after registration. Details: `reports/07_external.md`.

_This section: external run `20261211T010214Z` (code `bce2adeda834`), created 2026-12-11T01:02:14+00:00._

| protocol | registration (sha256) | run_id (external) | locked model run_id | external file (sha256) |
|---|---|---|---|---|
| `ev1` | `52dc212525606f5b` | `20261211T010214Z` | `20261211T002805Z` | `a9f2b7aaf4b73055` |

## Joint evaluation (descriptive)

- `yield_elongation` (ys & elong_t), 53 development compositions: residual ρ -0.54 [-0.68, -0.33]; both reached the medians 11.1%, product 23.1%, paired 17.3%; rank agreement 0.99.
- `yield_tensile` (ys & uts_t), 57 development compositions: residual ρ 0.66 [0.48, 0.80]; both reached the medians 40.7%, product 31.9%, paired 40.3%; rank agreement 0.98; predicted ys > uts_t in 15 of 194.
- Descriptive only; nothing here selects or changes a model. Details: `reports/08_joint.md`.

_This section: joint run `20261216T023058Z` from evaluate run `20261216T022451Z` (code `3e204d844db2`), created 2026-12-16T02:30:58+00:00._


## Next steps

- Details of each step: `reports/01_data.md`, `reports/02_model_selection.md`, `reports/03_evaluation.md`, `reports/04_prediction.md`, `reports/05_bo.md`, `reports/06_posthoc.md`.
- The display notebooks (`notebooks/`) read the same results and show figures with explanations.

## Identifiers for checking

Each display notebook first checks this table against the files in `runs/` (`task_fingerprint` of `task.json`, `run_id` of `deliverables.json`) and stops on a mismatch.

| task_id | task_fingerprint | run_id | config |
|---|---|---|---|
| `hv` | `6b476f555c5420920478e1c6c429a3b5b7ebefb235eeca946d53eecdfec3ff99` | `20261207T114830Z` | `default` |
| `ys` | `2d4e2a41dc62f62b05cd3ae00ea7e50e759a11aec1305a966ac0c8aa2735f1d1` | `20261207T114830Z` | `default` |
| `uts_t` | `18087cd9b0d6ddf6ea892c282864920830977d464b54eada93f026b4b86e48e3` | `20261207T114830Z` | `default` |
| `elong_t` | `516a90aeb3716b0b91140fb927323ad519f0c9bf0cf2bc9c85f92ce1258edcb1` | `20261207T114830Z` | `default` |
| `ys_ht` | `81fa187b98be081c9120368db9182b7033cfa5826f6bae3d258c47dad5fbc61a` | `20261207T114830Z` | `default` |
| `e_exp` | `4579842fe7702931d27ec6658892772f77e2b1c55070c7ac0856ca8f9753a395` | `20261207T114830Z` | `default` |

## Identifiers for checking (BO)

Notebook 05 first checks this table against `run_id` and `task_fingerprint` of `runs/bo/<task_id>/bo.json`.

| task_id | task_fingerprint | run_id (bo) | status |
|---|---|---|---|
| `hv` | `6b476f555c5420920478e1c6c429a3b5b7ebefb235eeca946d53eecdfec3ff99` | `20261207T115336Z` | `completed` |

_Data source: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9 (Apache-2.0)._
