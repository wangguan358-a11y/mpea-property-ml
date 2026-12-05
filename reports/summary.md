# Summary

- [spec_version](../docs/development.md#spec_version): `2.2`
- Config: `default`
- code_commit (code that made the results): `8a1cde140694190ea710ec651c1e1da2801f1a37`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (evaluate): `20261205T132844Z`
- Results created (UTC): 2026-12-05T13:28:44+00:00
- Report created (UTC): 2026-12-05T13:58:26+00:00 (code_commit `8a1cde140694190ea710ec651c1e1da2801f1a37`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## All steps at a glance

| task_id | evaluation_scope | records / groups | selected scheme | CV MAE ± SD | CV R² ± SD | test MAE | test R² | floor (test) | improvement | beats baseline (check fixed before testing) | Reading (post-hoc) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | `internal_holdout` | 365 / 286 | Extra Trees (direct, engineered) | 72.0 ± 14.0 | 0.70 ± 0.09 | 69.1 | 0.67 | Mean 163 | +57.6% | yes | usable |
| `ys` | `internal_holdout` | 1034 / 388 | Extra Trees (direct, original) | 230 ± 30.5 | 0.69 ± 0.06 | 182 | 0.76 | Mean 415 | +56.1% | yes | usable |
| `uts_t` | `internal_holdout` | 288 / 98 | GP (direct, original) | 223 ± 27.2 | 0.18 ± 0.15 | 218 | -0.29 | Mean 252 | +13.4% | yes | indicative |
| `elong_t` | `internal_holdout` | 284 / 83 | LightGBM untuned (direct, engineered) | 16.8 ± 3.11 | 0.16 ± 0.24 | 12.5 | 0.13 | Mean 18.7 | +33.1% | yes | indicative |
| `ys_ht` | `internal_holdout` | 285 / 83 | Extra Trees (ratio, grouped) | 109 ± 19.4 | 0.78 ± 0.09 | 136 | 0.70 | Base 690 | +80.3% | yes | usable |
| `e_exp` | `internal_holdout` | 109 / 50 | Extra Trees (delta, original) | 23.2 ± 7.35 | 0.45 ± 0.43 | 16.2 | -1.28 | Base 35.0 | +53.6% | yes | CV only |

_Records / groups: eligible records and their validation groups. Units differ by task and are never averaged across tasks._

## README figures

![Figure 1 Predicted vs measured (parity; filled: test, hollow: development OOF)](../figures/readme/fig5_parity.png)

![Figure 2 How the split method changes the estimate (ratio to composition-grouped CV)](../figures/readme/fig1_split_sensitivity.png)

![Figure 3 Physics baseline vs machine learning (e_exp)](../figures/readme/fig3_physics_baseline.png)

![Figure 4 Retrospective Bayesian-optimization simulation](../figures/readme/fig4_bo_retrospective.png)

Box plots of the outer-fold MAE (models vs the floor) are in `02_model_selection.md`.


## Conclusions and limitations

- 6/6 tasks can be modeled (`hv`: internal_holdout, `ys`: internal_holdout, `uts_t`: internal_holdout, `elong_t`: internal_holdout, `ys_ht`: internal_holdout, `e_exp`: internal_holdout).
- A model more than 2% better than the floor was selected for 6/6 tasks (`hv` Extra Trees (direct, engineered), CV MAE 72.0 HV against 161 for the Mean control, +55.3%, `ys` Extra Trees (direct, original), CV MAE 230 MPa against 484 for the Mean control, +52.6%, `uts_t` GP (direct, original), CV MAE 223 MPa against 258 for the Mean control, +13.6%, `elong_t` LightGBM untuned (direct, engineered), CV MAE 16.8 % against 21.3 for the Mean control, +21.1%, `ys_ht` Extra Trees (ratio, grouped), CV MAE 109 MPa against 766 for the Base control, +85.7%, `e_exp` Extra Trees (delta, original), CV MAE 23.2 GPa against 35.8 for the Base control, +35.2%). The selected scheme of `e_exp` reached a CV MAE of 23.2 GPa, better than the rule of mixtures (Base control) at 35.8 GPa. The selected scheme of `ys_ht` reached a CV MAE of 109 MPa, better than the Base control that uses the room-temperature value as it is at 766 MPa.
- Effect of the split method (README figure 2): The CV MAE of random KFold (the counterexample) was 0.77–1.00× that of composition-grouped CV (`ys_ht` 0.77, `ys` 0.79, `uts_t` 0.83, `elong_t` 0.88, `e_exp` 1.00, `hv` 1.00). The further below 1, the more an ungrouped split flatters the score; how much depends on the task, and for some it is close to 1. The clearer finding is that alloys from publications the model has not seen are harder to predict: grouping by publication (doi) gives 0.97–1.52× (above 1 for 5/6 tasks); the strict version grouping by composition and publication (comp_key+doi) gives 1.03–1.60× (above 1 for 6/6 tasks). This is an approximation with the final parameters fixed and is not used for selection.
- Beat the baseline (check fixed before testing): 6/6: `hv` Extra Trees (direct, engineered), `ys` Extra Trees (direct, original), `uts_t` GP (direct, original), `elong_t` LightGBM untuned (direct, engineered), `ys_ht` Extra Trees (ratio, grouped), `e_exp` Extra Trees (delta, original).
- Indicative-only note (not used for the check): `uts_t` beats the baseline (check fixed before testing), but its test MAE (218 MPa) is only +13.4% better than the mean baseline (252 MPa), short of the 20% this project asks of a useful model: the error is still large relative to the target, so treat its predictions as indicative only. This note does not change the check.
- Limits: the data are compiled from the literature, with systematic differences between publications and a bias in alloy families (mainly 3d transition-metal and refractory systems). The test set is an internal hold-out from the same data, not prospective validation. Development-side CV scores are not independent test scores.

## Bayesian optimization (retrospective simulation)

- In 50 experiments, GP + qLogNEI (BO) found on average 8.50 of the target compositions (top 5%, 12); random selection found 2.80 in simulation, 2.65 expected analytically. It reached random selection's expected yield of 50 experiments after 19 (62% fewer experiments). In this pool, the descriptors and the GP focused the experiments on the target compositions.
- Paired by seed (same initial designs), the difference d in targets found, GP + qLogNEI (BO) minus random selection: d > 0 for 30 seeds, d = 0 for 0, d < 0 for 0 (mean 5.70, median 6.00). d > 0 for a majority of seeds, so the advantage does not rest on a few lucky starts. Seeds differ only in the initial designs; no significance test is made.

## Next steps

- Details of each step: `reports/01_data.md`, `reports/02_model_selection.md`, `reports/03_evaluation.md`, `reports/04_prediction.md`, `reports/05_bo.md`, `reports/06_posthoc.md`.
- The display notebooks (`notebooks/`) read the same results and show figures with explanations.

## Identifiers for checking

Each display notebook first checks this table against the files in `runs/` (`task_fingerprint` of `task.json`, `run_id` of `deliverables.json`) and stops on a mismatch.

| task_id | task_fingerprint | run_id | config |
|---|---|---|---|
| `hv` | `6b476f555c5420920478e1c6c429a3b5b7ebefb235eeca946d53eecdfec3ff99` | `20261205T132844Z` | `default` |
| `ys` | `2d4e2a41dc62f62b05cd3ae00ea7e50e759a11aec1305a966ac0c8aa2735f1d1` | `20261205T132844Z` | `default` |
| `uts_t` | `18087cd9b0d6ddf6ea892c282864920830977d464b54eada93f026b4b86e48e3` | `20261205T132844Z` | `default` |
| `elong_t` | `516a90aeb3716b0b91140fb927323ad519f0c9bf0cf2bc9c85f92ce1258edcb1` | `20261205T132844Z` | `default` |
| `ys_ht` | `81fa187b98be081c9120368db9182b7033cfa5826f6bae3d258c47dad5fbc61a` | `20261205T132844Z` | `default` |
| `e_exp` | `4579842fe7702931d27ec6658892772f77e2b1c55070c7ac0856ca8f9753a395` | `20261205T132844Z` | `default` |

## Identifiers for checking (BO)

Notebook 05 first checks this table against `run_id` and `task_fingerprint` of `runs/bo/<task_id>/bo.json`.

| task_id | task_fingerprint | run_id (bo) | status |
|---|---|---|---|
| `hv` | `6b476f555c5420920478e1c6c429a3b5b7ebefb235eeca946d53eecdfec3ff99` | `20261205T133847Z` | `completed` |

_Data source: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9 (Apache-2.0)._
