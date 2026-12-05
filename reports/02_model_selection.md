# 02 Model selection and diagnostics

- [spec_version](../docs/development.md#spec_version): `2.2`
- Config: `default`
- code_commit (code that made the results): `8a1cde140694190ea710ec651c1e1da2801f1a37`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Results created (UTC): 2026-12-05T12:32:38+00:00 to 2026-12-05T13:28:36+00:00
- Report created (UTC): 2026-12-05T14:45:50+00:00 (code_commit `0e6881dcbe239b497eeb89af602ddbbab9a9347b`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## Unified metrics and selection

| task_id | floor_control | n_dev_records | n_dev_groups | selected | cv_mae ± sd | worst_fold_mae | cv_r2 ± sd | oof_r2 | floor_mae | improvement_vs_floor_pct | beat_floor_rate | stability_grade | selection_agreement | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | Mean | 289 | 228 | Extra Trees (direct, engineered) | 72.0 ± 14.0 | 105 | 0.70 ± 0.09 | 0.70 | 161 | +55.3% | 1.00 | relatively_stable | 1.00 (5 sets) | `model_selected` |
| `ys` | Mean | 841 | 310 | Extra Trees (direct, original) | 230 ± 30.5 | 297 | 0.69 ± 0.06 | 0.70 | 484 | +52.6% | 1.00 | intermediate | 0.80 (5 sets) | `model_selected` |
| `uts_t` | Mean | 249 | 78 | GP (direct, original) | 223 ± 27.2 | 267 | 0.18 ± 0.15 | 0.21 | 258 | +13.6% | 0.96 | relatively_stable | 0.80 (5 sets) | `model_selected` |
| `elong_t` | Mean | 245 | 66 | LightGBM untuned (direct, engineered) | 16.8 ± 3.11 | 20.8 | 0.16 ± 0.24 | 0.25 | 21.3 | +21.1% | 0.88 | relatively_stable | 0.20 (5 sets) | `model_selected` |
| `ys_ht` | Base | 229 | 66 | Extra Trees (ratio, grouped) | 109 ± 19.4 | 142 | 0.78 ± 0.09 | 0.81 | 766 | +85.7% | 1.00 | relatively_stable | 1.00 (5 sets) | `model_selected` |
| `e_exp` | Base | 45 | 40 | Extra Trees (delta, original) | 23.2 ± 7.35 | 37.9 | 0.45 ± 0.43 | 0.62 | 35.8 | +35.2% | 0.84 | intermediate | 0.60 (5 sets) | `model_selected` |

_CV metrics are the mean ± SD over all outer folds (sets × folds); Ridge and tuned LightGBM are scored by nested CV. worst_fold_mae is the MAE of the worst outer fold. Units differ by task and are never averaged across tasks._

## Split methods and physics reference values

| task_id | scheme diagnosed | comp_key CV MAE | random KFold ratio (counterexample) | doi ratio | comp_key+doi ratio | Base control CV MAE | best direct | best delta / ratio |
|---|---|---|---|---|---|---|---|---|
| `hv` | Extra Trees (direct, engineered) | 70.2 | 1.00 | 1.50 | 1.52 | — | — | — |
| `ys` | Extra Trees (direct, original) | 225 | 0.79 | 1.29 | 1.43 | — | — | — |
| `uts_t` | GP (direct, original) | 226 | 0.83 | 1.02 | 1.03 | — | — | — |
| `elong_t` | LightGBM untuned (direct, engineered) | 16.2 | 0.88 | 1.08 | 1.14 | — | — | — |
| `ys_ht` | Extra Trees (ratio, grouped) | 114 | 0.77 | 0.97 | 1.43 | 766 | 137 | 109 |
| `e_exp` | Extra Trees (delta, original) | 20.6 | 1.00 | 1.52 | 1.60 | 35.8 | 26.5 | 23.2 |

_Ratios are relative to the MAE of composition-grouped CV (comp_key). Random KFold puts one composition in both training and validation: a **counterexample**, never used for selection._

## Main figures

![Outer-fold MAE (best per model and the selected scheme; grey: the floor)](../figures/readme/fig2_outer_fold_mae.png)

![Split sensitivity (ratio to composition-grouped CV)](../figures/readme/fig1_split_sensitivity.png)


## Conclusions

- A model more than 2% better than the floor was selected for 6/6 tasks (`hv` Extra Trees (direct, engineered), CV MAE 72.0 HV against 161 for the Mean control, +55.3%, `ys` Extra Trees (direct, original), CV MAE 230 MPa against 484 for the Mean control, +52.6%, `uts_t` GP (direct, original), CV MAE 223 MPa against 258 for the Mean control, +13.6%, `elong_t` LightGBM untuned (direct, engineered), CV MAE 16.8 % against 21.3 for the Mean control, +21.1%, `ys_ht` Extra Trees (ratio, grouped), CV MAE 109 MPa against 766 for the Base control, +85.7%, `e_exp` Extra Trees (delta, original), CV MAE 23.2 GPa against 35.8 for the Base control, +35.2%). The selected scheme of `e_exp` reached a CV MAE of 23.2 GPa, better than the rule of mixtures (Base control) at 35.8 GPa. The selected scheme of `ys_ht` reached a CV MAE of 109 MPa, better than the Base control that uses the room-temperature value as it is at 766 MPa.
- The CV MAE of random KFold (the counterexample) was 0.77–1.00× that of composition-grouped CV (`ys_ht` 0.77, `ys` 0.79, `uts_t` 0.83, `elong_t` 0.88, `e_exp` 1.00, `hv` 1.00). The further below 1, the more an ungrouped split flatters the score; how much depends on the task, and for some it is close to 1. The clearer finding is that alloys from publications the model has not seen are harder to predict: grouping by publication (doi) gives 0.97–1.52× (above 1 for 5/6 tasks); the strict version grouping by composition and publication (comp_key+doi) gives 1.03–1.60× (above 1 for 6/6 tasks). This is an approximation with the final parameters fixed and is not used for selection.
- MAE across folds of the selected schemes: `hv` SD 14.0, worst 105 HV, `ys` SD 30.5, worst 297 MPa, `uts_t` SD 27.2, worst 267 MPa, `elong_t` SD 3.11, worst 20.8 %, `ys_ht` SD 19.4, worst 142 MPa, `e_exp` SD 7.35, worst 37.9 GPa. Fold sets: 5. Selection agreement of half or less, so the choice is sensitive to the partition: `elong_t` (the data may not yet be enough to tell the schemes apart).
- The three tree models (fold-by-fold against RF) were comparable 4, better 9 and worse 5 times. Nested tuning of LightGBM improved on the untuned version by more than 2% for 0/6 tasks; without an improvement, the data do not support finer parameters.
- Feature versions with descriptors against `original` (same model and mode): better 63, comparable 28, worse 29. Monotone constraints were compared for 4 tasks and cost at most 2% accuracy for 3. Of the 6 tasks with a learning curve, still decreasing: `hv`, `ys`, `elong_t`, `ys_ht`, `e_exp` (more data on new compositions would likely help).
- All of these are development-side scores, not independent test scores. The CV MAE used for selection is optimistic for the chosen scheme, so generalization is checked once on the held-out test set in `evaluate`.

## Next steps

- Test evaluation: `reports/03_evaluation.md`. Per-task figures are in `figures/02_model_selection/` (three tree models, selection stability, tuning process, parameters and error, learning curves, final_oof, MAE by group).
- Tables are in `runs/<task_id>/tables/` (stage_a_results, stability_table, assessment_table and others). To change the selection criteria, revise the selection rules and re-run `train`; do not swap models after reading the tables.
