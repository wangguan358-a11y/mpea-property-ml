# 02 Model selection and diagnostics

- [spec_version](../docs/development.md#spec_version): `2.3`
- Config: `default`
- code_commit (code that made the results): `f87b529f27f142715851050c5d84bafbeba1e124`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Results created (UTC): 2026-12-16T05:29:32+00:00 to 2026-12-16T06:14:16+00:00
- Report created (UTC): 2026-12-16T06:34:31+00:00 (code_commit `f87b529f27f142715851050c5d84bafbeba1e124`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## Unified metrics and selection

| task_id | floor_control | n_dev_records | n_dev_groups | selected | cv_mae ± sd | worst_fold_mae | cv_r2 ± sd | oof_r2 | floor_mae | improvement_vs_floor_pct | beat_floor_rate | stability_grade | selection_agreement | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | Mean | 298 | 230 | Extra Trees (direct, engineered) | 78.5 ± 14.0 | 111 | 0.67 ± 0.08 | 0.68 | 164 | +52.0% | 1.00 | relatively_stable | 0.80 (5 sets) | `model_selected` |
| `ys` | Mean | 842 | 313 | Extra Trees (direct, grouped) | 227 ± 28.3 | 299 | 0.67 ± 0.09 | 0.67 | 470 | +51.7% | 1.00 | relatively_stable | 0.60 (5 sets) | `model_selected` |
| `uts_t` | Mean | 241 | 79 | Extra Trees (direct, grouped) | 201 ± 32.3 | 260 | 0.13 ± 0.28 | 0.19 | 242 | +16.9% | 0.92 | relatively_stable | 0.20 (5 sets) | `model_selected` |
| `elong_t` | Mean | 237 | 68 | RF (direct, engineered) | 16.6 ± 2.88 | 21.6 | 0.03 ± 0.62 | 0.17 | 20.3 | +18.3% | 0.92 | relatively_unstable | 0.40 (5 sets) | `model_selected` |
| `ys_ht` | Base | 221 | 66 | Extra Trees (ratio, grouped) | 125 ± 24.2 | 175 | 0.74 ± 0.10 | 0.76 | 748 | +83.3% | 1.00 | relatively_stable | 0.60 (5 sets) | `model_selected` |
| `e_exp` | Base | 95 | 40 | LightGBM untuned (delta, original) | 29.5 ± 15.6 | 66.3 | -0.31 ± 0.96 | 0.18 | 40.1 | +26.5% | 0.84 | relatively_stable | 0.40 (5 sets) | `model_selected` |

_CV metrics are the mean ± SD over all outer folds (sets × folds); Ridge and tuned LightGBM are scored by nested CV. worst_fold_mae is the MAE of the worst outer fold. Units differ by task and are never averaged across tasks._

## Split methods and physics reference values

| task_id | scheme diagnosed | comp_key CV MAE | random KFold ratio (counterexample) | doi ratio | comp_key+doi ratio | Base control CV MAE | best direct | best delta / ratio |
|---|---|---|---|---|---|---|---|---|
| `hv` | Extra Trees (direct, engineered) | 79.6 | 0.96 | 1.37 | 1.29 | — | — | — |
| `ys` | Extra Trees (direct, grouped) | 227 | 0.76 | 1.16 | 1.33 | — | — | — |
| `uts_t` | Extra Trees (direct, grouped) | 206 | 0.75 | 1.13 | 1.18 | — | — | — |
| `elong_t` | RF (direct, engineered) | 16.9 | 0.81 | 1.02 | 1.11 | — | — | — |
| `ys_ht` | Extra Trees (ratio, grouped) | 121 | 0.86 | 1.11 | 1.44 | 748 | 152 | 124 |
| `e_exp` | LightGBM untuned (delta, original) | 35.8 | 0.34 | 1.06 | 1.45 | 40.1 | 33.3 | 29.5 |

_Ratios are relative to the MAE of composition-grouped CV (comp_key). Random KFold puts one composition in both training and validation: a **counterexample**, never used for selection._

## Main figures

![Split sensitivity (ratio to composition-grouped CV)](../figures/readme/fig1_split_sensitivity.png)


## Conclusions

- A model more than 2% better than the floor was selected for 6/6 tasks (`hv` Extra Trees (direct, engineered), CV MAE 78.5 HV against 164 for the Mean control, +52.0%, `ys` Extra Trees (direct, grouped), CV MAE 227 MPa against 470 for the Mean control, +51.7%, `uts_t` Extra Trees (direct, grouped), CV MAE 201 MPa against 242 for the Mean control, +16.9%, `elong_t` RF (direct, engineered), CV MAE 16.6 % against 20.3 for the Mean control, +18.3%, `ys_ht` Extra Trees (ratio, grouped), CV MAE 125 MPa against 748 for the Base control, +83.3%, `e_exp` LightGBM untuned (delta, original), CV MAE 29.5 GPa against 40.1 for the Base control, +26.5%). The selected scheme of `e_exp` reached a CV MAE of 29.5 GPa, better than the rule of mixtures (Base control) at 40.1 GPa. The selected scheme of `ys_ht` reached a CV MAE of 125 MPa, better than the Base control that uses the room-temperature value as it is at 748 MPa.
- The CV MAE of random KFold (the counterexample) was 0.34–0.96× that of composition-grouped CV (`e_exp` 0.34, `uts_t` 0.75, `ys` 0.76, `elong_t` 0.81, `ys_ht` 0.86, `hv` 0.96). The further below 1, the more an ungrouped split flatters the score; how much depends on the task, and for some it is close to 1. The clearer finding is that alloys from publications the model has not seen are harder to predict: grouping by publication (doi) gives 1.02–1.37× (above 1 for 6/6 tasks); the strict version grouping by composition and publication (comp_key+doi) gives 1.11–1.45× (above 1 for 6/6 tasks). This is an approximation with the final parameters fixed and is not used for selection.
- MAE across folds of the selected schemes: `hv` SD 14.0, worst 111 HV, `ys` SD 28.3, worst 299 MPa, `uts_t` SD 32.3, worst 260 MPa, `elong_t` SD 2.88, worst 21.6 %, `ys_ht` SD 24.2, worst 175 MPa, `e_exp` SD 15.6, worst 66.3 GPa. Fold sets: 5. Selection agreement of half or less, so the choice is sensitive to the partition: `uts_t`, `elong_t`, `e_exp` (the data may not yet be enough to tell the schemes apart).
- The three tree models (fold-by-fold against RF) were comparable 8, better 6 and worse 4 times. Nested tuning of LightGBM improved on the untuned version by more than 2% for 1/6 tasks (`elong_t`); without an improvement, the data do not support finer parameters.
- Feature versions with descriptors against `original` (same model and mode): better 66, comparable 33, worse 21. Monotone constraints were compared for 4 tasks and cost at most 2% accuracy for 3. Of the 6 tasks with a learning curve, still decreasing: `hv`, `ys`, `ys_ht` (more data on new compositions would likely help).
- All of these are development-side scores, not independent test scores. The CV MAE used for selection is optimistic for the chosen scheme, so generalization is checked once on the held-out test set in `evaluate`.

## Next steps

- Test evaluation: `reports/03_evaluation.md`. Per-task figures are in `figures/02_model_selection/` (three tree models, selection stability, tuning process, parameters and error, learning curves, final_oof, MAE by group).
- Tables are in `runs/<task_id>/tables/` (stage_a_results, stability_table, assessment_table and others). To change the selection criteria, revise the selection rules and re-run `train`; do not swap models after reading the tables.
