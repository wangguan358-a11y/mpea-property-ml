# 03 Test evaluation and interpretation

- [spec_version](../docs/development.md#spec_version): `2.2`
- Config: `default`
- code_commit (code that made the results): `74f5bb4aec9b5540741be4bc224c841bfd695b49`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (evaluate): `20261206T134624Z`
- Results created (UTC): 2026-12-06T13:46:24+00:00
- Report created (UTC): 2026-12-06T14:08:11+00:00 (code_commit `74f5bb4aec9b5540741be4bc224c841bfd695b49`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## Test scores and usability

| task_id | floor_control | evaluation_scope | selected | n_test_groups | test_r2 | test_mae | test_rmse | cv_mae ± sd / worst | cv_r2 ± sd | floor_mae_test | mae_improvement_vs_floor_pct | n_groups_improved / n_test_groups | test_position | repro_check | load_check | beats baseline (check fixed before testing) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | Mean | `internal_holdout` | Extra Trees (direct, engineered) | 58 | 0.67 | 69.1 | 117 | 72.0 ± 14.0 / 105 | 0.70 ± 0.09 | 163 | +57.6% | 46 / 58 | `within_cv_range` | passed | passed | yes |
| `ys` | Mean | `internal_holdout` | Extra Trees (direct, original) | 78 | 0.76 | 182 | 248 | 230 ± 30.5 / 297 | 0.69 ± 0.06 | 415 | +56.1% | 70 / 78 | `within_cv_range` | passed | passed | yes |
| `uts_t` | Mean | `internal_holdout` | GP (direct, original) | 20 | -0.29 | 218 | 267 | 223 ± 27.2 / 267 | 0.18 ± 0.15 | 252 | +13.4% | 12 / 20 | `within_cv_range` | passed | passed | yes |
| `elong_t` | Mean | `internal_holdout` | LightGBM untuned (direct, engineered) | 17 | 0.13 | 12.5 | 17.7 | 16.8 ± 3.11 / 20.8 | 0.16 ± 0.24 | 18.7 | +33.1% | 14 / 17 | `within_cv_range` | passed | passed | yes |
| `ys_ht` | Base | `internal_holdout` | Extra Trees (ratio, grouped) | 17 | 0.70 | 136 | 196 | 109 ± 19.4 / 142 | 0.78 ± 0.09 | 690 | +80.3% | 16 / 17 | `within_cv_range` | passed | passed | yes |
| `e_exp` | Base | `internal_holdout` | Extra Trees (delta, original) | 10 | -1.28 | 16.2 | 38.9 | 23.2 ± 7.35 / 37.9 | 0.45 ± 0.43 | 35.0 | +53.6% | 5 / 10 | `within_cv_range` | passed | passed | yes |

_The test set scored the selected scheme only, once. test_position says where the test MAE lies in the range of the outer-fold MAE._

## SHAP clues

| task_id | SHAP unit | top 5 inputs (direction, times in the top 5 of the three tree models) |
|---|---|---|
| `hv` | HV | `d_vec` (-, 3/3), `d_dchi` (+, 3/3), `x_Ti` (+, 1/3), `processing` (·, 2/3), `xcat_tm_3d` (-, 2/3) |
| `ys` | MPa | `test_temperature` (-, 3/3), `test_type` (·, 3/3), `x_Mo` (+, 3/3), `processing` (·, 3/3), `x_Al` (+, 1/3) |
| `uts_t` | MPa | `processing` (·, 3/3), `test_temperature` (-, 2/3), `x_Al` (+, 1/3), `x_Ni` (-, 1/3), `x_Mo` (+, 1/3) |
| `elong_t` | % | `d_e_rom` (+, 3/3), `d_smix` (-, 3/3), `xcat_tm_3d` (+, 2/3), `x_Fe` (+, 2/3), `x_Ni` (+, 1/3) |
| `ys_ht` | log ratio (exp(phi) - 1 ~ relative change) | `d_homologous_t` (-, 3/3), `test_temperature` (-, 3/3), `d_dchi` (+, 1/3), `processing` (·, 2/3), `d_tm` (+, 1/3) |
| `e_exp` | GPa (difference from base_y) | `x_Cr` (-, 3/3), `x_Fe` (-, 2/3), `x_Cu` (-, 3/3), `processing` (·, 1/3), `x_Co` (-, 2/3) |

_Direction: sign of the correlation between an input's value and its SHAP (· for categorical inputs). SHAP is an association in the predictions, not a causal effect._

## Main figures

![Predicted vs measured (parity; filled: test, hollow: development OOF, y=x)](../figures/readme/fig2_parity.png)

![Young's modulus: rule of mixtures vs the final model (e_exp)](../figures/03_evaluation/physics_baseline.png)

![SHAP beeswarm (selected scheme, out of fold) (1/2)](../figures/03_evaluation/shap_beeswarm_p1.png)

![SHAP beeswarm (selected scheme, out of fold) (2/2)](../figures/03_evaluation/shap_beeswarm_p2.png)

![Outer-fold and test MAE of the selected scheme and the floor (1/2)](../figures/03_evaluation/locked_floor_test_p1.png)

![Outer-fold and test MAE of the selected scheme and the floor (2/2)](../figures/03_evaluation/locked_floor_test_p2.png)


## Ranking (descriptive, added after the first results)

| task_id | test Spearman ρ | CV Spearman ρ, mean ± SD over the main folds | top 10% of the test set by prediction also in the top 10% measured |
|---|---|---|---|
| `hv` | 0.88 (n = 76) | 0.86 ± 0.06 (5 folds) | 4 / 8 |
| `ys` | 0.87 (n = 193) | 0.84 ± 0.04 (5 folds) | 13 / 19 |
| `uts_t` | 0.38 (n = 39) | 0.44 ± 0.15 (5 folds) | 3 / 4 |
| `elong_t` | 0.58 (n = 39) | 0.56 ± 0.23 (5 folds) | 0 / 4 |
| `ys_ht` | 0.88 (n = 56) | 0.89 ± 0.06 (5 folds) | 4 / 6 |
| `e_exp` | -0.05 (n = 64) | 0.73 ± 0.17 (5 folds) | 2 / 6 |

_Spearman ρ between predicted and measured values, computed from the saved predictions without retraining: once on the test set, and per fold of the main CV partition (development out-of-fold predictions), summarized as mean ± SD over the folds. A screening use ranks candidates rather than reading single values, so this is the number to look at for `hv`. Descriptive only: added after the first results and not used by any check or by the Reading._

_`ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`: the records span several test temperatures or test types, so ρ also counts ranking across conditions (a hot test below a room-temperature one), which is not how these models would be used to compare alloys._


## Permutation importance and physical interpretation (hypotheses)

For each model of the selected scheme's main folds, one column (or all columns of a family together) of that fold's validation records was shuffled; the MAE increase was averaged over 10 shuffles and summarized as mean ± SD over 5 folds (in the target's unit). The effect direction of the top 5 columns comes from ALE of the final model on the development records (partial dependence per level for categories). The test set is not touched, and none of this is used for selection or the check.

Reading rules: correlated columns share importance, so families are read first and single columns support them. Only columns with mean − SD > 0 are interpreted, and a hypothesis is adopted only when the direction agrees with the hypothesis library. Columns without a library entry, or with the opposite direction, get no new mechanism; possible confounding is described instead.

### `hv` (HV, Extra Trees (direct, engineered))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| descriptors | 6 | 71.5 ± 12.1 | yes |
| element fractions | 23 | 50.8 ± 6.87 | yes |
| category fractions | 5 | 18.4 ± 6.28 | yes |
| processing | 1 | 7.04 ± 4.86 | yes |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `d_vec` | 35.2 ± 6.67 | yes | non-monotonic | non-monotonic (hv-vec) |
| 2 | `x_Ti` | 18.3 ± 3.44 | yes | non-monotonic | non-monotonic (hv-sigma) |
| 3 | `d_dchi` | 17.5 ± 7.42 | yes | ↑ | agrees with the library (hv-dchi) |
| 4 | `xcat_tm_3d` | 9.06 ± 4.99 | yes | ↓ | no library entry |
| 5 | `processing` | 7.67 ± 6.71 | yes | POWDER > OTHER > WROUGHT > ANNEAL > CAST | agrees with the library (hv-processing) |
| 6 | `x_Cr` | 7.11 ± 2.01 | yes | — | — |
| 7 | `x_Ni` | 6.68 ± 1.46 | yes | — | — |
| 8 | `x_Fe` | 4.60 ± 2.51 | yes | — | — |
| 9 | `x_Mn` | 4.55 ± 1.24 | yes | — | — |
| 10 | `d_smix` | 4.48 ± 1.72 | yes | — | — |

- Shuffling a whole family raises the fold MAE for descriptors (+71.5 ± 12.1 HV), element fractions (+50.8 ± 6.87 HV), category fractions (+18.4 ± 6.28 HV) and processing (+7.04 ± 4.86 HV).
- Of the top single columns, `d_dchi` (↑) and `processing` (POWDER > OTHER > WROUGHT > ANNEAL > CAST) match the hypothesis library — possible reason (hypothesis): a larger electronegativity difference favours ordered phases and intermetallics; cold work raises dislocation density, and powder routes give fine grains and oxide dispersions.
- `d_vec` (highest near 6.26) and `x_Ti` (highest near 0.2): non-monotonic, so the library direction is not adopted; `xcat_tm_3d` (↓): more likely a marker of the alloy family (high x_Hf, x_Zr or x_Ta, for example, means the Hf-Nb-Ta-Ti-Zr family) or of the few laboratories that report it than an effect of the column itself.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP agrees: `d_vec` is first in all 3 tree models (mean |SHAP| rank: RF 1, ExtraTrees 1, LightGBM 1).

![hv permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_hv.png)

![hv permutation importance by family](../figures/03_evaluation/perm_importance_groups_hv.png)

### `ys` (MPa, Extra Trees (direct, original))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| test conditions | 2 | 274 ± 32.7 | yes |
| element fractions | 26 | 187 ± 24.3 | yes |
| processing | 1 | 35.6 ± 12.7 | yes |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `test_temperature` | 204 ± 46.2 | yes | ↓ | no library entry |
| 2 | `test_type` | 123 ± 43.1 | yes | C > T | agrees with the library (ys-test-type) |
| 3 | `x_Mo` | 50.3 ± 9.56 | yes | non-monotonic | non-monotonic (ys-refractory) |
| 4 | `x_Al` | 34.6 ± 21.7 | yes | non-monotonic | non-monotonic (ys-al) |
| 5 | `processing` | 33.3 ± 8.35 | yes | POWDER > WROUGHT > OTHER > ANNEAL > CAST | agrees with the library (ys-processing) |
| 6 | `x_Ti` | 21.9 ± 9.28 | yes | — | — |
| 7 | `x_Cr` | 21.2 ± 8.85 | yes | — | — |
| 8 | `x_Ta` | 20.1 ± 12.0 | yes | — | — |
| 9 | `x_Nb` | 18.1 ± 1.70 | yes | — | — |
| 10 | `x_Co` | 17.7 ± 6.71 | yes | — | — |

- Shuffling a whole family raises the fold MAE for test conditions (+274 ± 32.7 MPa), element fractions (+187 ± 24.3 MPa) and processing (+35.6 ± 12.7 MPa).
- Of the top single columns, `test_type` (C > T) and `processing` (POWDER > WROUGHT > OTHER > ANNEAL > CAST) match the hypothesis library — possible reason (hypothesis): compression data are mostly refractory BCC alloys (brittle in tension), so test_type mainly carries the alloy family, not the test method itself; cold work, fine grains and precipitates raise the yield strength.
- `test_temperature` (↓): no entry in the hypothesis library for this task, so no mechanism is proposed (correlated columns may share the importance); `x_Mo` (highest near 0.14) and `x_Al` (highest near 0.17): non-monotonic, so the library direction is not adopted.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP partly agrees: `test_temperature` is first in 2 of 3 tree models (mean |SHAP| rank: RF 1, ExtraTrees 3, LightGBM 1).

![ys permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_ys.png)

![ys permutation importance by family](../figures/03_evaluation/perm_importance_groups_ys.png)

### `uts_t` (MPa, GP (direct, original))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| element fractions | 17 | 28.3 ± 11.2 | yes |
| processing | 1 | 22.1 ± 24.9 | no |
| test conditions | 1 | 20.6 ± 23.7 | no |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `processing` | 20.8 ± 25.2 | no | WROUGHT > CAST > ANNEAL | mean − SD ≤ 0 |
| 2 | `test_temperature` | 20.0 ± 23.5 | no | ↓ | mean − SD ≤ 0 |
| 3 | `x_Al` | 11.3 ± 12.3 | no | ↑ | mean − SD ≤ 0 |
| 4 | `x_Ni` | 10.2 ± 8.96 | yes | ↓ | no library entry |
| 5 | `x_Mo` | 6.33 ± 5.74 | yes | ↑ | no library entry |
| 6 | `x_Hf` | 4.22 ± 4.00 | yes | — | — |
| 7 | `x_Fe` | 1.96 ± 1.97 | no | — | — |
| 8 | `x_Nb` | 1.44 ± 1.17 | yes | — | — |
| 9 | `x_Mn` | 1.08 ± 4.47 | no | — | — |
| 10 | `x_Sn` | 0.303 ± 1.32 | no | — | — |

- Shuffling a whole family raises the fold MAE for element fractions (+28.3 ± 11.2 MPa); for processing and test conditions the increase stays within one SD of zero.
- No top single column with mean − SD > 0 matches the hypothesis library.
- `x_Ni` (↓) and `x_Mo` (↑): more likely a marker of the alloy family (high x_Hf, x_Zr or x_Ta, for example, means the Hf-Nb-Ta-Ti-Zr family) or of the few laboratories that report it than an effect of the column itself; UTS depends on grain size, annealing temperature and time and precipitation state, none of which are inputs, which is why the model improves on the baseline by only +13.4%.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP partly agrees: `processing` is first in 2 of 3 tree models (mean |SHAP| rank: RF 1, ExtraTrees 1, LightGBM 2).

![uts_t permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_uts_t.png)

![uts_t permutation importance by family](../figures/03_evaluation/perm_importance_groups_uts_t.png)

### `elong_t` (%, LightGBM untuned (direct, engineered))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| descriptors | 6 | 3.39 ± 2.28 | yes |
| category fractions | 4 | 1.51 ± 1.40 | yes |
| element fractions | 16 | 1.37 ± 0.963 | yes |
| test conditions | 2 | 0.378 ± 0.994 | no |
| processing | 1 | 0.275 ± 0.397 | no |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `xcat_tm_3d` | 1.12 ± 1.38 | no | ↑ | mean − SD ≤ 0 |
| 2 | `d_e_rom` | 0.716 ± 1.48 | no | non-monotonic | mean − SD ≤ 0 |
| 3 | `x_Fe` | 0.644 ± 0.343 | yes | non-monotonic | no library entry |
| 4 | `xcat_tm_4d5d` | 0.467 ± 0.803 | no | ↓ | mean − SD ≤ 0 |
| 5 | `x_Nb` | 0.467 ± 0.601 | no | ↓ | mean − SD ≤ 0 |
| 6 | `d_dchi` | 0.4 ± 0.955 | no | — | — |
| 7 | `d_smix` | 0.399 ± 0.867 | no | — | — |
| 8 | `d_homologous_t` | 0.367 ± 0.937 | no | — | — |
| 9 | `d_tm` | 0.33 ± 0.229 | yes | — | — |
| 10 | `d_vec` | 0.305 ± 0.226 | yes | — | — |

- Shuffling a whole family raises the fold MAE for descriptors (+3.39 ± 2.28 %), category fractions (+1.51 ± 1.40 %) and element fractions (+1.37 ± 0.96 %); for test conditions and processing the increase stays within one SD of zero.
- No top single column with mean − SD > 0 matches the hypothesis library.
- `x_Fe` (non-monotonic, highest near 0.55): more likely a marker of the alloy family (high x_Hf, x_Zr or x_Ta, for example, means the Hf-Nb-Ta-Ti-Zr family) or of the few laboratories that report it than an effect of the column itself; elongation is sensitive to defects and specimen geometry and differs between laboratories, one source of the large error.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP ranks `xcat_tm_3d` lower: it is first in none of the 3 tree models (mean |SHAP| rank: RF 3, ExtraTrees 6, LightGBM 5).

![elong_t permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_elong_t.png)

![elong_t permutation importance by family](../figures/03_evaluation/perm_importance_groups_elong_t.png)

### `ys_ht` (MPa, Extra Trees (ratio, grouped))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| test conditions | 3 | 229 ± 59.7 | yes |
| descriptors | 6 | 49.1 ± 16.0 | yes |
| category fractions | 4 | 21.2 ± 16.9 | yes |
| processing | 1 | 9.24 ± 8.02 | yes |
| the reference value base_y | 1 | -0.65 ± 1.52 | no |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `d_homologous_t` | 100 ± 30.3 | yes | ↓ | agrees with the library (ysht-temperature) |
| 2 | `test_temperature` | 75.5 ± 21.5 | yes | ↓ | agrees with the library (ysht-temperature) |
| 3 | `d_dchi` | 19.2 ± 11.0 | yes | non-monotonic | no library entry |
| 4 | `xcat_sp_metal` | 10.2 ± 9.70 | yes | ↑ | no library entry |
| 5 | `processing` | 9.05 ± 8.46 | yes | CAST > ANNEAL > OTHER > POWDER > WROUGHT | agrees with the library (ysht-processing) |
| 6 | `test_type` | 5.34 ± 6.78 | no | — | — |
| 7 | `d_tm` | 5.14 ± 5.50 | no | — | — |
| 8 | `xcat_tm_4d5d` | 5.07 ± 4.38 | yes | — | — |
| 9 | `xcat_tm_3d` | 4.23 ± 3.84 | yes | — | — |
| 10 | `d_delta` | 4.03 ± 4.04 | no | — | — |

- Shuffling a whole family raises the fold MAE for test conditions (+229 ± 59.7 MPa), descriptors (+49.1 ± 16.0 MPa), category fractions (+21.2 ± 16.9 MPa) and processing (+9.24 ± 8.02 MPa); for the reference value base_y the increase stays within one SD of zero.
- Of the top single columns, `d_homologous_t` (↓), `test_temperature` (↓) and `processing` (CAST > ANNEAL > OTHER > POWDER > WROUGHT) match the hypothesis library — possible reason (hypothesis): a higher homologous temperature helps thermally activated dislocation motion, and above about 0.5–0.6 Tm diffusion, recovery and grain-boundary sliding set in; cold-worked and fine-grained states lose more strength at temperature.
- `d_dchi` (non-monotonic, highest near 0.34): no entry in the hypothesis library for this task, so no mechanism is proposed (correlated columns may share the importance); `xcat_sp_metal` (↑): more likely a marker of the alloy family (high x_Hf, x_Zr or x_Ta, for example, means the Hf-Nb-Ta-Ti-Zr family) or of the few laboratories that report it than an effect of the column itself.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP agrees: `d_homologous_t` is first in all 3 tree models (mean |SHAP| rank: RF 1, ExtraTrees 1, LightGBM 1).

![ys_ht permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_ys_ht.png)

![ys_ht permutation importance by family](../figures/03_evaluation/perm_importance_groups_ys_ht.png)

### `e_exp` (GPa, Extra Trees (delta, original))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| element fractions | 18 | 11.2 ± 5.99 | yes |
| processing | 1 | 2.74 ± 1.97 | yes |
| the reference value base_y | 1 | 0.924 ± 0.428 | yes |
| test conditions | 1 | -7.11e-16 ± 1.59e-15 | no |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `x_Cu` | 2.38 ± 4.13 | no | non-monotonic | mean − SD ≤ 0 |
| 2 | `processing` | 2.25 ± 1.73 | yes | WROUGHT > POWDER > CAST | agrees with the library (eexp-processing) |
| 3 | `x_Cr` | 1.89 ± 3.15 | no | ↓ | mean − SD ≤ 0 |
| 4 | `x_Fe` | 1.79 ± 2.62 | no | ↓ | mean − SD ≤ 0 |
| 5 | `x_Co` | 1.75 ± 3.46 | no | non-monotonic | mean − SD ≤ 0 |
| 6 | `x_Ti` | 1.64 ± 0.958 | yes | — | — |
| 7 | `x_Nb` | 1.54 ± 1.69 | no | — | — |
| 8 | `x_Al` | 1.30 ± 0.946 | yes | — | — |
| 9 | `base_y` | 1.20 ± 0.517 | yes | — | — |
| 10 | `x_Hf` | 0.228 ± 0.416 | no | — | — |

- Shuffling a whole family raises the fold MAE for element fractions (+11.2 ± 5.99 GPa), processing (+2.74 ± 1.97 GPa) and the reference value base_y (+0.92 ± 0.43 GPa); for test conditions the increase stays within one SD of zero.
- Of the top single columns, `processing` (WROUGHT > POWDER > CAST) matches the hypothesis library — possible reason (hypothesis): processing can bring texture (elastic anisotropy) and porosity from powder or additive routes; on the development records the measured modulus lies below the rule of mixtures on average (-29.2 GPa, 80% of records below, Hf-Nb-Ta-Ti-Zr family -23.7 GPa over 6 records) — possible reason (hypothesis): the atom-fraction-weighted (Voigt-type) rule overestimates the modulus.
- With 109 records in 50 groups (largest group 47.7%) the ranking is unstable, and the measurement method (tensile slope, ultrasonic, nanoindentation), which is not in the data, can also end up in the residual.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP partly agrees: `x_Cu` is first in 1 of 3 tree models (mean |SHAP| rank: RF 1, ExtraTrees 3, LightGBM 3).

![e_exp permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_e_exp.png)

![e_exp permutation importance by family](../figures/03_evaluation/perm_importance_groups_e_exp.png)

**All reasons are hypotheses, not conclusions; testing them would need phase or microstructure data, or experiments.**

**Caveats:**
- Permutation importance and effect directions are associations in the model's predictions, not causal effects.
- Correlated columns (x_Al, xcat_sp_metal, d_vec, d_delta and others) share importance. A low-ranked single column may still matter, so families are read first and single columns support them.
- When ALE moves one composition column, the other composition columns are not renormalized and the descriptors (d_*) are not recomputed. Composition is closed data (fractions sum to 1), so this is not the effect of adding that element alone.
- Computed on development records only, without touching the test set; never used for selection or the check.


## Conclusions

- Beat the baseline (check fixed before testing): 6/6: `hv` Extra Trees (direct, engineered), `ys` Extra Trees (direct, original), `uts_t` GP (direct, original), `elong_t` LightGBM untuned (direct, engineered), `ys_ht` Extra Trees (ratio, grouped), `e_exp` Extra Trees (delta, original).
- Of the 6 tasks with a test set, the test MAE did not fall below the floor for 0. Even above the floor, whether a model can screen alloys depends on the error each property can tolerate.
- Placed in the distribution of the selected scheme's outer-fold MAE, the test MAE is within range for 6 tasks, above the largest for 0 and below the smallest for 0. Read this comparison with care for tasks whose number of test groups lies outside the range of the validation folds (`hv`, `ys`, `e_exp`).
- Test MAE by input-coverage status: `hv` In 67.9 (52 records), Partial 64.7 (22 records), Strong 146 (2 records); `ys` In 167 (170 records), Partial 301 (22 records), Strong 141 (1 records); `uts_t` In 237 (33 records), Partial 118 (5 records), Strong 102 (1 records); `elong_t` In 12.9 (27 records), Partial 11.4 (7 records), Strong 11.7 (5 records); `ys_ht` In 139 (43 records), Partial 127 (13 records); `e_exp` In 95.5 (7 records), Partial 10.8 (8 records), Strong 5.80 (49 records). The coverage flags are warnings only; no record was removed because of them.
- Top SHAP inputs (out of fold, development only): `hv` `d_vec`, `d_dchi`; `ys` `test_temperature`, `test_type`; `uts_t` `processing`, `test_temperature`; `elong_t` `d_e_rom`, `d_smix`; `ys_ht` `d_homologous_t`, `test_temperature`; `e_exp` `x_Cr`, `x_Fe`. SHAP describes associations in the model's predictions, not causal effects. Composition is closed data (fractions sum to 1), so the SHAP of one element is not the effect of adding that element alone.
- Every evaluated task has a test set. The test set is an internal hold-out from the same data, not prospective external validation.

## Next steps

- Example predictions: `reports/04_prediction.md`. Model cards are in `reports/model_cards/`.
- Tables: `runs/<task_id>/tables/` (test_predictions, large_errors, coverage_errors, shap_global and others) and `runs/deliverables.json`. Models and parameters are not changed after seeing the test results.
