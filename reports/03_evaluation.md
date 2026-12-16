# 03 Test evaluation and interpretation

- [spec_version](../docs/development.md#spec_version): `2.3`
- Config: `default`
- code_commit (code that made the results): `f87b529f27f142715851050c5d84bafbeba1e124`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (evaluate): `20261216T061419Z`
- Results created (UTC): 2026-12-16T06:14:19+00:00
- Report created (UTC): 2026-12-16T06:34:31+00:00 (code_commit `f87b529f27f142715851050c5d84bafbeba1e124`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## Test scores and usability

| task_id | floor_control | evaluation_scope | selected | n_test_groups | test_r2 | test_mae | test_rmse | cv_mae ± sd / worst | cv_r2 ± sd | floor_mae_test | mae_improvement_vs_floor_pct | n_groups_improved / n_test_groups | test_position | repro_check | load_check | beats baseline (check fixed before testing) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | Mean | `internal_holdout` | Extra Trees (direct, engineered) | 56 | 0.73 | 71.6 | 98.6 | 78.5 ± 14.0 / 111 | 0.67 ± 0.08 | 154 | +53.5% | 44 / 56 | `within_cv_range` | passed | passed | yes |
| `ys` | Mean | `internal_holdout` | Extra Trees (direct, grouped) | 75 | 0.77 | 192 | 276 | 227 ± 28.3 / 299 | 0.67 ± 0.09 | 472 | +59.2% | 65 / 75 | `better_than_cv` | passed | passed | yes |
| `uts_t` | Mean | `internal_holdout` | Extra Trees (direct, grouped) | 19 | 0.08 | 262 | 360 | 201 ± 32.3 / 260 | 0.13 ± 0.28 | 308 | +15.0% | 11 / 19 | `worse_than_cv` | passed | passed | yes |
| `elong_t` | Mean | `internal_holdout` | RF (direct, engineered) | 15 | 0.33 | 16.0 | 21.1 | 16.6 ± 2.88 / 21.6 | 0.03 ± 0.62 | 22.1 | +27.5% | 9 / 15 | `within_cv_range` | passed | passed | yes |
| `ys_ht` | Base | `internal_holdout` | Extra Trees (ratio, grouped) | 17 | 0.72 | 119 | 141 | 125 ± 24.2 / 175 | 0.74 ± 0.10 | 757 | +84.3% | 16 / 17 | `within_cv_range` | passed | passed | yes |
| `e_exp` | Base | `internal_holdout` | LightGBM untuned (delta, original) | 10 | 0.60 | 31.6 | 35.2 | 29.5 ± 15.6 / 66.3 | -0.31 ± 0.96 | 35.7 | +11.5% | 5 / 10 | `within_cv_range` | passed | passed | yes |

_The test set scored the selected scheme only, once. test_position says where the test MAE lies in the range of the outer-fold MAE._

## SHAP clues

| task_id | SHAP unit | top 5 inputs (direction, times in the top 5 of the three tree models) |
|---|---|---|
| `hv` | HV | `d_vec` (-, 3/3), `d_dchi` (+, 3/3), `processing` (·, 3/3), `x_Mo` (+, 1/3), `x_Ti` (+, 1/3) |
| `ys` | MPa | `test_type` (·, 3/3), `d_homologous_t` (-, 2/3), `test_temperature` (-, 2/3), `processing` (·, 3/3), `d_vec` (-, 2/3) |
| `uts_t` | MPa | `processing` (·, 3/3), `d_homologous_t` (-, 3/3), `test_temperature` (-, 1/3), `d_smix` (+, 2/3), `d_tm` (+, 1/3) |
| `elong_t` | % | `xcat_tm_3d` (+, 3/3), `d_smix` (-, 3/3), `d_e_rom` (+, 3/3), `x_Fe` (+, 2/3), `d_dchi` (-, 1/3) |
| `ys_ht` | log ratio (exp(phi) - 1 ~ relative change) | `d_homologous_t` (-, 3/3), `test_temperature` (-, 3/3), `d_dchi` (+, 0/3), `processing` (·, 1/3), `xcat_sp_metal` (+, 0/3) |
| `e_exp` | GPa (difference from base_y) | `x_Cu` (-, 3/3), `x_Ti` (-, 2/3), `x_Nb` (-, 0/3), `x_Cr` (-, 3/3), `x_Fe` (-, 3/3) |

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
| `hv` | 0.87 (n = 67) | 0.85 ± 0.01 (5 folds) | 4 / 7 |
| `ys` | 0.87 (n = 192) | 0.83 ± 0.04 (5 folds) | 11 / 19 |
| `uts_t` | 0.44 (n = 47) | 0.46 ± 0.27 (5 folds) | 2 / 5 |
| `elong_t` | 0.69 (n = 47) | 0.34 ± 0.27 (5 folds) | 1 / 5 |
| `ys_ht` | 0.87 (n = 64) | 0.88 ± 0.03 (5 folds) | 3 / 6 |
| `e_exp` | 0.74 (n = 14) | 0.13 ± 0.36 (5 folds) | 0 / 1 |

_Spearman ρ between predicted and measured values, computed from the saved predictions without retraining: once on the test set, and per fold of the main CV partition (development out-of-fold predictions), summarized as mean ± SD over the folds. A screening use ranks candidates rather than reading single values, so this is the number to look at for `hv`. Descriptive only: added after the first results and not used by any check or by the Reading._

_`ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`: the records span several test temperatures or test types, so ρ also counts ranking across conditions (a hot test below a room-temperature one), which is not how these models would be used to compare alloys._


## Permutation importance and physical interpretation (hypotheses)

For each model of the selected scheme's main folds, one column (or all columns of a family together) of that fold's validation records was shuffled; the MAE increase was averaged over 10 shuffles and summarized as mean ± SD over 5 folds (in the target's unit). The effect direction of the top 5 columns comes from ALE of the final model on the development records (partial dependence per level for categories). The test set is not touched, and none of this is used for selection or the check.

Reading rules: correlated columns share importance, so families are read first and single columns support them. Only columns with mean − SD > 0 are interpreted, and a hypothesis is adopted only when the direction agrees with the hypothesis library. Columns without a library entry, or with the opposite direction, get no new mechanism; possible confounding is described instead.

### `hv` (HV, Extra Trees (direct, engineered))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| descriptors | 6 | 59.0 ± 6.72 | yes |
| element fractions | 25 | 45.0 ± 8.94 | yes |
| category fractions | 5 | 16.6 ± 4.50 | yes |
| processing | 1 | 10.6 ± 3.50 | yes |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `d_vec` | 28.0 ± 7.74 | yes | non-monotonic | non-monotonic (hv-vec) |
| 2 | `x_Ti` | 13.6 ± 3.24 | yes | non-monotonic | non-monotonic (hv-sigma) |
| 3 | `d_dchi` | 13.3 ± 1.90 | yes | ↑ | agrees with the library (hv-dchi) |
| 4 | `processing` | 10.2 ± 4.10 | yes | POWDER > OTHER > WROUGHT > ANNEAL > CAST | agrees with the library (hv-processing) |
| 5 | `xcat_tm_3d` | 9.87 ± 3.19 | yes | ↓ | no library entry |
| 6 | `x_Fe` | 9.44 ± 4.89 | yes | — | — |
| 7 | `x_Mo` | 6.54 ± 2.88 | yes | — | — |
| 8 | `x_Cr` | 6.31 ± 2.91 | yes | — | — |
| 9 | `x_Ni` | 4.73 ± 4.17 | yes | — | — |
| 10 | `d_smix` | 3.63 ± 1.92 | yes | — | — |

- Shuffling a whole family raises the fold MAE for descriptors (+59.0 ± 6.72 HV), element fractions (+45.0 ± 8.94 HV), category fractions (+16.6 ± 4.50 HV) and processing (+10.6 ± 3.50 HV).
- Of the top single columns, `d_dchi` (↑) and `processing` (POWDER > OTHER > WROUGHT > ANNEAL > CAST) match the hypothesis library — possible reason (hypothesis): a larger electronegativity difference favours ordered phases and intermetallics; cold work raises dislocation density, and powder routes give fine grains and oxide dispersions.
- `d_vec` (highest near 6.15) and `x_Ti` (highest near 0.2): non-monotonic, so the library direction is not adopted; `xcat_tm_3d` (↓): more likely a marker of the alloy family or of the few laboratories that report it than an effect of the column itself.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP agrees: `d_vec` is first in all 3 tree models (mean |SHAP| rank: RF 1, ExtraTrees 1, LightGBM 1).

![hv permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_hv.png)

![hv permutation importance by family](../figures/03_evaluation/perm_importance_groups_hv.png)

### `ys` (MPa, Extra Trees (direct, grouped))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| test conditions | 3 | 259 ± 52.7 | yes |
| descriptors | 6 | 93.9 ± 26.1 | yes |
| category fractions | 4 | 48.8 ± 17.8 | yes |
| processing | 1 | 26.3 ± 14.1 | yes |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `d_homologous_t` | 97.6 ± 31.1 | yes | ↓ | agrees with the library (ys-temperature) |
| 2 | `test_type` | 90.7 ± 19.3 | yes | C > T | agrees with the library (ys-test-type) |
| 3 | `test_temperature` | 73.0 ± 21.8 | yes | ↓ | agrees with the library (ys-temperature) |
| 4 | `d_vec` | 36.9 ± 14.2 | yes | non-monotonic | no library entry |
| 5 | `d_smix` | 29.1 ± 8.77 | yes | ↑ | no library entry |
| 6 | `processing` | 25.3 ± 15.6 | yes | — | — |
| 7 | `xcat_tm_3d` | 19.9 ± 13.8 | yes | — | — |
| 8 | `d_dchi` | 17.3 ± 9.30 | yes | — | — |
| 9 | `xcat_sp_metal` | 14.9 ± 4.61 | yes | — | — |
| 10 | `xcat_tm_4d5d` | 13.2 ± 7.77 | yes | — | — |

- Shuffling a whole family raises the fold MAE for test conditions (+259 ± 52.7 MPa), descriptors (+93.9 ± 26.1 MPa), category fractions (+48.8 ± 17.8 MPa) and processing (+26.3 ± 14.1 MPa).
- Of the top single columns, `d_homologous_t` (↓), `test_type` (C > T) and `test_temperature` (↓) match the hypothesis library — possible reason (hypothesis): a higher homologous temperature helps thermally activated dislocation motion, and above about 0.5–0.6 Tm diffusion, recovery and grain-boundary sliding set in; compression data are mostly refractory BCC alloys (brittle in tension), so test_type mainly carries the alloy family, not the test method itself.
- `d_vec` (non-monotonic, highest near 7.20): no entry in the hypothesis library for this task, so no mechanism is proposed (correlated columns may share the importance); `d_smix` (↑): more likely the number of components or the alloy family than strengthening by entropy.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP partly agrees: `d_homologous_t` is first in 1 of 2 tree models (mean |SHAP| rank: ExtraTrees 2, LightGBM 1).

![ys permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_ys.png)

![ys permutation importance by family](../figures/03_evaluation/perm_importance_groups_ys.png)

### `uts_t` (MPa, Extra Trees (direct, grouped))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| test conditions | 2 | 33.3 ± 46.4 | no |
| processing | 1 | 30.2 ± 37.4 | no |
| descriptors | 6 | 20.4 ± 28.4 | no |
| category fractions | 4 | 4.85 ± 9.88 | no |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `processing` | 28.2 ± 37.6 | no | WROUGHT > ANNEAL > OTHER > CAST | mean − SD ≤ 0 |
| 2 | `test_temperature` | 14.2 ± 18.4 | no | ↓ | mean − SD ≤ 0 |
| 3 | `d_homologous_t` | 8.77 ± 15.4 | no | ↓ | mean − SD ≤ 0 |
| 4 | `d_smix` | 5.33 ± 5.29 | yes | non-monotonic | no library entry |
| 5 | `d_vec` | 1.96 ± 6.37 | no | non-monotonic | mean − SD ≤ 0 |
| 6 | `d_dchi` | 1.89 ± 4.76 | no | — | — |
| 7 | `xcat_sp_metal` | 1.41 ± 3.36 | no | — | — |
| 8 | `d_delta` | 1.26 ± 3.72 | no | — | — |
| 9 | `xcat_tm_4d5d` | 0.909 ± 3.30 | no | — | — |
| 10 | `d_e_rom` | 0.769 ± 5.33 | no | — | — |

- No family of columns clears mean − SD > 0 when shuffled, so nothing is interpreted.
- No top single column with mean − SD > 0 matches the hypothesis library.
- `d_smix` (non-monotonic, highest near 1.49): more likely the number of components or the alloy family than strengthening by entropy; UTS depends on grain size, annealing temperature and time and precipitation state, none of which are inputs, which is why the model improves on the baseline by only +15.0%.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP partly agrees: `processing` is first in 1 of 3 tree models (mean |SHAP| rank: RF 2, ExtraTrees 1, LightGBM 2).

![uts_t permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_uts_t.png)

![uts_t permutation importance by family](../figures/03_evaluation/perm_importance_groups_uts_t.png)

### `elong_t` (%, RF (direct, engineered))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| category fractions | 4 | 1.66 ± 0.316 | yes |
| descriptors | 6 | 1.12 ± 0.937 | yes |
| element fractions | 16 | 0.756 ± 1.08 | no |
| test conditions | 2 | 0.186 ± 0.545 | no |
| processing | 1 | 0.0866 ± 0.302 | no |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `xcat_tm_3d` | 1.40 ± 0.407 | yes | ↑ | no library entry |
| 2 | `d_e_rom` | 0.691 ± 0.972 | no | non-monotonic | mean − SD ≤ 0 |
| 3 | `x_Nb` | 0.515 ± 0.518 | no | ↓ | mean − SD ≤ 0 |
| 4 | `d_homologous_t` | 0.306 ± 0.602 | no | non-monotonic | mean − SD ≤ 0 |
| 5 | `d_smix` | 0.275 ± 0.488 | no | ↓ | mean − SD ≤ 0 |
| 6 | `d_vec` | 0.224 ± 0.568 | no | — | — |
| 7 | `x_Fe` | 0.169 ± 0.22 | no | — | — |
| 8 | `x_Ni` | 0.0938 ± 0.276 | no | — | — |
| 9 | `xcat_tm_4d5d` | 0.0902 ± 0.162 | no | — | — |
| 10 | `d_tm` | 0.0886 ± 0.266 | no | — | — |

- Shuffling a whole family raises the fold MAE for category fractions (+1.66 ± 0.32 %) and descriptors (+1.12 ± 0.94 %); for element fractions, test conditions and processing the increase stays within one SD of zero.
- No top single column with mean − SD > 0 matches the hypothesis library.
- `xcat_tm_3d` (↑): more likely a marker of the alloy family or of the few laboratories that report it than an effect of the column itself; elongation is sensitive to defects and specimen geometry and differs between laboratories, one source of the large error.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP partly agrees: `xcat_tm_3d` is first in 2 of 3 tree models (mean |SHAP| rank: RF 1, ExtraTrees 2, LightGBM 1).

![elong_t permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_elong_t.png)

![elong_t permutation importance by family](../figures/03_evaluation/perm_importance_groups_elong_t.png)

### `ys_ht` (MPa, Extra Trees (ratio, grouped))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| test conditions | 3 | 239 ± 56.0 | yes |
| descriptors | 6 | 39.0 ± 9.54 | yes |
| category fractions | 4 | 22.4 ± 13.1 | yes |
| processing | 1 | 6.82 ± 9.94 | no |
| the reference value base_y | 1 | -1.83 ± 3.30 | no |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `test_temperature` | 88.3 ± 20.0 | yes | ↓ | agrees with the library (ysht-temperature) |
| 2 | `d_homologous_t` | 87.9 ± 18.9 | yes | ↓ | agrees with the library (ysht-temperature) |
| 3 | `d_dchi` | 16.7 ± 4.98 | yes | non-monotonic | no library entry |
| 4 | `xcat_sp_metal` | 13.4 ± 10.8 | yes | ↑ | no library entry |
| 5 | `processing` | 6.54 ± 8.57 | no | CAST > OTHER > ANNEAL > POWDER > WROUGHT | mean − SD ≤ 0 |
| 6 | `test_type` | 6.17 ± 6.97 | no | — | — |
| 7 | `xcat_tm_3d` | 5.05 ± 3.63 | yes | — | — |
| 8 | `d_delta` | 4.15 ± 4.49 | no | — | — |
| 9 | `d_tm` | 3.98 ± 2.70 | yes | — | — |
| 10 | `d_smix` | 2.58 ± 2.36 | yes | — | — |

- Shuffling a whole family raises the fold MAE for test conditions (+239 ± 56.0 MPa), descriptors (+39.0 ± 9.54 MPa) and category fractions (+22.4 ± 13.1 MPa); for processing and the reference value base_y the increase stays within one SD of zero.
- Of the top single columns, `test_temperature` (↓) and `d_homologous_t` (↓) match the hypothesis library — possible reason (hypothesis): a higher homologous temperature helps thermally activated dislocation motion, and above about 0.5–0.6 Tm diffusion, recovery and grain-boundary sliding set in.
- `d_dchi` (non-monotonic, highest near 0.38): no entry in the hypothesis library for this task, so no mechanism is proposed (correlated columns may share the importance); `xcat_sp_metal` (↑): more likely a marker of the alloy family or of the few laboratories that report it than an effect of the column itself.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP ranks `test_temperature` lower: it is first in none of the 3 tree models (mean |SHAP| rank: RF 2, ExtraTrees 2, LightGBM 2).

![ys_ht permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_ys_ht.png)

![ys_ht permutation importance by family](../figures/03_evaluation/perm_importance_groups_ys_ht.png)

### `e_exp` (GPa, LightGBM untuned (delta, original))

| family | columns | MAE increase mean ± SD | mean − SD > 0 |
|---|---|---|---|
| element fractions | 18 | 12.8 ± 12.0 | yes |
| processing | 1 | 0.118 ± 0.978 | no |
| test conditions | 1 | 0 ± 0 | no |
| the reference value base_y | 1 | -0.468 ± 1.24 | no |

| rank | column | MAE increase mean ± SD | mean − SD > 0 | effect direction (ALE) | against the hypothesis library |
|---|---|---|---|---|---|
| 1 | `x_Cu` | 4.54 ± 4.62 | no | ↓ | mean − SD ≤ 0 |
| 2 | `x_Co` | 2.97 ± 2.87 | yes | ↓ | no library entry |
| 3 | `x_Nb` | 1.28 ± 1.72 | no | ↓ | mean − SD ≤ 0 |
| 4 | `x_Cr` | 1.08 ± 4.20 | no | ↓ | mean − SD ≤ 0 |
| 5 | `x_Ti` | 1 ± 3.27 | no | non-monotonic | mean − SD ≤ 0 |
| 6 | `x_Fe` | 0.978 ± 2.19 | no | — | — |
| 7 | `x_Al` | 0.498 ± 2.43 | no | — | — |
| 8 | `processing` | 0.222 ± 0.748 | no | — | — |
| 9 | `x_Ni` | 0.101 ± 1.46 | no | — | — |
| 10 | `test_temperature` | 0 ± 0 | no | — | — |

- Shuffling a whole family raises the fold MAE for element fractions (+12.8 ± 12.0 GPa); for processing, test conditions and the reference value base_y the increase stays within one SD of zero.
- No top single column with mean − SD > 0 matches the hypothesis library; on the development records the measured modulus lies below the rule of mixtures on average (-31.0 GPa, 87% of records below, Hf-Nb-Ta-Ti-Zr family -25.8 GPa over 58 records) — possible reason (hypothesis): the atom-fraction-weighted (Voigt-type) rule overestimates the modulus.
- `x_Co` (↓): more likely a marker of the alloy family or of the few laboratories that report it than an effect of the column itself; with 109 records in 50 groups (largest group 47.7%) the ranking is unstable, and the measurement method (tensile slope, ultrasonic, nanoindentation), which is not in the data, can also end up in the residual.

Cross-check: the main method is permutation importance with ALE for the direction. SHAP ranks `x_Cu` lower: it is first in none of the 3 tree models (mean |SHAP| rank: RF 2, ExtraTrees 2, LightGBM 2).

![e_exp permutation importance (top 10 columns)](../figures/03_evaluation/perm_importance_e_exp.png)

![e_exp permutation importance by family](../figures/03_evaluation/perm_importance_groups_e_exp.png)

**All reasons are hypotheses, not conclusions; testing them would need phase or microstructure data, or experiments.**

**Caveats:**
- Permutation importance and effect directions are associations in the model's predictions, not causal effects.
- Correlated columns (x_Al, xcat_sp_metal, d_vec, d_delta and others) share importance. A low-ranked single column may still matter, so families are read first and single columns support them.
- When ALE moves one composition column, the other composition columns are not renormalized and the descriptors (d_*) are not recomputed. Composition is closed data (fractions sum to 1), so this is not the effect of adding that element alone.
- Computed on development records only, without touching the test set; never used for selection or the check.


## Conclusions

- Beat the baseline (check fixed before testing): 6/6: `hv` Extra Trees (direct, engineered), `ys` Extra Trees (direct, grouped), `uts_t` Extra Trees (direct, grouped), `elong_t` RF (direct, engineered), `ys_ht` Extra Trees (ratio, grouped), `e_exp` LightGBM untuned (delta, original).
- Of the 6 tasks with a test set, the test MAE did not fall below the floor for 0. Even above the floor, whether a model can screen alloys depends on the error each property can tolerate.
- Placed in the distribution of the selected scheme's outer-fold MAE, the test MAE is within range for 4 tasks, above the largest for 1 and below the smallest for 1. For the worse_than_cv tasks (`uts_t`), look first at the alloy systems and input coverage of the test groups. Read this comparison with care for tasks whose number of test groups lies outside the range of the validation folds (`hv`).
- Test MAE by input-coverage status: `hv` In 70.4 (55 records), Partial 77.3 (12 records); `ys` In 191 (182 records), Partial 225 (10 records); `uts_t` In 287 (38 records), Partial 175 (7 records), Strong 91.4 (2 records); `elong_t` In 16.6 (36 records), Partial 14.7 (8 records), Strong 12.1 (3 records); `ys_ht` In 132 (53 records), Partial 52.1 (11 records); `e_exp` In 38.7 (6 records), Partial 27.9 (7 records), Strong 15.4 (1 record). The coverage flags are warnings only; no record was removed because of them.
- Top SHAP inputs (out of fold, development only): `hv` `d_vec`, `d_dchi`; `ys` `test_type`, `d_homologous_t`; `uts_t` `processing`, `d_homologous_t`; `elong_t` `xcat_tm_3d`, `d_smix`; `ys_ht` `d_homologous_t`, `test_temperature`; `e_exp` `x_Cu`, `x_Ti`. SHAP describes associations in the model's predictions, not causal effects. Composition is closed data (fractions sum to 1), so the SHAP of one element is not the effect of adding that element alone.
- Every evaluated task has a test set. The test set is an internal hold-out from the same data, not prospective external validation.

## Next steps

- Example predictions: `reports/04_prediction.md`. Model cards are in `reports/model_cards/`.
- Tables: `runs/<task_id>/tables/` (test_predictions, large_errors, coverage_errors, shap_global and others) and `runs/deliverables.json`. Models and parameters are not changed after seeing the test results.
