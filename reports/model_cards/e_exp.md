# Model card: `e_exp` (Measured Young's modulus)

- spec_version: `2.3` / config: `default` / run_id: `20261216T061419Z`
- code_commit: `f87b529f27f142715851050c5d84bafbeba1e124` / data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Created (UTC): 2026-12-16T06:14:19+00:00

## 1. Target property and unit

Measured Young's modulus. Target column `e_exp`, unit GPa. Evaluation scope `internal_holdout`.

## 2. Final model, mode and main parameters

- Model: `LightGBM`, mode: `delta`, feature version: `original`
- Main parameters: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=15`, `min_child_samples=5`, `reg_lambda=0.0`, `subsample=0.8`, `colsample_bytree=0.8`
- Selection status: `model_selected` (floor: Base control)

## 3. Training records and groups

Final fit on all 95 development records (40 groups). Development-side evaluation: group CV with 5 sets × 5 folds.

## 4. Test and CV scores

- Test (14 records, 10 groups): R² 0.602, MAE 31.62 GPa, RMSE 35.22 GPa
- CV MAE: 29.5 ± 15.61 GPa (mean ± SD, 25 folds), worst-fold MAE 66.29 GPa (`3-2`)
- In the distribution of validation-fold MAE, the test MAE is `within_cv_range` (68% of folds at or below the test MAE).

## 5. Improvement over the mean control and the floor

- Test MAE: model 31.62, mean control 53.03, Base control 35.71 (GPa)
- Improvement over the floor (Base): +11.5% (beats the floor: yes)
- Test groups better than the floor: 5 / 10
- Development (CV): +26.5% against the floor of 40.11 GPa; share of folds better than the floor 0.84

## 6. Domain of application

- Main alloy systems (element sets of the development records): Hf-Nb-Ta-Ti-Zr (52 records), Al-Co-Cr-Fe-Ni-Ti (6 records), Al-Cr-Cu-Fe-Ni (4 records), Hf-Mo-Nb-Ta-Ti-Zr (3 records), Al-Hf-Nb-Ta-Ti-Zr (3 records), Al-Co-Cr-Cu-Fe-Mn-Ni-Ti-V (3 records) and 19 more systems
- Elements in the development records: 18
- Untestable elements: 1 (Y)
- Unlearned elements: 0
- Test temperature range: 20 to 840 °C
- Processing categories: CAST, OTHER, POWDER, WROUGHT
- Inputs outside the range get an input-coverage status (In-domain / Partial / Strong extrapolation): a risk indicator, not a confidence level.

## 7. Main limitations

- Data compiled from the literature, with systematic differences between publications; processing details and laboratory differences that the inputs cannot tell apart remain in the error.
- The test set is an internal hold-out from the same data, not prospective external validation, and it has few groups.
- All alloy systems are modeled together, so the conclusions mainly reflect the systems with most data; treat predictions for sparse systems with care.
- Interpretations such as SHAP are associations in the model's predictions, not causal effects.

## 8. Model file and data source

- Model: `models/e_exp/model_bundle.joblib` (standard sklearn and LightGBM objects and plain settings only; predictions are transformed back according to `scheme["mode"]`)
- Separate-process load check: `passed`
- Data: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9
- Source: MPEA_dataset.csv of CitrineInformatics/MPEA_dataset (Apache-2.0), commit `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`. The data are not redistributed.
