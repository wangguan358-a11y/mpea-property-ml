# Model card: `e_exp` (Measured Young's modulus)

- spec_version: `2.2` / config: `default` / run_id: `20261207T114830Z`
- code_commit: `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0` / data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Created (UTC): 2026-12-07T11:48:30+00:00

## 1. Target property and unit

Measured Young's modulus. Target column `e_exp`, unit GPa. Evaluation scope `internal_holdout`.

## 2. Final model, mode and main parameters

- Model: `ExtraTrees`, mode: `delta`, feature version: `original`
- Main parameters: `n_estimators=500`, `max_features=1.0`, `min_samples_leaf=1`, `bootstrap=False`
- Selection status: `model_selected` (floor: Base control)

## 3. Training records and groups

Final fit on all 45 development records (40 groups). Development-side evaluation: group CV with 5 sets × 5 folds.

## 4. Test and CV scores

- Test (64 records, 10 groups): R² -1.28, MAE 16.24 GPa, RMSE 38.91 GPa
- CV MAE: 23.2 ± 7.353 GPa (mean ± SD, 25 folds), worst-fold MAE 37.9 GPa (`2-0`)
- In the distribution of validation-fold MAE, the test MAE is `within_cv_range` (16% of folds at or below the test MAE).

## 5. Improvement over the mean control and the floor

- Test MAE: model 16.24, mean control 51.7, Base control 34.98 (GPa)
- Improvement over the floor (Base): +53.6% (beats the floor: yes)
- Test groups better than the floor: 5 / 10
- Development (CV): +35.2% against the floor of 35.78 GPa; share of folds better than the floor 0.84

## 6. Domain of application

- Main alloy systems (element sets of the development records): Al-Co-Cr-Fe-Ni-Ti (6 records), Co-Cr-Fe-Ni (5 records), Al-Co-Cr-Cu-Fe-Ni-Ti (3 records), Al-Hf-Nb-Ta-Ti-Zr (3 records), Hf-Mo-Nb-Ta-Ti-Zr (3 records), Co-Cr-Ni (3 records) and 19 more systems
- Elements in the development records: 18
- Untestable elements: 1 (Y)
- Unlearned elements: 0
- Test temperature range: -268.8 to 25 °C
- Processing categories: CAST, POWDER, WROUGHT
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
