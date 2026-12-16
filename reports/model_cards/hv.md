# Model card: `hv` (Vickers hardness (room temperature))

- spec_version: `2.3` / config: `default` / run_id: `20261216T061419Z`
- code_commit: `f87b529f27f142715851050c5d84bafbeba1e124` / data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Created (UTC): 2026-12-16T06:14:19+00:00

## 1. Target property and unit

Vickers hardness (room temperature). Target column `hv`, unit HV. Evaluation scope `internal_holdout`.

## 2. Final model, mode and main parameters

- Model: `ExtraTrees`, mode: `direct`, feature version: `engineered`
- Main parameters: `n_estimators=500`, `max_features=1.0`, `min_samples_leaf=1`, `bootstrap=False`
- Selection status: `model_selected` (floor: Mean control)

## 3. Training records and groups

Final fit on all 298 development records (230 groups). Development-side evaluation: group CV with 5 sets × 5 folds.

## 4. Test and CV scores

- Test (67 records, 56 groups): R² 0.727, MAE 71.59 HV, RMSE 98.58 HV
- CV MAE: 78.55 ± 14.04 HV (mean ± SD, 25 folds), worst-fold MAE 110.8 HV (`0-2`)
- In the distribution of validation-fold MAE, the test MAE is `within_cv_range` (32% of folds at or below the test MAE).

## 5. Improvement over the mean control and the floor

- Test MAE: model 71.59, mean control 154.1 (HV)
- Improvement over the floor (Mean): +53.5% (beats the floor: yes)
- Test groups better than the floor: 44 / 56
- Development (CV): +52.0% against the floor of 163.7 HV; share of folds better than the floor 1

## 6. Domain of application

- Main alloy systems (element sets of the development records): Al-Co-Cr-Fe-Ni (25 records), Al-Co-Cr-Fe-Mo-Ni (15 records), Al-Co-Cr-Fe-Mn-Ni (15 records), Al-Co-Cr-Fe-Ni-Ti (10 records), Al-Cr-Cu-Fe-Ni (10 records), Hf-Nb-Ta-Ti-Zr (10 records) and 96 more systems
- Elements in the development records: 25
- Untestable elements: 2 (Sc, Y)
- Unlearned elements: 1 (Nd)
- Test temperature range: not an input (room temperature only)
- Processing categories: ANNEAL, CAST, OTHER, POWDER, WROUGHT
- Inputs outside the range get an input-coverage status (In-domain / Partial / Strong extrapolation): a risk indicator, not a confidence level.

## 7. Main limitations

- Data compiled from the literature, with systematic differences between publications; processing details and laboratory differences that the inputs cannot tell apart remain in the error.
- The test set is an internal hold-out from the same data, not prospective external validation, and it has few groups.
- All alloy systems are modeled together, so the conclusions mainly reflect the systems with most data; treat predictions for sparse systems with care.
- Interpretations such as SHAP are associations in the model's predictions, not causal effects.

## 8. Model file and data source

- Model: `models/hv/model_bundle.joblib` (standard sklearn and LightGBM objects and plain settings only; predictions are transformed back according to `scheme["mode"]`)
- Separate-process load check: `passed`
- Data: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9
- Source: MPEA_dataset.csv of CitrineInformatics/MPEA_dataset (Apache-2.0), commit `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`. The data are not redistributed.
