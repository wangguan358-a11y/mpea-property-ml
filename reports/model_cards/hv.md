# Model card: `hv` (Vickers hardness (room temperature))

- spec_version: `2.2` / config: `default` / run_id: `20261207T114830Z`
- code_commit: `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0` / data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Created (UTC): 2026-12-07T11:48:30+00:00

## 1. Target property and unit

Vickers hardness (room temperature). Target column `hv`, unit HV. Evaluation scope `internal_holdout`.

## 2. Final model, mode and main parameters

- Model: `ExtraTrees`, mode: `direct`, feature version: `engineered`
- Main parameters: `n_estimators=500`, `max_features=1.0`, `min_samples_leaf=1`, `bootstrap=False`
- Selection status: `model_selected` (floor: Mean control)

## 3. Training records and groups

Final fit on all 289 development records (228 groups). Development-side evaluation: group CV with 5 sets × 5 folds.

## 4. Test and CV scores

- Test (76 records, 58 groups): R² 0.675, MAE 69.06 HV, RMSE 117.1 HV
- CV MAE: 72.03 ± 13.97 HV (mean ± SD, 25 folds), worst-fold MAE 104.7 HV (`0-3`)
- In the distribution of validation-fold MAE, the test MAE is `within_cv_range` (56% of folds at or below the test MAE).

## 5. Improvement over the mean control and the floor

- Test MAE: model 69.06, mean control 162.7 (HV)
- Improvement over the floor (Mean): +57.6% (below the floor: yes)
- Test groups better than the floor: 46 / 58
- Development (CV): +55.3% against the floor of 161 HV; share of folds better than the floor 1

## 6. Domain of application

- Main alloy systems (element sets of the development records): Al-Co-Cr-Fe-Ni (31 records), Al-Co-Cr-Fe-Mn-Ni (15 records), Al-Co-Cr-Fe-Mo-Ni (12 records), Hf-Nb-Ta-Ti-Zr (10 records), Co-Cr-Fe-Mn-Ni (9 records), Al-Co-Cr-Cu-Fe-Ni-V (9 records) and 90 more systems
- Elements in the development records: 23
- Untestable elements: 0
- Unlearned elements: 2 (Nd, Zn)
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
