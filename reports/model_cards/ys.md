# Model card: `ys` (0.2% yield strength (compression or tension))

- spec_version: `2.2` / config: `default` / run_id: `20261207T114830Z`
- code_commit: `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0` / data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Created (UTC): 2026-12-07T11:48:30+00:00

## 1. Target property and unit

0.2% yield strength (compression or tension). Target column `ys`, unit MPa. Evaluation scope `internal_holdout`.

## 2. Final model, mode and main parameters

- Model: `ExtraTrees`, mode: `direct`, feature version: `original`
- Main parameters: `n_estimators=500`, `max_features=1.0`, `min_samples_leaf=1`, `bootstrap=False`
- Selection status: `model_selected` (floor: Mean control)

## 3. Training records and groups

Final fit on all 841 development records (310 groups). Development-side evaluation: group CV with 5 sets × 5 folds.

## 4. Test and CV scores

- Test (193 records, 78 groups): R² 0.762, MAE 182 MPa, RMSE 247.6 MPa
- CV MAE: 229.6 ± 30.45 MPa (mean ± SD, 25 folds), worst-fold MAE 296.8 MPa (`4-0`)
- In the distribution of validation-fold MAE, the test MAE is `within_cv_range` (8% of folds at or below the test MAE).

## 5. Improvement over the mean control and the floor

- Test MAE: model 182, mean control 414.7 (MPa)
- Improvement over the floor (Mean): +56.1% (below the floor: yes)
- Test groups better than the floor: 70 / 78
- Development (CV): +52.6% against the floor of 484.1 MPa; share of folds better than the floor 1

## 6. Domain of application

- Main alloy systems (element sets of the development records): Al-Co-Cr-Fe-Ni (55 records), Co-Cr-Fe-Mn-Ni (45 records), Al-Co-Cr-Cu-Fe-Ni (36 records), Co-Cr-Fe-Mo-Ni (29 records), Hf-Nb-Ta-Ti-Zr (28 records), Al-Co-Cr-Fe-Ni-Ti (23 records) and 125 more systems
- Elements in the development records: 26
- Untestable elements: 2 (Pd, Sc)
- Unlearned elements: 0
- Test temperature range: -268.8 to 1600 °C
- Processing categories: ANNEAL, CAST, OTHER, POWDER, WROUGHT
- Inputs outside the range get an input-coverage status (In-domain / Partial / Strong extrapolation): a risk indicator, not a confidence level.

## 7. Main limitations

- Data compiled from the literature, with systematic differences between publications; processing details and laboratory differences that the inputs cannot tell apart remain in the error.
- The test set is an internal hold-out from the same data, not prospective external validation, and it has few groups.
- All alloy systems are modeled together, so the conclusions mainly reflect the systems with most data; treat predictions for sparse systems with care.
- Interpretations such as SHAP are associations in the model's predictions, not causal effects.

## 8. Model file and data source

- Model: `models/ys/model_bundle.joblib` (standard sklearn and LightGBM objects and plain settings only; predictions are transformed back according to `scheme["mode"]`)
- Separate-process load check: `passed`
- Data: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9
- Source: MPEA_dataset.csv of CitrineInformatics/MPEA_dataset (Apache-2.0), commit `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`. The data are not redistributed.
