# Model card: `uts_t` (Ultimate tensile strength (tensile tests only))

- spec_version: `2.2` / config: `default` / run_id: `20261207T114830Z`
- code_commit: `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0` / data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Created (UTC): 2026-12-07T11:48:30+00:00

## 1. Target property and unit

Ultimate tensile strength (tensile tests only). Target column `uts`, unit MPa. Evaluation scope `internal_holdout`.

## 2. Final model, mode and main parameters

- Model: `GP`, mode: `direct`, feature version: `original`
- Main parameters: `nu=2.5`, `ard=False`, `normalize_y=True`, `n_restarts_optimizer=3`, `noise_init=0.1`, `bounds={'constant': [0.001, 1000.0], 'length_scale': [0.01, 1000.0], 'noise': [1e-06, 10.0]}`
- Selection status: `model_selected` (floor: Mean control)

## 3. Training records and groups

Final fit on all 249 development records (78 groups). Development-side evaluation: group CV with 5 sets × 5 folds.

## 4. Test and CV scores

- Test (39 records, 20 groups): R² -0.295, MAE 218.4 MPa, RMSE 266.9 MPa
- CV MAE: 222.9 ± 27.21 MPa (mean ± SD, 25 folds), worst-fold MAE 267.4 MPa (`2-4`)
- In the distribution of validation-fold MAE, the test MAE is `within_cv_range` (44% of folds at or below the test MAE).

## 5. Improvement over the mean control and the floor

- Test MAE: model 218.4, mean control 252 (MPa)
- Improvement over the floor (Mean): +13.4% (beats the floor: yes)
- Test groups better than the floor: 12 / 20
- Development (CV): +13.6% against the floor of 257.9 MPa; share of folds better than the floor 0.96

## 6. Domain of application

- Main alloy systems (element sets of the development records): Co-Cr-Fe-Mo-Ni (33 records), Co-Cr-Fe-Mn-Ni (26 records), Co-Cr-Fe-Ni (19 records), Al-Co-Cr-Fe-Ni-Ti (17 records), Hf-Nb-Ta-Ti-Zr (17 records), Al-Co-Cr-Cu-Fe-Ni (14 records) and 27 more systems
- Elements in the development records: 17
- Untestable elements: 1 (V)
- Unlearned elements: 1 (Si)
- Test temperature range: -268.8 to 900 °C
- Processing categories: ANNEAL, CAST, WROUGHT
- Inputs outside the range get an input-coverage status (In-domain / Partial / Strong extrapolation): a risk indicator, not a confidence level.

## 7. Main limitations

- Data compiled from the literature, with systematic differences between publications; processing details and laboratory differences that the inputs cannot tell apart remain in the error.
- The test set is an internal hold-out from the same data, not prospective external validation, and it has few groups.
- All alloy systems are modeled together, so the conclusions mainly reflect the systems with most data; treat predictions for sparse systems with care.
- Interpretations such as SHAP are associations in the model's predictions, not causal effects.

## 8. Model file and data source

- Model: `models/uts_t/model_bundle.joblib` (standard sklearn and LightGBM objects and plain settings only; predictions are transformed back according to `scheme["mode"]`)
- Separate-process load check: `passed`
- Data: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9
- Source: MPEA_dataset.csv of CitrineInformatics/MPEA_dataset (Apache-2.0), commit `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`. The data are not redistributed.
