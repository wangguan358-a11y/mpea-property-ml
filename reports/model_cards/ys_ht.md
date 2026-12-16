# Model card: `ys_ht` (0.2% yield strength at temperatures other than room temperature)

- spec_version: `2.3` / config: `default` / run_id: `20261216T061419Z`
- code_commit: `f87b529f27f142715851050c5d84bafbeba1e124` / data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Created (UTC): 2026-12-16T06:14:19+00:00

## 1. Target property and unit

0.2% yield strength at temperatures other than room temperature. Target column `ys`, unit MPa. Evaluation scope `internal_holdout`.

## 2. Final model, mode and main parameters

- Model: `ExtraTrees`, mode: `ratio`, feature version: `grouped`
- Main parameters: `n_estimators=500`, `max_features=1.0`, `min_samples_leaf=1`, `bootstrap=False`
- Selection status: `model_selected` (floor: Base control)

## 3. Training records and groups

Final fit on all 221 development records (66 groups). Development-side evaluation: group CV with 5 sets × 5 folds.

## 4. Test and CV scores

- Test (64 records, 17 groups): R² 0.724, MAE 118.6 MPa, RMSE 140.8 MPa
- CV MAE: 124.6 ± 24.25 MPa (mean ± SD, 25 folds), worst-fold MAE 175.4 MPa (`1-0`)
- In the distribution of validation-fold MAE, the test MAE is `within_cv_range` (48% of folds at or below the test MAE).

## 5. Improvement over the mean control and the floor

- Test MAE: model 118.6, mean control 233.3, Base control 757.4 (MPa)
- Improvement over the floor (Base): +84.3% (beats the floor: yes)
- Test groups better than the floor: 16 / 17
- Development (CV): +83.3% against the floor of 748.5 MPa; share of folds better than the floor 1

## 6. Domain of application

- Main alloy systems (element sets of the development records): Al-Co-Cr-Cu-Fe-Ni (20 records), Al-Nb-Ti-V-Zr (12 records), Hf-Nb-Ta-Ti-Zr (11 records), Al-Cr-Nb-Ti-V (9 records), Hf-Mo-Ta-Ti-Zr (8 records), Mo-Nb-Ta-W (8 records) and 42 more systems
- Elements in the development records: 17
- Untestable elements: 0
- Unlearned elements: 1 (Re)
- Test temperature range: -196 to 1600 °C
- Processing categories: ANNEAL, CAST, OTHER, POWDER, WROUGHT
- Inputs outside the range get an input-coverage status (In-domain / Partial / Strong extrapolation): a risk indicator, not a confidence level.

## 7. Main limitations

- Data compiled from the literature, with systematic differences between publications; processing details and laboratory differences that the inputs cannot tell apart remain in the error.
- The test set is an internal hold-out from the same data, not prospective external validation, and it has few groups.
- All alloy systems are modeled together, so the conclusions mainly reflect the systems with most data; treat predictions for sparse systems with care.
- Interpretations such as SHAP are associations in the model's predictions, not causal effects.

## 8. Model file and data source

- Model: `models/ys_ht/model_bundle.joblib` (standard sklearn and LightGBM objects and plain settings only; predictions are transformed back according to `scheme["mode"]`)
- Separate-process load check: `passed`
- Data: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9
- Source: MPEA_dataset.csv of CitrineInformatics/MPEA_dataset (Apache-2.0), commit `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`. The data are not redistributed.
