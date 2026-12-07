# Model card: `elong_t` (Tensile elongation (tensile tests only))

- spec_version: `2.2` / config: `default` / run_id: `20261207T114830Z`
- code_commit: `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0` / data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Created (UTC): 2026-12-07T11:48:30+00:00

## 1. Target property and unit

Tensile elongation (tensile tests only). Target column `elongation`, unit %. Evaluation scope `internal_holdout`.

## 2. Final model, mode and main parameters

- Model: `LightGBM`, mode: `direct`, feature version: `engineered`
- Main parameters: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=15`, `min_child_samples=5`, `reg_lambda=0.0`, `subsample=0.8`, `colsample_bytree=0.8`
- Selection status: `model_selected` (floor: Mean control)

## 3. Training records and groups

Final fit on all 245 development records (66 groups). Development-side evaluation: group CV with 5 sets × 5 folds.

## 4. Test and CV scores

- Test (39 records, 17 groups): R² 0.131, MAE 12.47 %, RMSE 17.66 %
- CV MAE: 16.79 ± 3.109 % (mean ± SD, 25 folds), worst-fold MAE 20.75 % (`3-4`)
- In the distribution of validation-fold MAE, the test MAE is `within_cv_range` (12% of folds at or below the test MAE).

## 5. Improvement over the mean control and the floor

- Test MAE: model 12.47, mean control 18.65 (%)
- Improvement over the floor (Mean): +33.1% (below the floor: yes)
- Test groups better than the floor: 14 / 17
- Development (CV): +21.1% against the floor of 21.27 %; share of folds better than the floor 0.88

## 6. Domain of application

- Main alloy systems (element sets of the development records): Co-Cr-Fe-Mn-Ni (36 records), Co-Cr-Fe-Mo-Ni (31 records), Al-Co-Cr-Fe-Ni (23 records), Co-Cr-Fe-Ni (20 records), Al-Co-Cr-Fe-Ni-Ti (17 records), Co-Cr-Ni (15 records) and 20 more systems
- Elements in the development records: 16
- Untestable elements: 2 (Hf, Si)
- Unlearned elements: 1 (V)
- Test temperature range: -268.8 to 900 °C
- Processing categories: ANNEAL, CAST, OTHER, WROUGHT
- Inputs outside the range get an input-coverage status (In-domain / Partial / Strong extrapolation): a risk indicator, not a confidence level.

## 7. Main limitations

- Data compiled from the literature, with systematic differences between publications; processing details and laboratory differences that the inputs cannot tell apart remain in the error.
- The test set is an internal hold-out from the same data, not prospective external validation, and it has few groups.
- All alloy systems are modeled together, so the conclusions mainly reflect the systems with most data; treat predictions for sparse systems with care.
- Interpretations such as SHAP are associations in the model's predictions, not causal effects.

## 8. Model file and data source

- Model: `models/elong_t/model_bundle.joblib` (standard sklearn and LightGBM objects and plain settings only; predictions are transformed back according to `scheme["mode"]`)
- Separate-process load check: `passed`
- Data: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9
- Source: MPEA_dataset.csv of CitrineInformatics/MPEA_dataset (Apache-2.0), commit `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`. The data are not redistributed.
