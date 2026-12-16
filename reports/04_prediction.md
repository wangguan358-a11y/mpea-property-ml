# 04 Predictions for new alloys (example)

- [spec_version](../docs/development.md#spec_version): `2.3`
- Config: `default`
- code_commit (code that made the results): `f87b529f27f142715851050c5d84bafbeba1e124`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (evaluate): `20261216T061419Z`
- Results created (UTC): 2026-12-16T06:14:19+00:00, predictions 2026-12-16T06:17:57+00:00
- Report created (UTC): 2026-12-16T06:34:31+00:00 (code_commit `f87b529f27f142715851050c5d84bafbeba1e124`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## Prediction summary

Input: `examples/new_alloys.csv`; output: `predictions/example_predictions.csv`.

| alloy_id | formula | processing / test / temperature | hv (HV) | ys (MPa) | uts_t (MPa) | elong_t (%) | ys_ht (MPa) | e_exp (GPa) |
|---|---|---|---|---|---|---|---|---|
| `ex01_al03cocrfeni` | Al0.3 Co1 Cr1 Fe1 Ni1 | CAST / T / 25 °C | 205 [In] | 178 [In] | 343 [In] | 55.6 [In] | — | 165 (reference 214, difference -48.9) [In] |
| `ex02_hfnbtatizr_rt` | Hf1 Nb1 Ta1 Ti1 Zr1 | CAST / C / 25 °C | 330 [In] | 971 [In] | — | — | — | 68.4 (reference 111, difference -42.2) [In] |
| `ex03_hfnbtatizr_800c` | Hf1 Nb1 Ta1 Ti1 Zr1 | CAST / C / 800 °C | — | 589 [In] | — | — | 525 (reference 1000, difference -475) [In] | 65.0 (reference 111, difference -45.6) [In] |
| `ex04_monbtaw_1800c` | Mo1 Nb1 Ta1 W1 | POWDER / C / 1800 °C | — | 517 [Partial] | — | — | — | 284 (reference 258, difference +25.9) [Strong] |
| `ex05_cocrfemnni_nd` | Co1 Cr1 Fe1 Mn1 Ni1 Nd0.1 | CAST / T / 25 °C | 323 [Strong] | 286 [Partial] | 750 [Partial] | 51.9 [Partial] | — | 179 (reference 216, difference -36.8) [Partial] |
| `ex06_almglisc_ti_light` | Al1 Li0.5 Mg0.5 Sc0.2 Ti1 | CAST / C / 25 °C | 536 [Strong] | 672 [Strong] | — | — | — | 98.3 (reference 70.5, difference +27.7) [Strong] |

_Cells: prediction (± predictive SD for GP); for tasks with a reference value, the reference and the difference; [ ] is the input-coverage status; — means not predicted._

## Counts and reasons per task

| task_id | model | alloys predicted | alloys not predicted | coverage (In / Partial / Strong) | reasons for no prediction (count) |
|---|---|---|---|---|---|
| `hv` | Extra Trees (direct, engineered) | 4 | 2 | In 2, Partial 0, Strong 2 | `condition_not_selected` 2 |
| `ys` | Extra Trees (direct, grouped) | 6 | 0 | In 3, Partial 2, Strong 1 | — |
| `uts_t` | Extra Trees (direct, grouped) | 2 | 4 | In 1, Partial 1, Strong 0 | `condition_not_selected` 4 |
| `elong_t` | RF (direct, engineered) | 2 | 4 | In 1, Partial 1, Strong 0 | `condition_not_selected` 4 |
| `ys_ht` | Extra Trees (ratio, grouped) | 1 | 5 | In 1, Partial 0, Strong 0 | `rt_ys_missing` 5, `condition_not_selected` 4 |
| `e_exp` | LightGBM untuned (delta, original) | 6 | 0 | In 3, Partial 1, Strong 2 | — |

## Main figures

![Predictions and reference values per task (marker shape: coverage) (1/2)](../figures/04_prediction/predictions_p1.png)

![Predictions and reference values per task (marker shape: coverage) (2/2)](../figures/04_prediction/predictions_p2.png)


## Conclusions

- Strong extrapolation (several inputs outside the development data): `ex04_monbtaw_1800c` (e_exp), `ex05_cocrfemnni_nd` (hv), `ex06_almglisc_ti_light` (hv, ys, e_exp). Do not rely on these predictions as they are.
- Alloy × task pairs not predicted, with reasons: `hv` 2 (`condition_not_selected` 2); `uts_t` 4 (`condition_not_selected` 4); `elong_t` 4 (`condition_not_selected` 4); `ys_ht` 5 (`rt_ys_missing` 5, `condition_not_selected` 4). A task whose required input is missing returns an empty prediction with the reason; the reference value never stands in for the model's prediction.
- Predictions are not measurements. Input coverage is a risk indicator, not a confidence level (element combinations and descriptor ranges are not checked). The `rt_ys` of the example is illustrative, not measured. Tree models do not extrapolate along a test condition outside the development range: they return about their value at the edge of the range, so such a prediction shows the flag, not a trend.
- Running `predict` without `--no-log` appends to `predictions/prediction_log.csv`. After the experiments, fill in `actual`, `actual_date` and `abs_error` to collect external validation data. New experimental data never enter training automatically.

## Next steps

- Overall summary: `reports/summary.md`. The full warnings are in the `warnings` column of the prediction file.
- To predict alloys with elements outside the dictionary, add them to `elements.extra` and re-run from `prepare`.
