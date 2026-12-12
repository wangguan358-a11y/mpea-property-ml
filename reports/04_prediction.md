# 04 Predictions for new alloys (example)

- [spec_version](../docs/development.md#spec_version): `2.2`
- Config: `default`
- code_commit (code that made the results): `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (evaluate): `20261207T114830Z`
- Results created (UTC): 2026-12-07T11:48:30+00:00, predictions 2026-12-07T11:53:33+00:00
- Report created (UTC): 2026-12-07T22:59:40+00:00 (code_commit `da23c211d1b761598e6f89732415dea309a051b2`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## Prediction summary

Input: `examples/new_alloys.csv`; output: `predictions/example_predictions.csv`.

| alloy_id | formula | processing / test / temperature | hv (HV) | ys (MPa) | uts_t (MPa) | elong_t (%) | ys_ht (MPa) | e_exp (GPa) |
|---|---|---|---|---|---|---|---|---|
| `ex01_al03cocrfeni` | Al0.3 Co1 Cr1 Fe1 Ni1 | CAST / T / 25 °C | 199 [In] | 184 [In] | 842 ± 246 [In] | 43.3 [In] | — | 168 (reference 214, difference -46.1) [In] |
| `ex02_hfnbtatizr_rt` | Hf1 Nb1 Ta1 Ti1 Zr1 | CAST / C / 25 °C | 330 [In] | 1162 [In] | — | — | — | 81.5 (reference 111, difference -29.1) [Partial] |
| `ex03_hfnbtatizr_800c` | Hf1 Nb1 Ta1 Ti1 Zr1 | CAST / C / 800 °C | — | 578 [In] | — | — | 447 (reference 1000, difference -553) [In] | 81.5 (reference 111, difference -29.1) [Strong] |
| `ex04_monbtaw_1800c` | Mo1 Nb1 Ta1 W1 | POWDER / C / 1800 °C | — | 641 [Partial] | — | — | — | 239 (reference 258, difference -18.7) [Strong] |
| `ex05_cocrfemnni_nd` | Co1 Cr1 Fe1 Mn1 Ni1 Nd0.1 | CAST / T / 25 °C | 308 [Strong] | 215 [Partial] | 706 ± 258 [Partial] | 52.0 [Partial] | — | 163 (reference 216, difference -53.2) [Partial] |
| `ex06_almglisc_ti_light` | Al1 Li0.5 Mg0.5 Sc0.2 Ti1 | CAST / C / 25 °C | 556 [Partial] | 747 [Strong] | — | — | — | 85.0 (reference 70.5, difference +14.4) [Strong] |

_Cells: prediction (± predictive SD for GP); for tasks with a reference value, the reference and the difference; [ ] is the input-coverage status; — means not predicted._

## Counts and reasons per task

| task_id | model | alloys predicted | alloys not predicted | coverage (In / Partial / Strong) | reasons for no prediction (count) |
|---|---|---|---|---|---|
| `hv` | Extra Trees (direct, engineered) | 4 | 2 | In 2, Partial 1, Strong 1 | `condition_not_selected` 2 |
| `ys` | Extra Trees (direct, original) | 6 | 0 | In 3, Partial 2, Strong 1 | — |
| `uts_t` | GP (direct, original) | 2 | 4 | In 1, Partial 1, Strong 0 | `condition_not_selected` 4 |
| `elong_t` | LightGBM untuned (direct, engineered) | 2 | 4 | In 1, Partial 1, Strong 0 | `condition_not_selected` 4 |
| `ys_ht` | Extra Trees (ratio, grouped) | 1 | 5 | In 1, Partial 0, Strong 0 | `rt_ys_missing` 5, `condition_not_selected` 4 |
| `e_exp` | Extra Trees (delta, original) | 6 | 0 | In 1, Partial 2, Strong 3 | — |

## Main figures

![Predictions and reference values per task (marker shape: coverage) (1/2)](../figures/04_prediction/predictions_p1.png)

![Predictions and reference values per task (marker shape: coverage) (2/2)](../figures/04_prediction/predictions_p2.png)


## Conclusions

- Strong extrapolation (several inputs outside the development data): `ex03_hfnbtatizr_800c` (e_exp), `ex04_monbtaw_1800c` (e_exp), `ex05_cocrfemnni_nd` (hv), `ex06_almglisc_ti_light` (ys, e_exp). Do not rely on these predictions as they are.
- Alloy × task pairs not predicted, with reasons: `hv` 2 (`condition_not_selected` 2); `uts_t` 4 (`condition_not_selected` 4); `elong_t` 4 (`condition_not_selected` 4); `ys_ht` 5 (`rt_ys_missing` 5, `condition_not_selected` 4). A task whose required input is missing returns an empty prediction with the reason; the reference value never stands in for the model's prediction.
- Predictions are not measurements. Input coverage is a risk indicator, not a confidence level (element combinations and descriptor ranges are not checked). The `rt_ys` of the example is illustrative, not measured. Tree models do not extrapolate along a test condition outside the development range: they return about their value at the edge of the range, so such a prediction shows the flag, not a trend.
- Running `predict` without `--no-log` appends to `predictions/prediction_log.csv`. After the experiments, fill in `actual`, `actual_date` and `abs_error` to collect external validation data. New experimental data never enter training automatically.

## Next steps

- Overall summary: `reports/summary.md`. The full warnings are in the `warnings` column of the prediction file.
- To predict alloys with elements outside the dictionary, add them to `elements.extra` and re-run from `prepare`.
