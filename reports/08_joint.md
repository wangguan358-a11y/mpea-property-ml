# Joint evaluation (descriptive)

- [spec_version](../docs/development.md#spec_version): `2.3`
- Config: `default`
- code_commit (code that made the results): `f87b529f27f142715851050c5d84bafbeba1e124`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (joint): `20261216T063315Z`
- Results created (UTC): 2026-12-16T06:33:15+00:00
- Report created (UTC): 2026-12-16T06:34:31+00:00 (code_commit `f87b529f27f142715851050c5d84bafbeba1e124`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

- Rules: [design_decisions.md](../docs/design_decisions.md#joint-evaluation-descriptive)
- Pairs: `yield_elongation` (ys & elong_t), `yield_tensile` (ys & uts_t, ordered)
- Settings: limits = medians of the paired development records; min_groups 10; bootstrap 2000 resamples of compositions, seed 42, level 0.95

Every property has its own model. This report reads the saved predictions of two properties for the same records together and measures what the separate models miss; it fits no model, and nothing here selects or changes a result.

_Read from evaluate run `20261216T061419Z` (`runs/all_targets/predictions.csv`, sha256 `be48541775da08e0`); joint run `20261216T063315Z`._

## Table 1 Counts and rank correlations

| pair | side | records / compositions | ρ measured | ρ predicted | ρ residual (95% interval) | predicted first > second (measured) |
|---|---|---|---|---|---|---|
| `yield_elongation` | development | 222 / 67 | -0.61 | -0.39 | -0.61 [-0.74, -0.39] | — |
| `yield_elongation` | test | 44 / 14 | -0.58 | -0.58 | -0.66 [-0.86, -0.38] | — |
| `yield_tensile` | development | 220 / 68 | 0.83 | 0.68 | 0.72 [0.57, 0.83] | 14 (0) |
| `yield_tensile` | test | 41 / 15 | 0.73 | 0.89 | 0.54 [0.19, 0.88] | 3 (0) |

_Pairs: the same record predicted in both tasks with the same source (both development OOF, or both test). ρ: Spearman. Interval: bootstrap percentile over compositions. The last column only for ordered pairs._

## Table 2 Both properties at or above their medians

| pair | side | limits (medians) | both reached: measured | product (difference, pp) | paired (difference, pp) | Brier product / paired | rank agreement |
|---|---|---|---|---|---|---|---|
| `yield_elongation` | development | 484 MPa / 31.9 % | 13.1% | 27.1% (+14.1 [+7.7, +19.5]) | 20.0% (+6.9 [+0.4, +12.4]) | 0.124 / 0.112 | 0.96 |
| `yield_elongation` | test | 484 MPa / 31.9 % | 25.0% | 33.6% (+8.6 [-6.0, +24.8]) | 27.0% (+2.0 [-12.2, +17.0]) | 0.153 / 0.141 | 0.99 |
| `yield_tensile` | development | 490 MPa / 808 MPa | 42.3% | 33.1% (-9.2 [-17.4, +0.5]) | 41.5% (-0.7 [-8.9, +9.1]) | 0.210 / 0.201 | 1.00 |
| `yield_tensile` | test | 490 MPa / 808 MPa | 46.3% | 32.1% (-14.2 [-33.0, +1.4]) | 41.6% (-4.7 [-23.5, +10.9]) | 0.210 / 0.194 | 0.99 |

_Product: the two single-property chances multiplied (errors treated as independent). Paired: the share of development residual pairs, other compositions only, that reach both limits at once. Differences in percentage points against the measured share, with 95% intervals. Brier: mean squared difference between the probability and the measured 0 or 1 (smaller is better). Rank agreement: Spearman ρ of the two probabilities._

## Figure

![Residual pairs (filled: development OOF; hollow: test)](../figures/08_joint/residual_pairs.png)


## Conclusions

- `yield_elongation`: on 67 development compositions the errors of `ys` and `elong_t` move in opposite directions (residual ρ -0.61, 95% interval [-0.74, -0.39]). Multiplying the two probabilities gives 27.1% for both reaching the medians (+14.1 pp against the measured 13.1%); the paired calculation gives 20.0% (+6.9 pp).
- `yield_tensile`: on 68 development compositions the errors of `ys` and `uts_t` move together (residual ρ 0.72, 95% interval [0.57, 0.83]). Multiplying the two probabilities gives 33.1% for both reaching the medians (-9.2 pp against the measured 42.3%); the paired calculation gives 41.5% (-0.7 pp).
- Rank agreement of the two calculations: `yield_elongation` 0.96; `yield_tensile` 1.00.
- `yield_tensile`: in 14 of 220 paired development records the predicted `ys` is above the predicted `uts_t`, which is physically impossible (measured: 0).

## Changes after the first production run (`joint.change_log`)

None.

## How to read

- `share_product` away from the measured share while `share_paired` is closer: the errors of the two properties are linked. To give the chance that both reach a level, use the paired calculation.
- `rank_agreement` close to 1: the order in which alloys would be tried does not change, so the separate models can still be used for ranking.
- When `share_paired` is still off, read it only as closer than the product, not as an accurate probability.
- Where the predicted yield strength is above the predicted tensile strength, use neither prediction of that record.

## Limitations

- The rules were written after a trial run on the development side had been seen; descriptive only, with no pass or fail.
- The `uts_t` and `elong_t` models are weak in themselves (CV R² 0.18 and 0.16), so most of the link stays in the errors.
- The three tensile properties of a pair come from the same test. Unrecorded heat treatment and grain size probably move them together, and the present inputs cannot separate that.
- The limits are medians; with real specification values the shares would change.
- The residual pool comes from the main-fold development OOF predictions (each model trained on 4/5 of the development groups), while the test predictions come from the final model fitted on every development record; test errors are generally smaller than CV errors, so part of any test-side difference comes from this.

_Per-record rows: `runs/joint/joint_pairs.csv` (not committed)._
