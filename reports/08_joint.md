# Joint evaluation (descriptive)

- [spec_version](../docs/development.md#spec_version): `2.2`
- Config: `default`
- code_commit (code that made the results): `3e204d844db24c6ab6c05aff25f9f02d9fd7badb`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (joint): `20261216T023058Z`
- Results created (UTC): 2026-12-16T02:30:58+00:00
- Report created (UTC): 2026-12-16T03:04:45+00:00 (code_commit `3e204d844db24c6ab6c05aff25f9f02d9fd7badb`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

- Rules: [design_decisions.md](../docs/design_decisions.md#joint-evaluation-descriptive)
- Pairs: `yield_elongation` (ys & elong_t), `yield_tensile` (ys & uts_t, ordered)
- Settings: limits = medians of the paired development records; min_groups 10; bootstrap 2000 resamples of compositions, seed 42, level 0.95

Every property has its own model. This report reads the saved predictions of two properties for the same records together and measures what the separate models miss; it fits no model, and nothing here selects or changes a result.

_Read from evaluate run `20261216T022451Z` (`runs/all_targets/predictions.csv`, sha256 `65200a09669c5374`); joint run `20261216T023058Z`._

## Table 1 Counts and rank correlations

| pair | side | records / compositions | ρ measured | ρ predicted | ρ residual (95% interval) | predicted first > second (measured) |
|---|---|---|---|---|---|---|
| `yield_elongation` | development | 198 / 53 | -0.61 | -0.08 | -0.54 [-0.68, -0.33] | — |
| `yield_elongation` | test | 4 / 3 | — | — | — | — |
| `yield_tensile` | development | 194 / 57 | 0.78 | 0.41 | 0.66 [0.48, 0.80] | 15 (0) |
| `yield_tensile` | test | 2 / 2 | — | — | — | — |

_Pairs: the same record predicted in both tasks with the same source (both development OOF, or both test). ρ: Spearman. Interval: bootstrap percentile over compositions. The last column only for ordered pairs._

## Table 2 Both properties at or above their medians

| pair | side | limits (medians) | both reached: measured | product (difference, pp) | paired (difference, pp) | Brier product / paired | rank agreement |
|---|---|---|---|---|---|---|---|
| `yield_elongation` | development | 460 MPa / 38.9 % | 11.1% | 23.1% (+12.0 [+6.5, +18.2]) | 17.3% (+6.2 [+0.5, +12.8]) | 0.107 / 0.099 | 0.99 |
| `yield_elongation` | test | 460 MPa / 38.9 % | — | — | — | — | — |
| `yield_tensile` | development | 484 MPa / 804 MPa | 40.7% | 31.9% (-8.8 [-18.5, +1.1]) | 40.3% (-0.4 [-10.5, +9.5]) | 0.219 / 0.213 | 0.98 |
| `yield_tensile` | test | 484 MPa / 804 MPa | — | — | — | — | — |

_Product: the two single-property chances multiplied (errors treated as independent). Paired: the share of development residual pairs, other compositions only, that reach both limits at once. Differences in percentage points against the measured share, with 95% intervals. Brier: mean squared difference between the probability and the measured 0 or 1 (smaller is better). Rank agreement: Spearman ρ of the two probabilities._

## Figure

![Residual pairs (filled: development OOF; hollow: test)](../figures/08_joint/residual_pairs.png)


## Conclusions

- `yield_elongation`: on 53 development compositions the errors of `ys` and `elong_t` move in opposite directions (residual ρ -0.54, 95% interval [-0.68, -0.33]). Multiplying the two probabilities gives 23.1% for both reaching the medians (+12.0 pp against the measured 11.1%); the paired calculation gives 17.3% (+6.2 pp).
- `yield_tensile`: on 57 development compositions the errors of `ys` and `uts_t` move together (residual ρ 0.66, 95% interval [0.48, 0.80]). Multiplying the two probabilities gives 31.9% for both reaching the medians (-8.8 pp against the measured 40.7%); the paired calculation gives 40.3% (-0.4 pp).
- Rank agreement of the two calculations: `yield_elongation` 0.99; `yield_tensile` 0.98.
- `yield_tensile`: in 15 of 194 paired development records the predicted `ys` is above the predicted `uts_t`, which is physically impossible (measured: 0).
- Counts only, fewer than 10 compositions: `yield_elongation` test (3 compositions), `yield_tensile` test (2 compositions).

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
