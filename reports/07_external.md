# External validation (EV1)

- [spec_version](../docs/development.md#spec_version): `2.2`
- Config: `default`
- code_commit (code that made the results): `bce2adeda83474bdf05c5596b6bd28ef12c2bcaf`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (external): `20261211T010214Z`
- Results created (UTC): 2026-12-11T01:02:14+00:00
- Report created (UTC): 2026-12-11T01:02:25+00:00 (code_commit `bce2adeda83474bdf05c5596b6bd28ef12c2bcaf`)
- Tasks: `hv`

- Protocol: `ev1` (rules: [design_decisions.md](../docs/design_decisions.md#external-validation-ev1))
- Registration: `docs/external_registration.json`, sha256 `52dc212525606f5b374a5c7c4d256da826d31295eb08476eb4f1504898862fd7`
- External file sha256: `a9f2b7aaf4b7305535c321bf1354115ac0c157ef1159b23829dff850212ceacd`

## What was registered

Registered 2026-12-11T01:01:19+00:00 in `docs/external_registration.json` (commit `bce2adeda834`), before any value of the external file was read; the verdict wording was fixed in the code at the same time (sha256 `170008b8a228e411…`).

Locked model: `hv` `ExtraTrees|direct|engineered`, evaluate run `20261211T002805Z` (task_fingerprint `6b476f555c542092…`), not retrained or tuned here.

| registered value | value |
|---|---|
| `cv_mae` (composition-grouped CV, H1) | 72.0 |
| `strict_mae` (composition-and-publication CV, the expected value of H2) | 107 |
| `test_rho` (internal test Spearman ρ, H4) | 0.88 |
| `family_oof_mae` (OOF MAE of the 22 family records, D3) | 50.7 |
| `mean` control (289 development records) | 467 |
| `family_mean` control (22 records, 18 compositions) | 396 |
| `nearest_alloy` candidates (cast development compositions, each valued at the median of its records) | 187 |

Element-dictionary extension (set S only): `Ru`; existing rows recomputed with the same function must equal the bundle's.


## Table 1 Data and sets

| item | count |
|---|---|
| rows in the file | 86 |
| rows excluded: target_invalid | 0 |
| rows excluded: composition_invalid | 0 |
| rows whose at.% sum differs from 100 by more than 1 (kept, normalized) | 0 |
| rows merged into a composition already listed | 4 |
| compositions | 82 |
| P (new compositions) | 39 |
| S (need the dictionary extension) | 42 |
| K (known compositions) | 1 |
| main analysis set: P | 39 |
| compositions not predicted | 0 |

_Sets, in order: S has an element absent from the model's dictionary; K is within `match_tol` (0.005) of a development composition of the task; P is the rest. Main set: P has 39 compositions (min_primary 20)._

## Table 2 Main result (P, 39 compositions, HV)

| prediction | MAE (95% interval) | model gain over it (95% paired interval) | MAE difference to the model (95% paired interval) |
|---|---|---|---|
| locked model | 204 (152–258) | — | — |
| mean | 244 (185–308) | +16.4% (+9.3% to +22.5%) | 40.0 (19.9–58.0) |
| family mean | 300 (237–367) | +31.9% (+24.4% to +39.8%) | 95.8 (67.2–122) |
| nearest alloy (strongest) | 230 (175–289) | +11.3% (+3.8% to +19.7%) | 26.0 (7.92–46.1) |

|  | question | statistic | registered reference | verdict |
|---|---|---|---|---|
| H1 | Is a new laboratory harder than composition-grouped CV (the direction of Finding 1)? | MAE 204 (152–258) | `cv_mae` 72.0 HV | `larger`: larger than the composition-grouped CV error, as Finding 1 predicts |
| H2 | How much harder (the size of Finding 1)? | MAE 204 (152–258) | `strict_mae` 107 HV | `above`: above the error registered in advance from composition-and-publication grouping |
| H3 | Is the model worth using (strongest trivial prediction, minimum effect size)? | gain over nearest alloy +11.3% (+3.8% to +19.7%); MAE difference 7.92–46.1 | `min_effect_pct` 20% | `indicative`: improves on the strongest trivial prediction by less than 20%: indicative only |
| H4 | Does it rank alloys within one family? | Spearman ρ 0.50 (0.16–0.76) | > 0; internal test ρ 0.88 | `ranks`: ranks alloys within this one family; below the internal test (`below_internal`) |
| H5 | Do the coverage flags go with larger errors? | MAE Strong − Partial 182 (103–263) | each group ≥ `min_group` | `tracks_error`: coverage flags marked the larger errors |

R² -0.37, RMSE 260 HV; screening: 2 of the top 4 compositions by prediction are in the top 4 measured. Intervals: bootstrap percentile over compositions (2000 resamples, seed 42); the model and the controls share the resamples.

## Table 3 Errors by coverage (new compositions, P ∪ S)

| coverage status | compositions | MAE (HV) |
|---|---|---|
| In-domain | 7 | 57.3 |
| Partial extrapolation | 48 | 249 |
| Strong extrapolation | 26 | 431 |

| flag raised | compositions | MAE (HV) |
|---|---|---|
| `unseen_element` | 42 | 370 |
| `untested_element` | 0 | — |
| `unseen_condition` | 0 | — |
| `fraction_out_of_range` | 58 | 324 |

H5 `tracks_error`: coverage flags marked the larger errors (Partial 249 HV, n=48; Strong 431 HV, n=26).

## Table 4 Descriptive (D1–D4)

| item | value |
|---|---|
| D1 same composition, two laboratories: MAE of the external value against the literature median of the cast records (1 K compositions); model MAE on K (1) | 3.71; 9.05 HV |
| D2 repeats within the laboratory: median SD of the 2 compositions with two rows or more | 24.8 HV |
| D3 family reference: OOF MAE of the 22 cast family development records | 50.7 HV |
| D4 Spearman ρ of the distance to the nearest known cast alloy and the model's absolute error (81 new compositions) | 0.44 |

MAE by set: P 204 (152–258, n=39); S 370 (319–424, n=42); K 9.05 (9.05–9.05, n=1).

## Table 5 Largest absolute errors (5 compositions)

| composition | set | coverage | measured (HV) | predicted (HV) | abs. error (HV) | L1 distance to the nearest known cast alloy |
|---|---|---|---|---|---|---|
| Re25Ru25Ta25W25 | S | Strong extrapolation | 1311 | 588 | 723 | 1.059 |
| Nb25Re25Ru25W25 | S | Strong extrapolation | 1255 | 577 | 678 | 0.744 |
| Mo25Re25Ru25W25 | S | Strong extrapolation | 1220 | 553 | 667 | 0.744 |
| Mo33.33333333Ru33.33333333W33.33333333 | S | Strong extrapolation | 1099 | 483 | 616 | 0.974 |
| Mo20Re20Ru20Ta20W20 | S | Strong extrapolation | 1164 | 571 | 593 | 0.756 |

_Measured values: Detor, A., Oppenheimer, S., Casey, R., Crawford, C. Refractory high entropy alloy dataset with room temperature ductility screening. Data in Brief (2022), https://doi.org/10.1016/j.dib.2022.108582; data file https://doi.org/10.6084/m9.figshare.17032760.v1 (no license stated on Figshare; not redistributed). The per-alloy table stays in `runs/external/external_alloys.csv` (not committed)._

## Figures

![Predicted vs measured (filled: main set; hollow: S; crosses: K)](../figures/07_external/parity.png)

![Absolute errors by coverage status (new compositions)](../figures/07_external/errors_by_coverage.png)

![README figure linked from Finding 4](../figures/readme/fig4_external_validation.png)


## Conclusions

- The locked model scored MAE 204 HV (95% interval 152–258) on 39 compositions (P) of one laboratory; composition-grouped CV gave 72.0 HV and the registered expectation was 107 HV. H1: larger than the composition-grouped CV error, as Finding 1 predicts. H2: above the error registered in advance from composition-and-publication grouping.
- H3: the model improves on the strongest trivial prediction by less than 20%: indicative only; the strongest trivial prediction was nearest alloy.
- H4: the model ranks alloys within this one family. H5: coverage flags marked the larger errors.
- One laboratory, one alloy family, one property: no general claim. 0 change(s) were logged after registration.

## Changes after registration (`external.change_log`)

None.

## How to read

- H1 `larger` and H2 `consistent`: the development data's estimate of what a new laboratory costs holds.
- H1 `larger` and H2 `above`: a new laboratory costs more than the publication-grouped CV suggests, or refractory alloys are harder in themselves (see D3).
- H1 `smaller` or `indistinguishable`: this laboratory measures close to the literature, or its alloys sit where the model is familiar (see D4 and the coverage). This is a valid result too, not to be rescued by changing settings.
- H3: only `usable` supports "useful for a new laboratory's alloys". When `family_mean` or `nearest_alloy` wins, looking up the nearest known alloy is enough within this family.
- H5: on the internal test set, Partial and In-domain errors were similar; the external data test the coverage flags more directly.

## Limitations

- One laboratory: the bootstrap intervals reflect the sampling of compositions, not differences between laboratories; the error at a new laboratory is a single sample.
- As-cast refractory alloys and hardness only: the result does not carry over to other alloy families, processing states or properties.
- Microhardness at 500 g may differ systematically from hardness at other loads in the literature; the test temperature is assumed to be room temperature; GPa is converted to HV.
- The registered expectation `strict_mae` is itself a CV estimate with its own spread; the verdict treats it as fixed.
- Predictions for set S rely on the dictionary extension: the new elements enter only through category fractions and descriptors.
- The strongest trivial prediction is chosen on the external data, which is conservative for the model.
- This protocol was written after every internal result had been seen; only the external values were unseen.
- The external file states no license; it is not redistributed, and no per-alloy table is committed.
