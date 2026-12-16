# 01 Data overview and preprocessing

- [spec_version](../docs/development.md#spec_version): `2.3`
- Config: `default`
- code_commit (code that made the results): `f87b529f27f142715851050c5d84bafbeba1e124`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Results created (UTC): 2026-12-16T05:23:26+00:00
- Report created (UTC): 2026-12-16T06:34:31+00:00 (code_commit `f87b529f27f142715851050c5d84bafbeba1e124`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## Task status

| task_id | target | unit | base_rule | n_eligible_records | n_eligible_groups | n_dev_groups | n_test_groups | test records / all records | largest composition group / test records | n_folds | n_unique_partitions | evaluation_scope | readiness_reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | `hv` | HV | `null` | 365 | 286 | 230 | 56 | 18.4% | 6.0% | 5 | 5 | `internal_holdout` | shared test list |
| `ys` | `ys` | MPa | `null` | 1034 | 388 | 313 | 75 | 18.6% | 7.3% | 5 | 5 | `internal_holdout` | shared test list |
| `uts_t` | `uts` | MPa | `null` | 288 | 98 | 79 | 19 | 16.3% | 29.8% | 5 | 5 | `internal_holdout` | shared test list |
| `elong_t` | `elongation` | % | `null` | 284 | 83 | 68 | 15 | 16.5% | 31.9% | 5 | 5 | `internal_holdout` | shared test list |
| `ys_ht` | `ys` | MPa | `reference_rt` | 285 | 83 | 66 | 17 | 22.5% | 12.5% | 5 | 5 | `internal_holdout` | shared test list |
| `e_exp` | `e_exp` | GPa | `physics_rom_e` | 109 | 50 | 40 | 10 | 12.8% | 35.7% | 5 | 5 | `internal_holdout` | shared test list |

## Shared test list (spec 2.3)

One list of test groups for every task (`data/processed/holdout.csv`), drawn from the record counts of every configured task, never from a property value: groups holding more than 8% of a task's records stay in development; the others, sorted by the tasks they have (rarest first), their largest share and their id, give one test group in every 5 (seed 42). A task falls back to exploratory CV when it has no test group, fewer than 3 development groups, more test than development records, or one group above 40% of its test records.

| task_id | evaluation_scope | test groups | test records | largest group / test records | test groups in development under the 2.2 rule |
|---|---|---|---|---|---|
| `hv` | `internal_holdout` | 56 | 67 | 6.0% | 50 / 56 |
| `ys` | `internal_holdout` | 75 | 192 | 7.3% | 69 / 75 |
| `uts_t` | `internal_holdout` | 19 | 47 | 29.8% | 16 / 19 |
| `elong_t` | `internal_holdout` | 15 | 47 | 31.9% | 13 / 15 |
| `ys_ht` | `internal_holdout` | 17 | 64 | 12.5% | 14 / 17 |
| `e_exp` | `internal_holdout` | 10 | 14 | 35.7% | 7 / 10 |

| joint pair | both in development: compositions (paired records) | both in the test set: compositions (paired records) |
|---|---|---|
| `yield_elongation` (`ys` + `elong_t`) | 67 (222) | 14 (44) |
| `yield_tensile` (`ys` + `uts_t`) | 68 (220) | 15 (41) |

- The new test set is not new data: most of its compositions were development data under 2.2 (last column), and the rules and feature hypotheses were written after those results had been seen. The models are retrained, so nothing leaks directly, but it is not a fresh independent test.
- The most-studied alloys no longer enter the test set, so the test scores describe less-studied alloys.
- Few compositions have both properties of a joint pair on the test side, so the joint evaluation's test side has wide intervals; its development side stays the main evidence.
- The list separates compositions only: alloys of one publication can still sit on both sides (test records from development publications, table above).

## Data quality and leakage checks

- Raw data 1545 rows × 23 columns; after removing 20 exact duplicate rows, 1525 records from 265 publications.
- 0 records with an invalid composition, 0 with non-numeric values.
- 30 elements (element dictionary: pymatgen 2026.10.24). Missing attributes: youngs_modulus (B, C, Ga) (never filled by guesswork).
- Rule-of-mixtures modulus `d_e_rom` against `e_calc_src` of the source data: r = 0.997 over 727 pairs, median absolute difference 3.60 GPa (`e_calc_src` is not used in its place).
- Default groups (comp_key): 630, largest group share 5.6%; strict version: 110, largest 29.2% (all records).

| task_id | groups / largest group share (comp_key) | strict (comp_key + doi) | asserts passed | test records from development publications | test records with development element sets |
|---|---|---|---|---|---|
| `hv` | 286 / 2.5% | 57 / 15.9% | 5/5 | 62 records / 42 publications | 49 records |
| `ys` | 388 / 3.9% | 91 / 34.0% | 5/5 | 148 records / 62 publications | 123 records |
| `uts_t` | 98 / 6.9% | 42 / 20.1% | 5/5 | 24 records / 16 publications | 46 records |
| `elong_t` | 83 / 10.6% | 36 / 21.8% | 5/5 | 21 records / 14 publications | 46 records |
| `ys_ht` | 83 / 2.8% | 22 / 46.0% | 6/6 | 54 records / 12 publications | 17 records |
| `e_exp` | 50 / 47.7% | 10 / 60.6% | 5/5 | 10 records / 9 publications | 7 records |

## Main figures

![A1 Target distributions](../figures/01_data/a1_target_distributions.png)

![B1 ys_ht: non-room-temperature YS against the room-temperature reference (y=x, development only)](../figures/01_data/b1_reference_rt.png)

![B2 e_exp: measured against the rule of mixtures (y=x, development only)](../figures/01_data/b2_physics_rom_e.png)


## Colours in the figures

Only the 6 alloy systems with most records get their own colour; the rest are grey `Other systems` (one colour does not mean the same processing or test conditions).

| system_key | records |
|---|---|
| Al-Co-Cr-Fe-Ni | 138 |
| Hf-Nb-Ta-Ti-Zr | 114 |
| Al-Co-Cr-Cu-Fe-Ni | 71 |
| Co-Cr-Fe-Mn-Ni | 53 |
| Co-Cr-Fe-Mo-Ni | 48 |
| Al-Co-Cr-Fe-Ni-Ti | 38 |

## Conclusions

- 6/6 tasks can be modeled (`hv`: internal_holdout, `ys`: internal_holdout, `uts_t`: internal_holdout, `elong_t`: internal_holdout, `ys_ht`: internal_holdout, `e_exp`: internal_holdout).
- With the default composition groups (comp_key), the largest group holds 2.5%–47.7% of a task. The strict version (comp_key + doi) raises this to 15.9%–60.6%, because popular compositions link many publications; it cannot give balanced folds, so it is used only for the split-sensitivity diagnosis.
- The `ys_ht` reference value (room-temperature YS of the same publication, composition, processing and test type) is confirmed for 285 records. The 32 reference_pending records (several candidate values) and 21 reference_missing records (no candidate) were dropped, not filled with the first value or a mean. Reference and target share a group (checked by an assert).
- The `e_exp` reference value is the rule-of-mixtures modulus `d_e_rom`, computable for 109 records; the 7 records with an element lacking a modulus are base_missing. `d_e_rom` correlates with the source's computed value `e_calc_src` at r = 0.997 (median absolute difference 3.60 GPa) and does not replace it. Figure B2 (development records only) shows its relation to the measured values.
- The alloy systems with most records are Al-Co-Cr-Fe-Ni (138 records), Hf-Nb-Ta-Ti-Zr (114 records), Al-Co-Cr-Cu-Fe-Ni (71 records), Co-Cr-Fe-Mn-Ni (53 records), Co-Cr-Fe-Mo-Ni (48 records), Al-Co-Cr-Fe-Ni-Ti (38 records). All systems are modeled together, so the conclusions mainly reflect these; treat predictions for sparse systems (light alloys with Li, Mg or rare earths, for example) with care.
- The leakage asserts (development and test groups apart, every fold apart, set 0 equal to cv_fold, one group per composition) all passed for the 6 prepared tasks. The test side holds 10–148 records from publications also in development, which includes interpolation within known laboratory series, so it is an easier test than predicting an entirely new system.

## Next steps

- Model selection: `reports/02_model_selection.md`. All figures are in `figures/01_data/` (A2–A6, B4).
- Open decisions: whether records without a test temperature count as room temperature (`missing_temperature_as_rt`, only after checking the source), and whether to resolve the `ys_ht` reference_pending records by hand with `reference.by_record`.

_Data source: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9 (Apache-2.0). The reports and figures are derived from it._
