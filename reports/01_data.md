# 01 Data overview and preprocessing

- [spec_version](../docs/development.md#spec_version): `2.2`
- Config: `default`
- code_commit (code that made the results): `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- Results created (UTC): 2026-12-07T10:38:42+00:00
- Report created (UTC): 2026-12-07T12:09:46+00:00 (code_commit `c5bdc1d530ddead6ade1fb117ff49b6aeeb88bb0`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## Task status

| task_id | target | unit | base_rule | n_eligible_records | n_eligible_groups | n_dev_groups | n_test_groups | test records / all records | largest composition group / test records | n_folds | n_unique_partitions | evaluation_scope | readiness_reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | `hv` | HV | `null` | 365 | 286 | 228 | 58 | 20.8% | 5.3% | 5 | 5 | `internal_holdout` | random group hold-out |
| `ys` | `ys` | MPa | `null` | 1034 | 388 | 310 | 78 | 18.7% | 20.7% | 5 | 5 | `internal_holdout` | random group hold-out |
| `uts_t` | `uts` | MPa | `null` | 288 | 98 | 78 | 20 | 13.5% | 20.5% | 5 | 5 | `internal_holdout` | random group hold-out |
| `elong_t` | `elongation` | % | `null` | 284 | 83 | 66 | 17 | 13.7% | 17.9% | 5 | 5 | `internal_holdout` | random group hold-out |
| `ys_ht` | `ys` | MPa | `reference_rt` | 285 | 83 | 66 | 17 | 19.6% | 12.5% | 5 | 5 | `internal_holdout` | random group hold-out |
| `e_exp` | `e_exp` | GPa | `physics_rom_e` | 109 | 50 | 40 | 10 | 58.7% | 81.2% | 5 | 5 | `internal_holdout` | random group hold-out |

## Data quality and leakage checks

- Raw data 1545 rows × 23 columns; after removing 20 exact duplicate rows, 1525 records from 265 publications.
- 0 records with an invalid composition, 0 with non-numeric values.
- 30 elements (element dictionary: pymatgen 2026.10.24). Missing attributes: youngs_modulus (B, C, Ga) (never filled by guesswork).
- Rule-of-mixtures modulus `d_e_rom` against `e_calc_src` of the source data: r = 0.997 over 727 pairs, median absolute difference 3.60 GPa (`e_calc_src` is not used in its place).
- Default groups (comp_key): 630, largest group share 5.6%; strict version: 110, largest 29.2% (all records).

| task_id | groups / largest group share (comp_key) | strict (comp_key + doi) | asserts passed | test records from development publications | test records with development element sets |
|---|---|---|---|---|---|
| `hv` | 286 / 2.5% | 57 / 15.9% | 4/4 | 56 records / 36 publications | 49 records |
| `ys` | 388 / 3.9% | 91 / 34.0% | 4/4 | 137 records / 50 publications | 132 records |
| `uts_t` | 98 / 6.9% | 42 / 20.1% | 4/4 | 22 records / 12 publications | 32 records |
| `elong_t` | 83 / 10.6% | 36 / 21.8% | 4/4 | 12 records / 9 publications | 26 records |
| `ys_ht` | 83 / 2.8% | 22 / 46.0% | 5/5 | 40 records / 9 publications | 25 records |
| `e_exp` | 50 / 47.7% | 10 / 60.6% | 4/4 | 11 records / 8 publications | 7 records |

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
- The leakage asserts (development and test groups apart, every fold apart, set 0 equal to cv_fold, one group per composition) all passed for the 6 prepared tasks. The test side holds 11–137 records from publications also in development, which includes interpolation within known laboratory series, so it is an easier test than predicting an entirely new system.

## Next steps

- Model selection: `reports/02_model_selection.md`. All figures are in `figures/01_data/` (A2–A6, B4).
- Open decisions: whether records without a test temperature count as room temperature (`missing_temperature_as_rt`, only after checking the source), and whether to resolve the `ys_ht` reference_pending records by hand with `reference.by_record`.

_Data source: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9 (Apache-2.0). The reports and figures are derived from it._
