# 06 Post-hoc analyses (added after the first results)

- [spec_version](../docs/development.md#spec_version): `2.3`
- Config: `default`
- code_commit (code that made the results): `f87b529f27f142715851050c5d84bafbeba1e124`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (posthoc): `20261216T063300Z`
- Results created (UTC): 2026-12-16T06:33:00+00:00
- Report created (UTC): 2026-12-16T06:34:31+00:00 (code_commit `f87b529f27f142715851050c5d84bafbeba1e124`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

> Added on 2026-12-05, with every result of reports 01–05 already seen. The rules were written into the code and `docs/design_decisions.md` (Post-hoc additions) before these results were produced. Nothing here changes the test split, the folds, the selection rules, the hyperparameters, the baseline check or the hypothesis library, and the test set is not used to choose anything. Every addition, with the commit that fixed its rule and the commit of its results, is listed in [docs/audit.md](../docs/audit.md).

## 1. Reading of the results (post-hoc)

- Did not pass the baseline check (fixed before testing) → **not shown**.
- The largest composition group of the test set holds more than 40% of the test records (`split.max_test_group_share`) → **CV only**.
- The test MAE improves on the strongest control by less than 20% (`report.reference_only_below_pct`), or the CV R² is below 0.3 → **indicative**.
- Otherwise → **usable**.
- Strongest control: the smallest test MAE among the mean control, the base control (tasks with a reference value) and, for tasks with a room-temperature reference, the scaled reference of section 2.

| task_id | beats baseline (check fixed before testing) | largest test group / test records | strongest control (test MAE) | test MAE | improvement on the strongest control | CV R² | Reading (post-hoc) |
|---|---|---|---|---|---|---|---|
| `hv` | yes | 4 / 67 (6.0%) | mean 154 | 71.6 | +53.5% | 0.67 | usable |
| `ys` | yes | 14 / 192 (7.3%) | mean 472 | 192 | +59.2% | 0.67 | usable |
| `uts_t` | yes | 14 / 47 (29.8%) | mean 308 | 262 | +15.0% | 0.13 | indicative |
| `elong_t` | yes | 15 / 47 (31.9%) | mean 22.1 | 16.0 | +27.5% | 0.03 | indicative |
| `ys_ht` | yes | 8 / 64 (12.5%) | mean 233 | 119 | +49.2% | 0.74 | usable |
| `e_exp` | yes | 5 / 14 (35.7%) | physics baseline 35.7 | 31.6 | +11.5% | -0.31 | indicative |

Test MAE below CV MAE: `hv` (test 71.6 vs CV 78.5; baseline MAE 154 on the test set vs 164 in CV), `ys` (test 192 vs CV 227; baseline MAE 472 on the test set vs 470 in CV), `elong_t` (test 16.0 vs CV 16.6; baseline MAE 22.1 on the test set vs 20.3 in CV), `ys_ht` (test 119 vs CV 125; baseline MAE 757 on the test set vs 748 in CV). For `hv` the test set is easier for the baseline too (its baseline MAE is smaller there), and the final model is trained on all development records, while each CV fit sees 4/5 of them.


## 2. Scaled reference for `ys_ht`

Prediction = the room-temperature yield strength of the same alloy state × the mean ratio of the development records (0.4671). In CV the ratio comes from the training folds only (5 × 5 folds of selection); for the test set from all development records. Not a selection candidate; the base control of the check is unchanged.

| scheme | CV MAE ± SD (MPa) | test MAE (MPa) |
|---|---|---|
| base control (room-temperature value) | 748 ± 94.8 | 757 |
| scaled reference (× 0.467, post-hoc) | 302 ± 43.2 | 244 |
| best `direct` model: `GP\|direct\|engineered` | 152 ± 34.6 | — |
| selected model: `ExtraTrees\|ratio\|grouped` | 125 ± 24.2 | 119 |

- The selected model improves on the scaled reference by +58.7% in CV and +51.4% on the test set.
- The best `direct` model predicts the value itself instead of the ratio; the room-temperature value is still one of its input columns.
- `ys_ht` needs the measured room-temperature yield strength of the same alloy state as an input. It extrapolates a known room-temperature value to high temperature; it is not a design-stage prediction.

## 3. Domain-rule baselines in the BO simulation

Two strategies added to the retrospective simulation (logged in `bo.change_log`): `rule_al` picks the remaining candidate with the highest Al atomic fraction (Kao et al. 2009), `rule_low_vec` the one with the lowest VEC (Guo et al. 2011: low VEC favours BCC). Both share the random initial designs of each seed; ties go to the smaller `candidate_id`. Full tables: `reports/05_bo.md`.

- rule: highest Al first (post-hoc): 6.40 targets found on average in 50 experiments, against 8.43 for GP + qLogNEI (Bayesian optimization) and 2.80 for random selection. Paired by seed, the rule minus GP + qLogNEI: d > 0 for 1 seed, d = 0 for 2, d < 0 for 27 (mean -2.03).
- rule: lowest VEC first (post-hoc): 0.73 targets found on average in 50 experiments, against 8.43 for GP + qLogNEI (Bayesian optimization) and 2.80 for random selection. Paired by seed, the rule minus GP + qLogNEI: d > 0 for 0 seeds, d = 0 for 0, d < 0 for 30 (mean -7.70).
- Seeds whose shared initial design (10 random candidates) already contains a target: 16/30. On those seeds every strategy has found a target before choosing anything, so the experiment of the first target found cannot separate the strategies and is not reported.

## 4. `hv` records without a test temperature

60 records from 15 publications are excluded from `hv` only because their test temperature is blank (`condition_missing`). Listed by publication for checking against the sources; 2 of them have a composition of an `hv` test group.

| doi | records | compositions (examples) |
|---|---|---|
| 10.1016/j.matdes.2018.06.003 | 13 | `Al1 Mo1 Nb1 Ti1`, `Al1 Nb1 Ta1 Ti1`, `Cr1 Mo1 Ta1 Ti1` (+5) |
| 10.1155/2019/2157592 | 9 | `Al0.774 Fe1 Mn0.903 Ni0.484`, `Al0.774 Fe1 Mn0.903 Ni0.484 Ti0.026`, `Al0.774 Fe1 Mn0.903 Ni0.484 Ti0.097` |
| 10.1016/j.matdes.2019.107698 | 5 | `Co1 Cr1 Fe1 Ni1`, `Al0.3 Co1 Cr1 Fe1 Ni1`, `Al0.6 Co1 Cr1 Fe1 Ni1` (+2) |
| 10.1016/j.ultramic.2015.06.009 | 5 | `Al0.242 Co0.515 Cr0.515 Cu0.242 Fe0.515 Ni1`, `Al0.229 Co0.486 Cr0.4 Cu0.229 Fe0.486 Mo0.003 Ni1 Ti0.029 W0.003` |
| 10.1016/j.vacuum.2018.12.009 | 5 | `Co1 Cr1 Cu1 Fe1 Ni1`, `Al0.5 Co1 Cr1 Cu1 Fe1 Ni1`, `Al1 Co1 Cr1 Cu1 Fe1 Ni1` (+2) |
| 10.1016/j.jallcom.2019.01.341 | 4 | `Al1 Cr1 Cu1 Fe1 Ni1` |
| 10.1016/j.msea.2019.01.088 | 4 | `Co0.2 Cr0.2 Fe1 Mn0.6`, `B0.006 Co0.201 Cr0.201 Fe1 Mn0.604`, `B0.012 Co0.202 Cr0.202 Fe1 Mn0.607` (+1) |
| 10.1016/j.msea.2019.138181 | 3 | `Co1 Cr1 Fe1 Ni1 Ti0.3`, `Co0.333 Cr0.667 Fe0.667 Ni1 Ti0.2`, `Cr0.5 Fe0.5 Ni1 Ti0.15` |
| 10.1007/s11665-018-3822-8 | 2 | `Al0.5 Cr1 Cu1 Fe1 Ni1` |
| 10.1007/s11837-015-1484-7 | 2 | `Al0.278 Co0.694 Cr0.222 Fe0.417 Ni1 Ti0.167` |
| 10.1016/j.matchar.2018.06.036 | 2 | `Al0.242 Co0.515 Cr0.515 Cu0.242 Fe0.515 Ni1`, `Al0.229 Co0.486 Cr0.4 Cu0.229 Fe0.486 Mo0.003 Ni1 Ti0.029 W0.003` |
| 10.1016/j.msea.2019.05.003 | 2 | `Co0.139 Cr0.446 Cu0.99 Ni1 Si0.277` |
| 10.3390/coatings9010016 | 2 | `C0.111 Co1 Cr1 Fe1 Ni1 W0.111`, `C0.429 Co1 Cr1 Fe1 Ni1 W0.429` |
| 10.3390/e21030288 | 1 | `Co1 Cr1 Fe1 Ni1 Pd1` |
| 10.3390/met9030351 | 1 | `Co1 Cr1 Fe1 Mo0.149 Ni1` |

Sensitivity: with these records counted as room temperature, after removing those whose composition is in a test group, the locked scheme `ExtraTrees|direct|engineered` (same columns and parameters) is scored by composition-grouped CV (5 × 5 folds, drawn by the rule of `prepare`). No reselection, no test set; the main result and the default `missing_temperature_as_rt: {}` are unchanged.

| run | development records / groups | CV MAE ± SD (HV) |
|---|---|---|
| main result (selection) | 298 / 230 | 78.5 ± 14.0 |
| blank temperature as room temperature (post-hoc) | 356 / 257 | 79.2 ± 12.9 |

_58 records added in 36 groups; 0 development records of the main result are not in the sensitivity set (0 of them merged into an added record with the same publication, inputs and value). The folds differ from the main ones because the records differ._

## 5. Split balance (diagnostic)

| task_id | development / test records | test share of records | largest test group (records, system) | largest group / test records |
|---|---|---|---|---|
| `hv` | 298 / 67 | 18.4% | 4 (C-Co-Cr-Fe-Mn-Ni-Ti) | 6.0% |
| `ys` | 842 / 192 | 18.6% | 14 (Co-Cr-Fe-Ni) | 7.3% |
| `uts_t` | 241 / 47 | 16.3% | 14 (Co-Cr-Fe-Ni) | 29.8% |
| `elong_t` | 237 / 47 | 16.5% | 15 (Co-Cr-Fe-Ni) | 31.9% |
| `ys_ht` | 221 / 64 | 22.5% | 8 (Hf-Mo-Nb-Ta-Ti-Zr) | 12.5% |
| `e_exp` | 95 / 14 | 12.8% | 5 (Co-Cr-Fe-Ni) | 35.7% |

Protocol 2.3 draws one list of test composition groups for every task (`data/processed/holdout.csv`), one group in five from the record counts alone; a group holding more than 8% of a task's records stays in development, and a task whose test set one group would fill beyond 40% falls back to group CV ([design_decisions.md](../docs/design_decisions.md#protocol-23)).

## 6. Extra Trees surrogate in the BO simulation (second round)

Added later the same day, with every result above already seen; the rule was written into the code and `docs/design_decisions.md` first. `et_mean` refits the untuned Extra Trees of `modeling.et_params` at each step on the revealed candidates (random_state = the GP fit seed of the step) and picks the highest prediction, from the same initial designs as the other strategies. Reading: the gain is called specific to the GP only if `gp_mean` found more targets than `et_mean` for more than half of the seeds. Full tables: `reports/05_bo.md`.

- Surrogate (post-hoc): Extra Trees mean (exploitation only, post-hoc) found 7.17 targets on average in 50 experiments, against 9.37 for GP mean (exploitation only), the same greedy pick with the GP. By seed, the GP mean found more for 26, the same for 2 and fewer for 2 (mean of Extra Trees minus GP mean -2.20). The GP mean found more for a majority of seeds, so the gain is specific to the GP.

## 7. Target publications found in the BO simulation (second round)

Target publications: the DOIs of the target candidates. Per strategy and seed, at the budget: the target publications with at least one target found (initial design included), and the follow-ups, targets found in the search phase that share a publication with a target found earlier in the same campaign. Reading: the advantage of GP + qLogNEI is said to reach beyond same-publication neighbours only if it found targets in more publications than random selection for more than half of the seeds.

| strategy | targets found (mean) | target publications found (mean) | follow-ups (mean) | publications, paired with random d>0 / =0 / <0 |
|---|---|---|---|---|
| random selection (baseline) | 2.80 | 2.50 | 0.23 | — |
| GP mean (exploitation only) | 9.37 | 6.13 | 3.17 | 29 / 1 / 0 |
| GP + qLogNEI (Bayesian optimization) | 8.43 | 4.93 | 3.43 | 28 / 2 / 0 |
| rule: highest Al first (post-hoc) | 6.40 | 5.10 | 1.23 | 30 / 0 / 0 |
| rule: lowest VEC first (post-hoc) | 0.73 | 0.67 | 0.00 | 0 / 4 / 26 |
| Extra Trees mean (exploitation only, post-hoc) | 7.17 | 5.50 | 1.60 | 29 / 1 / 0 |

- Publications (post-hoc): the 12 targets come from 8 publications. Within 50 experiments, GP + qLogNEI (Bayesian optimization) found targets in 4.93 of them on average, random selection in 2.50; paired by seed, d > 0 for 28 seeds, d = 0 for 2, d < 0 for 0. Follow-ups (targets found from a publication in which a target had already been found): 3.43 against 0.23. GP + qLogNEI reached more publications for a majority of seeds, so its advantage reaches beyond same-publication neighbours.

_Data source: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9 (Apache-2.0)._
