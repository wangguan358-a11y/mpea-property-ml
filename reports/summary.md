# Summary

- [spec_version](../docs/development.md#spec_version): `2.3`
- Config: `default`
- code_commit (code that made the results): `f87b529f27f142715851050c5d84bafbeba1e124`
- data_commit: `d31e2510cccc3fb9e79d43ad62652f64ef8c2c5e`
- run_id (evaluate): `20261216T061419Z`
- Results created (UTC): 2026-12-16T06:14:19+00:00
- Report created (UTC): 2026-12-16T06:34:31+00:00 (code_commit `f87b529f27f142715851050c5d84bafbeba1e124`)
- Tasks: `hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`

## All steps at a glance

| task_id | evaluation_scope | records / groups | selected scheme | CV MAE ± SD | CV R² ± SD | CV improvement vs baseline | test MAE | test R² | baseline (test MAE) | test improvement vs baseline | CV Spearman ρ | test Spearman ρ | beats baseline (check fixed before testing) | Reading (post-hoc) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `hv` | `internal_holdout` | 365 / 286 | Extra Trees (direct, engineered) | 78.5 ± 14.0 | 0.67 ± 0.08 | +52.0% | 71.6 | 0.73 | Mean 154 | +53.5% | 0.85 ± 0.01 | 0.87 | yes | usable |
| `ys` | `internal_holdout` | 1034 / 388 | Extra Trees (direct, grouped) | 227 ± 28.3 | 0.67 ± 0.09 | +51.7% | 192 | 0.77 | Mean 472 | +59.2% | 0.83 ± 0.04 | 0.87 | yes | usable |
| `uts_t` | `internal_holdout` | 288 / 98 | Extra Trees (direct, grouped) | 201 ± 32.3 | 0.13 ± 0.28 | +16.9% | 262 | 0.08 | Mean 308 | +15.0% | 0.46 ± 0.27 | 0.44 | yes | indicative |
| `elong_t` | `internal_holdout` | 284 / 83 | RF (direct, engineered) | 16.6 ± 2.88 | 0.03 ± 0.62 | +18.3% | 16.0 | 0.33 | Mean 22.1 | +27.5% | 0.34 ± 0.27 | 0.69 | yes | indicative |
| `ys_ht` | `internal_holdout` | 285 / 83 | Extra Trees (ratio, grouped) | 125 ± 24.2 | 0.74 ± 0.10 | +83.3% | 119 | 0.72 | Base 757 | +84.3% | 0.88 ± 0.03 | 0.87 | yes | usable |
| `e_exp` | `internal_holdout` | 109 / 50 | LightGBM untuned (delta, original) | 29.5 ± 15.6 | -0.31 ± 0.96 | +26.5% | 31.6 | 0.60 | Base 35.7 | +11.5% | 0.13 ± 0.36 | 0.74 | yes | indicative |

_Records / groups: eligible records and their validation groups. Baseline: the floor control of selection (mean, or the reference value where the task has one); the README's strongest control can be stronger (`reports/06_posthoc.md`). Spearman ρ: descriptive, added after the first results (`reports/03_evaluation.md`). Units differ by task and are never averaged across tasks._

- Test MAE is below CV MAE for `hv`, `ys`, `elong_t`, `ys_ht`: the final model is trained on all development records (each CV fit sees 4/5 of them), and for `hv` the test set is easier for the baseline too.

## Verdict (spec 2.3)

- Development verdict (fixed before the 2.3 run; `train`, before the test set is opened): the gain of the selected scheme's CV MAE over the strongest control in CV (the smallest CV MAE among the mean control, the base control and, for tasks with a room-temperature reference, the scaled reference, all on the selection partitions): at least 20% → usable, above 0 → indicative, otherwise → not better than a simple baseline. Paired interval: the per-record MAE difference (strongest control − model, averaged over the partitions), 2000 resamples of compositions, seed 42; when it holds 0 the verdict carries “the difference is not distinguishable from zero”.
- Test-side Reading: the rule of `reports/06_posthoc.md` (added after the 2.2 results, fixed before the 2.3 run). README Verdict: the lower of the two; with no test reading (CV only), the development verdict.

| task_id | strongest control (CV MAE) | CV MAE | CV gain | MAE difference, 95% paired interval | development verdict | test-side Reading | Verdict (README) |
|---|---|---|---|---|---|---|---|
| `hv` | mean 164 | 78.5 | +52.0% | 85.0 [69.7, 102] | usable | usable | usable |
| `ys` | mean 470 | 227 | +51.7% | 243 [209, 281] | usable | usable | usable |
| `uts_t` | mean 242 | 201 | +16.9% | 41.2 [17.5, 67.9] | indicative | indicative | indicative |
| `elong_t` | mean 20.3 | 16.6 | +18.3% | 3.65 [1.29, 6.30] | indicative | indicative | indicative |
| `ys_ht` | scaled reference 302 | 125 | +58.7% | 178 [139, 218] | usable | usable | usable |
| `e_exp` | physics baseline 40.1 | 29.5 | +26.5% | 12.7 [2.89, 18.9] | usable | indicative | indicative |

## README figures

![Figure 1 How the split method changes the estimate (ratio to composition-grouped CV)](../figures/readme/fig1_split_sensitivity.png)

![Figure 2 Predicted vs measured (parity; filled: test, hollow: development OOF)](../figures/readme/fig2_parity.png)

![Linked from Finding 3: retrospective candidate-selection simulation](../figures/readme/fig3_selection_simulation.png)

Box plots of the outer-fold MAE (models vs the floor) are in `02_model_selection.md`.


## Conclusions and limitations

- 6 tasks read on the test set (`hv`, `ys`, `uts_t`, `elong_t`, `ys_ht`, `e_exp`).
- A model more than 2% better than the floor was selected for 6/6 tasks (`hv` Extra Trees (direct, engineered), CV MAE 78.5 HV against 164 for the Mean control, +52.0%, `ys` Extra Trees (direct, grouped), CV MAE 227 MPa against 470 for the Mean control, +51.7%, `uts_t` Extra Trees (direct, grouped), CV MAE 201 MPa against 242 for the Mean control, +16.9%, `elong_t` RF (direct, engineered), CV MAE 16.6 % against 20.3 for the Mean control, +18.3%, `ys_ht` Extra Trees (ratio, grouped), CV MAE 125 MPa against 748 for the Base control, +83.3%, `e_exp` LightGBM untuned (delta, original), CV MAE 29.5 GPa against 40.1 for the Base control, +26.5%). The selected scheme of `e_exp` reached a CV MAE of 29.5 GPa, better than the rule of mixtures (Base control) at 40.1 GPa. The selected scheme of `ys_ht` reached a CV MAE of 125 MPa, better than the Base control that uses the room-temperature value as it is at 748 MPa.
- Effect of the split method (README figure 1): The CV MAE of random KFold (the counterexample) was 0.34–0.96× that of composition-grouped CV (`e_exp` 0.34, `uts_t` 0.75, `ys` 0.76, `elong_t` 0.81, `ys_ht` 0.86, `hv` 0.96). The further below 1, the more an ungrouped split flatters the score; how much depends on the task, and for some it is close to 1. The clearer finding is that alloys from publications the model has not seen are harder to predict: grouping by publication (doi) gives 1.02–1.37× (above 1 for 6/6 tasks); the strict version grouping by composition and publication (comp_key+doi) gives 1.11–1.45× (above 1 for 6/6 tasks). This is an approximation with the final parameters fixed and is not used for selection.
- Beat the baseline (check fixed before testing): 6/6: `hv` Extra Trees (direct, engineered), `ys` Extra Trees (direct, grouped), `uts_t` Extra Trees (direct, grouped), `elong_t` RF (direct, engineered), `ys_ht` Extra Trees (ratio, grouped), `e_exp` LightGBM untuned (delta, original).
- **`uts_t`, `elong_t` and `e_exp` are indicative only:** `uts_t`: a CV gain of +16.9% over the best simple baseline (mean), a test gain of +15.0% over the best simple baseline (mean), CV R² 0.13; `elong_t`: a CV gain of +18.3% over the best simple baseline (mean), CV R² 0.03; `e_exp`: a test gain of +11.5% over the best simple baseline (rule of mixtures), CV R² -0.31.
- Limits: the data are compiled from the literature, with systematic differences between publications and a bias in alloy families (mainly 3d transition-metal and refractory systems). The test set is an internal hold-out from the same data, not prospective validation. Development-side CV scores are not independent test scores.

## Candidate-selection simulation (retrospective)

- Ranking candidates with a surrogate model beats random picking; counted by source publication, its lead over a one-line metallurgical rule is small. Retrospective simulation on cast-alloy hardness: 226 literature compositions, the top 12 as targets, 50 experiments, 30 seeds.
- Targets found on average: always testing the GP's highest prediction 9.37, the highest-Al-first rule 6.40, random selection 2.80.
- By source publication the lead over the Al rule shrinks to 1.0 or less (GP mean 6.13, Al-first rule 5.10, of 8). Judged by the median of the 30 seeds' best values, the Al-first rule reached the second-hardest alloy (1084 HV, a single record) first, by experiment 15 (GP + qLogNEI by experiment 24); the hardest value (1183 HV) was measured by nanoindentation, not Vickers, so it is left out of this comparison.
- qLogNEI's exploration added nothing over the plain ranking (8.43 targets), so this supports a small closed-loop test, not a claim that Bayesian optimization pays off.

## External validation (EV1)

- Archived: EV1 tested the locked `hv` model of spec_version 2.2; it is not run again under the current protocol, because the external values have been seen ([07_external.md](07_external.md), kept as committed; [docs/design_decisions.md](../docs/design_decisions.md#protocol-23)).


## Joint evaluation (descriptive)

- `yield_elongation` (ys & elong_t), 67 development compositions: residual ρ -0.61 [-0.74, -0.39]; both reached the medians 13.1%, product 27.1%, paired 20.0%; rank agreement 0.96.
- `yield_tensile` (ys & uts_t), 68 development compositions: residual ρ 0.72 [0.57, 0.83]; both reached the medians 42.3%, product 33.1%, paired 41.5%; rank agreement 1.00; predicted ys > uts_t in 14 of 220.
- Descriptive only; nothing here selects or changes a model. Details: `reports/08_joint.md`.

_This section: joint run `20261216T063315Z` from evaluate run `20261216T061419Z` (code `f87b529f27f1`), created 2026-12-16T06:33:15+00:00._


## Next steps

- Details of each step: `reports/01_data.md`, `reports/02_model_selection.md`, `reports/03_evaluation.md`, `reports/04_prediction.md`, `reports/05_bo.md`, `reports/06_posthoc.md`, `reports/07_external.md`, `reports/08_joint.md`.
- The display notebooks (`notebooks/`) read the same results and show figures with explanations.

## Identifiers for checking

Each display notebook first checks this table against the files in `runs/` (`task_fingerprint` of `task.json`, `run_id` of `deliverables.json`) and stops on a mismatch.

| task_id | task_fingerprint | run_id | config |
|---|---|---|---|
| `hv` | `304b902cb9bc279556a7580892ae2f147abda932570502cca7e63fa21435f570` | `20261216T061419Z` | `default` |
| `ys` | `1c5ce62f251cf0482e3eeb1a55795c11417a13dc77ddd225575a808d72fc9b51` | `20261216T061419Z` | `default` |
| `uts_t` | `bf5861d0c9c46df34be06270b4515d6ebc37f4884cc65d21060465b1038150bc` | `20261216T061419Z` | `default` |
| `elong_t` | `d5f84c4912ace30260cad16671bfe355531c37d137ea0c756154516eacb84d0f` | `20261216T061419Z` | `default` |
| `ys_ht` | `5c003d20caa48ab2be50a83160f7c18795b86e328ece362604a7433bb53b6662` | `20261216T061419Z` | `default` |
| `e_exp` | `3cabd3ad1d483a63023952c675cd22d889a4cae3267a9c02373a7156a57906a9` | `20261216T061419Z` | `default` |

## Identifiers for checking (BO)

Notebook 05 first checks this table against `run_id` and `task_fingerprint` of `runs/bo/<task_id>/bo.json`.

| task_id | task_fingerprint | run_id (bo) | status |
|---|---|---|---|
| `hv` | `304b902cb9bc279556a7580892ae2f147abda932570502cca7e63fa21435f570` | `20261216T061759Z` | `completed` |

_Data source: Borg, C. K. H. et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data 7, 430 (2020). https://doi.org/10.1038/s41597-020-00768-9 (Apache-2.0)._
