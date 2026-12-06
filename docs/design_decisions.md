# Design decisions

Each row records a design decision and why it was made. What was fixed before testing and what was added after results had been seen, with the commits that show the order: [audit.md](audit.md).

## Why this much process for about 1,500 records

Small, clustered literature data make it easy to fool yourself; each rule below closes one specific way of doing so.

- **Composition-grouped validation.** One alloy appears in many records (temperature series, repeats across papers), so random folds reward memorizing alloys. Records of one composition never sit on both sides of a split, so the scores estimate accuracy on unseen compositions; Figure 1 of the README shows how much a random split would flatter some tasks.
- **Rules fixed before the test set.** Dozens of model × target × feature-set combinations are compared on a few hundred composition groups, so the best CV score is partly luck. Nested grouped CV picks one configuration, the pass/fail check was written down beforehand, and the test set scores that single choice once.
- **A baseline to beat, with physics inside.** An R² of 0.7 means little until a model beats the mean or a reference value, so every score is shown next to its baseline. Young's modulus is learned as the residual on the rule of mixtures, high-temperature yield strength as the ratio to the room-temperature value.
- **Reasons only where expected in advance.** Importance plots invite after-the-fact stories; a physical reason is offered only when an effect's direction matches what the literature predicts, written down before the results were read.
- **No measured phases as inputs.** The observed FCC/BCC phase is an outcome unknown at design time, so it only describes the data.
- **Traceable outputs.** The README, reports and notebooks are regenerated from saved results and name the run they came from; a step refuses to mix results from different runs or rule versions.

## Validation and selection

| Decision | Why |
|---|---|
| Split by composition groups | The same composition in training and validation inflates the score |
| Use the test set once, at the end | Re-selecting on the test set turns it into a validation set |
| Fit preprocessing and rare-element filtering inside training folds | Keeps validation information out of preprocessing |
| Tune with Optuna inside nested CV | Tuning and scoring on the same folds is optimistic |
| 1-SE rule toward stronger regularization | CV error itself is noisy; the "best" trial may be luck |
| No early stopping | Choosing the number of trees on validation folds leaks |
| Require beating a baseline (the mean, or a physics / room-temperature reference value) | A model that cannot beat a trivial prediction is not useful |
| Physics baselines with residual (`delta`) and ratio (`ratio`) target modes | Combines physical models with data-driven ones and measures the gain |
| Repeated GroupKFold and selection agreement | Checks that conclusions do not hinge on one partition |
| CV stability is descriptive only | Selection criteria are not extended after the fact |
| No measured phases as inputs | Outcomes unknown at design time are not used as causes |
| Input coverage status | Extrapolated predictions are labeled as such |
| Reproducibility checks before saving, on reload and in a separate process | Published models give the same predictions everywhere |

## Reporting and interpretation

| Decision | Why |
|---|---|
| R² is reported (CV: mean ± SD of the per-fold R²; test: one value) but never used for selection | Readers expect R²; selection stays on MAE as fixed before the results |
| The parity figure is drawn from saved predictions only | No model is refitted or reselected to make a figure |
| Permutation importance on the development folds, families first | Correlated columns share importance; family importance is the robust reading |
| Physical reasons only from a hypothesis library written in advance, and only when the effect direction agrees | Prevents inventing a mechanism for whatever ranks high |
| "Indicative only" note below a 20% improvement, without changing the check | The baseline check, fixed before testing, stays as it was; the note only tells readers how far to trust a weak pass |
| Published results shown next to this project's, with each study's split method and this data's recorded split ratios | Readers compare with the literature anyway; showing how much a random split flatters each property here keeps that comparison honest |
| Reports, model cards and notebooks in English; the README in English and Japanese (`README.md`, `README-日本語.md`) | One language for everything a reader opens, plus a Japanese entry page; both READMEs take their numbers from the same generated blocks, so they cannot drift apart |
| `report --update-readme` refuses uncommitted code or an unrecorded commit | Every number in the README can be traced to one committed code state |
| CSV mode is the default; PostgreSQL mode is optional | A db test proves both modes prepare identical files, so the database is a design showcase, not a requirement |
| Database packages are an optional `db` extra, imported only in PostgreSQL mode | Follows from the row above: a reader who only wants to reproduce the results should not need a database driver |
| Python 3.11 or newer; committed results made with 3.14 and exact pins | Ranges keep the code usable on the Python a reader has; CI tests the oldest supported version, while the pins keep the committed numbers reproducible |
| The README shows one Reading per task; the check fixed before testing stays in `reports/summary.md`, `reports/03_evaluation.md` and [audit.md](audit.md) (2026-12-06, after the results) | Two verdicts side by side made the reader reconcile them; the check passed every task, so the Reading is the one that informs, and its post-hoc status is stated under the table |
| Spearman ρ and a top-10% screening share are reported as descriptive numbers, computed from saved predictions (2026-12-06, after the results) | Hardness is meant for ranking candidates, and an error estimate alone does not say whether the ranking holds; nothing is retrained or reselected |
| The README's learned table always shows the column ranked first, also when its direction does not match the hypothesis library (2026-12-06) | Hiding the top column because its effect is non-monotonic (`d_vec` for `hv`) looked like hiding an inconvenient result; the library still decides which reasons are offered |

## Retrospective Bayesian optimization

| Decision | Why |
|---|---|
| Evaluate candidate selection by retrospective simulation against random selection, checked with its analytic expectation; the README calls it a candidate-selection simulation, with GP + qLogNEI (Bayesian optimization) as one of its strategies | Without comparing to the simplest way of choosing, there is no telling whether BO helps |
| Fix the BO settings in the config before seeing results and log every later change | Adjusting settings to the results amounts to tuning on the test set |

## Post-hoc additions (2026-12-05)

Added on 2026-12-05, after the first results, with every committed result already seen. Each rule below was written into the code and this file before its results were produced, and none of them changes the test split, the folds, the selection rules, the hyperparameters, the baseline check or the hypothesis library. The results are shown apart from the original ones, in `reports/06_posthoc.md` and in columns marked "post-hoc".

| Decision | Why |
|---|---|
| The results column "Passes baseline check" is renamed "Beats baseline (check fixed before testing)"; the same rename applies to "usable" in the reports | The check says that a model beats its baseline under rules fixed before testing; "usable" read as a judgement the check never made |
| **Reading (post-hoc)**: a 2026-12-05 report rule added after the results were seen; it does not change the check. In order: (1) the task did not pass the check → "not shown"; (2) the largest composition group of the test set holds more than 40% of the test records → "CV only"; (3) the test MAE improves on the strongest control by less than 20% (`report.reference_only_below_pct`), or the CV R² is below 0.3 → "indicative"; (4) otherwise → "usable". The strongest control is the control with the smallest test MAE among the mean control, the base control (tasks with a reference value) and, for `ys_ht`, the scaled reference below | Passing the check is necessary but says nothing about how far a reader can lean on a model. The rule tells a reader whether the test set can carry a judgement at all and whether the model is far enough ahead of the best trivial prediction |
| **Scaled reference for `ys_ht`**: prediction = room-temperature yield strength × the mean ratio (high-temperature / room-temperature yield strength) of the development records. In CV the ratio comes from the training folds only (the same 5 × 5 composition-grouped folds as selection); for the test set it comes from all development records. It is not a selection candidate and does not replace the base control of the check | The base control (the room-temperature value itself) ignores that strength falls with temperature, so beating it is easy. A one-number scaling is the fairest trivial competitor for a model that learns the ratio |
| **Domain-rule strategies in the BO simulation**: `rule_al` picks the remaining candidate with the highest Al atomic fraction (Kao et al. 2009), `rule_low_vec` the one with the lowest VEC (Guo et al. 2011: low VEC favours BCC). Both share the 10 random initial designs of each seed with the other strategies, then pick one candidate at a time by the rule; ties go to the smaller `candidate_id`. Logged in `bo.change_log` | Beating random selection is a low bar; a metallurgist would pick by a rule of thumb. The two rules are the ones the hypothesis library already cites for hardness |
| The BO tables report "seeds whose initial design already contains a target (k / n_seeds)" instead of `first_hit`, and add the paired d against `gp_qlognei` | Every strategy shares the initial design of a seed, so `first_hit` is the same for all of them whenever the start already holds a target and cannot separate the strategies |
| **`hv` test-temperature sensitivity**: the `hv` records excluded only because their test temperature is blank are listed by publication for checking against the sources. As a sensitivity check they are added as room temperature, after removing those whose composition belongs to an `hv` test group, and the locked scheme (model, target mode, feature version, columns and parameters unchanged) is scored by composition-grouped CV with folds drawn by the rule of `prepare` (`split.cv_repeats` partitions, seed `split.random_state` + r, K = min(`split.max_folds`, groups)). No reselection, no test set; `missing_temperature_as_rt` stays `{}` and the main result is unchanged | Shows how much the main CV estimate depends on that exclusion without deciding it before the sources are read |
| Split balance diagnostics: the test share of the records and the largest composition group's share of the test records, per task | The hold-out takes a fifth of the groups, not of the records; with uneven group sizes one group can dominate a small test set. A later protocol version will draw the hold-out stratified by group size; this one keeps the split as drawn |

**Added later the same day, after the results of the rule strategies had been seen** (a reporting rule only; no strategy, setting or number changes): in the README summary (Finding 3), a domain rule that found fewer targets than random selection is called no real comparison and is not counted as a baseline the GP beat. The low-VEC rule is such a case. The VEC–phase relation of Guo et al. holds within the 3d transition-metal alloys, but the lowest-VEC candidates of the pool are soft alloys built mainly from Ti, Zr, Hf, Nb, Ta, Sc and Y, while the targets sit at intermediate VEC. The rule is kept as it was fixed, not replaced by a better one after the results.

### Second round (2026-12-05): two checks of the BO result

Written into the code and this file before either was run, with every result above already seen, the domain-rule strategies included. Logged in `bo.change_log`; nothing else in the BO settings changes.

| Decision | Why |
|---|---|
| **Extra Trees surrogate (`et_mean`)**: at each step, refits the untuned Extra Trees of `modeling.et_params` (500 trees, scikit-learn defaults, one thread; `random_state` = the GP fit seed of that step) on the revealed candidates and picks the highest prediction. Same features and initial designs as the GP strategies. Compared with `gp_mean`, the same greedy pick with the GP, paired by seed. **Reading**: the gain is called specific to the GP only if `gp_mean` found more targets than `et_mean` for more than half of the seeds; otherwise the README says the gain is shown for a surrogate model, not for the GP in particular, and the headline of Finding 3 says "a surrogate model" instead of "a GP surrogate" | Finding 3 credits a GP surrogate, but no other surrogate had been simulated. Extra Trees is the model of the hardness task, and these settings were fixed before any result was read |
| **Target publications found**: the target publications are the DOIs of the target candidates. Per strategy and seed, at the budget: the number of target publications with at least one target found (initial design included), and the follow-ups, targets found in the search phase that share a publication with a target found earlier in the same campaign. Paired by seed: publications found by GP + qLogNEI minus those found by random selection. **Reading**: the GP's advantage is said to reach beyond same-publication neighbours only if GP + qLogNEI found targets in more publications than random selection for more than half of the seeds; otherwise the README says it is not shown beyond them | The targets cluster in a few publications, so a surrogate that has found one target finds its neighbours from the same paper easily. Counting publications instead of targets removes that shortcut |

**Added after the results of the two checks had been seen** (a reporting addition only; no rule, threshold or number changes): in Finding 3, after the publication verdict, the README lists with their means the strategies other than random selection that reached more target publications than GP + qLogNEI, and says that the verdict compares GP + qLogNEI with random selection only. In this run the GP mean, the Extra Trees surrogate and the Al-first rule all reached more publications than GP + qLogNEI; the verdict itself is unchanged.
