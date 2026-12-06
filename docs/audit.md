# Audit log: what was fixed in advance, and what was added after results were seen

The README presents the results in one reading per task. This file keeps the record behind that reading: the check written down before testing, every rule or reporting change added after results had been seen, and the commits that show the order. Numbers are not repeated here; they live in the generated reports ([06_posthoc.md](../reports/06_posthoc.md) for the post-hoc analyses, [05_bo.md](../reports/05_bo.md) for the candidate-selection simulation, [summary.md](../reports/summary.md) for both readings side by side).

## Fixed before testing

- **Protocol:** composition-grouped hold-out (a fifth of the groups), nested composition-grouped CV for selection, the selection rules and the hypothesis library, all in `configs/default.yaml`, `src/mpeaml/` and [design_decisions.md](design_decisions.md) (`spec_version` 2.2).
- **The baseline check:** a model is selected only when its CV MAE is more than 2% below that of the floor control (`modeling.simple_tie_pct`), and the task "beats baseline" when its test MAE is then below the floor's test MAE. The floor is the mean control, or the reference value where the task has one (the rule of mixtures for `e_exp`, the room-temperature value for `ys_ht`).
- **What the check turned out to be:** all six tasks passed it, so it could not tell a strong model from a weak one. For `ys_ht` the reference was the room-temperature value as it is, which any model of the high- to room-temperature ratio beats easily. This is the main lesson of the project: the next protocol version compares against the strongest trivial prediction already during development and sets a minimum effect size.
- **Limit of the evidence:** the public history starts with a staged import on 2026-12-02, after the first results existed, so for the protocol itself the commits do not prove the order. They do for every addition below.

The check stays in [summary.md](../reports/summary.md) and [03_evaluation.md](../reports/03_evaluation.md) ("beats baseline (check fixed before testing)"); the README shows only the Reading.

## Added after results had been seen

Each rule was committed before the run that produced its results; `git merge-base --is-ancestor <rule> <result>` confirms the order for each pair.

| Date | Addition | Results seen before the rule? | Rule commit | Result commit |
|---|---|---|---|---|
| 2026-12-05 | **Reading** of each task (not shown / CV only / indicative / usable) against the strongest control; scaled room-temperature reference for `ys_ht`; Al-first and low-VEC rules in the selection simulation; `hv` test-temperature sensitivity check; split-balance diagnostics | yes, all results of reports 01–05 | `0121b9f` | `4ee5dd0` (code `8a1cde1`) |
| 2026-12-05 | Reporting rule: a domain rule that finds fewer targets than random selection is no real comparison (the low-VEC rule) | yes, including the rule strategies | `1ac85f1` | no new numbers |
| 2026-12-05 | Extra Trees surrogate (`et_mean`) and the count of target publications found, each with its reading rule | yes, including the rule strategies | `97d9c3b` | `f63b637` |
| 2026-12-06 | Listing the strategies that reached more target publications than GP + qLogNEI | yes, including the two checks above | `6462061` | no new numbers |
| 2026-12-06 | Presentation only, see below | yes, all of the above | this round's code commit, named in the header of every report | the following results commit |

Rules and reasons of the first three rows: [design_decisions.md](design_decisions.md#post-hoc-additions-2026-12-05). Settings changes of the simulation are also logged in `bo.change_log` of `configs/default.yaml`, which [05_bo.md](../reports/05_bo.md) lists.

### 2026-12-06: presentation only

No split, fold, selection rule, hyperparameter, check, threshold or hypothesis changed, and no model was retrained; every new number is computed from saved predictions or trajectories.

- **README:** one table with one reading per task (CV MAE, CV R², test MAE, the strongest control and the gain over it); `e_exp` shown as exploratory, from CV only, because one alloy fills 81% of its test set; Finding 3 rewritten to compare the surrogate with the Al-first rule as well as with random selection; the material on process and post-hoc additions moved here and to [design_decisions.md](design_decisions.md).
- **Spearman ρ** between predicted and measured values (test set; per fold of the main CV partition), and the share of the top 10% of the test set by prediction that is also in the top 10% measured: [03_evaluation.md](../reports/03_evaluation.md). Descriptive only.
- **Reach of the hardest compositions** in the candidate-selection simulation: per strategy, the share of seeds whose best found reached the pool maximum and the second-highest value, and the step at which the median best reached them: [05_bo.md](../reports/05_bo.md) Table 2. Descriptive only. The Al-first rule is deterministic after the shared initial design, so its 30 seeds differ only in that design.
- **What the models learned:** the column ranked first by permutation importance is always shown, with its effect, also when its direction does not match the hypothesis library (`d_vec` for `hv`: non-monotonic, highest at intermediate VEC). The SHAP cross-check is a line in [03_evaluation.md](../reports/03_evaluation.md).
- **Figures** renamed in README order (`fig1_split_sensitivity`, `fig2_parity`, `fig3_selection_simulation`); the physics-baseline figure moved to `figures/03_evaluation/`; the parity caption describes the points that stand out, from the recorded values.
- **Committed results** regenerated in the repository's Docker image; the environment is recorded in [reports/environment.json](../reports/environment.json) ([development.md](development.md#environment-of-the-committed-results)).

## Next protocol version (2.3), not applied to these results

Changing the split of `e_exp` now would be choosing a split after seeing its results, so the split stays as drawn. Version 2.3 will:

- turn a hold-out into exploratory CV when the test records outnumber the development records or one composition group holds more than 40% of the test records (`holdout_split` in `src/mpeaml/splits.py`; `group_summary` already computes the share);
- check every task against its strongest trivial prediction during development, with a minimum effect size, instead of the check above.

## Data-quality questions raised by the results

Kept as published, because the test set was fixed before any result was read; they are the first records to check against the sources.

- `hv`: Al1Co1Cr1Ni1 at 1183 HV, a single record labelled as cast, is both the largest test error and the maximum of the selection pool; the processing label is to be checked against the paper.
- `e_exp`: a Ni-rich FCC group recorded below the modulus of every constituent element (likely a tensile-curve slope taken without an extensometer).
- `uts_t`: Al0.3CoCrFeNi in cast, annealed and cold-rolled-and-annealed states that one processing label covers.
- `hv`: 60 records excluded only because their test temperature is blank ([06_posthoc.md](../reports/06_posthoc.md) lists them by publication).
