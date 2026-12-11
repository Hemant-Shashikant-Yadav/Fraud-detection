# Router step-size redesign (v4): what changes, and the run to approve

Status: code and paper text prepared; **nothing has been run**. Start the run yourself when you
approve (command at the end).

## 1. The problem (11 December draft)

Before the test, the router picks its price step size γb. The old rule tried each value in
{0.001, 0.003, 0.01, 0.03} on the operating data and kept the one whose intervention rate came
closest to ρ = 3 %. On the operating data all four land between 3.0 % and 3.45 %, so the choice is
decided by noise:

| Run | Old pick | Router vs best hindsight price |
|---|---|---|
| PaySim seeds 42, 4 | 0.001 | +1.1 % to +2.1 % (better) |
| PaySim seeds 1, 2, 3 | 0.03 | −66 % to −77 % (much worse) |
| IEEE-CIS seeds | 0.01 | −0.4 % to +2.5 % |

A large step forces about 3 % interventions in *every* window, so the router cannot spend more of
its budget when fraud bursts. The post-hoc replay confirmed it: with the step fixed at 0.003 the
router beat the hindsight price in 15/15 PaySim and 15/17 IEEE-CIS cases.

## 2. The new rule (from the paper's own Proposition 1)

Proposition 1 bounds the long-run intervention rate after T transactions:
rate ≤ ρ + (η_max − η₁)/(γb·T). The new rule picks the **smallest** step for which this guarantees
at most (1 + ε)ρ over the planned number of transactions T:

    γb = (η_max − η₁) / (ε · ρ · T),   ε = 1 fixed in advance,   kept in [0.001, 0.03]

* η₁ is the warm-start price that meets ρ on the operating scores (unchanged from before).
* T is the planned volume; in our stream protocol, the number of test transactions (a count only,
  no labels or scores).
* No labels, no tuning against results, one constant (ε = 1: "never more than twice the budget
  in the worst case").

Steps it will choose (computed now from pre-test quantities only):

| Run | New γb | Old pick |
|---|---|---|
| PaySim seeds 42, 1, 2, 3, 4 (ρ = 3 %) | 0.0039–0.0040 | 0.001 / 0.03 |
| PaySim ρ = 1 % / 5 % | 0.0093 / 0.0026 | 0.001 / 0.001 |
| IEEE-CIS seeds (ρ = 3 %) | 0.0026 | 0.01 |
| IEEE-CIS ρ = 1 % / 5 % | 0.0072 / 0.0016 | 0.03 / 0.01 |

The choice no longer flips between seeds. Honest caveats:

* The rule was adopted **after** seeing the PaySim failure; the paper says so.
* 0.004 lies between 0.003 (good in the post-hoc replay) and 0.01 (bad), so a good PaySim result is
  likely but not guaranteed. PaySim at ρ = 1 % gets 0.0093, close to the bad 0.01 region; that case
  may come out worse than in the 11 December draft.
* On IEEE-CIS the new step (0.0026) is smaller than the old pick (0.01); in the replay, 0.003 there
  was slightly weaker for the baselines (mean +12.7 % vs +15.7 % against hindsight) and about equal
  for MG-ECFM. The equal-friction results (Table V, Table X) do not use the router and do not change.

## 3. Code changes (uncommitted until you approve)

* `experiments/run_drift_eval.py`: `select_budget_step(..., rule="horizon"|"closest", horizon, epsilon)`;
  the pipeline reads `gamma_budget_rule`, `budget_horizon`, `budget_epsilon` from the config.
* `configs/hyperparams.json`: `gamma_budget_rule = "horizon"`, `budget_horizon = "test"`,
  `budget_epsilon = 1.0`. Setting the rule back to `"closest"` reproduces the 11 December runs.
* `paper/experiments/router_replay.py`: the replay uses the configured rule (horizon = evaluated
  transactions).
* `paper/experiments/runs.py`: run set `PAPER_RUNS=v3` (11 December draft) or `v4` (new runs).
* `paper/experiments/run_router_v4.sh`: the resumable run (below).
* `src/orchestrator/service.py`: bug fix. "What-if" scoring moved the live budget price; it now
  routes with a private copy. This only affected the demo service, not any experiment.
* Tests: 3 new tests for the rule (formula, clipping, the guarantee on a worst-case stream);
  291 tests pass.

## 4. Paper changes

* Method (Section IV-C), Algorithm 1 and Table II describe the new rule (see the preview PDF).
* After the run: router results, budget sweep, router-on-other-detectors, seeds, step-size
  paragraph, abstract, discussion and conclusion are regenerated from the v4 files; every stated
  direction is re-checked by `check_claims()`, and the length goes back to 8 pages (the preview is 9
  because of its notice and longer method text).

## 5. What is re-run, and what is reused

| Re-run (MG-ECFM only, CPU) | Time (laptop) |
|---|---|
| IEEE-CIS MG-ECFM seeds 42, 1–4 + budget sweep 1 %, 5 % | ~10 min |
| PaySim MG-ECFM seed 42 + merge/analysis | ~25 min |
| PaySim MG-ECFM seeds 1–4 | ~1.5 h |
| PaySim budget sweep 1 %, 5 % | ~40 min |
| PaySim ablation | ~45 min |
| All summaries (replay, seeds, reviewer checks, step-size check, …) | ~1 h |
| **Total** | **about 4–5 h** |

Reused unchanged: all baseline runs (PaySim from `v3_full_gpu`, IEEE-CIS from `v2`); the leakage
illustration, latency profile and poisoning test.

## 6. Command (run it yourself when you approve)

```bash
cd "/d/Coding/Project/Fraud detection new" && bash paper/experiments/run_router_v4.sh
```

Output: `reports/paper_runs/v4_router/` (progress in `progress.log`). Re-running the same command
resumes after a crash. Pause Windows Update first.
