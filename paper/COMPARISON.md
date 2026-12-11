# Improvement rounds: what changed in the evidence

## Round 1 (2026-12-07): items 1, 2, 5

Sources: `reports/paper_runs/v2/router_replay.json` (+ `.log`), `reports/paper_runs/v2/budget_sweep/`,
`paper/experiments/latency_profile_v2.json`. Scripts: `paper/experiments/router_replay.py`,
`experiments/run_drift_eval.py --intervention-budget`, `paper/experiments/latency_profile.py --out`.

**Checks.** (a) The replay reproduces MG-ECFM's logged decisions exactly (28,259 / 28,259 PaySim,
206,705 / 206,705 IEEE-CIS). (b) Re-running PaySim MG-ECFM gives bit-identical scores and actions.

### Item 1: the router on every detector's scores (budget 3 %, windows 2–50)

Same protocol for all five: window 1 is a label-free burn-in (step size and price chosen on its
scores), then decision-time price updates, labels one window late. "Hindsight" = best fixed price
chosen on the test rows themselves, at the router's own intervention rate.

**IEEE-CIS** (loss in $)

| Detector | Router rate | Router loss | Hindsight fixed price | Router vs hindsight | Detector's own threshold policy |
|---|---|---|---|---|---|
| MG-ECFM | 3.01 % | 652,774 | 668,589 | **+2.4 %** | 651,883 at 3.0 % (pipeline router) |
| BP1 | 2.96 % | 673,351 | 892,933 | **+24.6 %** | 1,350,262 at 2.8 % |
| BP2 | 2.97 % | 694,370 | 814,150 | **+14.7 %** | 1,287,682 at 2.6 % |
| BP3 | 2.97 % | 664,892 | 779,114 | **+14.7 %** | 1,336,550 at 2.8 % |
| BP4 | 2.99 % | 759,041 | 1,113,031 | **+31.8 %** | 1,852,323 at 4.7 % |

Over all budgets (1/3/5 %): router beats hindsight in 14 of 15 cases (MG-ECFM at 5 %: −0.5 %).

**PaySim** (loss in $M; the test stream is only 28,259 rows, so window 1 is ~565 rows)

| Detector | Router rate | Router loss | Hindsight | Router vs hindsight |
|---|---|---|---|---|
| MG-ECFM | 4.10 % | 13.81 | 14.19 | +2.6 % |
| BP1 | 2.88 % | 32.91 | 30.06 | −9.5 % |
| BP2 | 0.86 % | 57.05 | 78.82 | +27.6 % (but under-spends the budget) |
| BP3 | 1.09 % | 50.49 | 67.06 | +24.7 % (but under-spends the budget) |
| BP4 | 2.85 % | 22.02 | 23.97 | +8.2 % |

Over all budgets: router beats hindsight in 11 of 15 cases; budget tracking is loose (0.86–4.10 % at 3 %).

### Item 2: budget sweep, full MG-ECFM pipeline (price set on the operating split)

| Dataset | Budget | Router rate | Router loss | Hindsight at same rate | Router vs hindsight | Selected step |
|---|---|---|---|---|---|---|
| IEEE-CIS | 1 % | 1.00 % | 859,259 | 862,718 | +0.4 % | 0.03 |
| IEEE-CIS | 3 % | 3.02 % | 667,242 | 684,307 | +2.5 % | 0.01 |
| IEEE-CIS | 5 % | 5.01 % | 578,699 | 575,395 | −0.6 % | 0.01 |
| PaySim | 1 % | 1.42 % | 42.10 M | 41.57 M | −1.3 % | 0.001 |
| PaySim | 3 % | 3.41 % | 19.10 M | 21.65 M | +11.8 % | 0.001 |
| PaySim | 5 % | 5.21 % | 15.01 M | 11.88 M | −26.3 % | 0.03 |

### Item 5: latency with the v2 router (PaySim service, 2,000 single transactions, same CPU)

| | v1 | v2 |
|---|---|---|
| End-to-end median / p95 / p99 (ms) | 7.73 / 12.21 / 14.44 | 7.84 / 11.89 / 14.92 |
| Router + scoring median (ms) | 2.58 | 2.65 |

### What this means for the paper

* **Stronger:** on real data (IEEE-CIS) the router is detector-agnostic: it holds 1/3/5 % budgets to
  within 0.04 points for every detector at 3 % and 5 %, beats the hindsight fixed price on all four
  baselines at every budget (by 3.7–37.8 %), and halves each baseline's loss relative to its own
  threshold policy at a similar intervention rate.
* **Must be reworded:** the PaySim "+11.8 % vs hindsight" holds at 3 % only (−1.3 % at 1 %,
  −26.3 % at 5 %), and PaySim overshoots at every budget (+0.2 to +0.4 points).
* **Honest consequence:** with the router, BP3 (664,892) and BP1 (673,351) come within 1.9 % and 3.2 % of
  MG-ECFM (652,774) on IEEE-CIS. Most of the loss reduction comes from the decision layer, not the
  detector; this supports the paper's framing but weakens any claim that MG-ECFM's detector drives it.
* **Latency:** unchanged (7.8 ms median), so the v1 figure can be replaced by the v2 measurement.

## Round 2 (2026-12-07): item 3, five model seeds for MG-ECFM

Source: `reports/paper_runs/v2/seed_summary.json` (script `paper/experiments/seed_summary.py`), runs in
`reports/paper_runs/v2/seeds/`. Seeds 42 (the paper's run), 1, 2, 3, 4. Only the model seed changes:
PaySim keeps the same 2,000,000-row sample (`--sample-seed 42`), so every seed is scored on the same
test transactions as the baselines (checked: identical transaction ids). Baselines: seed 42 only.

| Measure | PaySim, mean ± sd [min, max] | IEEE-CIS, mean ± sd [min, max] |
|---|---|---|
| PR-AUC | 0.586 ± 0.007 [0.573, 0.591] | 0.358 ± 0.008 [0.348, 0.369] |
| PR-AUC rank of 5 | 1st in 5 of 5 seeds | 4th in 5 of 5 seeds |
| ROC-AUC | 0.961 ± 0.001 | 0.841 ± 0.001 |
| Brier | 0.0091 ± 0.0000 | 0.0282 ± 0.0002 |
| Router intervention rate (budget 3 %) | 3.39 ± 0.16 % [3.14, 3.54] | 3.015 ± 0.003 % [3.010, 3.019] |
| Router loss | 19.27 ± 2.09 M [16.70, 22.54] | 663,770 ± 2,808 [660,125, 667,242] |
| Router vs best fixed price in hindsight | +4.5 ± 4.6 % [+0.4, +11.8] | +0.7 ± 1.1 % [−0.4, +2.5] |
| Lowest loss of the 5 models at the 1 / 2 / 3 / 5 % cap | 5 / 5 / 4 / 2 of 5 seeds | 5 / 5 / 5 / 5 of 5 seeds |

### What this means for the paper

* **Robust:** detection results are stable (PR-AUC sd < 0.01; the ranks never change). On IEEE-CIS the
  router holds the budget to within 0.02 points in every seed, and MG-ECFM has the lowest loss at
  every cap in every seed.
* **Seed 42 was the luckiest seed for the router.** Its +11.8 % (PaySim) and +2.5 % (IEEE-CIS) gains over
  the hindsight fixed price are the best of five; the means are +4.5 % and +0.7 %. The honest claim is
  that the router *matches* the best fixed price chosen with hindsight (IEEE-CIS: within ±2.5 %) without
  seeing any label first, and is ahead of it on PaySim in all five seeds.
* **PaySim "lowest loss at every cap" holds at 1 % and 2 % only.** At 3 % and 5 % BP4 wins in 1 and 3 of
  the 5 seeds (BP4: 24.34 M and 12.78 M); this matches the paper's statement that the saving over BP4 is
  not significant.
* PaySim still overshoots the 3 % budget in every seed (3.14–3.54 %).

## Round 3 — IEEE-CIS baselines over seeds (item 4)

Source: `reports/paper_runs/v2/baseline_seed_summary.json` (script
`paper/experiments/baseline_seed_summary.py`). MG-ECFM: seeds 42, 1–4. BP1–BP4: seeds 42, 1, 2. Every run
uses all IEEE-CIS rows; the test stream is identical for every model and seed (checked on `tx_id`).
Router = replay of the v2 router on each run's saved scores at ρ = 3 %, windows 2–50 (round-1 protocol,
the same for every detector).

| Model (seeds) | PR-AUC | Loss at 1 % cap | 2 % cap | 3 % cap | 5 % cap | Router loss (3 %) | Router vs hindsight |
|---|---|---|---|---|---|---|---|
| MG-ECFM (5) | 0.357 ± 0.008 | 859,111 ± 5,971 | 733,364 ± 5,893 | 665,147 ± 7,047 | 577,089 ± 3,973 | 649,453 ± 4,160 | +0.7 ± 1.1 % |
| BP1 (3) | 0.385 ± 0.024 | 972,893 ± 11,921 | 919,656 ± 9,177 | 896,297 ± 11,316 | 890,125 ± 21,558 | 681,039 ± 7,478 | +22.8 ± 1.8 % |
| BP2 (3) | 0.398 ± 0.006 | 983,189 ± 26,319 | 867,458 ± 9,773 | 835,060 ± 14,036 | 829,436 ± 19,839 | 695,712 ± 17,259 | +14.9 ± 0.8 % |
| BP3 (3) | 0.403 ± 0.010 | 944,891 ± 34,327 | 855,577 ± 55,800 | 831,905 ± 57,892 | 820,979 ± 69,006 | 663,503 ± 8,570 | +18.2 ± 4.8 % |
| BP4 (3) | 0.299 ± 0.016 | 1,186,160 ± 584 | 1,151,884 ± 18,595 | 1,151,884 ± 18,595 | 1,151,884 ± 18,595 | 769,515 ± 20,101 | +32.1 ± 2.3 % |

Robustness of "MG-ECFM has the lowest loss":

* **Every cap, every seed pair.** At 1, 2, 3 and 5 % MG-ECFM is lower in 60 of 60 (MG-ECFM seed,
  baseline seed) pairs, and MG-ECFM's *worst* seed is below every baseline's *best* seed. The closest
  baseline is BP3 at every cap; by mean, MG-ECFM is lower by 9.1 % (1 %), 14.3 % (2 %), 20.0 % (3 %)
  and 29.7 % (5 %).
* **With the router on every detector**, MG-ECFM is still lowest in all 15 seed pairs against each baseline,
  but the margin shrinks to 2.1 % over BP3 by mean (649,453 vs 663,503), and MG-ECFM's worst seed
  (653,519) is only 0.1 % below BP3's best (654,324).
* **PR-AUC:** MG-ECFM is 4th of 5 against the baseline means in every seed. BP1 varies most
  (0.357–0.402), so its seed-42 value was at the high end.

### What this means for the paper

* The IEEE-CIS cost result is now the strongest claim: it holds when *both* MG-ECFM and the baselines
  are re-trained with new seeds, at every cap, with no overlap between seed ranges.
* Most of that gap comes from the decision layer: once the same router is given to the baselines the
  gap falls from 9–30 % to about 2 %. The paper should say this plainly — the router is the main
  contribution, and it transfers to other detectors (hindsight gain +15 % to +32 % for BP1–BP4).
* Detection (PR-AUC) on IEEE-CIS remains behind three baselines; this is unchanged and already stated.

## Round 4 — reviewer checks and leakage illustration (2026-12-07)

Sources: `reports/paper_runs/v2/reviewer_checks.json` (`paper/experiments/reviewer_checks.py`) and
`reports/paper_runs/v2/leakage_demo.json` (`paper/experiments/leakage_demo.py`). Seed-42 scores, no retraining.

**IEEE-CIS, ρ = 3 %: how much less the router lost than each comparator (%, † = 95 % CI includes 0)**

| Detector | No shift (θ = 0) | Rolling price | Top-score (Hold) | Hindsight price |
|---|---|---|---|---|
| MG-ECFM | −0.4† | −1.5† | +13.6 | +2.4 |
| BP1 | +24.9 | +26.0 | +37.2 | +24.6 |
| BP2 | +14.2 | +14.3 | +33.0 | +14.7 |
| BP3 | +14.3 | +14.7 | +35.5 | +14.7 |
| BP4 | +43.4 | +45.0 | +31.3 | +31.8 |

* Weighing the amount matters: the router beats the amount-blind top-score rule for every detector.
* For MG-ECFM (already calibrated) the router is **no better than a simple rolling price**, and the drift shift
  contributes nothing. For the baselines the shift is what helps: it re-calibrates their scores from labels.
* At ρ = 1 % the router under-spends badly for BP1 and BP3 (0.09 %, 0.18 %) and loses ~17 % vs the rolling price.
* PaySim: controllers end at different intervention rates and CIs are wide; no conclusion drawn.
* MG-ECFM + router vs BP + router (ρ = 3 %): IEEE-CIS significant vs BP2, BP4; **not** vs BP1, BP3.
  PaySim significant vs all four.

**Calibration fairness** (isotonic on windows 1–5, equal-friction loss on windows 7–50; MG-ECFM as is):

* IEEE-CIS: baselines' Brier 0.12–0.60 → 0.026–0.029 (MG-ECFM 0.027). Best re-calibrated baseline within 2 % of
  MG-ECFM at every cap; MG-ECFM lower at 1 % and 2 %, **higher at 3 % and 5 %**.
* PaySim: MG-ECFM lower at 2/3/5 %, not at 1 %.
* The IEEE-CIS money advantage is calibration plus amount-aware routing, which baselines also gain once
  re-calibrated. The paper now says so in the abstract, results, discussion and conclusion.

**Leakage illustration** (full PaySim, same XGBoost settings, inputs amount/type/hour):

| Split | without balance columns | with balance columns |
|---|---|---|
| By time (paper's test period) | PR-AUC 0.48, ROC-AUC 0.944 | PR-AUC 0.98, ROC-AUC 0.9996 |
| Random 80/20 | PR-AUC 0.31, ROC-AUC 0.940 | PR-AUC 0.89, ROC-AUC 0.999 |

The balance columns, not the random split, make PaySim look easy (the random split's test fraud rate is
0.13 % vs 1.40 %, so PR-AUC is not comparable across splits).

**Tuning parity:** no model (ours included) gets a hyperparameter search; all use fixed reduced settings and
pick τ on the operating split; only MG-ECFM calibrates. Stated in Limitations.

## Round 5 — PaySim on the full log (2026-12-11)

| PaySim, seed 42 | 2M sample (v2) | Full log (v3) |
|---|---|---|
| Test transactions / frauds | 28,259 / 404 | 89,466 / 1,252 |
| PR-AUC MG-ECFM / BP4 / best of BP1–3 | 0.589 / 0.572 / 0.548 | 0.669 / 0.665 / 0.614 |
| ΔPR-AUC vs BP4, 95 % CI | includes 0 | +0.004 [−0.033, +0.032] |
| Loss at 3 % cap, % of approve-all (MG / BP4) | 3.55 / 3.73 | 2.09 / 2.13 |
| Savings vs BP1–3 significant at | 1 % and 5 % | every cap |
| Savings vs BP4 significant at | no cap | 1 % only (BP4 lower at 2 % and 5 %) |
| Router rate / gain vs hindsight | 3.41 % / +11.8 % | 3.08 % / +2.1 % |
| Router over 5 MG seeds | gain > 0 in all | > 0 in 2 seeds (γb 0.001), −66 to −77 % in 3 (γb 0.03) |
| Budget sweep ρ = 5 % | −26.3 % vs hindsight | +6.5 % |
| Recovery as run | 0 | 0 (254 of 325 approved frauds are cash-outs) |

Every model improves with 3× more test data and the full account histories; MG-ECFM's lead over BP1–BP3
becomes clearer, BP4 becomes its equal, and the step-size rule of the router is exposed as the weak point.

## Round 6 — router step size from Proposition 1 (v4, 2026-12-11)

| PaySim (full log) | v3 old rule | v4 new rule |
|---|---|---|
| Step size over 5 seeds | 0.001 or 0.03 | 0.0039–0.0040 |
| Router vs hindsight price, mean (range) | −41.9 % (−76.7 to +2.1) | −0.4 % (−4.8 to +3.2) |
| Router loss per seed (million) | 42.7–75.9 | 43.2–46.9 |
| Budget sweep ρ = 1 % / 5 % | +0.4 % / +6.5 % | +0.7 % / −5.5 % |
| Replay: router beats hindsight | 1 of 15 | 12 of 15 |
| IEEE-CIS router vs hindsight, mean | +0.7 % | +0.9 % |

Detection and equal-friction losses are unchanged (they do not use the router).
