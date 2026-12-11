# Changes from the first draft to the submission version

Target: IEEE DICON 2027 (backup: Springer CSOC 2027). Output: `paper/MG_ECFM_DICON2027_Final.docx` and `.pdf`, built with `python paper/build/build_paper.py` inside the official IEEE A4 conference template (`paper/IEEE-conference-template-a4.docx`, downloaded from ieee.org).

## 1. Status of the data in this version

All results now come from the **re-run of 2026-12-06/07 in `reports/paper_runs/`**, made with the current code (budgeted router and isotonic tie-break), together with the follow-up experiments in `paper/experiments/` from the same code state:

- PaySim drift evaluation, all five models: `reports/paper_runs/paysim_fast/` (analysed by `paper/experiments/analyze_run.py` → `paper_analysis.json`)
- IEEE-CIS drift evaluation: `reports/paper_runs/ieee_cis_fast/`
- PaySim ablation: `reports/paper_runs/paysim_fast_ablation/`
- Recovery diagnosis: `reports/paper_runs/paysim_fast/recovery_diagnosis.json`
- Router step-size sensitivity: `paper/experiments/router_sensitivity.json`
- Single-transaction latency (AMD Ryzen 5 5600H): `paper/experiments/latency_profile.json`

The poisoning stress test of the gate does not depend on the detector and still comes from `reports/adversarial_robustness_results.csv`.

**What the re-run changed compared with the earlier version of the paper (old run of 2026-11-21):**

| Claim | Earlier version | Now |
|:---|:---|:---|
| Pooled PR-AUC | 0.593, CI above 0 vs all four baselines | 0.589; CI above 0 vs BP1–BP3, **includes 0 vs BP4** |
| Brier | MG-ECFM lowest | **BP4 lowest** (0.0086 vs 0.0091) |
| Recall, R@1 % | MG-ECFM highest | BP2 highest recall; BP1 marginally higher R@1 %; F1 tied with BP1 |
| Per-window Wilcoxon (Holm) | PR-AUC sig. only vs BP4; F1 vs BP1, BP3, BP4 | PR-AUC and F1 sig. only vs BP4 |
| McNemar (Holm) | sig. vs BP1–BP3, not BP4 | sig. vs BP2, BP3; **not BP1, not BP4** |
| Equal-friction savings | sig. vs all at 1 % and 2 % | sig. vs BP1–BP3 at 1 % and 5 %; **none at 2 %/3 %; never vs BP4** |
| Own router | 13.94M at 4.6 % | 12.91M at 4.7 % |

The abstract, results, discussion and conclusion were rewritten to match; `paper_numbers.check_claims()` asserts every direction stated in the text.

## 2. What changed

| Area | First draft | This version |
|:---|:---|:---|
| Template | IEEE ProComm 2024 template; guidance text and red notes left in | Official IEEE A4 conference template; all guidance text, sub-title note, red notes and sample figures removed |
| Title | — | 14 words, keeps "martingale" and "conformal", names the application |
| Abstract | Citations/claims not traced | 229 words incl. label, no citations or symbols, reports where the method does not win |
| Contributions | Unnumbered | 4 numbered contributions with section/table pointers |
| Fig. 1 | Stale (AP 0.571 vs 0.593 in text) | Replaced by a single-column architecture figure (300 dpi PNG + PDF), `paper/figures/make_architecture.py` |
| Result figures | Screenshots from the deck | Regenerated with matplotlib from the result files: per-window PR-AUC, cost at equal friction, router budget trajectory; same colour, line style and marker per model (readable in B/W) |
| Brier | Window mean (0.212 for MG-ECFM) | Pooled per transaction (0.0091); the text explains why the window mean is misleading (13 windows hold ≤ 4 transactions) |
| Statistics | Two-sided Wilcoxon only | Window-block bootstrap CI for ΔPR-AUC, one-sided Wilcoxon (W/L as effect size), exact McNemar; all Holm-adjusted over the four baselines; non-significant results reported (Table IV, Discussion) |
| Money | Own-policy losses compared at different friction | Equal-friction comparison at 1/2/3/5 % caps with bootstrap savings (Table V, Fig. 3); own-policy losses reported but explicitly not used to rank |
| Router | Draft eq. (2) did not match the code | Equations (2)–(5) match `src/conformal/budgeted_crc.py` (log-price η, clipped updates, label-time updates); Algorithm 1 |
| Budget overshoot | Not discussed | Reported (4.7 % vs 3 %), explained with the price trajectory (Fig. 4) and the slack of Proposition 1 (≈ 0.40 on this stream) |
| Gate | Described as active | Presented as a safety layer tested on simulated feeds; the text states that it admitted 0 rules on PaySim and why (candidate precision 0.14 ≪ p0 = 0.5) |
| Formal results | Informal claim of a "guarantee" | Proposition 1 (budget bound, deterministic) and Proposition 2 (Ville bound for admission/rollback) with stated assumptions and proof sketches |
| Ablation | Recovery row identical to the no-recovery row; 65.39M (gate off) compared with 13.94M as if equal friction | Duplicate row removed and explained; gate-off row shown with its 99.97 % intervention rate; static router reported (lower loss at higher friction) |
| Recovery | Implied benefit | Stated as zero: 79 of 118 cases are first-hop cash-outs, the other 39 are confirmed after the 24 h window (median 90 h); a 1 h counterfactual would recover all 39 |
| Threat model | Missing | Section III |
| Related work | Four references | 18 verified references incl. 2024–2026 work (PMP, ARGUS, Menezes & Filho, Alarfaj & Shahzadi, CRC, Waudby-Smith & Ramdas); ✓/✗ table checked against each paper's abstract |
| References | Two wrong titles ([3], [5]), one missing title ([6]); Ville 1939 and Vovk 2005 unverified | Corrected; unverified ones dropped (see `REFERENCES_VERIFIED.md`) |
| India statistic | None | RBI Trend & Progress 2024–25, App. Table IV.7: 29,080 of 36,052 bank-fraud cases (≥ ₹1 lakh) in 2023–24 were card/internet frauds |
| BP4 description | "SSM" variant implied as the original | Described as our re-implementation; no claim about the original's internals |
| Reproducibility | — | Settings table (Table II), seed, CPU-only, code-availability sentence ("released on acceptance") |
| Prior (rejected) work | Comparison section | Removed; no mention of earlier submissions or rejections |

## 3. Reviewer objections (strict review) and how they are handled

1. **"The graph, rule base and recovery components contribute nothing measurable, so the title over-sells the method."**
   *Handled in the text, not fixable with the current data.* The ablation (Table VI) and the Discussion say plainly that XGBoost alone ranks as well as the full detector (0.589 vs 0.589), the gate admitted no rule on PaySim and recovery was zero. The claims rest on the calibrated detector plus the budgeted router (equal-friction savings, Table V) and on the gate's guarantee plus the simulated poisoning test. *Remaining risk:* a reviewer may still ask for a dataset where the graph and the rule base matter. IEEE-CIS (no destination account) does not answer this either: the graph branch did not help there.

2. **"Only one simulated dataset, a reduced model profile, and re-implemented baselines."**
   *Partly handled.* IEEE-CIS (first 250,000 transactions) is now Section VI-F / Table VIII. It is reported honestly: MG-ECFM has the *lowest* PR-AUC there but the lowest loss at every cap (significant vs all four). AMLSim is not available beyond a 45-row toy file; the full profile did not fit the compute (BP3 alone took about 10 h in the fast profile). Limitations states all of this.

3. **"The router breaks its own budget, and the 'guarantee' is vacuous at this stream length."**
   *Handled.* The paper does not call the budget a guarantee; Proposition 1 is stated with its slack, which is computed for this stream (≈ 0.40), and Fig. 4 shows the overshoot and the slow price update. The equal-friction comparison (Table V) does not depend on the router meeting its budget. The step-size study has now run (Section VI-C): larger γ_b tracks the budget (4.7 % → 2.4 %) but the loss rises (12.91M → 78.73M); the selection rule fixed in advance on the operating split picks γ_b = 0.03, which meets the budget and loses the most. Reported as is.

## 4. Requested items not done (and why)

| Item | Status | Reason / next step |
|:---|:---|:---|
| AMLSim | Not possible | Only a 45-row toy file is available in `data/`. |
| `--profile full` | Not possible | Fast-profile BP3 alone took about 10 h on this laptop. Stated in Limitations. |
| IEEE-CIS on all 590k rows | Not run | The configured subset is the first 250,000 rows; stated in Setup and Limitations. |
| Author e-mails | Placeholders "[email address]" | Edit `AUTHORS` in `paper/build/content_method.py`, rebuild. |
| Similarity check (iThenticate) | Not run | No access from here; all prose is newly written. Run the conference's check before submission. |
| Copyright line in the first-page footer | Template placeholder kept | Replace at camera-ready. |

**Fixes made to the experiment scripts in this round:** `router_sensitivity.py` ran out of memory deep-copying the fitted pipeline; it now refits each variant with the same seed, one at a time (the default variant reproduces the main run's loss exactly, which the build asserts). `recovery_diagnosis.py` called a property as a method; fixed.

## 5. Code–paper consistency notes

- The router equations, the clipping, label-time updates and the warm start were checked against `src/conformal/budgeted_crc.py` and `experiments/compare_with_prior_work.py`.
- The gate admission e-process is the fixed-alternative likelihood ratio in `src/epistemic_gate/martingale_eprocess.py` (p0 = 0.5, p1 = 0.8); the paper describes exactly that, not an adaptive betting strategy.
- BP4 in the code uses a diagonal state-space convolution for its token mixing; the published ARGUS describes gated depthwise-convolutional token mixing. The paper only says "our re-implementation".
- The cost-curve sweep is over the log-price η (400 evenly spaced values in [0, η_max]); the paper says so.

## 5. Version 2 (2026-12-07): router fix, full IEEE-CIS, reframing

**Code (pushed to GitHub branch `paper-v2-runs`; paper files stay local).**
- Router: the intervention price is updated at decision time (the interruption is known at once);
  the drift shift still waits for released labels. Step size and starting price are chosen without
  labels on the operating split (grid 0.001, 0.003, 0.01, 0.03). `src/conformal/budgeted_crc.py`,
  `src/conformal/router.py`, `experiments/run_drift_eval.py::select_budget_step`, new unit test.
- IEEE-CIS: all 590,540 rows; the configured raw columns were loaded but never used as features
  before (the paper said "20 causal features", which was correct). Now card/address/distance/
  e-mail, C1–C14, D1–D15, M1–M9 and identity fields are encoded row-wise: 107 features.
  V1–V339 left out (memory).
- Analysis: router compared with the best fixed price chosen with hindsight (`router_hindsight`).

**Runs.** `reports/paper_runs/v2/`. PaySim baselines were not re-run (unchanged code and data);
their v1 predictions are merged with the new MG-ECFM run (`merge_runs.py` checks identical splits).

| Claim | v1 | v2 |
|---|---|---|
| PaySim router interventions / loss | 4.7 % / 12.91 M | 3.41 % / 19.10 M |
| Router vs best fixed price in hindsight (same rate) | +0.5 % | −11.8 % (PaySim), −2.5 % (IEEE-CIS) |
| IEEE-CIS router interventions | — | 3.02 % (budget 3 %) |
| IEEE-CIS ROC-AUC (all models) | < 0.70 | 0.84–0.85 |
| IEEE-CIS MG-ECFM PR-AUC rank | last | 4th of 5 (below BP1–BP3, above BP4) |
| IEEE-CIS lowest loss at every cap, significant vs all | yes | yes (savings 6–49 %) |
| Recovery: eligible / cash-out / transfer; 1 h counterfactual | 118 / 79 / 39; 2.61 M | 149 / 87 / 62; 6.85 M |
| PaySim detection, cost curve, McNemar, Wilcoxon | unchanged (same scores) | unchanged |

**Latency re-measured in section 6.** The v1 profile (7.7 ms median) was from the v1 saved service; the router
change adds one scalar update per decision (routing alone is about 3 µs in the unit test).
The old router-sensitivity study (`router_sensitivity.json`) refers to the v1 router and is no
longer cited.

## 6. Robustness additions (2026-12-07): seeds, router on every detector, budget sweep, latency

New experiments (full comparison in `paper/COMPARISON.md`), each with a script and a result file:

| Experiment | Script | Result file |
|:---|:---|:---|
| Router replayed on every detector's saved scores, ρ = 1/3/5 % | `paper/experiments/router_replay.py` | `reports/paper_runs/v2/router_replay.json` |
| Full pipeline at ρ = 1 % and 5 % | `experiments/run_drift_eval.py --intervention-budget`; `paper/experiments/budget_sweep_summary.py` | `reports/paper_runs/v2/budget_sweep/summary.json` |
| MG-ECFM seeds 1–4 (PaySim sample fixed with `--sample-seed 42`) | `paper/experiments/seed_summary.py` | `reports/paper_runs/v2/seed_summary.json` |
| IEEE-CIS baselines seeds 1–2 | `paper/experiments/baseline_seed_summary.py` | `reports/paper_runs/v2/baseline_seed_summary.json` |
| Latency of the v2 saved service | `paper/experiments/latency_profile.py --out` | `paper/experiments/latency_profile_v2.json` |

What changed in the paper:

| Claim | Before | Now |
|:---|:---|:---|
| Router vs best fixed price in hindsight | "lost 11.8 % (PaySim) and 2.5 % (IEEE-CIS) less" | Seed 42 kept, labelled as the most favourable of five seeds; mean +4.5 % (PaySim, positive in all seeds) and +0.7 % (IEEE-CIS, −0.4 to +2.5 %): "matches" on IEEE-CIS |
| Lowest loss at every cap | Both datasets, every cap | IEEE-CIS: every cap, all 60 seed pairs, worst MG-ECFM seed below every baseline's best. PaySim: 1 % and 2 % in all seeds, 3 % and 5 % in 4 and 2 of 5 (BP4 lower otherwise) |
| Router generality | Not tested | New subsection VI-D and Table VI: the router lowers every baseline's loss (15–32 % vs hindsight on IEEE-CIS); the gap to BP3 falls from 20 % to 2.1 %, so much of the saving is the decision layer |
| Budget control | ρ = 3 % only | ρ = 1/5 %: IEEE-CIS met (1.00 %, 5.01 %); PaySim overshoots (1.42 %, 5.21 %) and loses 26.3 % more than hindsight at 5 % — stated as the router's weakest part |
| Latency | v1 service (7.7 ms median) | v2 service: 7.8 / 11.9 / 14.9 ms (median / p95 / p99) |
| Limitations | "one seeded run" | Five MG-ECFM seeds, three IEEE-CIS baseline seeds; PaySim baselines, ablation and budget sweep single runs |
| Abstract | 229 words | 250 words, rewritten around the IEEE-CIS seed result and the router finding |

`check_claims()` now also asserts the seed, replay and sweep directions stated in the text. Length: 8 pages (limit 8).

## 7. Reframing and reviewer checks (2026-12-07)

- **Title:** "Budget-Aware Cost-Sensitive Routing with Martingale-Gated Rule Governance for Payment Fraud
  Under Drift" (router first; the gate stays as a secondary contribution). Keywords: "graph neural networks"
  replaced by "cost-sensitive decisions".
- **Introduction:** states that the router is the main component and that on IEEE-CIS most of the advantage
  comes from the decision layer; contribution 1 points to the router-transfer result.
- **Abstract (247 words):** rewritten; the IEEE-CIS cost claim is now qualified by the calibration-fairness
  result (re-calibrated baselines within 2 %).
- **New subsection VI-E and Table VII** (`reviewer_checks.py`): simpler controllers, the router without the
  drift shift, window-block bootstrap CIs, calibration fairness. Findings that weaken earlier wording are
  stated in Results, "Where it does not win" and the Conclusion.
- **Discussion:** "Published PaySim scores" paragraph (`leakage_demo.py`); the earlier unverified guess
  about recalibration is replaced by the measured no-shift and re-calibration results.
- **Limitations:** no model received a hyperparameter search; only MG-ECFM calibrates.
- `check_claims()` asserts all new directions. Still 8 pages.

## 8. PaySim on the full log (2026-12-11)

- **Data:** PaySim now uses all 6,362,620 transactions (no sampling); test stream 89,466 transactions with
  1,252 frauds (was 28,259 / 404). Runs: `paper/experiments/run_full_paysim.sh` →
  `reports/paper_runs/v3_full_gpu/`. MG-ECFM and its ablation on the CPU; PaySim baselines on a GTX 1650
  GPU (exact k-NN on both devices). IEEE-CIS unchanged (v2 runs).
- **All analysis scripts** read run locations from `paper/experiments/runs.py`; summaries go to
  `reports/paper_runs/v3_full_gpu/summaries/`. New: PaySim baseline seeds (BP1, BP2, BP4 seeds 1–2) and
  `step_size_check.py`.
- **Text changes forced by the new results** (all guarded by `check_claims()`):
  - Detection: MG-ECFM now highest on PR-AUC, ROC-AUC, F1, recall and R@1 %FPR; BP4 statistically level
    (CI includes 0, BP4 wins 19 of 32 decided windows, McNemar n.s.).
  - Cost: significant savings against BP1–BP3 at every cap (12–48 %), and in all 35 seed pairs; against BP4
    level (MG-ECFM lowest at 1 % and 3 %, BP4 at 2 % and 5 %; significant only at 1 %).
  - Router: the label-free step-size rule chose γb = 0.03 in seeds 1–3, where the router lost 66–77 % more
    than the hindsight price; in seeds 42 and 4 (γb = 0.001) it beat it by 1–2 %. New post-hoc paragraph
    "Step size" reports the diagnosis (fixed 0.003: 15/15 PaySim cases beat hindsight).
  - Budget sweep on the full log: router beat hindsight at ρ = 1, 3, 5 % (seed 42); the old "loses 26 % at
    5 %" sentence is gone.
  - Abstract (249 words), Discussion "Where it does not win", Limitations and Conclusion rewritten.
- Still 8 pages; 288 tests pass.

## 9. Router step size from Proposition 1 (2026-12-11, run set v4)

- New rule (`gamma_budget_rule = "horizon"`): γb = (η_max − η₁)/(ε ρ T), ε = 1, kept in [0.001, 0.03].
  The earlier "closest operating rate" rule is kept in code (`"closest"`) to reproduce v3.
- Re-run: MG-ECFM only (both datasets, 5 seeds, budget sweep, PaySim ablation) by
  `paper/experiments/run_router_v4.sh` into `reports/paper_runs/v4_router/`; baselines reused.
- `reviewer_checks.py` now uses the configured rule (it had kept the old default; fixed and re-run).
- Text: Section IV-C, Algorithm 1 and Table II describe the rule; router, sweep, replay, checks,
  "How the step-size rule came about", abstract (249 words), discussion, limitations and conclusion
  updated; all directions re-asserted in `check_claims()`. 8 pages.
