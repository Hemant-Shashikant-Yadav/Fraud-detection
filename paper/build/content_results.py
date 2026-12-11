"""Results, discussion and conclusion text. Every number enters through {n:key} (see paper_numbers.py).

The wording was checked against the re-run in reports/paper_runs/; if a rerun changes the
direction of a comparison, paper_numbers.check_claims stops the build.
"""

ABSTRACT = (
    "Instant payments must be authorised in milliseconds, while fraud patterns drift, confirmed labels "
    "arrive days later and the rule base can be poisoned. Detectors are usually judged by ranking, yet a "
    "bank must act on each payment while limiting how many customers it interrupts. In MG-ECFM, a "
    "calibrated detector feeds a budgeted cost-sensitive router that chooses Approve, Step-Up, Hold or "
    "Block by expected monetary cost; an online price enforces a long-run intervention budget, and an "
    "intercept shift learned from delayed labels corrects for drift. A rule gate admits and rolls back "
    "rules with betting e-processes, bounding false admissions by Ville's inequality. On chronological "
    "IEEE-CIS data MG-ECFM loses the least of five models at every intervention rate from 1 % to 5 % "
    "across five training seeds, although three baselines rank fraud better. The gain lies in the "
    "decision layer rather than the detector: replayed on the baselines' scores, the router lowered "
    "their losses by {n:bs_bp_gain_range} % against the best fixed price chosen with hindsight, mainly "
    "through its intercept shift, and baselines whose scores are re-calibrated come within "
    "{n:rc_ie_calgap_abs_max} % of MG-ECFM. On the full PaySim log it loses significantly less "
    "than three baselines, ties the strongest, and its router matches the best hindsight price in "
    "every seed. The gate admitted at most {n:adv_far_max} % of harmful rules in a simulated poisoning test, "
    "and one authorisation takes {n:lat_end_p50} ms (median) on a laptop CPU. We also report where it "
    "falls short; the rule base and recovery modules had no effect."
)

RESULTS_DETECT = [
    ("p", "{tab:detect} gives the pooled detection metrics. MG-ECFM has the highest PR-AUC "
          "({n:ps_mg_pr_auc}), ROC-AUC, F1 ({n:ps_mg_f1}), recall and recall at 1 % false-positive rate, "
          "but BP4 is close behind on PR-AUC ({n:ps_bp4_pr_auc}). BP4 is the most precise "
          "({n:ps_bp4_precision} against {n:ps_mg_precision}) but finds {n:ps_bp4_fewer_tp} fewer frauds "
          "at its threshold, and it is slightly better calibrated (Brier {n:ps_bp4_brier} against "
          "{n:ps_mg_brier}); the other baselines are an order of magnitude worse on Brier because their "
          "scores are not calibrated."),
    ("p", "{tab:tests} gives the paired tests. The pooled PR-AUC difference is positive against every "
          "baseline. Its bootstrap interval lies above zero against BP1, BP2 and BP3, although only just "
          "against BP1, but includes zero against BP4 ({n:ps_boot_bp4}). Per window ({fig:windows}), "
          "MG-ECFM wins more windows than it loses against BP1–BP3 but fewer against BP4 ({n:ps_wil_pr_bp4_wl}), "
          "and after Holm adjustment the Wilcoxon test on per-window PR-AUC is significant only against "
          "{n:ps_wil_pr_sig_list} (per-window F1: against {n:ps_wil_f1_sig_list}). At *τ*, McNemar tests "
          "show {n:ps_mcn_sentence}. In ranking, MG-ECFM and BP4 cannot be told apart on PaySim."),
]

RESULTS_COST = [
    ("p", "{fig:cost} and {tab:cost} compare monetary loss at equal friction. For seed 42, MG-ECFM has the "
          "lowest loss at the {n:ps_cc_mg_low_caps} caps and BP4 at {n:ps_cc_bp4_low_caps}; the two curves "
          "nearly coincide. At 1 % MG-ECFM loses {n:ps_cc1_mg} million against {n:ps_cc1_range} million for the "
          "baselines, stops {n:ps_cc1_mg_stopped} % of the fraud value by Hold or Block, and puts friction "
          "on {n:ps_cc1_mg_legit} % of genuine transactions ({n:ps_cc1_bp_legit_range} % for the "
          "baselines). Against {n:ps_cc_sig_against} the savings ({n:ps_cc_bp123_pct_range} % of their "
          "loss) are significant at every cap. Against BP4 the difference ranges from "
          "{n:ps_cc_bp4_pct_range} % and is significant only at 1 % ({n:ps_cc1_bp4_pct} %, *p* = "
          "{n:ps_cc1_bp4_p}); over training seeds the two are level ({sec:seeds_res})."),
]

RESULTS_ROUTER = [
    ("p", "With its own online router, MG-ECFM's net loss on the test stream was {n:ps_router_loss} million. "
          "It intervened on {n:ps_router_int} % of transactions, put friction on {n:ps_router_legit} % of "
          "genuine ones and stopped {n:ps_router_hb} % of the fraud value by Hold or Block. The baselines' "
          "own approve/block policies lost {n:ps_bp_own_range} million at {n:ps_bp_own_int_range} % "
          "interventions. Because the friction levels differ, these figures do not rank the models; "
          "{tab:cost} is the fair comparison."),
    ("p", "The step-size rule of {sec:router}, applied before the test, gave *γ*_{b} = {n:gamma_b} on "
          "PaySim and {n:ie_gamma_b} on IEEE-CIS (seed 42; {n:ps_seed_gamma_range} and "
          "{n:ie_seed_gamma_range} over five seeds). "
          "On PaySim the router intervened on {n:ps_rt_int} % of test transactions, slightly above the "
          "{n:rho_pct} % budget: the test stream's fraud rate is almost twice that of the operating "
          "period, so the early windows push the rate up, and the price rises from {n:nu_first} only "
          "gradually ({fig:router}); Proposition 1 guarantees at most {n:budget_bound_pct} %. On "
          "IEEE-CIS the router met the budget ({n:ie_rt_int} %)."),
    ("p", "To judge the router itself, we compare it with the best *fixed* price chosen with hindsight "
          "on the test labels, using the same scores and costs; no online rule can know this price in "
          "advance. For seed 42 on PaySim, the best fixed price that intervenes no more often than the router "
          "lost {n:ps_rt_fix_loss} million at {n:ps_rt_fix_int} %, about the same as the router "
          "({n:ps_rt_loss} million), and holding exactly {n:rho_pct} % would have cost "
          "{n:ps_rt_rho_loss} million even with hindsight; on IEEE-CIS the router lost "
          "{n:ie_rt_gain_pct} % less than that price ({n:ie_rt_loss} against {n:ie_rt_fix_loss} thousand "
          "USD). Over five training seeds the router matched the hindsight price on both data sets: the "
          "mean gain was {n:ps_seed_gain} % on PaySim (range {n:ps_seed_gain_range} %) and "
          "{n:ie_seed_gain} % on IEEE-CIS (range {n:ie_seed_gain_range} %)."),
    ("p", "We also re-ran the full pipeline with *ρ* = 1 % and 5 % (seed 42). On IEEE-CIS the router met "
          "both budgets ({n:sw_ie_01_rate} % and {n:sw_ie_05_rate} %) and stayed close to the hindsight "
          "price (gain {n:sw_ie_01_gain} % and {n:sw_ie_05_gain} %). On PaySim it intervened on "
          "{n:sw_ps_01_rate} % and {n:sw_ps_05_rate} %; it matched the hindsight price at 1 % "
          "({n:sw_ps_01_gain} %) but lost {n:sw_ps_05_more} % more at 5 %."),
]

RESULTS_TRANSFER = [
    ("p", "The router needs only a probability and an amount, so we replayed it, unchanged, on the saved "
          "test scores of every detector. Window 1 is a label-free burn-in in which the step size is "
          "selected and the price warm-started; *θ* starts at 0, the labels of each window are released "
          "one window late, and windows 2–50 are evaluated. Replaying MG-ECFM from its logged state "
          "reproduces its logged actions exactly ({n:rp_exact} % agreement). On IEEE-CIS at *ρ* = 3 % "
          "the router stayed within the budget for every detector ({n:bs_rate_range} %), but on the "
          "baselines' poorly calibrated scores it under-spent it: the warm-start price is high, so "
          "the step is small. It still lost {n:bs_bp_gain_range} % less than the hindsight fixed price "
          "for BP1–BP4 ({tab:transfer}); "
          "with *ρ* = 1, 3 and 5 % (seed 42) it beat that price in {n:rp_ie_wins} of {n:rp_ie_cases} "
          "detector–budget cases. It also narrows the gap between detectors. At the 3 % cap MG-ECFM "
          "loses {n:bs_cap3_gap} % less than the closest baseline, {n:bs_close}; with the router on "
          "both, the difference is {n:bs_router_gap} %, at different intervention rates. MG-ECFM still has the lower loss in all "
          "{n:bs_pairs_per_bp} seed pairs with each baseline, but its worst seed is only "
          "{n:bs_router_overlap} % below {n:bs_close}'s best. On PaySim the router beat the hindsight "
          "price in {n:rp_ps_wins} of {n:rp_ps_cases} detector–budget cases, again intervening less on "
          "the baselines' scores ({n:rp_ps_bp_rate3_range} % at *ρ* = 3 %). With the router on every "
          "detector (*ρ* = 3 %, seed 42), MG-ECFM's loss is significantly lower than that of all four "
          "baselines on IEEE-CIS, and than that of {n:rc_ps_cross_sig} ({n:rc_ps_cross_range} %) but not "
          "BP4 ({n:rc_ps_cross_bp4} %) on PaySim (window-block bootstrap); since the baselines' routers "
          "intervene less, these comparisons are not at equal friction, and {tab:cost} remains the fair one."),
    ("p", "**How the step-size rule came about.** Our first full PaySim run used a different rule: try "
          "each step of the grid {n:gamma_grid} on the operating scores and keep the one whose rate there is "
          "closest to *ρ*. All four candidates land within a few tenths of a percent of *ρ*, so the "
          "choice was decided by noise; it picked the largest step in {n:old_ps_bad_n} of five PaySim seeds, and the "
          "router then lost {n:old_ps_bad_more} % more than the hindsight price, because a large step "
          "holds the rate near *ρ* in every window and cannot spend more of the budget where fraud is "
          "concentrated. Replayed on every detector, that rule beat the hindsight price in "
          "{n:old_sz_ps_wins} of {n:sz_ps_cases} PaySim cases. We therefore replaced it by the rule of "
          "{sec:router}, which follows from Proposition 1 and has one constant, *ε* = 1, fixed before the "
          "re-run; all results in this paper use it. With it, the router beat the hindsight price in "
          "{n:sz_ps_sel_wins} of the {n:sz_ps_cases} PaySim and {n:sz_ie_sel_wins} of the {n:sz_ie_cases} "
          "IEEE-CIS detector–seed cases. The rule was chosen after seeing the first run, and on poorly "
          "calibrated scores it under-spends the budget."),
]

RESULTS_CHECKS = [
    ("p", "**Simpler controllers.** We replayed two label-free controllers on the same windows and costs: "
          "a *rolling price*, re-fitted before each window so that the Bayes rule would have met *ρ* on "
          "the most recent (at least 500) scores, and the common *top-score* rule, which holds every "
          "transaction whose score exceeds the (1 − *ρ*) quantile of the recent scores, whatever its "
          "amount ({tab:checks}). On IEEE-CIS at *ρ* = 3 % the router lost {n:rc_ie_ts_range} % less than "
          "the top-score rule for every detector, so weighing the amount matters. For MG-ECFM it was no "
          "better than the rolling price ({n:rc_ie_rp_mg}, 95 % CI), because its scores are already "
          "calibrated; for BP1–BP4 it lost {n:rc_ie_rp_bp_range} % less (significant for "
          "{n:rc_ie_rp_bp_sig}) while intervening on fewer transactions ({n:rc_ie_bp_router_rate} % "
          "against {n:rc_ie_bp_rp_rate} %). Switching off the intercept shift explains this: it raises the "
          "baselines' loss by {n:rc_ie_shift_bp_range} % (significant for {n:rc_ie_shift_bp_sig}) but "
          "changes MG-ECFM's by only {n:rc_ie_shift_mg} %, so the shift re-calibrates poorly calibrated "
          "scores from the delayed labels. On PaySim all intervals are wide (MG-ECFM's router against the "
          "hindsight price: {n:rc_ps_hs_mg}), so we draw no conclusion there."),
    ("p", "**Calibration fairness.** Only MG-ECFM calibrates its scores, which favours it at equal "
          "friction. We therefore re-calibrated every detector with isotonic regression on the labelled "
          "windows 1–5 and recomputed the equal-friction losses on windows 7–50. On IEEE-CIS the "
          "baselines' Brier scores fell from {n:rc_ie_brier_raw} to {n:rc_ie_brier_rec} (MG-ECFM: "
          "{n:rc_ie_brier_mg}), and the best re-calibrated baseline came within {n:rc_ie_calgap_abs_max} % "
          "of MG-ECFM at every cap and was lower than MG-ECFM at {n:rc_ie_cal_mg_loses}. On PaySim MG-ECFM stayed lower "
          "than every re-calibrated baseline at all four caps. The IEEE-CIS advantage in {tab:ieee} "
          "is thus an advantage of calibrated, amount-aware decisions, which a baseline also gains once "
          "its scores are re-calibrated."),
]

RESULTS_ABLATION = [
    ("p", "{tab:ablation} isolates the components. XGBoost alone on the 32 causal features reaches a "
          "PR-AUC of {n:ab_b1_pr_auc}, the same as the full detector ({n:ab_b4_pr_auc}), so the graph and "
          "autoencoder branches add no ranking quality on this data, where most senders appear only "
          "once. The decision layer is what changes the loss. With binary approve/block at *τ*, the "
          "XGBoost arm loses {n:ab_b1_loss} million at {n:ab_b1_int} % interventions; the full pipeline "
          "with the adaptive router loses {n:ab_b4_loss} million at {n:ab_b4_int} %. These two rows differ "
          "in friction as well as in routing, so the equal-friction curves of {fig:cost} are the cleaner "
          "evidence. A static router, with the price frozen after the warm start, lost {n:ab_b3s_loss} "
          "million at {n:ab_b3s_int} % interventions: the adaptive price kept friction closer to the "
          "budget but did not lower the loss."),
    ("p", "**Rule base.** Turning the gate off admits all {n:ab_b2_rules} candidate rules. Their mean "
          "precision on the stream is {n:ab_b2_prec}, the rule floor sends {n:ab_b2_int} % of "
          "transactions to at least Step-Up, and the loss rises to {n:ab_b2_loss} million. With the gate "
          "on, no candidate reached the admission threshold, which is expected when rule precision lies "
          "far below *p*_{0} = {n:p0}. The rule base therefore did not influence any PaySim decision, and "
          "the gate's role here was only to keep the low-precision rules out."),
    ("p", "**Recovery.** TD-TPF recovered nothing on this stream. Of the {n:rec_eligible} frauds that were "
          "approved, {n:rec_untraceable} were cash-outs, which leave the ledger on their first hop and "
          "cannot be traced. The other {n:rec_traceable} were transfers, but their simulated confirmation "
          "delay (median {n:rec_delay_med} h) always exceeded the 24 h tracing window. In a counterfactual "
          "replay in which each fraud is confirmed after 1 h, all {n:rec_1h_cases} transfers would have "
          "been recovered, {n:rec_1h_value} million or {n:rec_1h_pct} % of the fraud value, and in every "
          "case the money was still in the first receiving account. Recovery on PaySim is thus limited by "
          "label delay and by cash-outs, and the trace never had to follow an onward hop; we make no "
          "claim about multi-hop tracing."),
]

RESULTS_POISON = [
    ("p", "The gate was tested on simulated rule feeds of {n:adv_candidates} candidates, of which 5 % to "
          "25 % were harmful (poisoned, Sybil, stale or conflicting). Outcomes were drawn from each rule's "
          "true precision over {n:adv_cycles} update cycles with {n:adv_firings} verified firings per rule "
          "and cycle ({tab:poison}). Without the gate every harmful candidate is admitted. With it, at most "
          "{n:adv_far_max} % were admitted at any contamination rate, while {n:adv_good_min}–"
          "{n:adv_good_max} % of the genuine rules were admitted, against {n:adv_sl_good_range} % for the "
          "opinion screen alone. Every harmful rule injected directly into the active base was rolled "
          "back, after {n:adv_ttr_mean_range} update cycles on average (at most {n:adv_ttr_max}). The "
          "exact probability that a null rollback process crosses 1/*α* within {n:adv_ville_horizon} "
          "firings is {n:adv_ville_exact}, and the Monte-Carlo rates were {n:adv_ville_mc_range}, all "
          "below *α* = 0.05, as Proposition 2 requires."),
]

RESULTS_IEEE = [
    ("p", "On IEEE-CIS ({tab:ieee}) the ranking result does not carry over. With the standard fields "
          "all five models rank well (ROC-AUC {n:ie_roc_range}), but MG-ECFM's PR-AUC "
          "({n:ie_mg_ecfm_pr_auc}) is below that of BP1–BP3 ({n:ie_bp123_pr_range}); the difference to "
          "the best baseline, {n:ie_best_bp}, is {n:ie_boot_best} with a bootstrap interval below zero. "
          "MG-ECFM is above BP4 ({n:ie_boot_bp4}). Without a destination account the graph branch sees "
          "only card and address links, and on this data it does not help ranking. MG-ECFM is, however, "
          "by far the best calibrated (Brier {n:ie_mg_ecfm_brier} against {n:ie_bp_brier_range}), and at "
          "equal friction it has the lowest loss at every cap, in every seed ({sec:seeds_res}), with savings of {n:ie_cc_saving_pct_range} % "
          "that are significant against all four baselines at all four caps: {n:ie_cc1_mg} against "
          "{n:ie_cc1_bp_range} thousand USD at 1 %, and {n:ie_cc5_mg} against {n:ie_cc5_bp_range} "
          "thousand at 5 %. Approving everything would lose {n:ie_approve_all} thousand. These are the "
          "baselines' own scores; re-calibrated, they come within {n:rc_ie_calgap_abs_max} % "
          "({sec:checks_res})."),
]

RESULTS_SEEDS = [
    ("p", "We re-trained MG-ECFM with four further seeds (1–4) on the same test streams, and each baseline "
          "with two further seeds (1, 2), except BP3 on PaySim, whose single run took over two hours. "
          "Detection is stable: MG-ECFM's PR-AUC was {n:ps_seed_pr} on PaySim and {n:ie_seed_pr} on "
          "IEEE-CIS (mean ± sd); it ranked first or second on PaySim, where BP4 averaged {n:bsp_pr_bp4}, "
          "and always fourth on IEEE-CIS. On IEEE-CIS the equal-friction result holds for every "
          "combination: at each cap MG-ECFM has the lower loss in all {n:bs_pairs} pairs of an MG-ECFM "
          "seed and a baseline seed, and its worst seed is below every baseline's best; on average it "
          "loses {n:bs_cap_gap_range} % less than the closest baseline, {n:bs_close} ({tab:transfer}). On PaySim "
          "MG-ECFM has the lower loss than BP1–BP3 in all {n:bsp_pairs_bp123} seed pairs at every cap "
          "(by {n:bsp_bp123_gap} % on average), but against BP4 it is lower in {n:bsp_bp4_wins} of "
          "{n:bsp_bp4_pairs} pairs at 1, 2, 3 and 5 %: the two are level. The router intervened on "
          "{n:ps_seed_rate_range} % of PaySim and {n:ie_seed_rate_range} % of IEEE-CIS transactions."),
]

RESULTS_LATENCY = [
    ("p", "**Latency.** We scored {n:lat_n} PaySim test transactions one at a time through the saved "
          "service on one {n:lat_cpu} laptop CPU ({n:lat_threads} PyTorch threads, no GPU). Featurising "
          "the event from the causal ledger took {n:lat_featurisation_p50} ms at the median and "
          "{n:lat_featurisation_p99} ms at the 99th percentile; scoring and routing took "
          "{n:lat_authorisation_p50} ms and {n:lat_authorisation_p99} ms. End to end, the median was "
          "{n:lat_end_p50} ms, the 95th percentile {n:lat_end_p95} ms and the 99th percentile "
          "{n:lat_end_p99} ms. This is a single-process prototype without batching or a feature store."),
]

DISCUSSION = [
    ("p", "**Why it helps.** The detection gain over the baselines comes mostly from calibrated, "
          "leakage-free features and gradient boosting: the ablation shows that XGBoost alone already "
          "ranks as well as the full detector on PaySim. The monetary gain comes from using that "
          "calibration. Because the router weighs the probability against the amount, it spends its "
          "limited interventions on large transfers, and Hold, which costs the same for any amount, is "
          "chosen for large risky payments where a block would risk a costly false alarm. IEEE-CIS shows "
          "the same effect more clearly: MG-ECFM ranks below three baselines there but loses the least, "
          "because its probabilities are usable for an amount-aware decision at a fixed price and the "
          "baselines' are not. The router adds to this and is not tied to MG-ECFM: given the baselines' "
          "scores it lowered their loss too, and the gap between MG-ECFM and {n:bs_close} at 3 % shrank "
          "from {n:bs_cap3_gap} % to {n:bs_router_gap} % (with {n:bs_close}'s router intervening less). Much of the IEEE-CIS saving therefore comes from "
          "the decision layer rather than the detector: the intercept shift re-calibrates the baselines' "
          "scores from delayed labels, and re-calibrating them offline closes most of the gap "
          "({sec:checks_res})."),
    ("p", "**Published PaySim scores.** Many studies report near-perfect results on PaySim. On this log "
          "that comes from the four balance columns, which are recorded after the transaction and show "
          "whether the money left the account. With the same XGBoost settings on the full log and only "
          "amount, type and hour as inputs, PR-AUC on our test period is {n:lk_tn_pr} (ROC-AUC "
          "{n:lk_tn_roc}); adding the balance columns raises it to {n:lk_tw_pr} ({n:lk_tw_roc}). A random "
          "80/20 split gives the same picture ({n:lk_rn_pr} and {n:lk_rw_pr}; its test fraud rate is "
          "{n:lk_rn_frate} % against {n:lk_tn_frate} %, so PR-AUC differs between the splits). Scores "
          "obtained with these columns are not comparable with ours."),
    ("p", "**Where it does not win.** On PaySim BP4 is as good as MG-ECFM: the pooled PR-AUC difference "
          "is not significant, BP4 wins more windows, McNemar's test finds no difference in errors (Holm "
          "*p* = {n:ps_mcn_bp4_p}), BP4 is more precise and slightly better calibrated, and over seeds "
          "neither has the lower loss at equal friction. On IEEE-CIS MG-ECFM "
          "has a lower PR-AUC than BP1–BP3, its router only matches the hindsight price (mean gain "
          "{n:ie_seed_gain} %), for its own calibrated scores the router is no better than a simple "
          "rolling price, and re-calibrated baselines lose less than MG-ECFM at {n:rc_ie_cal_mg_loses}. On "
          "PaySim the router only matches the hindsight price, slightly exceeded its budget in every seed "
          "({n:ps_seed_rate_range} % against {n:rho_pct} %) and at *ρ* = 5 % lost {n:sw_ps_05_more} % "
          "more than that price; on poorly calibrated scores its step-size rule under-spends the budget; "
          "and a frozen router that intervened more "
          "often ({n:ab_b3s_int} %) lost less ({n:ab_b3s_loss} million), so the adaptive price buys budget "
          "control, not a lower loss at any friction level. The graph branch, the rule base and the "
          "recovery module contributed nothing measurable on PaySim."),
    ("p", "**Limitations.** All runs use the reduced \"fast\" model profile; a run at full capacity did "
          "not fit the compute available to us. MG-ECFM was re-trained with five seeds and the baselines "
          "with three, but BP3 on PaySim, the ablation and the budget sweep are single runs (seed 42). "
          "The router's step-size rule was adopted after the first full PaySim run ({sec:transfer_res}). "
          "PaySim is simulated, and the "
          "IEEE-CIS log has no destination account and we left out its 339 anonymised V fields, so "
          "neither tests the graph branch on rich account histories. The baselines are our "
          "re-implementations, not the authors' code, and run on our features. No model, ours included, "
          "received a hyperparameter search: all use fixed reduced settings and choose their threshold on "
          "the operating split, and only MG-ECFM calibrates its scores, which is part of the method. The gate's guarantee "
          "assumes outcome feeds that the adversary cannot alter, and its empirical test uses simulated "
          "rule feeds; on PaySim it admitted no rule, so its benefit on real traffic is not shown here."),
]

CONCLUSION = [
    ("p", "MG-ECFM separates risk estimation, budgeted action and rule governance in one payment-"
          "authorisation pipeline. At equal intervention rates it lost the least money on IEEE-CIS at every "
          "tested rate and in every training seed, and on the full PaySim log less than three of four "
          "baselines while tying the strongest, mainly through calibrated, amount-aware routing; its "
          "ranking is level with the strongest baseline on PaySim and below three baselines on IEEE-CIS. "
          "Its budgeted router, whose step size follows from its own budget guarantee, matched the best "
          "fixed price chosen with hindsight in every seed on both datasets and lowered the loss of the "
          "baseline detectors as well; re-calibrated baselines come close to MG-ECFM, so the saving "
          "comes from this calibrated, amount-aware decision layer rather than from the detector. Its rule "
          "gate "
          "bounds false admissions by construction and kept harmful admissions low in a simulated "
          "poisoning test. Future work should let the step size account for poorly calibrated scores, on "
          "which the router under-spends its budget, evaluate the pipeline at full model capacity on data with account histories, test the "
          "gate on real rule feeds, and shorten the label delay that prevented recovery."),
]
