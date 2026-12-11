"""Paper text that does not depend on experiment numbers (method, related work, threat model).

Markup: *italic*, **bold**, _{sub}, ^{sup}; {c:key} citations; {fig:key}/{tab:key}/{alg:key}/{eq:key}
cross-references; {sec:key} section references. Numbers come only through {n:key}.

The step-size rule described for the router follows the run set (PAPER_RUNS): v3 = the earlier
"closest rate" rule, v4 = the Proposition-1 ("horizon") rule.
"""
import os

HORIZON_RULE = os.environ.get("PAPER_RUNS", "v4").strip().lower() == "v4" or os.environ.get("PAPER_RULE") == "horizon"

TITLE = ("Budget-Aware Cost-Sensitive Routing with Martingale-Gated Rule Governance "
         "for Payment Fraud Under Drift")

AUTHORS = [
    ["Shradha Vijay Kolekar", "Dept. of Computer Science & Engineering",
     "Annasaheb Dange College of Engineering & Technology", "Ashta, Sangli, India", "[email address]"],
    ["Dr. Anisa B. Shikalgar", "Dept. of Computer Science & Engineering",
     "Annasaheb Dange College of Engineering & Technology", "Ashta, Sangli, India", "[email address]"],
]

KEYWORDS = ("anytime-valid inference, concept drift, conformal risk control, cost-sensitive "
            "decisions, digital payments, e-processes, fraud detection")

# ---------------------------------------------------------------------------------------------
INTRO = [
    ("p", "Instant payment rails settle a transfer within seconds, so a fraud control has to decide "
          "before the money moves and cannot wait for a confirmed label. In India, card and internet "
          "fraud made up {n:rbi_card_internet_cases} of the {n:rbi_total_cases} bank-fraud cases of "
          "₹1 lakh or more reported in 2023–24 {c:rbi}. Three features of this setting make a "
          "stand-alone classifier a weak basis for action. Fraud patterns drift, so a threshold fixed on "
          "historical data loses its meaning. Labels arrive days later through disputes and chargebacks. "
          "And the cost of an error depends on the amount: missing a large transfer costs far more than "
          "asking a genuine customer for a second factor."),
    ("p", "Operational systems also keep a base of expert and mined rules, and that rule base is an "
          "attack surface. Anyone who can submit or influence a rule can raise false alarms on a target "
          "segment or, through a stale or conflicting rule, hide a pattern. Published fraud detectors "
          "mostly optimise ranking quality {c:dou2020,zhuo2024,alarfaj2025,almazroi2023}; recent work adds "
          "uncertainty and conformal risk control to the classifier {c:nayak2026}, but the decision layer "
          "and the governance of the rule base are rarely treated with explicit error guarantees."),
    ("p", "This paper describes MG-ECFM (Martingale-Gated Epistemic-Conformal Fraud Mitigation). Its "
          "focus is the decision taken after scoring, not the score itself: which of four actions to take "
          "for each payment so that money lost is small while the share of customers who are interrupted "
          "stays within a budget, and which rules may influence that decision. Its main component is the "
          "router: it needs only a fraud probability and an amount, so it can sit behind any detector, "
          "and on IEEE-CIS most of MG-ECFM's advantage over published detectors comes from this decision "
          "layer rather than from the detector. The contributions are:"),
    ("num", "A budgeted cost-sensitive router (CS-ACRC) that chooses Approve, Step-Up, Hold or Block by "
            "expected monetary cost. An online price enforces a long-run intervention budget; it is updated "
            "when each decision is made, because whether a payment was interrupted is known at once, while "
            "an intercept shift for drift waits for the delayed labels. Replayed on the scores of four "
            "published detectors, it lowers their losses as well ({sec:router}, {alg:router}, "
            "{sec:transfer_res})."),
    ("num", "A rule gate that admits and rolls back rules with betting e-processes, with false admission "
            "and false rollback bounded by Ville's inequality under stated assumptions ({sec:gate}, "
            "Proposition 2)."),
    ("num", "A chronological evaluation against four re-implemented published detectors, including the "
            "graph model CARE-GNN, on the full PaySim log and the full IEEE-CIS card data, comparing money lost at "
            "equal intervention rates over several training seeds, comparing the router with the best fixed "
            "price chosen in hindsight, and replaying the router on every detector's scores ({sec:results}, {tab:detect}, {tab:cost}, {tab:ieee})."),
    ("num", "An ablation, a simulated poisoning stress test of the gate, a single-transaction latency "
            "profile and an explicit report of where the method does not win ({tab:ablation}, "
            "{tab:poison}, {sec:discussion})."),
]

RELATED = [
    ("p", "**Graph and deep detectors.** GraphSAGE learns inductive node embeddings by sampling and "
          "aggregating neighbourhoods {c:hamilton2017}. CARE-GNN filters camouflaged neighbours with a "
          "label-aware similarity before aggregation {c:dou2020}, and PMP aggregates neighbours of "
          "different classes with separate functions instead of discarding them {c:zhuo2024}. Alarfaj and "
          "Shahzadi combine a graph neural network in a Lambda architecture with an autoencoder "
          "{c:alarfaj2025}. Almazroi and Ayub use SMOTE, autoencoder and ResNet features and a Jaya-tuned "
          "ResNeXt-GRU classifier {c:almazroi2023}. Menezes and Filho train GNN detectors on an IEEE-CIS "
          "knowledge graph and measure their decay over 50 later time windows {c:menezes2025}; we adopt "
          "the same 50-window chronological protocol."),
    ("p", "**Conformal and online risk control.** Conformal risk control bounds the expected value of a "
          "monotone loss under exchangeability {c:angelopoulos2024}. Under distribution shift, adaptive "
          "conformal inference updates a threshold online and keeps long-run coverage for any data "
          "sequence {c:gibbs2021}; the same idea extends to online risk control {c:feldman2023} and to "
          "PID-style control of time series {c:angelopoulos2023pid}. ARGUS adds Monte-Carlo-dropout "
          "uncertainty and conformal risk control to a hybrid transformer for card fraud {c:nayak2026}. "
          "These methods control a property of a prediction set or of one threshold; they do not choose "
          "among several actions by monetary cost under a friction budget."),
    ("p", "**Anytime-valid testing.** A test martingale that starts at one and is nonnegative exceeds "
          "1/*α* with probability at most *α* at any time (Ville's inequality), which allows continuous "
          "monitoring with optional stopping {c:shafer2021,ramdas2023}. Betting constructions give "
          "efficient tests and confidence sequences for bounded means {c:waudby2024}. Subjective Logic "
          "represents belief, disbelief and uncertainty with provenance discounting {c:josang2016}. We "
          "are not aware of a fraud system that uses anytime-valid tests to govern its own rule base. "
          "{tab:related} summarises the comparison."),
]

# ✓ / ✗ only where the cited source states it (abstract or method description).
RELATED_TABLE = {
    "caption": "Feature comparison with related work",
    "header": ["Work", "Graph", "Cal.", "Risk", "Budget", "Gate", "Poison", "Drift"],
    "rows": [
        ["CARE-GNN {c:dou2020}", "✓", "✗", "✗", "✗", "✗", "✗", "✗"],
        ["PMP {c:zhuo2024}", "✓", "✗", "✗", "✗", "✗", "✗", "✗"],
        ["EARN+RXT-J {c:almazroi2023}", "✗", "✗", "✗", "✗", "✗", "✗", "✗"],
        ["GNN+AE {c:alarfaj2025}", "✓", "✗", "✗", "✗", "✗", "✗", "✗"],
        ["ARGUS {c:nayak2026}", "✗", "✓", "✓", "✗", "✗", "✗", "✗"],
        ["Menezes & Filho {c:menezes2025}", "✓", "✗", "✗", "✗", "✗", "✗", "✓"],
        ["Online risk control {c:feldman2023}", "✗", "✗", "✓", "✗", "✗", "✗", "✓"],
        ["MG-ECFM (this paper)", "✓", "✓", "✓", "✓", "✓", "✓^{a}", "✓"],
    ],
    "widths": [1.15, 0.32, 0.32, 0.32, 0.36, 0.32, 0.36, 0.32],
    "note": "✓: stated in the cited paper's abstract or method description; ✗: not reported there. "
            "Cal.: calibrated probabilities or predictive uncertainty. Risk: conformal or online risk "
            "control. Budget: several actions chosen under a friction budget. Gate: governed rule base. "
            "Poison: rule-poisoning test. Drift: chronological drift evaluation. ^{a}Simulated rule feeds ({sec:poison_ref}).",
}

THREAT = [
    ("p", "The adversary can submit candidate rules, or influence the evidence attached "
          "to them, through any channel that feeds the rule base: poisoned rules with inflated claimed "
          "precision, Sybil clusters of near-identical rules from colluding sources, stale rules and rules "
          "that conflict with active ones. The adversary cannot alter verified outcomes (chargebacks and "
          "confirmed disputes), cannot change the order in which outcomes are released after they are "
          "observed, and cannot modify the scoring code or the versioned rule store. The guarantee of "
          "{sec:gate} concerns rule governance only; evasion of the detector itself is out of scope."),
]

METHOD_LEDGER = [
    ("p", "Transactions arrive in discrete steps. For a transaction *e*_{*t*} in step *τ*_{*t*}, every "
          "feature is computed only from events in earlier steps, so features do not depend on the order "
          "of events inside a step. PaySim's post-event balance columns and its rule flag are dropped on "
          "ingestion, and their absence is asserted before featurisation. The resulting 32 features are "
          "the log amount, hour, one-hot type, velocity counts over 1, 5 and 20 steps, running per-entity "
          "moments, and the pre-event balance and its changes."),
]

METHOD_DETECTOR = [
    ("p", "A temporal memory keeps a bounded recent neighbourhood for each account. A GraphSAGE encoder "
          "{c:hamilton2017} aggregates over this neighbourhood after an *ℓ*_{1} label-aware similarity filter "
          "has removed edges to dissimilar neighbours, following CARE-GNN {c:dou2020}. A denoising "
          "autoencoder trained on genuine traffic contributes its reconstruction residual, and active rules "
          "contribute trigger features *ϕ*_{KB}. A cost-sensitive XGBoost {c:chen2016} fuses these inputs "
          "with the causal features. Its margin is calibrated by isotonic regression fitted on the "
          "calibration split. Because the isotonic map is a step function, ties are broken by the raw "
          "margin *s*:"),
    ("eq", "*p* = (1 − *ε*) *p*_{iso}(*s*) + *ε* *σ*(*s*),   *ε* = 10^{−6},", "tiebreak"),
    ("p", "which keeps the ranking of *s* and moves each probability by at most *ε*."),
]

ROUTER_SELECT_CLOSEST = (
    "Before the test stream, *γ*_{b} and the starting price are chosen without labels on the operating "
    "scores: for each *γ*_{b} in a small grid, *η* is set by bisection to meet *ρ* on the first "
    "half and the rule is run over the second half; the *γ*_{b} whose intervention rate there is "
    "closest to *ρ* is kept, and *η* is then reset to meet *ρ* on all operating scores. ")
ROUTER_SELECT_HORIZON = (
    "Before the test stream, the starting price and *γ*_{b} are chosen without labels. *η* is set by "
    "bisection so that the rule meets *ρ* on the operating scores, giving *η*_{1}; *γ*_{b} is then the "
    "smallest step for which Proposition 1 below guarantees an average rate of at most (1 + *ε*)*ρ* "
    "over the planned number of transactions *T*, i.e. *γ*_{b} = (*η*_{max} − *η*_{1})/(*ερT*), with "
    "*ε* = 1 fixed in advance and *γ*_{b} kept in [0.001, 0.03]. A small step lets the price stay low "
    "through a burst of risky traffic and recover the budget later; a large one holds the rate near "
    "*ρ* in every short stretch and so cannot move interventions to where fraud is concentrated. ")
ROUTER_SELECT = ROUTER_SELECT_HORIZON if HORIZON_RULE else ROUTER_SELECT_CLOSEST

METHOD_ROUTER = [
    ("p", "Let *p*_{*t*} be the calibrated probability and *m*_{*t*} the amount. The router first applies "
          "an intercept shift, *q*_{*t*} = *σ*(logit *p*_{*t*} + *θ*_{*t*}), and then evaluates the "
          "expected loss of each action *a* ∈ {A, S, H, B} (Approve, Step-Up, Hold, Block):"),
    ("eq", "*E*_{A} = *q*_{*t*}*m*_{*t*},  *E*_{S} = *c*_{s} + *βq*_{*t*}*m*_{*t*} + *ν*_{*t*},", "costs1"),
    ("eq", "*E*_{H} = *c*_{h} + *ν*_{*t*},  *E*_{B} = (1 − *q*_{*t*})*c*_{b} + *ν*_{*t*},", "costs2"),
    ("p", "and routes to *a*_{*t*} = arg min_{*a*} *E*_{*a*}. Here *c*_{s}, *c*_{h} and *c*_{b} are the "
          "costs of a step-up challenge, a hold-and-verify and a wrongly blocked genuine customer, *β* is "
          "the probability that a fraudster passes the challenge, and *ν*_{*t*} ≥ 0 is the price of one "
          "intervention. With *ν* = *θ* = 0 this is the Bayes action for the cost matrix, and the chosen "
          "action is non-decreasing in *q*_{*t*}. The price is kept in log form, *ν*_{*t*} = "
          "exp(*η*_{*t*}) − 1, and updated by projected dual ascent on the budget constraint "
          "E[*I*_{*t*}] ≤ *ρ*, where *I*_{*t*} = 1[*a*_{*t*} ≠ A]:"),
    ("eq", "*η*_{*t*+1} = clip(*η*_{*t*} + *γ*_{b}(*I*_{*t*} − *ρ*);  0, *η*_{max}),", "eta"),
    ("eq", "*θ*_{*t*+1} = clip(*θ*_{*t*} + *γ*_{c}(*y*_{*t*} − *q*_{*t*});  −*θ*_{max}, *θ*_{max}),", "theta"),
    ("p", "where clip(*x*; *l*, *u*) = min(max(*x*, *l*), *u*). The two updates use different "
          "information. Whether a payment was interrupted, *I*_{*t*}, is known as soon as *a*_{*t*} is "
          "chosen, so ({eq:eta}) is applied at decision time; waiting for labels would leave the price "
          "one release window behind the traffic it prices. The shift ({eq:theta}) needs the fraud "
          "label and is applied when *y*_{*t*} is released, so it uses verified feedback only. "
          + ROUTER_SELECT +
          "{alg:router} lists the procedure. The update "
          "({eq:eta}) is the dual analogue of adaptive conformal inference {c:gibbs2021}, which gives a "
          "deterministic long-run statement:"),
    ("prop", "**Proposition 1 (budget).** For any sequence of scores, amounts and labels, after *T* "
             "processed transactions, (1/*T*) Σ_{*t*≤*T*} *I*_{*t*} ≤ *ρ* + (*η*_{max} − *η*_{1} + "
             "*C*_{*T*}^{+})/(*γ*_{b}*T*), where *C*_{*T*}^{+} ≥ 0 is the total amount removed by the upper "
             "clip in ({eq:eta})."),
    ("p", "*Proof sketch.* Summing ({eq:eta}) gives *η*_{*T*+1} − *η*_{1} = *γ*_{b} Σ (*I*_{*t*} − *ρ*) "
          "− *C*_{*T*}^{+} + *C*_{*T*}^{−} with *C*_{*T*}^{−} ≥ 0 from the lower clip; use "
          "*η*_{*T*+1} ≤ *η*_{max} and drop *C*_{*T*}^{−}. ∎ The bound needs no exchangeability, but its "
          "slack decays only as 1/(*γ*_{b}*T*). With the settings of {tab:hyper} and the {n:ps_n_test} "
          "test transactions and the warm-start value *η*_{1} ≈ {n:eta1}, the slack term is about {n:budget_slack}" + (
          ", which is *ερ* by the choice of *γ*_{b}; the guarantee is therefore a cap of (1 + *ε*)*ρ*, and "
          "{sec:router_res} reports how close to *ρ* the rate stayed. The " if HORIZON_RULE else
          ", so on a stream of this length the "
          "budget is a target rather than an enforced cap; {sec:router_res} reports what happened. The ") +
          "same argument bounds the average calibration error |(1/*T*) Σ (*y*_{*t*} − *q*_{*t*})| by "
          "(2*θ*_{max} + |*C*_{*T*}|)/(*γ*_{c}*T*)."),
]

ALG_ROUTER = {
    "title": "**Algorithm 1.** Budgeted CS-ACRC router (at decision time and on label release)",
    "lines": [
        "**Input:** costs *c*_{s}, *c*_{h}, *c*_{b}, *β*; budget *ρ*; steps *γ*_{b}, *γ*_{c}; bounds *η*_{max}, *θ*_{max}",
        ("**Init:** *θ* ← 0; *η* ← smallest value meeting *ρ* on operating scores; "
         "*γ*_{b} ← (*η*_{max} − *η*)/(*ερT*) (no labels)") if HORIZON_RULE else
        "**Init:** *θ* ← 0; choose *γ*_{b}, then *η* ← smallest value meeting *ρ* on operating scores (no labels)",
        "**on** transaction (*p*_{*t*}, *m*_{*t*}) **do**",
        "  *q*_{*t*} ← *σ*(logit *p*_{*t*} + *θ*);  *ν* ← exp(*η*) − 1",
        "  compute *E*_{A}, *E*_{S}, *E*_{H}, *E*_{B} by ({eq:costs1})–({eq:costs2})",
        "  *a*_{*t*} ← arg min_{*a*} *E*_{*a*};  *I*_{*t*} ← 1[*a*_{*t*} ≠ A]",
        "  *η* ← min(max(*η* + *γ*_{b}(*I*_{*t*} − *ρ*), 0), *η*_{max});  queue (*a*_{*t*}, *p*_{*t*})",
        "  **return** *a*_{*t*}",
        "**on** release of label *y*_{*t*} for a queued transaction **do**",
        "  *θ* ← min(max(*θ* + *γ*_{c}(*y*_{*t*} − *q*_{*t*}), −*θ*_{max}), *θ*_{max})",
    ],
}

METHOD_GATE = [
    ("p", "Each candidate rule *k* carries a Subjective-Logic opinion *ω*_{*k*} = (*b*, *d*, *u*, *a*) "
          "{c:josang2016}, fused over its sources with provenance discounting and a freshness decay. "
          "Candidates with low belief or high uncertainty are rejected; the rest enter quarantine, where "
          "they fire but do not influence decisions. For every verified firing *i* of rule *k* let "
          "*X*_{*i*} = 1 if the transaction was fraud. The admission e-process bets on a fixed alternative "
          "*p*_{1} > *p*_{0}:"),
    ("eq", "*M*^{adm}_{*n*} = Π_{*i*≤*n*} [*X*_{*i*}*p*_{1}/*p*_{0} + (1 − *X*_{*i*})(1 − *p*_{1})/(1 − *p*_{0})],", "madm"),
    ("p", "which equals Π (1 + *λ*(*X*_{*i*} − *p*_{0})) with the constant bet *λ* = (*p*_{1} − *p*_{0})/"
          "(*p*_{0}(1 − *p*_{0})). The rule is admitted when *M*^{adm}_{*n*} ≥ 1/*α*. An active rule is "
          "monitored by a second e-process of the same form on *Z*_{*i*} = 1 − *X*_{*i*} (a false alarm), "
          "with null false-alarm rate *q*_{0} and alternative *q*_{1}, and is rolled back atomically when "
          "*M*^{rb}_{*n*} ≥ 1/*α*. Every admission and rollback is a versioned snapshot of the rule store, "
          "so it can be audited and undone. {alg:gate} gives the procedure."),
    ("prop", "**Proposition 2 (gate).** Fix a rule and let F_{*i*−1} be the information before its *i*-th "
             "verified firing. Assume (i) E[*X*_{*i*} | F_{*i*−1}] ≤ *p*_{0} for every *i* (the rule's "
             "precision is at most *p*_{0}), and (ii) *p*_{0}, *p*_{1} are fixed before monitoring and the "
             "order in which outcomes are fed to the test does not depend on their values. Then "
             "P(∃*n*: *M*^{adm}_{*n*} ≥ 1/*α*) ≤ *α*. The same holds for false rollback of a rule whose "
             "false-alarm rate is at most *q*_{0}."),
    ("p", "*Proof sketch.* Each factor in ({eq:madm}) is linear and increasing in *X*_{*i*} with "
          "conditional mean *π*_{*i*}*p*_{1}/*p*_{0} + (1 − *π*_{*i*})(1 − *p*_{1})/(1 − *p*_{0}) ≤ 1 when "
          "*π*_{*i*} = E[*X*_{*i*} | F_{*i*−1}] ≤ *p*_{0}. Hence *M*^{adm} is a nonnegative supermartingale "
          "with *M*_{0} = 1, and Ville's inequality {c:ramdas2023} gives the bound. ∎ Conditionally "
          "independent outcomes with precision at most *p*_{0} satisfy (i). Delayed labels are allowed "
          "as long as (ii) holds. The bound is per test: a rule that can be re-admitted after a rollback "
          "faces at most {n:max_adm} admission tests, and over many null rules the expected number of false "
          "admissions is at most *α* times their number."),
]

ALG_GATE = {
    "title": "**Algorithm 2.** Martingale admission and rollback gate (one update cycle)",
    "lines": [
        "**Input:** verified firings of each rule in the cycle; *p*_{0}, *p*_{1}, *q*_{0}, *q*_{1}, *α*",
        "**for each** quarantined rule *k* **do**",
        "  **for each** firing outcome *X* **do** *M*^{adm}_{*k*} ← *M*^{adm}_{*k*}·[*Xp*_{1}/*p*_{0} + (1−*X*)(1−*p*_{1})/(1−*p*_{0})]",
        "  **if** *M*^{adm}_{*k*} ≥ 1/*α* **then** snapshot store; activate *k*; *M*^{rb}_{*k*} ← 1",
        "**for each** active rule *k* **do**",
        "  **for each** firing outcome *X* **do** *M*^{rb}_{*k*} ← *M*^{rb}_{*k*}·[(1−*X*)*q*_{1}/*q*_{0} + *X*(1−*q*_{1})/(1−*q*_{0})]",
        "  **if** *M*^{rb}_{*k*} ≥ 1/*α* **then** snapshot store; deactivate *k*; return *k* to quarantine",
        "update opinions *ω*_{*k*} with the cycle's outcomes; refresh rule triggers *ϕ*_{KB}",
    ],
}

METHOD_RECOVERY = [
    ("p", "**Recovery and closed loop.** For a fraud that was approved or passed a step-up, a "
          "time-decaying tainted-flow tracer (TD-TPF) follows the stolen value through mule accounts "
          "inside the 24 h settlement window and simulates freezes and chargebacks. A verification queue "
          "releases labels after 1 to 14 days and feeds the router updates and the rule gate."),
]
