"""Experimental-setup text (numbers only through {n:key})."""
from content_method import HORIZON_RULE

SETUP_DATA = [
    ("p", "**Data.** PaySim is a mobile-money simulator whose public log has 6.36 million transactions over "
          "743 hourly steps {c:paysim}. We use the whole log ({n:ps_n_rows} transactions, no sampling) in "
          "time order and split it by step: steps 1–520 train the detector ({n:ps_n_train} "
          "transactions), 521–575 fit the "
          "calibration, 576–631 (the operating split) select thresholds and warm up the router, and "
          "632–743 form the test stream of {n:ps_n_test} transactions with {n:ps_n_fraud} frauds "
          "({n:ps_fraud_rate} %). The fraud rate on the operating split is {n:ps_op_fraud_rate} %, so the "
          "test stream has almost twice the fraud rate that the router was tuned on."),
    ("p", "**Second dataset.** IEEE-CIS contains real card-not-present e-commerce transactions with "
          "fraud labels {c:ieeecis}. We use all {n:ie_n_rows} labelled transactions in time order, with "
          "hourly steps, split into training ({n:ie_n_train}), calibration, operating and test parts; the "
          "test stream has {n:ie_n_test} transactions with {n:ie_n_fraud} frauds ({n:ie_fraud_rate} %), in "
          "50 windows. The log has no destination account, so the graph links transactions through card, "
          "billing-address and e-mail-domain fields. Besides the causal ledger features, every model "
          "receives the dataset's standard fields: card, address, distance and e-mail fields, the count "
          "(C1–C14), time-delta (D1–D15) and match (M1–M9) fields, and the identity fields. They are "
          "encoded row by row without fitting on any split (signed log for numbers, ordinal codes for "
          "text, −1 for missing), giving {n:ie_n_features} features. The 339 anonymised V fields are left "
          "out to fit in memory. Amounts are in USD. Recovery does not apply, because there is no onward "
          "flow of money to trace."),
    ("p", "**Protocol.** The test stream is cut into 50 chronological windows, as in {c:menezes2025}; "
          "because PaySim activity varies strongly by hour, the windows hold between {n:ps_win_min} and "
          "{n:ps_win_max} transactions. Models are trained once. The baselines then stay frozen, and "
          "MG-ECFM's online parts (router updates and rule gate) learn only from labels released one "
          "window after the transactions were scored. Each model's detection threshold *τ* maximises F1 "
          "on the operating split, so no test label is used for any setting. All models score the same "
          "transactions (paired design)."),
    ("p", "**Baselines.** We re-implemented four published detectors from their papers, since their code "
          "is not available: BP1, EARN+RXT-J {c:almazroi2023}; BP2, GNN+AE {c:alarfaj2025}; BP3, "
          "CARE-GNN {c:dou2020}; and BP4, ARGUS {c:nayak2026}. All use the same causal features and "
          "splits. Their own policy is to approve or block at *τ*."),
    ("p", "**Metrics and tests.** PR-AUC (average precision) is the primary metric; we also report ROC-AUC, "
          "precision, recall and F1 at *τ*, recall at 1 % false-positive rate and the Brier score. All are "
          "pooled over the test stream, so each transaction has equal weight. The Brier score in "
          "particular is not averaged over windows: {n:ps_small_windows} of the 50 windows hold four or "
          "fewer transactions, and a window mean would give each of them the weight of a window with "
          "thousands. For a difference in pooled PR-AUC we report the estimate, a 95 % confidence "
          "interval and a one-sided *p*-value from a paired window-block bootstrap (2,000 resamples of "
          "the 50 windows). Per-window PR-AUC and F1 are compared with one-sided Wilcoxon signed-rank "
          "tests, with the numbers of windows won and lost as effect size, and per-transaction "
          "correctness at *τ* with exact McNemar tests; both are Holm-adjusted over the four baselines."),
    ("p", "**Money at equal friction.** A policy that intervenes more loses less, so comparing each "
          "model's own policy mixes detection quality with friction. For every model we sweep the "
          "log-price *η* of the Bayes rule ({eq:costs1})–({eq:costs2}) over 400 evenly spaced values in "
          "[0, *η*_{max}], with no shift and no labels in any decision, and trace net loss against the share of "
          "transactions that receive Step-Up, Hold or Block. We then read off the lowest loss whose "
          "intervention rate is at most 1 %, 2 %, 3 % or 5 %. As on an ROC curve, choosing that point "
          "uses the test labels, in the same way for every model; the curve itself does not. Savings are "
          "tested with the window-block bootstrap. Costs are *c*_{s} = {n:c_step}, *c*_{h} = "
          "{n:c_hold}, *c*_{b} = {n:c_block} and *β* = {n:beta} (PaySim monetary units); a missed fraud "
          "costs its amount."),
    ("p", "**Reproducibility.** The main runs use seed 42; {sec:seeds_res} repeats them with further "
          "seeds. MG-ECFM ran on a laptop CPU. On PaySim the baselines were trained on a laptop GPU "
          "(GTX 1650, 4 GB), which also ran their nearest-neighbour search (exact, as on the CPU). The detector uses the "
          "repository's reduced-capacity \"fast\" profile; {tab:hyper} lists the main settings. The code, "
          "configuration and scripts that produce every table and figure will be released on acceptance."),
]

HYPER_TABLE = {
    "caption": "Main settings (fast profile)",
    "header": ["Component", "Setting"],
    "rows": [
        ["XGBoost fusion", "120 trees, depth 4, learning rate 0.05, early stop 30, cost-sensitive weights"],
        ["Temporal GraphSAGE", "memory dim 16; hidden 32, output 16; fan-outs (5, 3); 2 epochs"],
        ["Similarity filter", "*ℓ*_{1}, label-aware, linear (hidden dim 0)"],
        ["Denoising autoencoder", "64–32–16, noise std 0.1, genuine traffic only, 5 epochs"],
        ["Calibration", "isotonic on calibration split; tie-break *ε* = 10^{−6}"],
        ["Router", ("*ρ* = 0.03, *γ*_{b} from Proposition 1 with *ε* = 1 (range 0.001–0.03), *γ*_{c} = 0.02, "
                    "*η*_{max} = 20, *θ*_{max} = 4") if HORIZON_RULE else
                   "*ρ* = 0.03, *γ*_{b} = 0.001, *γ*_{c} = 0.02, *η*_{max} = 20, *θ*_{max} = 4"],
        ["Costs", "*c*_{s} = 5, *c*_{h} = 25, *c*_{b} = 150, *β* = 0.1"],
        ["Gate", "*p*_{0} = 0.5, *p*_{1} = 0.8, *q*_{0} = 0.2, *q*_{1} = 0.5, *α* = 0.05, ≤ 2 admissions per rule"],
        ["Opinion screen", "belief ≥ 0.55, uncertainty ≤ 0.35, prior weight 2"],
        ["TD-TPF", "24 h window, decay 0.10 per h, ≤ 6 hops"],
        ["Label delay", "1–14 days (one window in the stream protocol)"],
    ],
    "widths": [1.0, 2.45],
}
