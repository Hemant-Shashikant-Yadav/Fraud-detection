# Prompt: refine the MG-ECFM conference paper

Copy everything below the line into a fresh Claude chat, opened in the root of the Fraud-detection repository.

---

You are helping me turn a first-draft research paper into a submission-ready IEEE conference paper. Work carefully and slowly. Correctness matters more than speed. I would rather have a slightly shorter paper with every claim backed by evidence than a polished paper with one wrong number or one invented reference.

## 1. Background

- **Project:** MG-ECFM, "Martingale-Gated Epistemic-Conformal Fraud Mitigation". It is an M.Tech dissertation project at Annasaheb Dange College of Engineering & Technology, Ashta. The authors are Shradha Vijay Kolekar (student) and Dr. Anisa B. Shikalgar (guide).
- **The code and all experiment outputs are in this repository.** Start with `README.md`, `reports/COMPARISON_WITH_PRIOR_WORK.md`, `reports/paper_tables.md`, and the `*_EXPLAINED.md` file next to every module in `src/` and `experiments/`.
- **The two files in `paper/`:**
  - `paper/Full-Paper-template.docx`: the official IEEE conference template. **The final paper must be built in this template** so that its styles, margins, columns and headings are exactly IEEE's.
  - `paper/MG_ECFM_IEEE_Conference_Paper.docx`: the first draft (4 pages). Its red "[Author note: …]" paragraphs list known problems. Use it as the starting content, not as the final form.
- **Target venue:** an IEEE conference in India whose proceedings go to IEEE Xplore and are indexed in Scopus. The first choice is IEEE DICON 2027 (IEEE Delhi Section; paper deadline 21 Dec 2026, decision 15 Jan 2027). The backup is the Springer CSOC 2027 (deadline 20 Dec 2026). Before you start writing, ask me for:
  - the page limit (assume 6 pages if I don't know),
  - whether review is double-blind (if yes, remove author names, affiliations and identifying text),
  - the authors' email addresses.

## 2. Hard rules (never break these)

1. **No invented numbers.** Every number in the paper must come from a file in `reports/` or from an experiment you run in this session. Keep a "claim → source file" table as you write (see deliverables).
2. **No invented references.** Check every reference with a web search against the publisher's page or DOI before you use it. Use only papers you have confirmed exist, with correct authors, title, venue and year. If you cannot confirm one, leave it out and tell me. In particular, the draft's references [3] Alarfaj & Shahzadi (IEEE Access 2025), [5] Nayak & Bushara (IEEE Access 2026) and [6] Menezes & Filho (2025) still need checking. The baseline source files in `src/baselines/` contain partial citations to start from.
3. **Honest claims.** Never write "guaranteed", "state of the art on all metrics" or similar unless the data shows it. Report the results that are not significant too: the per-window Wilcoxon results, the McNemar test against BP4, and the router going over its budget. Reviewers trust a paper that states its limits.
4. **Original wording.** Don't copy sentences from the README, the dissertation report PDF in `reports/`, or the cited papers. Conferences check similarity with iThenticate, usually requiring under 15–20%, and the dissertation report may already be in plagiarism databases.
5. **Clean template.** Remove all IEEE template guidance text and all red author notes from the final file. IEEE says that leftover template text can stop a paper being published.
6. **No mention of earlier rejections.** `COMPARISON_WITH_PRIOR_WORK.md` mentions an earlier version that was desk-rejected. Don't mention that in the paper.

## 3. Problems I already know about in the draft (fix all of them)

1. **Fig. 1 is out of date.** `reports/deck_charts/pooled_pr_roc_curves.png` shows MG-ECFM AP = 0.571 from before the isotonic tie-break, but Table I says PR-AUC 0.593. Regenerate it with `python reports/generate_paper_figures.py`, or rebuild it from the prediction files, and check that the numbers match the table.
2. **The recovery row in the ablation is identical to the row without recovery** (Table III: "Full MG-ECFM (+ recovery)" equals "adaptive CS-ACRC"). Read `experiments/run_ablation_study.py` and `src/recovery/` to find out why. Then either fix the experiment or report TD-TPF recovery separately (value recovered within 24 h, number of mule hops traced; see `reports/deck_charts/tdtpf_recovery.png`).
3. **Only one dataset.** All results use one seeded 2M-row PaySim sample on the "fast" profile. The pipeline also supports IEEE-CIS and AMLSim (`configs/project_config.json`, `scripts/download_datasets.py`). Two things to try, if the data and compute are available here:
   - run the drift evaluation on IEEE-CIS (and AMLSim if possible),
   - re-run PaySim with `--profile full`.

   Results on a second dataset are the single biggest thing that would raise acceptance odds. If you can't run them, explain why to me and put the reason in the Limitations section. Don't fake them.
4. **Brier score.** Table 2 in `reports/paper_tables.md` averages Brier over windows, and some windows hold only 1–4 rows, so MG-ECFM looks badly calibrated. Use the pooled (per-transaction) Brier score and say so in the table note. Section 3.2 of `COMPARISON_WITH_PRIOR_WORK.md` explains why.
5. **The router went over its budget:** 4.6% interventions against a 3% target. Keep the honest explanation (the fraud rate doubled in the test period; the guarantee is long-run). If it is cheap to do, also show what happens with a larger dual step size or a warm start. Choose that setting on the operating split only, never on the test split.

## 4. What the paper is missing (add these, within the page limit)

Add them in order of value, and drop the lowest items if space runs out:

1. **An architecture figure.** One clear diagram of the whole pipeline: causal ledger → detector (temporal GraphSAGE + similarity filter, DAE residual, XGBoost fusion, isotonic calibration) → budgeted CS-ACRC router (Approve / Step-Up / Hold / Block) → delayed-label queue → Subjective-Logic screen → martingale admission/rollback gate → versioned rule store → TD-TPF recovery. Make it as a vector-quality image, 300 dpi PNG or better, that reads at single-column width.
2. **A clear novelty statement and a comparison table.** Compare against related work on these features: graph-based, calibrated, conformal or risk-controlled decisions, multi-action routing under a budget, anytime-valid rule-base control, poisoning robustness, post-incident recovery. Use ✓/✗ only where the cited paper really does it, and check each one.
3. **Algorithm boxes.** One for the budgeted router (per-transaction decision plus the online updates of ν and θ). One for the admission/rollback gate. Write them as IEEE-style pseudocode with numbered lines.
4. **A formal guarantee.** State the Ville-inequality bound as a proposition, with its assumptions written out: conditionally independent outcomes and a predictable bet. Add a short proof sketch or cite the right source. Do the same for the long-run budget bound of the router, if you can state it correctly.
5. **A threat model.** In one paragraph, say what the attacker can do (submit or influence candidate rules; poisoned, Sybil, stale or conflicting rules) and what they cannot do.
6. **Latency.** Payments must be decided in milliseconds, so report scoring latency per transaction. Use the numbers in `reports/paper_tables.md` Table 2, and profile the single-transaction path if you can. Name the hardware.
7. **Reproducibility.** Add a short paragraph and a compact table with the key hyperparameters from `configs/hyperparams.json` and the settings chosen on the operating split. Add a code-availability sentence, but ask me first whether the repository can be made public.
8. **Better figures.** Pick the best 3–5 for the page limit from `reports/deck_charts/`, after checking each one is up to date:
   - the money lost at equal intervention rate, as a cost curve built from the Section 5.3 numbers,
   - `drift_pr_auc_windows.png` (performance across the drift windows),
   - `action_mix.png`,
   - `paired_difference_ci.png` (bootstrap confidence intervals),
   - `martingale_wealth.png` or `ville_bound.png`.

   Every figure must be readable in black-and-white print, use the same colours for the same models, label its axes with units, and be referred to in the text. Regenerate figures with Python (matplotlib) from the CSV/JSON files, not by editing images.
9. **Motivation with one verified statistic** about digital-payment fraud in India, such as UPI fraud cases or losses from an official RBI or NPCI source. Verify it with a web search, cite it, and skip it if you can't verify it.
10. **Related work with 3–6 recent papers (2024–2026)** on graph fraud detection, conformal prediction for fraud, and e-values or anytime-valid inference. Check every one.

## 5. Writing quality

- **Title:** 12–15 words. Keep "martingale" and "conformal", and name the application.
- **Abstract:** 150–250 words. Cover the problem, the method and the 2–3 strongest numerical results. No citations or symbols.
- **Contributions:** 3–5 numbered points at the end of the introduction, each one checkable from a section or table.
- Use the same name for each thing everywhere (MG-ECFM, CS-ACRC, BP1–BP4). Define every symbol once. Number the equations. Refer to every table and figure in the text before it appears.
- **Statistics:** for each comparison, give the effect size and confidence interval, not only the p-value, and say which test you used.
- **Discussion:** explain why the method wins, for example calibration plus amount-aware routing. Also say where it doesn't win: per-window PR-AUC tests, precision against BP4.
- Write in IEEE style: consistent British or American English, short clear sentences, and no marketing words like "novel", "revolutionary" or "seamless".

## 6. How to work

1. **Read first.** Read the repository files named above, the draft and the template. Then write me a short plan: the section outline with a page budget per section, the list of figures and tables, the experiments you intend to run, and the open questions. **Wait for my OK before you write the paper.**
2. **Run experiments next,** before writing the results section. If a new run changes a number, update every place it appears.
3. **Build the paper inside `paper/Full-Paper-template.docx`.** Don't make a new document from scratch. Use the template's own styles for the title, authors, abstract, headings, body text, equations, figure and table captions, and references.
4. **Check the output.** Convert the .docx to PDF, look at every page as an image, and check:
   - the page count against the limit,
   - no overflowing tables or equations,
   - figures readable at print size,
   - captions in the right place (tables above, figures below),
   - reference numbering in order of first citation.
5. **Run the checklist in Section 7 before you call it done.**

## 7. Deliverables

1. `paper/MG_ECFM_<Conference>_Final.docx`, plus a PDF export, within the page limit.
2. `paper/figures/`: every figure as a 300-dpi PNG, plus the script that makes it.
3. `paper/CLAIMS_TRACE.md`: every number in the paper, with the file (and row or field) it comes from.
4. `paper/REFERENCES_VERIFIED.md`: each reference with the URL or DOI you used to confirm it.
5. `paper/CHANGES.md`: what changed from the draft and why. Also list any items from Sections 3–4 you couldn't do, and the reason.
6. `paper/SUBMISSION_CHECKLIST.md`, ticked off:
   - [ ] page limit met
   - [ ] blind review handled
   - [ ] template text removed
   - [ ] all figures cited in the text
   - [ ] references verified
   - [ ] no number without a source
   - [ ] similarity risk reviewed
   - [ ] IEEE PDF eXpress check still to do at camera-ready
   - [ ] copyright form still to do at camera-ready

## 8. Your own judgement

Beyond this list, act as a strict reviewer at an IEEE conference. Before you finish, write the three strongest reviewer objections you would raise against the paper. Fix each one in the paper, or note it in `CHANGES.md` with why it can't be fixed now. If you think a result is too weak to claim, tell me rather than writing around it. If you notice that something in the code contradicts what the paper says, stop and show me.
