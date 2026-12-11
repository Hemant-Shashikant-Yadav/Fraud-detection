# Submission checklist: MG-ECFM, IEEE DICON 2027

File: `paper/MG_ECFM_DICON2027_Final.docx` / `.pdf` (build: `python paper/build/build_paper.py`, then `paper/build/docx_to_pdf.ps1`).

| # | Item | Status | Notes |
|:--|:---|:---:|:---|
| 1 | Page limit (8 pages) | ✅ | 8 pages, A4, two columns, including references. |
| 2 | Blind review | ✅ n/a | Not blind (author decision); author names and affiliation shown. |
| 3 | Template guidance text removed | ✅ | Sub-title note, body guidance, sample figure/table text and red notes removed by `PaperBuilder.clear_body()`; checked on every rendered page. |
| 4 | Author e-mails | ❌ | "[email address]" placeholders: fill in `paper/build/content_method.py` → `AUTHORS`, rebuild. |
| 5 | Every figure and table cited before it appears | ✅ | Enforced by `build_paper.resolve()` (build fails otherwise). Figs. 1–4, Tables I–VIII, Algorithms 1–2. |
| 6 | Figures readable in B/W, 300 dpi, axis units | ✅ | `paper/figures/*.png` (300 dpi) + PDF; distinct line styles and markers per model. |
| 7 | Equations numbered | ✅ | (1)–(6). |
| 8 | References verified | ✅ | 19 references, all checked (IEEE-CIS dataset added 2026-12-07) (`paper/REFERENCES_VERIFIED.md`); numbered by first citation; every reference cited (enforced by the build). |
| 9 | No number without a source | ✅ | `paper/CLAIMS_TRACE.md` (generated); direction checks in `paper_numbers.check_claims()`. |
| 10 | Non-significant results reported | ✅ | Nothing significant vs BP4 (PR-AUC CI, savings, McNemar p = 1.00); per-window Wilcoxon vs BP1–BP3; no savings significant at 2 %/3 %; IEEE-CIS PR-AUC lowest; router over budget (4.7 % vs 3 %) and the cost of fixing it. |
| 11 | No marketing words / over-claims | ✅ | No "guaranteed", "state of the art on all metrics", "novel"; guarantees stated as propositions with assumptions. |
| 12 | No mention of earlier submissions or rejections | ✅ | |
| 13 | Similarity risk reviewed | ⚠️ | All prose newly written; run the conference's iThenticate check (target < 15–20 %). Highest-risk passages: standard definitions (Ville's inequality, related-work summaries). |
| 14 | Second dataset | ✅ | IEEE-CIS, Section VI-F, Table VIII (first 250,000 transactions). |
| 15 | Results from the newest code state | ✅ | Re-run of 2026-12-06/07 in `reports/paper_runs/`. |
| 16 | Hardware named for latency | ✅ | AMD Ryzen 5 5600H, single-transaction profile (Section VI-F, Latency). |
| 17 | Copyright line in first-page footer | ⏳ camera-ready | Replace the template's "XXX-X-XXXX-XXXX-X/XX/$XX.00 ©20XX IEEE". |
| 18 | IEEE PDF eXpress check | ⏳ camera-ready | Convert/validate the final PDF with the conference's PDF eXpress ID. |
| 19 | IEEE copyright form (eCF) | ⏳ camera-ready | Submit after acceptance. |
| 20 | Code availability | ✅ | "will be released on acceptance" (Setup, Reproducibility). |

- [ ] (v2) Optional: re-measure latency with a v2 saved service (`--save-service`), then rerun `paper/experiments/latency_profile.py`.
