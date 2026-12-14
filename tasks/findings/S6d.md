# S6d: validation run, acceptance criteria status

Date: 2026-12-14. Branch `wave14/s6d`. Writing only: no code change, no tuning, no reruns. Numbers come from the existing runs: `F:/transcriber-2/style/s6a/summary.json`, `F:/transcriber-2/out/s6c/mutations.md`, `F:/transcriber-2/out/s6c/report.md`.

| AC | Result | Numbers | What was done about failures |
|---|---|---|---|
| AC-S2 rules hold on test | pass/fail not stated per rule; "each failing rule is demoted with its reason" | S6a: 635 rules; 351 pass, 167 demote, 117 no test data. 33 test songs, 31 gate-passed (noisy) | The 167 demotions are already applied in `complete.yaml` (S4d). 117 rules have no test data and are untested. |
| AC-S3 false positives | same run as AC-S2 | same counts: 351 pass, 167 demote, 117 no test data (of 635) | Same as AC-S2: each failing rule is demoted with its reason. Rules with no test data are untested. |
| AC-S4 mutation test | PASS | 45/45 published (error, warning), 567/567 mined, 25/25 scan-chart pairs | None needed. |
| AC-S6 priors make a difference | **FAIL** | 16 songs, all in STRUM training data (3 artists). 4 of 6 checks hold. f1_holds fails: drums (-0.0140) and guitar (-0.0107) drop more than 0.01 at 50 ms. diversity_priors fails: guitar (CI low 0.187) and bass (CI low 0.286). Distance improves: 0.0252 [0.0131, 0.0370]. | Not a per-rule check, so nothing is demoted. Decision for Aaron (checkpoint packet, decision S6): a) no priors on STRUM charts for now; b) priors on bass only; c) redesign the post-processor. |

## Notes

- AC-S2/S3 pass only in the sense the plan uses: each failing rule is demoted with its reason. S6a had 31 gate-passed test songs, so the evidence is noisy. Do not read these rows as a pass beyond that.
- AC-S6 detail (six checks, distance and F1 tables, the criteria from code) is in `tasks/findings/S6c.md`, section 4.
- AC-S6 is the only failing criterion for this run.
