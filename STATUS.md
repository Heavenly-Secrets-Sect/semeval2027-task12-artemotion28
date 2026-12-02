# STATUS: semeval2027-task12-artemotion28
Last updated: 2026-12-03. Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 12: ArtEmotion-28: https://github.com/artemotion-28/artemotion-28
- Platform: Codabench 18466 (ST1), 18467 (ST2), 18468 (ST3); ONE account per team, roster frozen when evaluation starts; upload a zip of prediction CSVs (both ST1 runs required)
- Data: git clone of artemotion-28/artemotion-28 into data/task-repo (gitignored, ~130 MB): annotations CC BY 4.0; images are third-party WikiArt works, never commit them. 1,658 paintings, 173,745 annotations, 28 languages; test 242 paintings
- Metric: ST1 per-language F1-macro averaged (text-only and multimodal runs); ST2 log loss in bits per annotator; ST3 within-painting Pearson contrast. Decoy gate: real-image wins must beat wrong-image wins (one-sided McNemar p<0.05); text-only run must label a real row and its decoy identically >=99%.
- Rules: One account per team; participants may be in only one team (exceptions need prior approval before evaluation); membership frozen once evaluation starts; only the final submission in the evaluation phase counts; a system description paper is REQUIRED for the official ranking and each team is expected to review another team's paper; consent to public release of scores. External resources must be cited. Submission limits and tie-break not read.
- Dates: ST1 (Codabench 18466): development until 16 Jan 07:00 GMT+7, evaluation 17 Jan 13:00 to 1 Feb 13:00 GMT+7. The task page says ST3 test is released 10 Jan and closes 16 Jan 23:59 UTC (check 18468). Paper in February (tentative).

## Current state
- Phase: Khởi động (C0 done)
- C0 done on Mac. Official ST2/ST3 baselines reproduced with our scorer; ST1 official baseline not reproduced (needs ~4.8 GPU-h). Image changes labels but the multimodal gain over text-only is noise (+0.002 CV). ST3 gain over official LR is +0.007 CV, 0 on dev. Dev was looked at for some hyperparameters before CV selection (logged in PROTOCOL.md).
- Numbers: C0 grouped CV (5-fold by painting, 3 seeds) | dev: ST1 text F1 .5514 | .5592 (official baseline .550); ST1 multimodal .5532 | .5645 (official .535); ST2 log loss .6602 | .7267 (official .795); ST3 contrast .4422 | .4488 (official .448). Decoy check on dev: 684 vs 391 (p=1.6e-19).

## Next step
- C1 night round is PREPARED, not run (stage `c1_night`, 2 Kaggle sessions, kaggle-run.yml set; the Kaggle pipeline has never run, so each session starts with a smoke gate). Session 1: text-only XLM-R CV + kill check; session 2: text + frozen CLIP fusion CV + candidate dev ST1 zip. Release only after an independent check. Code: src/artemotion/ft.py, tests/test_ft.py.
- After the results: ingest report_cv.json into runs.csv and the C1 card; if the kill criterion fires, park fine-tuning and do the zero-GPU painting-level bootstrap of the ST3 gain. Freeze ST3 before 16 Jan.
- ST2/ST3 stay at the C0 floors (a fine-tuned encoder for them was judged not cheap enough for this round).

## Open questions and unverified items (for the user, from Codabench 18466/18467/18468)
- **Unverified**, please read and tell me: (1) maximum submissions per day and in total, in development and in evaluation, per subtask; (2) tie-break rule; (3) is using pretrained LLMs/VLMs, extra data (other emotion corpora, translation models) allowed, and must it be declared; (4) ST3 exact deadline and whether the ST3 test file appears before 10 Jan; (5) is the ST1 multimodal run excluded from ranking if the decoy gate fails; (6) the one team account to register.
- PROTOCOL.md final-submission rules are not frozen beyond what is already there.
