# STATUS: semeval2027-task12-artemotion28
Last updated: 2026-12-03 (C1 ingested; c2-r2 CANCELLED by the Kaggle timeout with no output, fix list below). Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 12: ArtEmotion-28: https://github.com/artemotion-28/artemotion-28
- Platform: Codabench 18466 (ST1), 18467 (ST2), 18468 (ST3); ONE account per team, roster frozen when evaluation starts; upload a zip of prediction CSVs (both ST1 runs required)
- Data: git clone of artemotion-28/artemotion-28 into data/task-repo (gitignored, ~130 MB): annotations CC BY 4.0; images are third-party WikiArt works, never commit them. 1,658 paintings, 173,745 annotations, 28 languages; test 242 paintings
- Metric: ST1 per-language F1-macro averaged (text-only and multimodal runs); ST2 log loss in bits per annotator; ST3 within-painting Pearson contrast. Decoy gate: real-image wins must beat wrong-image wins (one-sided McNemar p<0.05); text-only run must label a real row and its decoy identically >=99%.
- Rules: One account per team; participants may be in only one team (exceptions need prior approval before evaluation); membership frozen once evaluation starts; only the final submission in the evaluation phase counts; a system description paper is REQUIRED for the official ranking and each team is expected to review another team's paper; consent to public release of scores. External resources must be cited. Submission limits and tie-break not read.
- Dates: ST1 (Codabench 18466): development until 16 Jan 07:00 GMT+7, evaluation 17 Jan 13:00 to 1 Feb 13:00 GMT+7. The task page says ST3 test is released 10 Jan and closes 16 Jan 23:59 UTC (check 18468). Paper in February (tentative).

## Current state
- Phase: Khởi động (C0 and C1 done; C2 prepared, waiting for the release OK)
- C0 done on Mac. Official ST2/ST3 baselines reproduced with our scorer; ST1 official baseline not reproduced (needs ~4.8 GPU-h). Image changes labels but the multimodal gain over text-only is noise (+0.002 CV). ST3 gain over official LR is +0.007 CV, 0 on dev. Dev was looked at for some hyperparameters before CV selection (logged in PROTOCOL.md).
- Numbers: C0 grouped CV (5-fold by painting, 3 seeds) | dev: ST1 text F1 .5514 | .5592 (official baseline .550); ST1 multimodal .5532 | .5645 (official .535); ST2 log loss .6602 | .7267 (official .795); ST3 contrast .4422 | .4488 (official .448). Decoy check on dev: 684 vs 391 (p=1.6e-19).

## Next step
- C1 (release c1-night-001, commit 40efbea) is ingested: kill criterion fired, fine-tuning of text-only XLM-R parked. Grouped CV tau 0.5, mean±SD over 3 seeds: text_base 0.5293±0.0012 (floor 0.5514), mm_base 0.5435±0.0012 (floor 0.5532); mm beats text by +0.0142 (25/28 languages) but both are below the floors. Dev (train-only fits): text 0.5366, mm 0.5605 vs floors 0.5592 / 0.5645. Decoy gate passes (dev 654 vs 385, p=3e-17; text agreement 1.0). Cost: 9.0 h wall, about 18 T4-GPU-h (planned about 14). See cycles.md C1.
- Session 2's "text_base missing" in report_cv.json is a reporting artefact (text CV is in session 1's zip); its mm CV, dev finals and candidate zip are valid but below the floors, so not a submission candidate.
- C2 prepared locally (commit on main, NOT pushed or released): stage `c2_night`, one session, 7.5 h budget, est. 5.5 h wall (about 11 T4-GPU-h). Corrected fine-tune (lr 1e-5; 2e-5 exploratory; 2 epochs; early stopping on an inner grouped validation split; held-out loss per epoch; text-only and multimodal in the same session, 3 seeds) + OOF blend with the TF-IDF+CLIP floor; the kill rule and the per-arm pilot rule are computed inside the session (decisions.json, KILL_VERDICT.txt). Card and numbers: cycles.md C2.
- Zero-GPU results already in hand (C2 card): ST3 gain over the official LR, painting-level paired bootstrap, CV +0.0067 [0.0025, 0.0112] (1496 paintings), dev +0.0003 [-0.029, 0.029] (82 paintings); C1 fine-tunes: held-out NLL mm 1.004 / text 1.030; 3-seed ensemble of mm_base 0.5560 vs floor 0.5532 (exploratory, no SD; dev ensemble still below the floor); nested blend mm x text fine-tunes 0.5501. The blend with the floor itself needs the floor OOF (not stored): CPU step, first in the session, or locally with the user's OK.
- Needs the user: release OK for c2_night; OK to run the floor OOF locally (CPU about 10 min); Codabench rules below. Freeze ST3 before 16 Jan.
- ST2/ST3 stay at the C0 floors.

## Open questions and unverified items (for the user, from Codabench 18466/18467/18468)
- **Unverified**, please read and tell me: (1) maximum submissions per day and in total, in development and in evaluation, per subtask; (2) tie-break rule; (3) is using pretrained LLMs/VLMs, extra data (other emotion corpora, translation models) allowed, and must it be declared; (4) ST3 exact deadline and whether the ST3 test file appears before 10 Jan; (5) is the ST1 multimodal run excluded from ranking if the decoy gate fails; (6) the one team account to register.
- PROTOCOL.md final-submission rules are not frozen beyond what is already there.

## c2-night-001 failed at the smoke gate (2026-12-03)
The mm smoke arm died after 89 s in `wrong_images` (`rng.integers(1, 1)`: the smoke test slice held a single painting). Text arm and the C1 gate had passed. Fixed: the smoke slice now takes 6 rows from each of 2 paintings, and `wrong_images` raises a clear error for fewer than 2 paintings (unit test added). Needs a new commit + release to rerun; nothing else was run, so no cycle numbers are affected.

## c2-r2 cancelled by the Kaggle timeout, no output (2026-12-03)
Round c2-r2 (commit afaa4a8, stage c2_night, 1 session, budget_hours 7.5 -> Kaggle sessionTimeoutSeconds = 7.5 h + 1800 s = 8.0 h, bot kaggle-round.js:71) shows CANCELLED after 8.34 h. `fetch-results.mjs afaa4a8 --list`: s1 v1 cancelled, no output files. No numbers, no pilot decisions, no session.log: everything lived in /kaggle/temp/work and is zipped only at the end (run_kaggle.sh:118); the EXIT trap (run_kaggle.sh:14-21) zips only on a non-zero exit, and a Kaggle kill runs no trap. The exact stall point cannot be seen. The cause is in the design: the 7.5 h budget only decides when a new job may start. Nothing sets an absolute deadline, and 0.5 h between the budget and the Kaggle limit was the only safety margin:
- `ft.can_start` (ft.py:56-59; c2.py:294) is checked only between jobs. Its time estimate is 1.2 x the longest *successful* job (c2.py:151-158, read from cv/*/*.json); a failed job records no `secs` (c2.py:271-274), so if jobs fail late the estimate stays 0 and jobs keep starting until 6.9 h.
- No time limit on a job (train_eval c2.py:195-232), on a GPU worker (`p.wait()` c2.py:479-480), on the night process, or on the second report (run_kaggle.sh:110). A hung worker stalls the session indefinitely.
- `wait_floor` blocks the GPUs for up to 45 min (c2.py:522); the floor job has its own 3.5 h timeout (run_kaggle.sh:107) and `wait` (run_kaggle.sh:109) waits for it.
- SESSION_T0 is set in run_kaggle.sh:10, after Kaggle boot and the launcher clone, so the script's clock starts later than Kaggle's timer.
Fix list for the builder (no code changed here): see cycles.md C2, round 2. Needs a new commit + release; C2 Result stays pending.
