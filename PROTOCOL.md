# PROTOCOL: semeval2027-task12-artemotion28
Version: v1 (set at Khởi động; bump to v2 at Chốt). Frozen: 2026-11-28, against code commit 8e42054.
Source of every rule below: `data/task-repo/README.md` (local clone of github.com/artemotion-28/artemotion-28, read 2026-11-28). The Codabench pages were NOT read; items marked UNVERIFIED must be checked there before submitting.

## Frozen evaluation protocol (changes go in the log below, never silently)
- Primary metric and tie-break:
  - ST1: F1-Macro per language (over emotions present in that language's gold), then unweighted mean over languages. The multimodal run is ranked; the text-only run is scored too, plus the multimodal gain over text-only. Test: 20 languages scored, 18 ranked (>= 50 test captions). Official baseline on dev: multimodal 0.535, text-only 0.550.
  - ST2: log loss in bits per annotator, q clipped to [0.01, 0.99]; mean per (source, target) pair, then over a target's source partners, then over targets with >= 5 partners on >= 3 paintings; lower is better. Baselines on dev: 0.80 blend, 0.88 prior, 1.05 copy.
  - ST3: within-painting Pearson between predictions and observed p_positive across the painting's languages (>= 3 languages, constant gold skipped, constant prediction scores 0), mean over paintings; higher is better. Log loss reported, not ranked. Baselines on dev: 0.45 (language-specific CLIP LR), 0.37 (shared weights), 0.36 (language prior).
  - Tie-break: UNVERIFIED (not stated in the README). Our own rule: ST1 F1-Weighted, ST2 JSD, ST3 log loss.
- Selection data and grouping (group by target / document / painting / scenario, never by row): group by PAINTING (`painting` column; `image_id` is not unique and must never be used). Repeated 5-fold grouped CV on the TRAIN split only (1,572 paintings); see the first change-log entry.
- Dev use: repeated grouped CV on the train split for selection; the official dev (the 86 `val` paintings, model fitted on train only) is a second check only (yes). Dev has only 85 ST3 paintings, so it is noisy; do not select on it.
- Seeds: exploration 3; candidates 5 (42, 123, 2024, 7, 99). Same seeds for every compared arm. Seeds drive fold assignment (CV) and, for ST2, the simulated revealed/hidden split; ST1 and ST3 fits are deterministic given the folds.
- Selection rule: adopt a change only if the mean gain exceeds 1 SD of the reference AND the paired CI excludes 0, on grouped CV and on official dev, same direction. (SD over 3 fold-assignment seeds understates true uncertainty; a painting-level paired bootstrap is the planned CI.)
- Variant budget before Chốt: 8 (count every variant tried, failures included). Used at C0: 7 (ST3 ridge on B/32, on L/14, on both; ST2 shrinkage, ST2 shrinkage with per-target slopes; ST1 text LR, ST1 multimodal LR). Hyper-parameter grids inside a variant (ST3 lambdas 3 points, ST1 C in {1,3} and tau in {0..1}) are disclosed in `runs.csv` but not counted separately. The official ST3 LR and ST2 blend ports are references, not variants.
- Confirmatory hypotheses (at most 3), PROPOSED, to be fixed at Chốt:
  - H1 (ST1): a multimodal run that conditions on the image beats the text-only run of the same family on grouped CV in more than half of the scored languages, and passes the decoy test.
  - H2 (ST2): using every revealed language of the painting beats source-plus-prior blending.
  - H3 (ST3): language-specific image weights beat one shared weight vector.
- Final-submission rule (which system, chosen how, fixed before any test score is seen): PROPOSED. Per subtask, the candidate with the best mean grouped-CV score under the selection rule; refit on train+val for the test phase; ST3 decided before 10 Jan because it locks on 16 Jan 23:59 UTC. The same family produces both ST1 runs.
- Official submission limits for this task: UNVERIFIED (Codabench not read). Known from the README: one zip per subtask competition; ST1 zip must hold `predictions_text.csv` and `predictions_multimodal.csv` covering every id including decoys; ST2/ST3 zip holds `predictions.csv` with every triple/pair exactly once; only the final submission counts in the evaluation phase; ST3 closes 16 Jan 23:59 UTC; ST1/ST2 files released 17 Jan, close 31 Jan. Decoy checks: multimodal real-image wins must exceed wrong-image wins (one-sided McNemar p < 0.05); text-only must label a real row and its decoy identically on >= 99% of pairs. Test = 242 paintings; ST1 and ST2 use different halves; English, Arabic, Chinese are not scored at test. LLM / extra-data guidance: UNVERIFIED ("will be published with the competition platform details"). Do not use annotations of test paintings from the original ArtELingo release.
- Exploratory work is labelled exploratory and gets no p-values. Never use a leaderboard as a dev set.

## Change log (append only)
| Date | What changed | Why | Had results been seen? | Effect on conclusions |
|---|---|---|---|---|
| 2026-11-28 | CV pool is the train split only, not train+dev. | Keeps the official dev a clean second check. | No | Selection sees 1,572 paintings, not 1,658. |
| 2026-11-28 | Before CV, dev was looked at for the ST3 ridge lambdas (16 settings), and for ST1 C in {1,3,10}, image scale in {0,1,2} and tau in {0,0.5,1}. | Smoke test of the code. | Yes (dev) | Final C0 settings were chosen from CV, and the ST1 choice coincides with the best of the dev smoke test, so the dev check for ST1 is not fully independent. |
| 2026-11-28 | ST2 training triples were first built with draws pooled per painting, which let a hidden target of one draw act as a revealed source of another. Fixed with a per-draw id. | Leak found in review. | Yes (CV 0.6618 before, 0.6602 after, same ordering) | None. |
