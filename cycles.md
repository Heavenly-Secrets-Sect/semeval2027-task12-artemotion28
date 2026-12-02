# Cycles: semeval2027-task12-artemotion28
One card per cycle (one hypothesis, one release/round). Append only. The paper's ablation table is built from these.

```
## C<n> · <date> · release <tag>
H: <one sentence> | kill if: <criterion>
Run: <config diff vs C<n-1>>, seeds=<n>, GPU-h=<x> (ledger: <spent>/<envelope>)
Result: dev <metric> mean±CI vs baseline <b> and vs best-so-far <c>
Why: <1-2 lines: error slice or critic finding; write "unexplained" if so>
Decision: continue | pivot | park | promote   -> next H: <one line>
Needs user: none | <exact question>
```

## C0 · 2026-11-28 · release none (local Mac, no GPU)
H: floors built from frozen CLIP, TF-IDF and shrinkage reproduce the official baselines on dev and give valid zips for ST1 (both runs), ST2, ST3. | kill if: an official number cannot be reproduced within 0.01, or a zip fails validation or the decoy check
Run: first cycle; configs/C0_floor.json; seeds=3 (42, 123, 2024; 5-fold grouped CV by painting on train), GPU-h=0 (ledger: 0/envelope not set)
Result (CV mean±SD over seeds | official dev | official baseline, dev):
- ST3 contrast: 0.4422±0.0006 | 0.4488 | 0.448 (our port of the official LR: 0.4355±0.0004 CV, 0.4485 dev). Log loss dev 0.762 vs 0.750 (ours is worse).
- ST2 log loss: 0.6602±0.0070 | 0.7267±0.0011 over 3 sim seeds | 0.795 (port: 0.7522±0.0019 CV, 0.7954 dev)
- ST1 F1-Macro text-only: 0.5514±0.0003 | 0.5592 | 0.550 (not reproduced; stand-in starter-kit SVM 0.5306)
- ST1 F1-Macro multimodal: 0.5532±0.0003 | 0.5645 | 0.535 (starter-kit SVM+CLIP 0.5291). Decoys on dev: real wins 684 vs wrong 391, p=1.6e-19; text agreement 100%. Multimodal gain over text: +0.0018 CV, +0.0053 dev, inside noise.
Why: ST2 gain comes from using all revealed languages as anomalies against language priors. ST3 gain over the official LR is CV-only (+0.0067) and absent on dev. ST1 multimodal changes labels with the image (F1 drops 0.046 with wrong images) but adds almost nothing over text: unexplained.
Decision: continue -> next H: fine-tuned XLM-R+image beats the TF-IDF floor on grouped CV (ST1), and L/14+B/32 features plus a painting-level paired bootstrap confirm the ST3 gain.
Needs user: none

## C1 · 2026-12-03 · release pending (night round, stage c1_night, 2 sessions)
H: fine-tuned XLM-R (language-conditioned head) beats the 0.5514 TF-IDF floor on 5-fold grouped CV by more than 1 seed SD, and adding a frozen CLIP image branch with language-conditioned FiLM fusion beats the 0.5532 multimodal floor while passing the decoy gate. | kill if: fine-tuned XLM-R text-only (base, tau 0.5) does not beat 0.5514 by more than 1 seed SD (SD over seeds 42/123/2024, never below the floor SD 0.0003) on grouped CV -> park fine-tuning, keep the floors and do the ST3 painting-level bootstrap.
Run: ST1 only; arms text_base, mm_base (xlm-roberta-base, 3 epochs, bs 64, lr 3e-5, max_len 64, fp16), text_large (xlm-roberta-large, seed 42 only, gradient checkpointing, budget-gated, skipped if the kill check fires); 5-fold grouped CV by painting on train, seeds 42/123/2024 (same folds as C0); per-language logit adjustment with the fit-set prior, tau frozen at 0.5 (all taus logged); then final fits on train (dev second check) and, once phase_inputs/test exists, train+val; candidate ST1 zip (both runs) built in session 2. ST2/ST3 stay at the C0 floors (not run).
Plan: session 1 = text_base CV (15 jobs over 2 GPUs) + kill check + final text fits + text_large; session 2 = mm_base CV + final mm and text fits + candidate zip. Planned wall time about 3-4 h per session (unmeasured), about 7 session-h in total (about 14 T4-GPU-h); each session has a smoke gate and respects BUDGET_HOURS=8.
Result: pending
Decision: pending
Needs user: Codabench submission limits, tie-break and LLM/extra-data rules are still unverified (see STATUS.md).
