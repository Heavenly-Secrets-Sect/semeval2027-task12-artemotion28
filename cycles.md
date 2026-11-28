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
