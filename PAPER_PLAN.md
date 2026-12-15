# PAPER PLAN: semeval2027-task12-artemotion28
Written 2026-12-03, before any C2 result is known (c2-r2 is running). Fixing the framing now acts like pre-registration:
anything decided after c2-r2 or after the test scores must be logged in `PROTOCOL.md` and labelled exploratory.
Sources: STATUS.md, PROTOCOL.md (v1 and its change log), cycles.md (C0-C2), runs.csv, rounds.csv, RESEARCH.md, the task README
(`data/task-repo/README.md`, local clone), hub ROUNDS.md and KAGGLE-RUNBOOK.md.

## 1. Task
ArtEmotion-28 is built on ArtELingo-28 (WikiArt paintings with emotion captions from native speakers of 28 languages; 1,658
public paintings, 173,745 annotations; test = 242 paintings). **ST1**: given a painting and a caption in one language, predict
1 of 8 emotions. Score = F1-Macro per language, averaged over languages. Two runs are required: a text-only run and a
multimodal run (only the multimodal run is ranked). A decoy gate applies: each test caption also appears with a wrong image,
the multimodal run must win more often with the real image (one-sided McNemar test, p<0.05), and the text-only run must give
the real row and its decoy the same label at least 99% of the time. **ST2**: given the positive share of the revealed
languages of a painting, predict the positive share of a hidden target language. Score = log loss in bits per annotator
(lower is better). **ST3**: from the image only, predict the positive share in each language. Score = within-painting Pearson
"contrast" across languages. ST3 locks on 16 Jan 2027 (23:59 UTC); ST1 and ST2 run 17-31 Jan. One account per team. A system
paper is required to appear in the ranking. **We enter all three subtasks** (ST2 and ST3 are cheap, and they are where our
light models are strongest).

## 2. Paper type
**Primary: PARADIGM COMPARISON on ST1, with REUSE (strong light models) on ST2/ST3 and an analysis of when the image helps.**
Why:
- The evidence so far does not support PROPOSE. Fine-tuned XLM-R is below the light floors (text 0.5293 vs 0.5514; mm 0.5435
  vs 0.5532), and no new component has beaten a baseline by more than 1 SD on both CV and dev.
- The organisers name the central question themselves ("make the image help"; every team's multimodal gain is reported).
- A comparison of paradigms on the same protocol yields a paper whether the fine-tune wins or loses.
- ST2 (0.727 vs 0.795 official on dev) and ST3 (+0.0067 CV, CI excludes 0) are clean reuse results with small, explainable
  modelling choices.

**Fallback (if c2-r2 and c3-r1 add nothing): pure REUSE.** "Light frozen-feature models are hard to beat on ArtEmotion-28."
This uses the C0 floors as the submitted systems, C1/C2 as documented negative results, the per-language image-gain analysis
from C1, and the ST2/ST3 ablations. All of these inputs are DONE or zero-GPU, so the fallback needs no further GPU time.

**Optional proposed tweak (promoted only under the selection rule):** a log-linear OOF blend of the fine-tuned multimodal
encoder with the TF-IDF+CLIP floor. It becomes "the system" only if it beats the mm floor by more than 1 SD with a paired CI
that excludes 0. Otherwise it is reported as an analysis row.

**Update 2026-12-04 (after c2-r3 / c3-r1, results seen):** the pre-registered H1b holds: every dense model is below the TF-IDF floor alone, yet the nested OOF blends beat the floors by +.02-.03 (5 seeds, bootstrap CI > 0), so the paper becomes PARADIGM COMPARISON + COMPLEMENTARITY ("sparse and dense views are complementary; neither fine-tuning nor the image is what helps"). The 3-way blend is exploratory until c4-r1 confirms it. H2a (image helps) is weak: +.003 at most once blended.

**Working title:** "*<Team>* at SemEval-2027 Task 12: Light Frozen-Feature Models vs. Fine-Tuned Encoders, and When the
Painting Helps across 28 Languages"

## 3. Research questions, hypotheses, contributions
- **RQ1 (paradigms, ST1). Does fine-tuning a multilingual encoder beat a classical model on frozen features, and do the two
  combine?** Table: main ST1 rows.
  - H1a: fine-tuned XLM-R-base does not beat the TF-IDF floor on text-only (C1: -0.022; to be confirmed by the corrected
    fine-tune in c2-r2).
  - H1b: the fine-tune and the floor are complementary, so their nested OOF blend beats the mm floor by more than 1 SD.
- **RQ2 (image, ST1). When does the image help: in which paradigm, and in which languages?** Table: mm minus text per
  paradigm and per language, plus the decoy margins.
  - H2a (= PROTOCOL H1): in the fine-tuned paradigm, mm beats text in more than half of the scored languages and passes the
    decoy gate. C1 gives +0.014 in 25 of 28 languages, while the floor's concatenation gives only +0.002.
  - H2b: the image gain is larger for low-resource languages. In C1 the largest gains are in Emakhuwa, Igbo, IsiXhosa and
    Kinyarwanda. This pattern was observed post hoc, so it stays EXPLORATORY unless the fresh c2-r2 seeds reproduce the
    rank correlation.
- **RQ3 (cross-cultural structure, ST2/ST3). Do models that represent language-specific structure beat pooled ones?**
  Table: ST2 and ST3 ablations.
  - H3a (= PROTOCOL H2): using all revealed languages as anomalies against the language priors beats blending the source
    with a prior. DONE: 0.6602 vs 0.7522 CV.
  - H3b (= PROTOCOL H3): language-specific image weights beat one shared weight vector. Shared-only ablation is TODO (CPU).
- **Contributions**
  - Light, reproducible systems for all three subtasks that beat or match the official baselines (ST2 by about 0.07 bits on
    dev).
  - A paradigm comparison on one grouped-CV protocol (sparse classical, frozen dense encoder, full fine-tune, blend), with
    cost in GPU-h.
  - A per-language analysis of the multimodal gain and the decoy margins, for the organisers' "make the image help"
    question.
  - An honest protocol: painting-grouped CV, a painting-level paired bootstrap, and the variant budget disclosed.

## 4. Related work positioning
- ArtEmis (Achlioptas et al., CVPR 2021, https://arxiv.org/abs/2101.07396), ArtELingo (Mohamed et al., EMNLP 2022,
  https://aclanthology.org/2022.emnlp-main.600 [id not re-verified]) and ArtELingo-28 (Mohamed et al., EMNLP 2024,
  https://aclanthology.org/2024.emnlp-main.1165, verified). **Reused**: the data and the finding that cross-lingual transfer
  works better between culturally related languages. **New**: we test that finding on the ST2 source-to-target structure.
- Multilingual encoders: XLM-R (Conneau et al., ACL 2020, https://aclanthology.org/2020.acl-main.747) and CLIP (Radford et
  al., 2021, https://arxiv.org/abs/2103.00020). **Reused** as the backbone and as frozen features. **New**: the evidence that
  fine-tuning loses to TF-IDF on short, noisy emotion captions.
- Logit adjustment for label shift (Menon et al., ICLR 2021, https://arxiv.org/abs/2007.07314). **Reused** for the
  per-language prior with a frozen tau.
- Learning from disagreement and perspectivism: Uma et al. 2021 (JAIR, https://doi.org/10.1613/jair.1.12752) and
  LeWiDi / SemEval-2023 Task 11 (Leonardelli et al., https://aclanthology.org/2023.semeval-1.314 [id not re-verified]).
  This frames ST2 as predicting group-level distributions, not single labels. **New**: anomaly-against-prior shrinkage across
  languages.
- Multimodal emotion and sentiment tasks where images often fail to help (e.g. Memotion 2.0 systems,
  https://arxiv.org/abs/2202.07543). This motivates the decoy-margin analysis.

## 5. MAIN RESULTS TABLE
**Protocol (frozen, PROTOCOL v1)**
- 5-fold CV on the train split, grouped by painting (1,572 paintings).
- Seeds 42/123/2024 for exploration. Candidates get 5 seeds (adding 7 and 99).
- Report mean ± SD over seeds. Significance: painting-level paired bootstrap (B=10,000) of the difference against the
  reference, plus a sign test over the 28 languages for ST1.
- Official dev (86 paintings, models fitted on train only) is a second check only.
- Logit adjustment: tau frozen at 0.5.
- The over-budget variant count (more than 8) is disclosed.

**Table 1: ST1.** Columns: text F1 CV | text F1 dev | mm F1 CV | mm F1 dev | mm-text CV | decoy (real vs wrong, p) | GPU-h.

| # | System | Status |
|---|---|---|
| 1 | Language prior (majority per language) | DONE c3-r1 s6: CV .0661±.0001 (5 seeds) |
| 2 | Official XLM-R + ViT concat (quoted dev 0.550 / 0.535) | DONE (quoted from the README, not reproduced; footnote) |
| 3 | Starter-kit SVM (+CLIP) | DONE C0: dev 0.5306 / 0.5291 |
| 4 | **Sparse classical floor**: per-language TF-IDF (char+word) LR, + CLIP B/32 for mm | DONE C0: CV .5514±.0003 / .5532±.0003; dev .5592 / .5645; decoy 684 vs 391 |
| 5 | Frozen dense multilingual encoder (multilingual-e5-large, LaBSE, XLM-R-large/base) + linear probe per language and pooled, + CLIP B/32 | DONE c3-r1 s3: chosen fe_e5l_perlang (16 arms, disclosed): CV text .5379±.0006 / mm .5350±.0007 (5 seeds), dev .5416 / .5453; decoy CV 17304/11154, dev 900/554 (p 5e-20); agreement 1.0. Below the floor alone |
| 6 | XLM-R-base fine-tune, C1 config (lr 3e-5, 3 epochs; FiLM CLIP for mm) | DONE C1: .5293±.0012 / .5435±.0012; dev .5366 / .5605 |
| 7 | XLM-R-base fine-tune, corrected (lr 1e-5, 2 epochs, inner early stopping) | DONE c2-r3: CV text .4660±.0014 / mm .4984±.0012 (5 seeds; under-fits, best epoch = last in 25/25); decoy CV 17092/8785; agreement 1.0; about 15.4 GPU-h. No dev |
| 8 | Nested OOF blend: fine-tune × floor (also frozen encoder × floor) | DONE c4-r1 (5 seeds, CV + dev): floor+e5 text .5808±.0004 / mm .5747±.0011 (dev .5873 / .5895); floor+ft(C1) text .5840±.0006 / mm .5885±.0007 (dev .5885 / .5908); earlier ft(lr1e-5)×floor c2-r3 .5744 / .5776 |
| 9 | **Submitted system** (chosen by the PROTOCOL rule; refit on train+val; replaced by A6 = row C6-a only if H6 passes and ff-r2 lands by 28 Jan) | SELECTED c4-r1 (`c4.decide`): 3-way blend floor+e5+ft, text .5941±.0008 / mm .5938±.0010 CV (5 seeds, +.043 / +.041 vs floor, paired vs floor+e5 +.0133 / +.0191, CI > 0 every seed), dev .5958 / .5973 vs .5598 / .5649; decoy CV + dev pass, agreement 1.0. Final train+val fits TODO; test 17-31 Jan |
| 8b | Exploratory blend components: XLM-R-large text fine-tune (C1 config), image-only SigLIP / L14 probes | DONE c4-r1 (expl.): text_large alone .5519±.0008 (3 seeds); floor+e5+large .6028±.0005, dev .6056 (3 seeds, not promotable without confirmatory round); SigLIP / L14 probes alone .246 / .253, weight 0 in every blend |

Rows added for the big round (2026-12-03 night, BUILT, all marked in PROTOCOL as exploratory unless noted):
| 5b | Image-encoder swap in the floor: TF-IDF + CLIP L/14, B/32+L/14, multilingual SigLIP image block | DONE c3-r1 s4 (expl.): .5545 / .5553 / .5546 vs .5532 (< MIN_EFFECT); decoy pass |
| 5c | Multilingual SigLIP text tower (+ B/32 / L/14 / SigLIP image; + text x image interaction) linear probe | DONE c3-r1 s4 (expl.): .29-.42 alone, blends +.0005-.0033 (fail); decoy pass, agreement 1.0 |
| 10 | LoRA VLM (Qwen2-VL-2B-Instruct, mm and text, 1 seed, fold 0, sub-sampled; paired with the floor on the same rows) | FAILED c3-r1 s5 (torchao) and c4-r1 s11 (CUDA OOM: smoke probed short rows, no checkpointing); rerun c4-r2-s11 pending (fix 9f1f594) |
| ST2 | Annotator-aware shrinkage, language-similarity anomaly, boosted trees | DONE c4-r1 s12 (expl., 5 seeds): shrink .6660±.0100, gbm .6624±.0084 (inside SD), shrink_n .6741, shrink_sim .6844; clip5 .6651 / .6820; seed-42 jump only in the pooled score (check st2_score pooling before reporting) |
| — | Floor rerun (noise; seeds 42/123/2024 reproduce C0, + 7/99) | DONE c3-r1 s6: text .5512±.0005, mm .5528±.0009 (5 seeds); 3-seed means reproduce C0 |

Rows added for C5 (PROPOSAL-v2 Table 1 numbering in brackets; PROTOCOL 2026-12-05; all BUILT 2026-12-05, not released; confirmatory = rows 12-15 and 25-28 under H5a, row 30 under H5b, row 38 under H5c; everything else exploratory):
| C5-a | [12-15] FT plain @ new max_len + NFC: XLM-R-large@96, AfroXLMR-76L+TAPT@96, Glot500-base@96, Serengeti@64 (African-10), 3 seeds | DONE (partial) 2026-12-15: in {floor,e5,b} XL .6028±.0012, AF+TAPT .6146±.0008, Glot500 .5922±.0005, Serengeti (Afr-10) .5245±.0011, 3 seeds; alone .5523/.5872/.5192/.4699 |
| C5-b | [25-28] **LARE** on the same 4 backbones (cross-fitted anchor, zero-init head, β_lang / b_lang), 3 seeds (XL/AF/SE seeds 7/99 in c5-r3) | NEGATIVE RESULT (paper; row C6-c). DONE (partial) 2026-12-15: **H5a NOT SUPPORTED**: LARE-plain in-blend Glot500 -.0036±.0018, Serengeti -.0072±.0006, XL s42 -.0121, AF s42/123 -.0108 (CIs below 0); missing XL-LARE s123 f0/f1, s2024 f0, AF-LARE s2024 f1 (s23 running); seeds 7/99 never built |
| C5-c | [30] **Routed R** (a-priori: AfrIn→AF, AfrNot→Serengeti, rest→XL) composed on CPU; [31] nested per-group routing (expl.) | PARTIAL 2026-12-15: R s42 only: AfrIn +.0270 [.022,.032] (pending s23), AfrNot -.0019 [-.011,.007] NOT SUPPORTED; R-plain (expl.) +.0200±.0007 over b3; nested routing s42 +.0044 over a-priori |
| C5-d | [38] **System S** = nested {floor, e5, R} vs b3, text and mm, 5 seeds | INCOMPLETE 2026-12-15 (c5-r3 never built): s42 S text .5977 vs b3 .5944 (dev -.0033), mm .6002 vs .5944; S vs x3 -.0046 -> b3 stays |
| C5-e | [20-23] LLM QLoRA heads: Qwen3-8B, Llama-3.1-8B-Instruct, Aya-expanse-8B, tiny-aya-global, seed 42, 5 folds + dev, 3.75 h cap; [19] Qwen3-8B 8-shot prompting (fold-0 sample + dev) | PARTIAL 2026-12-15: tiny-aya 5 folds .5697 (+fe .6137, +.0192 over b3; selected for r3); Qwen3-8B f0/f2 .433/.435, Aya-exp-8B .405/.434 (K3 stop); Llama-3.1-8B s27 running; Qwen3 8-shot fold-0 sample .442 |
| C5-f | [18] Monolingual encoders, own language, plain + LARE, seed 42 (15 pairs) | DONE 2026-12-15 (13 of 15 pairs complete; kir LARE f3, tha plain f4 K4): plain adds more than LARE in 12/13; best gains KLUE kor +.057, DarijaBERT +.031 over floor+e5 on own language |
| C5-g | [16] mmBERT-base@192 (3 seeds); [17] LaBSE FT plain + LARE, mDeBERTa-v3-base plain (seed 42) | DONE 2026-12-15: mmBERT .5437±.0011 (+fe .5980); LaBSE plain/LARE .5600/.5872 (+fe .6026/.5996); mDeBERTa .5301 (+fe .5967) |
| C5-h | [9] probes AfriE5-L / bge-m3 / Qwen3-Embedding-4B / me5-large-instruct; [6] kNN k=32 on e5 / bge-m3 (3 seeds) | DONE 2026-12-15: probes AfriE5-L .5612, bge-m3 .5227, Qwen3-Emb-4B .5331, me5-L-instr .5638 (+fe .5938/.5842/.5920/.5944); kNN32 e5/bge-m3 .4707/.4690 (+fe ~.581) |
| C5-i | [4] floor on NFC text; [5] family-pooled TF-IDF (5 seeds, CV + dev) | DONE 2026-12-15: NFC floor .5512 (= floor), family-pooled .5460 (5 seeds); no gain in floor+e5 |
| C5-j | [29] LLM-LARE, [32-34] −TAPT / family-LoRA / leakage check, ST2 B8-B10, ST3 B12/B13, [39] all-expert blend | TODO (c5-r3 / c5-r4 / CPU, not built) |

Rows added for C6 (PROTOCOL 2026-12-16 'C6'; BUILT 2026-12-16, not released; cycles.md C6):
| C6-a | **A6 (confirmatory, H6)** = nested {floor, e5, AfroXLMR-large-76L + in-session TAPT, plain CE @96}, text and mm, 5 seeds (42/123/2024 from c5-r1 were SEEN and A6 was selected on them: disclosed; 7/99 from c6-r1) + train-only dev fits for all 5 seeds; vs b3 under the C4 rules (1)-(5) incl. the paired comparison, dev gain vs floor and vs b3, decoy gate / text agreement; joint over text and mm. If H6 passes it becomes row 9 (submitted system) through the train+val final fit ff-r2 (by 28 Jan, D3) | BUILT 2026-12-16 (c6-r1 s31-s32, 31.4 T4-GPU-h; ff-r2 20.5 T4-GPU-h after H6). Exploratory numbers that motivated it (3 seeds): text .6146±.0008 / mm .6198±.0005 vs b3 .5941 / .5938; dev s42 .6183 / .6171 |
| C6-b | {floor, e5, AF+TAPT plain, tiny-aya} (EXPLORATORY, seed 42 only, never promotable in C6) | in hand from C5: s42 .6225 (dev .6270); re-reported by `c6 merge` without p-values |
| C6-c | LARE rows C5-b / C5-d = **NEGATIVE RESULT** in the paper (H5a not supported: LARE duplicates the floor inside the blend; S fails H5c at seed 42) | reported as is; C6 does not revisit them |

Row 5 is the only new pre-registered paradigm. It is cheap (about 1 GPU-h to embed) and answers the question a reviewer will ask: is
TF-IDF beating "fine-tuning" or beating "dense representations"? (2026-12-03 night: the owner asked for an exploratory 1-seed LoRA VLM row, Qwen2-VL-2B, c3-r1 s5; the full-size VLM below stays dropped.) A LoRA VLM (Qwen2.5-VL) is **dropped**: it costs 25-40
GPU-h, above the 15-25 GPU-h left, and the paper does not need it. Mention it in the Limitations section.

**Table 2: ST2 and ST3.**

| Subtask | System | Status |
|---|---|---|
| ST2 | Copy the source (1.05) / target prior (0.88) | DONE (quoted from the README; prior can be recomputed on CPU) |
| ST2 | Official blend (our port) | DONE C0: CV .7522±.0019, dev .7954 |
| ST2 | **Anomaly shrinkage over all revealed languages** | DONE C0: CV .6602±.0070, dev .7267±.0011 |
| ST3 | Language prior (0.36) / shared weights (0.37) | DONE (quoted); shared-weights rerun in Table 3 |
| ST3 | Official LR on B/32 (our port) | DONE C0: CV .4355±.0004, dev .4485 |
| ST3 | **Two-stage ridge on CLIP B/32 + L/14** | DONE C0: CV .4422±.0006, dev .4488; bootstrap +.0067 [.0025, .0112] CV, +.0003 [-.029, .029] dev |

**Counts across Tables 1 and 2 (15 rows):** 10 DONE (counting the quoted/ported references), 2 RUNNING, 3 TODO.

## 6. Ablation and analysis tables / figures
| ID | Content | RQ | Status |
|---|---|---|---|
| T3 | ST3 ablation: B/32 vs L/14 vs concatenation; shared-only vs language-specific weights; lambda grid (disclosed) | RQ3 / H3b | DONE: C0 (b32 .4321, l14 .4340, cat .4422); shared-only .3390 (-.103, CI [-.115,-.092]) -> H3 supported; lang-only .4333; SigLIP .4315, cat3 .4444 (+.0022, CI [-.0002,+.0046], expl.) |
| T4 | ST2 ablation: source+prior blend vs anomaly shrinkage vs + per-target slopes (.6553, not adopted: inside 1 SD) | RQ3 / H3a | DONE C0 |
| T5 | ST1 fine-tune diagnostics: lr/epoch (C1 vs C2), held-out NLL per epoch, seed ensemble (.5560 exploratory), mm×text blend (.5501) | RQ1 | DONE: c2-r3 val loss text 1.18->1.11, mm 1.13->1.06 over 2 epochs, still falling (under-fit) |
| F1 | Per-language mm-text gain for floor vs fine-tune (28 bars), sorted by training size; Spearman correlation with the language's training rows | RQ2 / H2b | DATA DONE (floor per-language F1 in c3-r1 s6 report, fine-tune OOF in c2-r3); figure + Spearman TODO (CPU) |
| F2 | ST2 heatmap: which source languages reduce the target's log loss (source × target), grouped by language family / region | RQ3 | DATA DONE c3-r1 s6 (25 targets, 530 pairs, mean gain .196 bits); figure TODO (CPU) |
| T6 | Decoy analysis: real vs wrong wins, F1 with wrong images, per paradigm | RQ2 | DONE C0-C4: 3-way mm blend CV min 13883/8223, dev 674/416 (p <= 4e-14) every seed; text agreement 1.0; VLM missing (s5 env, s11 OOM) |
| T7 | Cost: GPU-h and wall time per paradigm | RQ1 | DONE: C1 ~18, c2-r3 ~15.4, c3-r1 ~23.4, c4-r1 ~70 T4-GPU-h (text_large ~36 of it) |

## 7. Trial submission (development phase, open now until 16 Jan 07:00 GMT+7)
- **What:** the C0 floor zips that already exist (`outputs/baseline`: st1_dev.zip with both runs, st2_dev.zip, st3_dev.zip).
  The purpose is to check the format and the scorer agreement (our dev numbers against Codabench's), not to select a system.
  Upload once per subtask.
- **When:** as soon as the one team account is registered and the Codabench limits have been read. Target: week of 7 Dec.
- **Unverified (blocking):** submissions per day and in total; tie-break; LLM / extra-data rules; whether the mm run is
  excluded or the team removed if the decoy gate fails; ST3 page dates.
- **Format check:** `artemotion.submission` validation (every id once, decoys included, both ST1 files). We expect the
  Codabench dev scores to match ours to 3 decimals; a mismatch means a scorer bug and is fixed before anything else.
- The leaderboard is never used as a dev set.

## 8. Remaining experiment plan (budget for this task: 15-25 GPU-h; about 18 already spent in C1)
| Round | Arms | Sessions / GPU-h | Decision / kill | Fills |
|---|---|---|---|---|
| **c2-r2** (RUNNING) | `floor_oof` (CPU), `text_lr1e-5`, `mm_lr1e-5`, `mm_lr2e-5` (exploratory), nested `blend` | 1 session, est. 5.5 h wall (about 11 T4-GPU-h, worst case 15) | In-session kill (cycles.md C2): if neither the fine-tune nor the blend beats its floor by more than 1 seed SD, stop fine-tuning | T1 rows 7-8, T5, F1 (floor per-language), T6 |
| **c3-r1** (after c2-r2 is ingested; mid-Dec) | Always: `frozen_enc` (text and mm, 3 seeds; embeddings about 1 GPU-h, rest CPU) and `noise_rerun` (rerun of the best c2 arm at seed 42 with an identical config, to measure run-to-run against seed noise, about 0.5 h). **If the blend is promoted:** `best_ft` seeds 7 and 99 (5-seed candidate, about 2 h); `final_fit` on train (dev check) and train+val (test), 3 seeds (about 2 h) | 1 session; 2-3 GPU-h if killed, 8-10 GPU-h if promoted | `frozen_enc` is promoted only under the selection rule. The blend is submitted only if its 5-seed CV gain exceeds 1 SD, the paired bootstrap CI excludes 0, the dev check has the same sign, and the decoy gate passes. Otherwise submit the floors. | T1 rows 5 and 9; noise note for every claim |
| **c3-r2 / test** (10 Jan ST3; 17-20 Jan ST1/ST2) | ST3: CPU refit of the ridge on train+val, frozen and submitted by 14 Jan. ST1/ST2: CPU floors; GPU inference of the blend only if promoted (about 1-2 GPU-h) | 0-2 GPU-h | Final-submission rule fixed before 10 Jan in PROTOCOL.md (done 2026-12-12). Run the decoy gate on the test predictions before upload. Status 2026-12-14: final fit ff-r1-s1 DONE (b3 artifacts 20/20 on the private HF repo, 6.5 GPU-h); CPU dry run ff-r1-s4 DONE (ST3 .4487, ST2 .7260, ST1 floor .5597/.5648 reproduce C0); ST1 b3 CPU dry run ff-r1-s5 TODO; test sessions s6-s8 TODO. | T1 row 9, official ranks |
| CPU-only, no round (local with the owner's OK, or inside c3-r1) | `lang_prior` (T1 row 1), `st3_shared` (T3), `st2_heatmap` (F2), per-language Spearman (F1) | 0 GPU-h | none | rows / figures marked TODO-CPU |

Total planned: about 11-15 (c2-r2) + 2-10 (c3-r1) + 0-2 (test) = **13-27 GPU-h**. The upper end applies only if the blend is
promoted.

**Noise:** every headline claim uses the painting-level bootstrap. Seed SD (0.0012 for the fine-tune) may understate the
run-to-run spread, so `noise_rerun` reports both numbers. If the run-to-run spread is larger, the paper uses it as the SD.

## 9. Risks, fallback, decisions
- **The fine-tune and the blend fail (likely, given C1).** Fallback = pure REUSE (section 2). RQ1 becomes the negative
  result "classical beats fine-tuned", which is still informative: the organisers' own fine-tuned baseline is also below
  our floor.
- **The test set is small (242 paintings, about 18 ranked languages).** Ranks will be noisy, so the paper relies on CV plus
  the bootstrap rather than on the leaderboard.
- **Decoy gate.** The floor passes easily (p about 1e-19), but the blend must be checked. A text-only run that is not
  deterministic risks exclusion.
- **Protocol caveats to disclose.** Dev was looked at in C0; the variant budget is exceeded (10+ of 8); the ST3 p-value is
  descriptive because the ridge setting was chosen on the same folds.
- **ST3 deadline (16 Jan).** Freeze the ST3 system by 9 Jan; the test-day work is CPU only.
- **Unknown rules (LLM, extra data, limits).** The plan uses only CLIP, XLM-R and e5/LaBSE, all of which will be cited.

**The 3 things the owner must decide**
1. **Framing:** accept PARADIGM COMPARISON (no LoRA VLM) with the REUSE fallback, and agree that the submitted ST1 system is
   the floor unless the blend passes the selection rule.
2. **Codabench:** register the single team account, read and record the submission limits, tie-break and LLM / extra-data
   rules, and approve one dev-phase upload of the C0 zips per subtask.
3. **Budget:** approve c3-r1 (2-3 GPU-h if c2-r2 kills fine-tuning, 8-10 GPU-h if the blend is promoted), and approve
   running the CPU-only analyses locally (floor OOF / prior / heatmap, about 10-15 min CPU).

## 10. Paper skeleton (5 pages + references + Limitations)
- **Intro (0.6 p):** the task, the "make the image help" question, our answer in one sentence (light models are strong; the
  image helps fine-tuned fusion, mostly in low-resource languages), and the official ranks.
- **Background (0.4 p):** the ArtELingo-28 data and the three subtasks, with the decoy gate and the metrics.
- **System (1.1 p):** the ST1 paradigms (sparse floor, frozen encoder, fine-tune with FiLM image fusion, blend, logit
  adjustment); ST2 anomaly shrinkage; ST3 two-stage ridge on CLIP.
- **Experimental setup (0.5 p):** grouped CV by painting, seeds, bootstrap, dev used as a check only, compute, disclosures
  (dev look, variant count).
- **Results (1.0 p):** Tables 1 and 2, the official test scores, and the submitted system marked.
- **Analysis (1.0 p):** F1 (per-language image gain), T6 (decoy), T3/T4 ablations, F2 (ST2 language structure), T5
  (why the fine-tune underperforms).
- **Conclusion (0.2 p).**
- **Limitations (unnumbered):** no VLM or LLM paradigm (compute); only 3-5 seeds; small dev and test sets; the image
  licences limit the release.
- **Ethics:** this is cultural emotion data, so the paper must not profile annotators.
