# RESEARCH: semeval2027-task12-artemotion28
Last updated: 2026-12-02. Not imported by CLAUDE.md (long): read it when planning a cycle. Items marked [U] are unverified.

## Verified facts (Codabench 18466, read 2026-12-02)
- Registration: exactly one account per team; participants may be in only one team (exceptions need prior approval before evaluation); membership cannot change after evaluation starts. Only the final submission in the evaluation phase counts. A system description paper is REQUIRED to appear in the ranking and each team is expected to review another team's paper. Consent to public release of scores.
- ST1 phases: development until 16 Jan 07:00 GMT+7 (practice on the validation split), evaluation 17 Jan 13:00 to 1 Feb 13:00 GMT+7. The task page says ST3 test is released 10 Jan and closes 16 Jan 23:59 UTC (check 18468 for ST3 dates). Submission limits not read.
- C0 (Mac): ST1 text .5514 CV / .5592 dev (official .550), ST1 multimodal .5532 / .5645 (official .535), ST2 log loss .6602 / .7267 (official .795), ST3 contrast .4422 / .4488 (official .448). Decoy check on dev: 684 vs 391 (p=1.6e-19); text-only run labels a real row and its decoy identically 100%. The multimodal gain over text-only is noise (+0.002 CV); the image does change labels (F1 drops 0.046 with wrong images).
## Candidate methods
1. ST3: frozen CLIP B/32 + L/14 (or SigLIP) embeddings, per-language offsets, low-rank language-by-image interaction with language-family shrinkage; cheap (3-6 GPU-h). Backup: ridge on CLIP features.
2. ST1: XLM-R (fine-tuned) + frozen CLIP image branch with language-conditioned fusion, shuffled-image negatives so the image changes predictions; ~3 GPU-h per C1. Backup: text-only plus a small image prior.
3. ST1 translate-test branch (NLLB to English + English model) and per-language logit adjustment.
4. ST2: calibrated shrinkage (source distribution + language-pair offset + image features + ST3 prior), temperature-calibrated for log loss.
5. VLM LoRA (Qwen2.5-VL-3B/7B): 25-40 GPU-h, only if quota is left.
## First cycle and kill criterion
C1 = method 2 (stage ft, ~3 GPU-h). Kill if no gain over the 0.5514 TF-IDF floor on both CV and dev. Zero GPU: painting-level bootstrap of the ST3 gain. Freeze ST3 before 16 Jan.
## Risks
Test is 242 paintings (noisy rank); decoy gate can exclude the multimodal run; dev was looked at for some hyperparameters (logged in PROTOCOL.md); ST3 closes earliest.
