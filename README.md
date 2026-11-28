# semeval2027-task12-artemotion28

System for **SemEval-2027 Task 12: ArtEmotion-28** (ST1 emotion, ST2 sentiment divergence, ST3 image-only sentiment).

- Task page: https://github.com/artemotion-28/artemotion-28
- Protocol, cycles and runs: see `PROTOCOL.md`, `cycles.md`, `runs.csv`
- Run on Kaggle: publish a release (pre-release = dry run only); see `kaggle-run.yml` (`STAGE=baseline` in `run_kaggle.sh` runs the floor below)

Task data is not in this repo and must never be committed (the paintings are third-party works). Clone it once:

```bash
git clone --depth 1 https://github.com/artemotion-28/artemotion-28 data/task-repo
pip install -r requirements.txt
```

## One command

```bash
PYTHONPATH=src python3 -m artemotion.cli baseline --phase dev --out outputs
```

Writes `outputs/st1_dev.zip` (text-only + multimodal), `st2_dev.zip`, `st3_dev.zip` and `report_dev.json`
(official-dev scores, decoy checks, zip validation). About 40 s once the CLIP features are cached under
`data/cache/` (first run downloads CLIP B/32 and L/14 and embeds the 1,658 paintings; a few minutes on MPS).
`--phase test` refits on train+val and predicts `phase_inputs/test/` once the organisers release it.

Other commands:

```bash
python3 -m pytest -q                      # unit tests (stdlib unittest style)
scripts/repro_official.sh                 # run the organisers' ST2/ST3 baselines, score them with our scorer
scripts/c0_sweep.sh                       # the grouped-CV exploration behind configs/C0_floor.json
```

## Results (C0 floor; CV = 5-fold grouped by painting on train, 3 seeds, mean±SD; dev = official val paintings)

| Subtask | Metric | CV | Dev | Official baseline (dev) |
|---|---|---|---|---|
| ST1 text-only | F1-Macro | 0.5514±0.0003 | 0.5592 | 0.550 (quoted, not reproduced) |
| ST1 multimodal | F1-Macro | 0.5532±0.0003 | 0.5645 | 0.535 (quoted, not reproduced) |
| ST2 | log loss (lower is better) | 0.6602±0.0070 | 0.7267±0.0011 | 0.795 (reproduced: 0.7954) |
| ST3 | contrast | 0.4422±0.0006 | 0.4488 | 0.448 (reproduced: 0.4485) |

The ST1 baseline (XLM-R + ViT, about 4.8 GPU-h) was not run. Stand-in: the starter-kit SVM scores 0.531 text / 0.529 multimodal on dev.
Scorers are our re-implementations of the README definitions; ST2/ST3 reproduce the quoted baselines, ST2's eligibility rule for targets is our reading (unverified).
