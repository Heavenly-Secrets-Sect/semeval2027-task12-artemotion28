#!/usr/bin/env bash
# Reproduce the organisers' ST2/ST3 baselines with THEIR code, then score the dev predictions with OUR scorer.
# ST1 (XLM-R + ViT, ~4.8 GPU-h on a GB10) is not run here; see README for the stand-in references.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONWARNINGS=ignore
T=data/task-repo
( cd $T/baselines/st2 && python3 blend.py --phase dev )
( cd $T/baselines/st3 && python3 clip_language_lr.py --phase dev )
python3 -m artemotion.score st2 $T/baselines/st2/results/dev/predictions.csv
python3 -m artemotion.score st3 $T/baselines/st3/results/dev/predictions.csv
python3 -m artemotion.cli reference
