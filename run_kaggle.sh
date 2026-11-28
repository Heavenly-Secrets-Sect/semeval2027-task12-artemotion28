#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
mkdir -p "$OUT" "$WORK"

nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }

case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ;;
  baseline)
    # C0 floor: ST1 (text + multimodal), ST2, ST3 dev predictions + report. Resume-safe: skipped if report exists.
    ROOT="$(cd "$(dirname "$0")" && pwd)"
    TASK="${ARTEMOTION_DATA:-$WORK/task-repo}"
    PACK="$WORK/baseline"
    if [ ! -s "$PACK/report_dev.json" ]; then
      [ -d "$TASK/.git" ] || git clone --depth 1 https://github.com/artemotion-28/artemotion-28 "$TASK"
      pip install -q -r "$ROOT/requirements.txt"
      ARTEMOTION_DATA="$TASK" PYTHONPATH="$ROOT/src" python3 -m artemotion.cli baseline \
        --config "$ROOT/configs/C0_floor.json" --phase dev --out "$PACK"
    fi
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

( cd "${PACK:-$WORK}" && zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . )
ls -l "$OUT"
