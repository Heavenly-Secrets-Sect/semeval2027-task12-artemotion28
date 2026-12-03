#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
mkdir -p "$OUT" "$WORK"
export SESSION_T0="$(date +%s)"
export BUDGET_HOURS="${BUDGET_HOURS:-8}"
# Everything below is logged into the zip; on any non-zero exit the whole work dir is zipped as *_FAILED.zip.
exec > >(tee -a "$WORK/session.log") 2>&1
on_exit() {
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "FAILED rc=$rc stage=$STAGE session=$SESSION" | tee -a "$WORK/session.log" || true
    ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" . ) || true
  fi
}
trap on_exit EXIT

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
  c1_night)
    # C1: fine-tuned XLM-R for ST1. Session 1 = text-only (+ kill check, large arm), session 2 = multimodal.
    ROOT="$(cd "$(dirname "$0")" && pwd)"
    TASK="${ARTEMOTION_DATA:-/kaggle/temp/task-repo}"
    PACK="$WORK/c1"
    mkdir -p "$PACK"
    [ -d "$TASK/.git" ] || git clone --depth 1 https://github.com/artemotion-28/artemotion-28 "$TASK"
    pip install -q -r "$ROOT/requirements.txt" || echo "WARN pip requirements failed"
    pip install -q sentencepiece protobuf || echo "WARN sentencepiece install failed"
    export ARTEMOTION_DATA="$TASK" PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false
    NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -gt 2 ] && NG=2
    ft() { python3 -m artemotion.ft "$@"; }
    # run an ft stage on every GPU in parallel (round-robin job shards); a failed worker is not fatal
    par() {
      local pids=() g rc=0
      for ((g=0; g<NG; g++)); do
        CUDA_VISIBLE_DEVICES=$g python3 -m artemotion.ft "$@" --out "$PACK" --worker "$g" --workers "$NG" & pids+=($!)
      done
      for p in "${pids[@]}"; do wait "$p" || rc=1; done
      [ "$rc" -eq 0 ] || echo "WARN a worker exited non-zero: $*"
      return 0
    }
    # smoke gate: fails the session (non-zero) within minutes if anything is broken
    CUDA_VISIBLE_DEVICES=0 ft smoke --out "$PACK"
    case "$SESSION" in
      1)
        par cv --arm text_base
        ft report --out "$PACK"
        if grep -q '"KILL' "$PACK/report_cv.json"; then
          echo "kill criterion hit: skipping large arm and final fits"
        else
          par final --arm text_base
          par cv --arm text_large
          ft report --out "$PACK"
        fi
        ;;
      2)
        par cv --arm mm_base
        ft report --out "$PACK"
        par final --arm mm_base
        par final --arm text_base
        ft zip --out "$PACK" --phase dev || echo "WARN dev zip step failed"
        ft zip --out "$PACK" --phase test || true
        ft report --out "$PACK"
        ;;
      *) echo "c1_night has sessions 1 and 2" >&2; exit 4 ;;
    esac
    ;;
  c2_night)
    # C2: corrected XLM-R fine-tune (lr 1e-5 / 2e-5, 2 epochs, inner-validation early stopping) + blend with the floor.
    # ONE session; the kill rule is computed inside the session from its own CV (decisions.json), no cross-session state.
    [ "$SESSION" = "1" ] || { echo "c2_night has one session" >&2; exit 4; }
    ROOT="$(cd "$(dirname "$0")" && pwd)"
    TASK="${ARTEMOTION_DATA:-/kaggle/temp/task-repo}"
    PACK="$WORK/c2"
    mkdir -p "$PACK"
    export BUDGET_HOURS="$(python3 -c "import os;print(min(float(os.environ.get('BUDGET_HOURS','8')),7.5))")"
    [ -d "$TASK/.git" ] || git clone --depth 1 https://github.com/artemotion-28/artemotion-28 "$TASK"
    pip install -q -r "$ROOT/requirements.txt" || echo "WARN pip requirements failed"
    pip install -q sentencepiece protobuf || echo "WARN sentencepiece install failed"
    export ARTEMOTION_DATA="$TASK" PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false
    NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -gt 2 ] && NG=2
    export NUM_GPUS="$NG"
    # smoke gate (C1 gate + C2 loop + one real floor fit); fails the session within minutes. Also builds the CLIP table.
    CUDA_VISIBLE_DEVICES=0 python3 -m artemotion.c2 smoke --out "$PACK"
    # floor OOF log-probs on the CPU in the background (needed for the blend); never fatal, always leaves floor.done
    ( OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 12600 nice -n 10 python3 -m artemotion.c2 floor --out "$PACK" --jobs 2 || echo "WARN floor OOF failed"; touch "$PACK/floor.done" ) &
    python3 -m artemotion.c2 night --out "$PACK"
    wait || true
    python3 -m artemotion.c2 report --out "$PACK" || echo "WARN final report failed"
    cat "$PACK/KILL_VERDICT.txt" || true
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

# Zip: the stage output dir if there is one, else the work dir (smoke). Never the task data or caches.
( cd "${PACK:-$WORK}" && cp "$WORK/session.log" ./session.log 2>/dev/null; zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . )
ls -l "$OUT"
