#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, results zipped into $CI_OUTPUT_DIR, non-zero exit on failure.
# SESSION_T0 is taken HERE, before anything else (c2-r2: a late T0 hid boot time from the budget).
export SESSION_T0="${SESSION_T0:-$(date +%s)}"
set -euo pipefail
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
#
# Harness (KAGGLE-RUNBOOK + BIG-ROUND brief, learned from c2-r2 which Kaggle killed at 8 h with zero output):
#   outer process: T0, logging, HARD_STOP = T0 + (BUDGET_HOURS - 1.25) h, a background partial zipper (every 10 min),
#                  `timeout` around the inner process (HARD_STOP + 30 min, KILL 5 min later), final zip on ANY exit.
#   inner process: the stage itself; background CPU jobs start with setsid and are killed (process group) at HARD_STOP
#                  instead of an unbounded `wait`. Python code checks HARD_STOP before every job (harness.JobClock),
#                  writes <stage>_s<k>_partial.zip after every job and logs a HEARTBEAT line per job.
# The bot sets the Kaggle limit to budget_hours + 0.5 h (budget 9 -> 9.5 h); planned work per session <= ~7 h.
SESSION="${1:?session}"
MODE="${2:-outer}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
export BUDGET_HOURS="${BUDGET_HOURS:-9}"
export HARD_STOP="${HARD_STOP:-$(awk -v t="$SESSION_T0" -v b="$BUDGET_HOURS" 'BEGIN{printf "%d", t + (b - 1.25) * 3600}')}"
export STAGE SESSION ROOT CI_OUTPUT_DIR="$OUT"
export SESSION_LOG="$WORK/session.log"
PACK="$WORK/pack"
export PACK
hz() { PYTHONPATH="$ROOT/src" python3 -m artemotion.harness "$@"; }

# ================================================================ outer
if [ "$MODE" = "outer" ]; then
  mkdir -p "$OUT" "$WORK" "$PACK"
  exec > >(tee -a "$SESSION_LOG") 2>&1
  echo "[$(date +%T)] session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown} T0=$SESSION_T0 budget=${BUDGET_HOURS}h HARD_STOP=$HARD_STOP (in $(( (HARD_STOP - $(date +%s)) / 60 )) min)"
  # rolling partial zip every 10 min (covers long single jobs); its own process group, killed in finish()
  setsid bash -c "while sleep 600; do PYTHONPATH='$ROOT/src' python3 -m artemotion.harness partial --src '$PACK' --extra '$SESSION_LOG' >/dev/null 2>&1 || true; done" &
  ZIPPER=$!
  DONE=0
  finish() {
    local rc=$1
    [ "$DONE" = 1 ] && return 0
    DONE=1
    kill -TERM -- -"$ZIPPER" 2>/dev/null || kill "$ZIPPER" 2>/dev/null || true
    local name="${STAGE}_s${SESSION}.zip"
    if [ "$rc" -ne 0 ]; then
      name="${STAGE}_s${SESSION}_FAILED.zip"
      if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then echo "TIMEOUT: inner work hit HARD_STOP + 30 min (rc=$rc)"; fi
      echo "FAILED rc=$rc stage=$STAGE session=$SESSION"
    fi
    echo "[$(date +%T)] final zip $name (elapsed $(( ($(date +%s) - SESSION_T0) / 60 )) min)"
    rm -f "$PACK/session.log"
    if ! hz final --src "$PACK" --name "$name" --extra "$SESSION_LOG"; then
      cp "$SESSION_LOG" "$PACK/session.log" 2>/dev/null || true
      ( cd "$PACK" && zip -qr "$OUT/$name" . -x '*.tmp*' ) || true
      rm -f "$OUT/${STAGE}_s${SESSION}_partial.zip"
    fi
    ls -l "$OUT" || true
  }
  trap 'rc=$?; finish $rc' EXIT
  trap 'echo "TERM received by outer"; exit 143' TERM INT
  NEED_GPU=1
  [ "$STAGE" = c5_round ] && [ "$SESSION" = 22 ] && NEED_GPU=0   # c5-r2 CPU session (accelerator: none)
  case "$STAGE" in ff_dry|ff_test) NEED_GPU=0 ;; esac            # ff-r1 CPU sessions (accelerator: none)
  case "$STAGE" in ff6_dry|ff6_test) NEED_GPU=0 ;; esac          # ff-r2 CPU sessions (accelerator: none)
  [ "$NEED_GPU" = 0 ] || nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }
  LIMIT=$(( HARD_STOP + 1800 - $(date +%s) ))
  [ "$LIMIT" -gt 60 ] || { echo "no time left (LIMIT=$LIMIT s)" >&2; exit 5; }
  set +e
  timeout --signal=TERM --kill-after=300 "$LIMIT" bash "$0" "$SESSION" inner
  rc=$?
  set -e
  exit "$rc"
fi

# ================================================================ inner
BG_PIDS=()
bg_start() {  # run a command in its own process group (killable as a whole); echo its pgid
  setsid "$@" &
  BG_PIDS+=($!)
  echo "[$(date +%T)] background pgid $! : $*"
}
bg_kill() {
  local p=$1
  kill -0 "$p" 2>/dev/null || return 0
  echo "[$(date +%T)] killing background group $p"
  kill -TERM -- -"$p" 2>/dev/null || true
  sleep 10
  kill -KILL -- -"$p" 2>/dev/null || true
}
bg_kill_all() { for p in "${BG_PIDS[@]:-}"; do [ -n "$p" ] && bg_kill "$p"; done; return 0; }
bg_wait() {  # wait for a background group, never past HARD_STOP
  local p=$1
  while kill -0 "$p" 2>/dev/null && [ "$(date +%s)" -lt "$HARD_STOP" ]; do sleep 15; done
  bg_kill "$p"
}
trap 'echo "inner: TERM, killing background groups"; bg_kill_all; exit 143' TERM INT
left() { echo $(( HARD_STOP - $(date +%s) )); }
hb() { echo "[$(date +%T)] HEARTBEAT elapsed $(( ($(date +%s) - SESSION_T0) / 60 )) min left $(( $(left) / 60 )) min | $*"; }

TASK="${ARTEMOTION_DATA:-/kaggle/temp/task-repo}"
setup_common() {
  [ -d "$TASK/.git" ] || git clone --depth 1 https://github.com/artemotion-28/artemotion-28 "$TASK"
  pip install -q -r "$ROOT/requirements.txt" || echo "WARN pip requirements failed"
  pip install -q sentencepiece protobuf || echo "WARN sentencepiece install failed"
  export ARTEMOTION_DATA="$TASK" PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false
  export ARTEMOTION_CACHE="/kaggle/temp/cache"   # embedding caches: outside $PACK, never zipped
  NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -gt 2 ] && NG=2
  export NUM_GPUS="$NG"
}
CPU_ENV=(env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10)
SMOKE_ONLY=0
case "$STAGE" in *_smoke) SMOKE_ONLY=1 ;; esac
export SMOKE_ONLY

case "$STAGE" in
  smoke)
    nvidia-smi > "$PACK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$PACK/info.txt"
    ;;
  baseline)
    # C0 floor (dev predictions + report). Resume-safe: skipped if the report exists.
    setup_common
    [ -s "$PACK/report_dev.json" ] || python3 -m artemotion.cli baseline --config "$ROOT/configs/C0_floor.json" --phase dev --out "$PACK"
    ;;
  c2_night|c2_smoke)
    # C2 round 3 (c2-r3): the corrected XLM-R fine-tune, one family per session (s1 text, s2 mm) + floor OOF + blend.
    case "$SESSION" in
      1) ARM=text_lr1e-5; FAM=text ;;
      2) ARM=mm_lr1e-5; FAM=mm ;;
      *) echo "c2_night has sessions 1 (text) and 2 (mm)" >&2; exit 4 ;;
    esac
    setup_common
    hb "setup done"
    CUDA_VISIBLE_DEVICES=0 python3 -m artemotion.c2 smoke --out "$PACK" --arms "$ARM"
    hz partial --src "$PACK" --extra "$SESSION_LOG" >/dev/null || true
    [ "$SMOKE_ONLY" = 1 ] && { echo "smoke only: done"; exit 0; }
    # floor OOF (CPU, killable at HARD_STOP); seeds in order 42,123,2024,7,99, each fold gated by the deadline
    bg_start "${CPU_ENV[@]}" python3 -m artemotion.c2 floor --out "$PACK" --fams "$FAM" --jobs 2
    FLOOR_PID=${BG_PIDS[-1]}
    python3 -m artemotion.c2 night --out "$PACK" --arms "$ARM" || echo "WARN night exited non-zero"
    hb "night finished; waiting for the floor (bounded by HARD_STOP)"
    bg_wait "$FLOOR_PID"
    if [ "$(left)" -gt 600 ]; then
      python3 -m artemotion.c2 report --out "$PACK" || echo "WARN report failed"
      cat "$PACK/KILL_VERDICT.txt" || true
    else
      echo "less than 10 min left: report skipped (run it locally from the zip)"
    fi
    ;;
  c3_round|c3_smoke)
    # C3 round 1 (c3-r1): new paradigm rows. s3 frozen text encoders + LR, s4 image encoders (CLIP L/14, B/32,
    # multilingual SigLIP), s5 LoRA VLM (exploratory), s6 ST2/ST3 variants + floor rerun (CPU).
    case "$SESSION" in 3|4|5|6) ;; *) echo "c3_round has sessions 3-6" >&2; exit 4 ;; esac
    setup_common
    [ "$SESSION" = 5 ] && { pip install -q "peft>=0.11" || echo "WARN peft install failed (the VLM arm will skip)"; }
    hb "setup done"
    CUDA_VISIBLE_DEVICES=0 python3 -m artemotion.c3 smoke --session "$SESSION" --out "$PACK"
    hz partial --src "$PACK" --extra "$SESSION_LOG" >/dev/null || true
    [ "$SMOKE_ONLY" = 1 ] && { echo "smoke only: done"; exit 0; }
    case "$SESSION" in
      3|4)
        # CPU floors in the background (killable), GPU encoders + linear probes in the foreground
        bg_start "${CPU_ENV[@]}" python3 -m artemotion.c3 cpu --session "$SESSION" --out "$PACK" --jobs 2
        CPU_PID=${BG_PIDS[-1]}
        python3 -m artemotion.c3 gpu --session "$SESSION" --out "$PACK" || echo "WARN gpu part exited non-zero"
        hb "gpu part finished; waiting for the CPU floors (bounded by HARD_STOP)"
        bg_wait "$CPU_PID"
        ;;
      5)
        bg_start "${CPU_ENV[@]}" python3 -m artemotion.c3 cpu --session 5 --out "$PACK" --jobs 2
        CPU_PID=${BG_PIDS[-1]}
        python3 -m artemotion.c3 gpu --session 5 --out "$PACK" || echo "WARN vlm part exited non-zero"
        bg_wait "$CPU_PID"
        ;;
      6)
        env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 -m artemotion.c3 cpu --session 6 --out "$PACK" --jobs 4 \
          || echo "WARN cpu part exited non-zero"
        ;;
    esac
    if [ "$(left)" -gt 600 ]; then
      python3 -m artemotion.c3 report --session "$SESSION" --out "$PACK" || echo "WARN report failed"
    else
      echo "less than 10 min left: report skipped (run it locally from the zip)"
    fi
    ;;
  c4_round)
    # C4 round 1 (c4-r1, cycles.md C4). NO separate smoke release: every session first runs a SELF-SMOKE of its own
    # arms (same code, --size smoke, into $PACK/smoke; one PASS/FAIL line per family; non-zero exit within minutes on
    # any failure), then the real work. Environment: nothing is upgraded; the Kaggle image's packages are used as is
    # (the c3-r1 sessions ran on them), only s11 installs a PINNED peft and removes torchao; `pip freeze` -> env.txt.
    export ARTEMOTION_DATA="$TASK" PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false ARTEMOTION_CACHE="/kaggle/temp/cache"
    export HF_HOME="${HF_HOME:-/kaggle/temp/hf}"
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true          # every model of this round is ungated
    [ -d "$TASK/.git" ] || git clone --depth 1 https://github.com/artemotion-28/artemotion-28 "$TASK"
    [ -s "$TASK/annotations/artelingo28_train_val.csv" ] || { echo "FATAL task data missing after clone" >&2; exit 6; }
    if [ "$SESSION" = 11 ]; then
      pip install -q "peft==${PEFT_VERSION:-0.18.0}" || { echo "FATAL peft install failed" >&2; exit 7; }
      pip uninstall -y torchao || true   # c3-r1 s5: Kaggle torchao 0.10.0 vs peft's >= 0.16 check -> ImportError
    fi
    pip freeze > "$PACK/env.txt" 2>/dev/null || true
    python3 - <<'PY' || { echo "FATAL core imports / versions failed" >&2; exit 8; }
import sklearn, pandas, scipy, PIL, torch, transformers
print("versions torch", torch.__version__, "transformers", transformers.__version__, "sklearn", sklearn.__version__, "pandas", pandas.__version__)
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
assert v >= (4, 46), f"transformers {transformers.__version__} < 4.46 (non-reentrant checkpointing kwargs needed)"
PY
    if [ "$SESSION" = 11 ]; then
      python3 -c "from peft import LoraConfig, get_peft_model; import peft; print('peft', peft.__version__)" \
        || { echo "FATAL peft import (LoraConfig, get_peft_model) failed" >&2; exit 8; }
    fi
    NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -gt 2 ] && NG=2; export NUM_GPUS="$NG"
    hb "setup done"
    case "$SESSION" in
      [1-9]|10)
        python3 -m artemotion.c4 session --session "$SESSION" --size smoke --out "$PACK/smoke" \
          || { echo "SELF-SMOKE FAILED (session $SESSION): see smoke/ft_progress.log" >&2; exit 9; }
        hz partial --src "$PACK" --extra "$SESSION_LOG" >/dev/null || true
        hb "self-smoke passed"
        python3 -m artemotion.c4 session --session "$SESSION" --size full --out "$PACK"
        ;;
      11)
        CUDA_VISIBLE_DEVICES=0 python3 -m artemotion.c4 vlmsmoke --out "$PACK" \
          || { echo "SELF-SMOKE FAILED (VLM): see vlm/plan.json" >&2; exit 9; }
        hz partial --src "$PACK" --extra "$SESSION_LOG" >/dev/null || true
        bg_start "${CPU_ENV[@]}" python3 -m artemotion.c3 cpu --session 5 --out "$PACK" --jobs 2
        CPU_PID=${BG_PIDS[-1]}
        python3 -m artemotion.c3 gpu --session 5 --out "$PACK" || echo "WARN vlm part exited non-zero"
        bg_wait "$CPU_PID"
        python3 -m artemotion.c3 report --session 5 --out "$PACK" || { echo "FATAL VLM report failed" >&2; exit 10; }
        python3 - "$PACK" <<'PY'
import json, sys
r = json.load(open(sys.argv[1] + "/report_c3_s5.json"))["vlm"]
print("VLM report:", json.dumps(r)[:800])
ok = any(v.get("f1_tau0.5") is not None for v in r.get("arms", {}).values())
sys.exit(0 if ok else 10)
PY
        ;;
      12)
        env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -m artemotion.c4 cpu --size smoke --out "$PACK/smoke" \
          || { echo "SELF-SMOKE FAILED (cpu)" >&2; exit 9; }
        hb "self-smoke passed"
        env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 -m artemotion.c4 cpu --size full --out "$PACK"
        ;;
      *) echo "c4_round has sessions 1-12" >&2; exit 4 ;;
    esac
    ;;
  c5_round)
    # C5 (c5-r1 sessions 1-12, c5-r2 sessions 13-21 GPU + 22 CPU, repair c5-rep 23-30; cycles.md C5, PROTOCOL
    # 2026-12-05 + amendments b, c). Every session
    # SELF-SMOKES its own arms first (same code, --size smoke into $PACK/smoke) and exits 9 within minutes when a
    # confirmatory family fails (an exploratory arm that fails is dropped and logged). Environment = the c4-r1 Kaggle
    # image as is (torch 2.11.0+cu130, transformers 5.20.2, nothing upgraded, never `pip install -U`); LLM sessions add
    # ONLY bitsandbytes==0.50.2 (ran on this torch in Task 4 c2-r2) and peft==0.18.0 (c4-r1 s11) and remove torchao;
    # session 19 tries py_vncorenlp==0.1.4 (PhoBERT is dropped without it). Models are downloaded once with HF_TOKEN
    # (gated LLMs), then the token is unset and the hub is offline. `pip freeze` -> env.txt.
    export ARTEMOTION_DATA="$TASK" PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false ARTEMOTION_CACHE="/kaggle/temp/cache"
    export HF_HOME="${HF_HOME:-/kaggle/temp/hf}" TAPT_DIR="/kaggle/temp/tapt" VNCORENLP_DIR="/kaggle/temp/vncorenlp"
    # Task 4 c2-r2 s5-s7: transformers 5.x kernelizes layers with Hub kernels unless USE_HUB_KERNELS is false, which
    # fails under HF_HUB_OFFLINE (Llama rotary). The c4-r1 image has no `kernels` package, but never rely on that.
    export USE_HUB_KERNELS=0
    KIND=$(python3 -m artemotion.c5 kind --session "$SESSION") || { echo "c5_round has sessions 1-32" >&2; exit 4; }
    echo "c5 session $SESSION kind $KIND"
    [ -d "$TASK/.git" ] || git clone --depth 1 https://github.com/artemotion-28/artemotion-28 "$TASK"
    [ -s "$TASK/annotations/artelingo28_train_val.csv" ] || { echo "FATAL task data missing after clone" >&2; exit 6; }
    case "$KIND" in
      llm)
        pip install -q "bitsandbytes==${BNB_VERSION:-0.50.2}" "peft==${PEFT_VERSION:-0.18.0}" \
          || { echo "FATAL pip install bitsandbytes / peft failed" >&2; exit 7; }
        pip uninstall -y torchao || true ;;   # c3-r1 s5: Kaggle torchao 0.10.0 vs peft's version check -> ImportError
      mono)
        pip install -q "py_vncorenlp==0.1.4" || echo "WARN py_vncorenlp install failed: PhoBERT (exploratory) will be dropped" ;;
    esac
    pip freeze > "$PACK/env.txt" 2>/dev/null || true
    python3 - "$KIND" <<'PY' || { echo "FATAL core imports / versions failed" >&2; exit 8; }
import sys
import pandas, scipy, sklearn, torch, transformers
print("versions torch", torch.__version__, "transformers", transformers.__version__, "sklearn", sklearn.__version__,
      "pandas", pandas.__version__, flush=True)
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
assert v >= (4, 46), f"transformers {transformers.__version__} < 4.46 (non-reentrant checkpointing kwargs needed)"
if sys.argv[1] == "llm":
    import bitsandbytes, peft
    from peft import LoraConfig, get_peft_model  # noqa: F401
    from transformers import BitsAndBytesConfig  # noqa: F401
    print("bitsandbytes", bitsandbytes.__version__, "peft", peft.__version__, flush=True)
    assert peft.__version__ == "0.18.0" and bitsandbytes.__version__ == "0.50.2", "pins not what Python imports"
PY
    if [ "$KIND" != cpu ]; then NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -gt 2 ] && NG=2; export NUM_GPUS="$NG"; fi
    python3 -m artemotion.c5 prefetch --session "$SESSION" --out "$PACK" \
      || { echo "FATAL model download failed (see prefetch.json)" >&2; exit 7; }
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    hb "setup done"
    python3 -m artemotion.c5 session --session "$SESSION" --size smoke --out "$PACK/smoke" \
      || { echo "SELF-SMOKE FAILED (session $SESSION): see smoke/report_c5_s$SESSION.json and smoke/ft_progress.log" >&2; exit 9; }
    hz partial --src "$PACK" --extra "$SESSION_LOG" >/dev/null || true
    hb "self-smoke passed"
    python3 -m artemotion.c5 session --session "$SESSION" --size full --out "$PACK"
    ;;
  ff_fit|ff_dry|ff_test)
    # FINAL FIT (round ff-r1, cycles.md FF, PROTOCOL 2026-12-12; code src/artemotion/ff.py). Sessions:
    #   ff_fit  (GPU)  1 text + mm | 2 text only | 3 mm only: train+val fits -> PRIVATE HF repo (seeds already there skipped)
    #   ff_dry  (CPU)  4 C0 reproduction on dev + ST2/ST3 test-path rehearsal | 5 ST1 final system on dev from the HF repo
    #   ff_test (CPU)  6 ST3 test (from 10 Jan) | 7 ST2 test (from 17 Jan 00:00 UTC) | 8 ST1 test (from 17 Jan 06:00 UTC)
    # Test input: the fresh clone below (organisers add phase_inputs/test/ + test images to GitHub); if the clone lacks it,
    # the private HF dataset in configs/FF_final.json test_hf_dataset (same layout). Environment = the image as is
    # (nothing installed or upgraded; versions vs the c4-r1 pin -> env_check.json, drift logged). HF_TOKEN from the
    # manifest secrets is never printed. Every session SELF-SMOKES (same code, --size smoke into $PACK/smoke, the real
    # HF calls: a 12 MB upload/download/delete self-test in ff_fit) and exits 9 within minutes on failure.
    # Full-run exit codes: 0 ok, 1 gate or missing output, 6 test input missing, 20 ST1 fallback used (zip still written).
    export ARTEMOTION_DATA="$TASK" PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false ARTEMOTION_CACHE="/kaggle/temp/cache"
    export HF_HOME="${HF_HOME:-/kaggle/temp/hf}" FF_ART_DIR="/kaggle/temp/ff_art" FF_WEIGHTS_DIR="/kaggle/temp/ff_weights"
    export FF_BASE_DIR="/kaggle/temp/ff_base" USE_HUB_KERNELS=0
    [ -d "$TASK/.git" ] || git clone --depth 1 https://github.com/artemotion-28/artemotion-28 "$TASK"
    [ -s "$TASK/annotations/artelingo28_train_val.csv" ] || { echo "FATAL task data missing after clone" >&2; exit 6; }
    git -C "$TASK" log -1 --format='task repo commit %h %ci' || true
    ls "$TASK/phase_inputs/test" 2>/dev/null | sed 's/^/task repo phase_inputs\/test: /' || echo "task repo has no phase_inputs/test yet"
    pip freeze > "$PACK/env.txt" 2>/dev/null || true
    python3 -m artemotion.ff env --stage "$STAGE" --out "$PACK" || { echo "FATAL core imports / versions failed" >&2; exit 8; }
    if [ "$STAGE" != ff_dry ] || [ "$SESSION" != 4 ]; then
      [ -n "${HF_TOKEN:-}" ] || { echo "FATAL HF_TOKEN not set (manifest secrets: [\"HF_TOKEN\"])" >&2; exit 7; }
    fi
    if [ "$STAGE" = ff_fit ]; then NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -gt 2 ] && NG=2; export NUM_GPUS="$NG"; fi
    hb "setup done"
    python3 -m artemotion.ff session --stage "$STAGE" --session "$SESSION" --size smoke --out "$PACK/smoke" \
      || { echo "SELF-SMOKE FAILED (stage $STAGE session $SESSION): see smoke/ft_progress.log" >&2; exit 9; }
    hz partial --src "$PACK" --extra "$SESSION_LOG" >/dev/null || true
    hb "self-smoke passed"
    python3 -m artemotion.ff session --stage "$STAGE" --session "$SESSION" --size full --out "$PACK"
    ls -l "$PACK/submission" 2>/dev/null || true
    ;;
  ff6_fit|ff6_dry|ff6_test)
    # FINAL FIT ff-r2 of A6 (cycles.md C6, PROTOCOL 2026-12-16 'C6'; code src/artemotion/ff6.py). RELEASE ONLY AFTER H6
    # PASSED: `ff6 guard` exits 11 unless configs/FF_A6.json carries 'A6 replaces b3' and every A6 weight (written by
    # `c6 merge --write-ff-config`). Sessions:
    #   ff6_fit  (GPU)  11 TAPT + af_plain_tapt_l96 seeds 42/123/2024 | 12 TAPT + seeds 7/99, train+val -> PRIVATE HF repo
    #   ff6_dry  (CPU)  13 A6 on the dev inputs from the hub (CPU path; gates as ff-r1-s5)
    #   ff6_test (CPU)  14 ST1 TEST with A6 (from 17 Jan 06:00 UTC); fallback = the ff-r1 chain b3 -> b2 -> floor
    # Environment = the image as is (versions vs the c4-r1 / c5 pin -> env_check.json). HF_TOKEN never printed.
    # Full-run exit codes: 0 ok, 1 gate or missing output, 6 test input missing, 11 guard, 20 fallback used.
    export ARTEMOTION_DATA="$TASK" PYTHONPATH="$ROOT/src" TOKENIZERS_PARALLELISM=false ARTEMOTION_CACHE="/kaggle/temp/cache"
    export HF_HOME="${HF_HOME:-/kaggle/temp/hf}" FF_ART_DIR="/kaggle/temp/ff_art" FF_WEIGHTS_DIR="/kaggle/temp/ff_weights"
    export FF_BASE_DIR="/kaggle/temp/ff_base" TAPT_DIR="/kaggle/temp/tapt" USE_HUB_KERNELS=0
    python3 -m artemotion.ff6 guard || { echo "FATAL ff6 guard: H6 has not passed (see configs/FF_A6.json)" >&2; exit 11; }
    [ -d "$TASK/.git" ] || git clone --depth 1 https://github.com/artemotion-28/artemotion-28 "$TASK"
    [ -s "$TASK/annotations/artelingo28_train_val.csv" ] || { echo "FATAL task data missing after clone" >&2; exit 6; }
    git -C "$TASK" log -1 --format='task repo commit %h %ci' || true
    ls "$TASK/phase_inputs/test" 2>/dev/null | sed 's/^/task repo phase_inputs\/test: /' || echo "task repo has no phase_inputs/test yet"
    pip freeze > "$PACK/env.txt" 2>/dev/null || true
    python3 -m artemotion.ff6 env --stage "$STAGE" --out "$PACK" || { echo "FATAL core imports / versions failed" >&2; exit 8; }
    [ -n "${HF_TOKEN:-}" ] || { echo "FATAL HF_TOKEN not set (manifest secrets: [\"HF_TOKEN\"])" >&2; exit 7; }
    if [ "$STAGE" = ff6_fit ]; then NG=$(nvidia-smi -L | grep -c GPU); [ "$NG" -gt 2 ] && NG=2; export NUM_GPUS="$NG"; fi
    hb "setup done"
    python3 -m artemotion.ff6 session --stage "$STAGE" --session "$SESSION" --size smoke --out "$PACK/smoke" \
      || { echo "SELF-SMOKE FAILED (stage $STAGE session $SESSION): see smoke/ft_progress.log" >&2; exit 9; }
    hz partial --src "$PACK" --extra "$SESSION_LOG" >/dev/null || true
    hb "self-smoke passed"
    python3 -m artemotion.ff6 session --stage "$STAGE" --session "$SESSION" --size full --out "$PACK"
    ls -l "$PACK/submission" 2>/dev/null || true
    ;;
  harness_selftest)
    # local/CI check of the kill path: a background group and a foreground job that outlive HARD_STOP
    bg_start sleep 3000
    python3 -c "import time; time.sleep(3000)"
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac
bg_kill_all
hb "stage done"
