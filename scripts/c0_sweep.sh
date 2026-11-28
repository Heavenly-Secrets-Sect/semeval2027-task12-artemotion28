#!/usr/bin/env bash
# C0 exploration: every variant is repeated grouped CV by painting (5 folds x seeds 42,123,2024) on the train split.
# Output: one log per variant in outputs/cv/. Count each line below against the variant budget in PROTOCOL.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONWARNINGS=ignore
mkdir -p outputs/cv
run() { name=$1; task=$2; spec=$3
  [ -s "outputs/cv/$name.log" ] && grep -q '^\[' "outputs/cv/$name.log" && { echo "skip $name"; return; }   # resume-safe
  python3 -m artemotion.cli cv --task "$task" --spec "$spec" --name "$name" > "outputs/cv/$name.log"; tail -n +1 "outputs/cv/$name.log" | grep -v '^\['; }
# ST3 (official LR is the reference, not a variant)
run st3_official_b32   st3 '{"model":"official","emb":"b32"}'
run st3_ridge_b32      st3 '{"model":"ridge","emb":"b32","lam_shared":10,"lam_lang":10}'
run st3_ridge_l14      st3 '{"model":"ridge","emb":"l14","lam_shared":10,"lam_lang":10}'
run st3_ridge_cat_10_10  st3 '{"model":"ridge","emb":"cat","lam_shared":10,"lam_lang":10}'
run st3_ridge_cat_30_10  st3 '{"model":"ridge","emb":"cat","lam_shared":30,"lam_lang":10}'
run st3_ridge_cat_10_30  st3 '{"model":"ridge","emb":"cat","lam_shared":10,"lam_lang":30}'
# ST2
run st2_blend          st2 '{"model":"blend"}'
run st2_shrink_C1      st2 '{"model":"shrink","C":1.0}'
run st2_shrink_slope   st2 '{"model":"shrink","C":0.3,"slope":true}'
# ST1 (tau grid is evaluated inside each run)
run st1_text_C1        st1 '{"C":1.0,"scale":0}'
run st1_text_C3        st1 '{"C":3.0,"scale":0}'
run st1_mm_C3_s1       st1 '{"C":3.0,"scale":1.0}'
