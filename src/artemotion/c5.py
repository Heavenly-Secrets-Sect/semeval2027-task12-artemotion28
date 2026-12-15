"""C5 (c5-r1 factorial core, c5-r2 LLM / monolingual / cheap rows): LARE x backbone factorial with a-priori routing.
Spec: PROPOSAL-v2 §4; pre-registration: PROTOCOL.md 2026-12-05 (H5a-H5c, K1-K4); card: cycles.md C5.

    python -m artemotion.c5 session  --session K --size smoke|full --out DIR   self-smoke, then the real work
    python -m artemotion.c5 prefetch --session K                              download every model of session K
    python -m artemotion.c5 kind     --session K                              enc|tapt|llm|mono|cpu (run_kaggle.sh)
    python -m artemotion.c5 plan                                              session -> arms -> planned wall / GPU-h
    python -m artemotion.c5 merge    --roots D1,... --c4-roots C1,... --out DIR  H5a/H5b/H5c verdicts (CPU, ingest)
    internal: worker --jobs-file F | anchors --session K | cpu (session 22)

Sessions: c5-r1 = 1-12 (XLM-R-large 1-5, AfroXLMR-76L+TAPT 6-10, Glot500 + Serengeti 11-12); c5-r2 GPU = 13-21
(Qwen3-8B 13-14, Llama-3.1-8B 15-16, Aya-expanse-8B 17-18 with tiny-aya and the few-shot row on their spare lanes,
monolingual 19, mmBERT 20, LaBSE / mDeBERTa / probes / kNN 21); c5-r2 CPU = 22 (accelerator none, separate manifest);
repair c5-rep = 23-30; round c6-r1 = 31-32 (AfroXLMR-76L+TAPT plain seeds 7/99 + dev fits; PROTOCOL 2026-12-16 C6).
Every session first SELF-SMOKES exactly its own arms (--size smoke: 240 paintings, seed 42, fold 0 + the dev fit of
every arm, a train-mode memory probe at the real micro-batch on worst-case inputs at the real max_len, 3 optimiser
steps, predict, the real scorer, the inner nested blend, the official dev decoy / agreement check, partial zip) and
exits non-zero within minutes when a CONFIRMATORY family fails; a failing EXPLORATORY arm is dropped and logged.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import blend, c4, cv, data, ft, harness, lare, route

SEEDS3 = (42, 123, 2024)
SEEDS5 = (42, 123, 2024, 7, 99)
K = ft.K_FOLDS
TAU = blend.TAU
STAGE = "c5_round"
R1 = tuple(range(1, 13))
R2_GPU = tuple(range(13, 22))
R2_CPU = (22,)
MIN_EFFECT = ft.MIN_EFFECT
H5B_MIN = 0.010
SD_FLOOR = ft.FLOOR["sd"]


# ================================================================ arms (ids immutable once used)
def _enc(hf, max_len, lare_, ckpt, cost, backbone=None, languages=None, strip_zw=False, tapt=False, conf=False,
         segment=None):
    return dict(fam="enc", hf=hf, max_len=max_len, lare=lare_, ckpt=ckpt, cost=cost, backbone=backbone,
                languages=languages, strip_zw=strip_zw, tapt=tapt, confirmatory=conf, segment=segment)


BACKBONES = {"xl": ("FacebookAI/xlm-roberta-large", 96, True, "large96", None),
             "af": ("Davlan/afro-xlmr-large-76L", 96, True, "large96", None),
             "gl": ("cis-lmu/glot500-base", 96, False, "base96", None),
             "se": ("UBC-NLP/serengeti", 64, False, "se64", lare.AFRICAN)}
CELL = {"xl": ("xl_plain_l96", "xl_lare_l96"), "af": ("af_plain_tapt_l96", "af_lare_tapt_l96"),
        "gl": ("gl_plain_l96", "gl_lare_l96"), "se": ("se_plain_l64_afr", "se_lare_l64_afr")}
ARMS = {}
for _bb, (_hf, _ml, _ck, _co, _lg) in BACKBONES.items():
    for _arm, _lare in zip(CELL[_bb], (False, True)):
        ARMS[_arm] = _enc(_hf, _ml, _lare, _ck, _co, _bb, _lg, tapt=_bb == "af", conf=True)
ARMS.update({
    "mmbert_plain_l192": _enc("jhu-clsp/mmBERT-base", 192, False, False, "mmbert192"),
    "labse_plain_l96": _enc("setu4993/LaBSE", 96, False, False, "base96"),
    "labse_lare_l96": _enc("setu4993/LaBSE", 96, True, False, "base96"),
    "mdeberta_plain_l96": _enc("microsoft/mdeberta-v3-base", 96, False, False, "deb96"),
})
# monolingual encoders (F-tokenizer §1; UzBERT, KazakhBERTmulti, MyanmarBERT, HausaBERTa excluded by F), own language
MONO = [("phobert", "vinai/phobert-base-v2", "Vietnamese", "base"), ("klue", "klue/roberta-large", "Korean", "large"),
        ("wangchan", "airesearch/wangchanberta-base-att-spm-uncased", "Thai", "base"),
        ("indobert", "indobenchmark/indobert-large-p2", "Indonesian", "large"),
        ("muril", "google/muril-large-cased", "Hindi", "large"), ("muril", "google/muril-large-cased", "Tamil", "large"),
        ("muril", "google/muril-large-cased", "Urdu", "large"),
        ("berturk", "dbmdz/bert-base-turkish-cased", "Turkish", "base"),
        ("kazroberta", "kz-transformers/kaz-roberta-conversational", "Kazakh", "base"),
        ("kyrgyzbert", "metinovadilet/KyrgyzBert", "Kyrgyz", "base"),
        ("tahrirchi", "tahrirchi/tahrirchi-bert-base", "Uzbek", "base"),
        ("tagalog", "jcblaise/roberta-tagalog-large", "Tagalog", "large"),
        ("burmeseroberta", "saihtaungkham/BurmeseRoBERTa", "Burmese", "base"),
        ("darijabert", "SI2M-Lab/DarijaBERT", "Darija", "base"),
        ("swahiliroberta", "flax-community/roberta-swahili", "Swahili", "base")]
for _n, _hf, _lg, _sz in MONO:
    for _form, _lare in (("plain", False), ("lare", True)):
        ARMS[f"mono_{_n}_{lare.ISO[_lg]}_{_form}_l64"] = _enc(
            _hf, 64, _lare, _sz == "large", f"mono_{_sz}", None, (_lg,), strip_zw=True,
            segment="vncorenlp" if _n == "phobert" else None)
LLM_ARMS = {"llm_qwen3_8b_plain_l256": ("qwen3_8b", "llm8b"), "llm_llama31_8b_plain_l256": ("llama31_8b", "llm8b"),
            "llm_ayaexp_8b_plain_l256": ("ayaexp_8b", "llm8b"), "llm_tinyaya_plain_l256": ("tinyaya", "llm3b")}
for _a, (_m, _c) in LLM_ARMS.items():
    ARMS[_a] = dict(fam="llm", model=_m, cost=_c, confirmatory=False)
ARMS["llm_qwen3_8b_fewshot8"] = dict(fam="fewshot", model="qwen3_8b", cost="fewshot", confirmatory=False)
PROBE_ARMS = ("fe_afrie5l_perlang_text", "fe_bgem3_perlang_text", "fe_qwen3emb4b_perlang_text", "fe_me5li_perlang_text")
KNN_ARMS = {"knn32_e5l_text": "e5l", "knn32_bgem3_text": "bgem3"}
for _a in PROBE_ARMS:
    ARMS[_a] = dict(fam="probe", cost="probes", confirmatory=False)
for _a in KNN_ARMS:
    ARMS[_a] = dict(fam="knn", cost="knn", confirmatory=False)
ARMS["fe_e5l_perlang_text"] = dict(fam="probe", cost="e5probe", confirmatory=False)   # DONE c4 component, for K3/kNN
CPU_ARMS = ("floor_nfc_text", "floor_fampool_text")
for _a in CPU_ARMS:
    ARMS[_a] = dict(fam="cpu", cost="cpu", confirmatory=False)
DEFERRED = {   # PROPOSAL-v2 r2 items not built in this round (see cycles.md C5): no GPU quota at stake
    "st2_b8_eb_clusters": "ST2 B8, underspecified in v2; CPU, next build",
    "st2_b9_st3_feature": "ST2 B9, CPU, next build", "st2_b10_pair_mlp": "ST2 B10, CPU, next build",
    "st3_b13_caption_distilled": "ST3 B13, CPU, next build", "st3_b12_concept_tags": "ST3 B12 (s21), next build",
    "d_diagnostics_c4": "D-style diagnostics on c4 OOF: c4 OOF files are not inside a Kaggle session; run locally",
    "row39_all_expert_blend": "CPU at merge time, next build",
}


def is_confirmatory(arm):
    return bool(ARMS[arm].get("confirmatory"))


# ================================================================ jobs and the session map
def J(kind, arm, seed=42, fold=None):
    return {"kind": kind, "arm": arm, "seed": seed, "fold": fold}


def job_id(j):
    f = "" if j["fold"] is None else f"_f{j['fold']}"
    return f"{j['kind']}:{j['arm']}:s{j['seed']}{f}"


def cell_jobs(arm, seeds, dev_seeds):
    return [J("cv", arm, s, f) for s in seeds for f in range(K)] + [J("dev", arm, s) for s in dev_seeds]


def backbone_jobs(bb):
    """Pre-registered r1 jobs of one backbone as scheduling UNITS: each dev job alone, then each (plain, LARE) pair of
    the same seed and fold together, so every session holds both arms (and K1 can compare them in-session).
    plain: 3 seeds, dev s42 only; LARE: 3 seeds, dev every seed."""
    plain, lr = CELL[bb]
    p, q = cell_jobs(plain, SEEDS3, (42,)), cell_jobs(lr, SEEDS3, SEEDS3)
    pcv, qcv = [j for j in p if j["kind"] == "cv"], [j for j in q if j["kind"] == "cv"]
    return [[j] for j in p + q if j["kind"] == "dev"] + [list(pair) for pair in zip(pcv, qcv)]


# ---------------------------------------------------------------- cost table (T4 hours per job; PROPOSAL-v2 §4)
# COST_H_V1 = the table c5-r1/r2 were BUILT with: it fixes the session map of sessions 1-22 (frozen, never edit).
COST_H_V1 = {
    ("cv", "large96"): 1.8, ("dev", "large96"): 2.3,          # XLM-R-large class at 96 (measured 1.4-1.6 at 64)
    ("cv", "base96"): 0.55, ("dev", "base96"): 0.65,
    ("cv", "deb96"): 0.7, ("dev", "deb96"): 0.85,
    ("cv", "se64"): 0.2, ("dev", "se64"): 0.25,                # Serengeti, African rows only
    ("cv", "mmbert192"): 0.7, ("dev", "mmbert192"): 0.85,
    ("cv", "mono_base"): 0.05, ("dev", "mono_base"): 0.06, ("cv", "mono_large"): 0.09, ("dev", "mono_large"): 0.11,
    ("cv", "llm8b"): 3.75, ("dev", "llm8b"): 3.75,            # capped (K3)
    ("cv", "llm3b"): 1.8, ("dev", "llm3b"): 1.8,              # tiny-aya; capped at 3.75 too (deadline-gated)
    ("tapt", "tapt"): 0.8,                                     # bucketed batches, masked-position LM head
    ("fewshot", "fewshot"): 1.5, ("probes", "probes"): 0.3, ("probes", "e5probe"): 0.15, ("knn", "knn"): 0.2,
    ("cpu", "cpu"): 1.5,                                       # session 22, CPU hours per row (no GPU)
}
# COST_H = measured (c5-r1/r2 job_times.jsonl, single attempts, waits excluded; max over sessions, ~x1.1-1.2):
# cv large96 1.43-1.64 h, dev large96 1.78-1.95, TAPT 1.40-1.42 (v1 0.8: s6 lost a job), cv base96 0.52-0.68,
# dev base96 0.65-0.74, mmBERT@192 cv 0.87-0.94 / dev 1.08-1.14 (v1 0.7/0.85), tiny-aya cv 2.85-2.96 / dev 3.37
# (v1 1.8), few-shot 1.63, e5 probe 0.12-0.13. Serengeti and mDeBERTa never ran: base96-derived estimates.
# Used for planning (repair sessions 23-30), the JobClock priors and the plan table.
COST_H = dict(COST_H_V1)
COST_H.update({
    ("cv", "base96"): 0.75, ("dev", "base96"): 0.85,
    ("cv", "deb96"): 0.9, ("dev", "deb96"): 1.1,
    ("cv", "se64"): 0.25, ("dev", "se64"): 0.3,
    ("cv", "mmbert192"): 1.05, ("dev", "mmbert192"): 1.3,
    ("cv", "llm3b"): 3.3, ("dev", "llm3b"): 3.75,
    ("tapt", "tapt"): 1.7, ("fewshot", "fewshot"): 1.8,
})
SETUP_H = {"enc": 0.1, "tapt": 0.1, "llm": 0.25, "mono": 0.15, "cpu": 0.05}
SMOKE_H = {"enc": 0.25, "tapt": 0.3, "llm": 0.45, "mono": 0.35, "cpu": 0.1}
MAX_PLANNED_WALL_H = 8.5


def job_cost(j, table=None):
    table = COST_H if table is None else table
    arm = j["arm"]
    if j["kind"] == "tapt":
        return table[("tapt", "tapt")]
    return table[(j["kind"], ARMS[arm]["cost"])]


def lane_wall(lane, table=None):
    return float(sum(job_cost(j, table) for j in lane))


def balance(jobs, n=2, start=None, table=None):
    """Greedy least-loaded assignment (dev jobs first, then the given order); returns lanes."""
    lanes, load = [[] for _ in range(n)], list(start or [0.0] * n)
    for j in sorted(jobs, key=lambda x: x["kind"] != "dev"):
        g = int(np.argmin(load))
        lanes[g].append(j)
        load[g] += job_cost(j, table)
    return lanes


def lane_order(lane):
    """Within a lane: TAPT, probes first; then plain cv, plain dev, LARE cv, LARE dev (plain jobs hide the anchor
    latency of the first LARE job); LLM / other kinds keep their order."""
    def key(j):
        a = ARMS.get(j["arm"], {})
        pri = {"tapt": 0, "probes": 1}.get(j["kind"], 2)
        return (pri, bool(a.get("lare")), j["kind"] == "dev")
    return sorted(lane, key=key)


def _spread(units, n, table=None):
    """Greedy least-loaded assignment of job units to n sessions (units in the given order: dev jobs first)."""
    parts, load = [[] for _ in range(n)], [0.0] * n
    for u in units:
        g = int(np.argmin(load))
        parts[g].extend(u)
        load[g] += sum(job_cost(j, table) for j in u)
    return parts


def _mono_jobs():
    arms = [a for a in ARMS if a.startswith("mono_")]
    return [j for a in arms for j in cell_jobs(a, (42,), (42,))]


def _llm(m, kind, f=None):
    arm = {"qwen3_8b": "llm_qwen3_8b_plain_l256", "llama31_8b": "llm_llama31_8b_plain_l256",
           "ayaexp_8b": "llm_ayaexp_8b_plain_l256", "tinyaya": "llm_tinyaya_plain_l256"}[m]
    return J(kind, arm, 42, f)


def _e5():
    return J("probes", "fe_e5l_perlang_text", 42)


def build_sessions():
    """session -> {release, kind, lanes: [[job, ...], [job, ...]]} for the full size (the smoke derives from it)."""
    S = {}
    V1 = COST_H_V1   # sessions 1-22 keep the map they were released with
    for k, part in enumerate(_spread(backbone_jobs("xl"), 5, V1), start=1):
        S[k] = {"release": "c5-r1", "kind": "enc", "lanes": [lane_order(x) for x in balance(part, table=V1)]}
    for k, part in enumerate(_spread(backbone_jobs("af"), 5, V1), start=6):
        tapt = J("tapt", "af_lare_tapt_l96", 42)
        t = job_cost(tapt, V1)
        lanes = balance(part, 2, start=[t, t], table=V1)   # lane 1 waits for TAPT (it needs the adapted backbone)
        lanes[0] = [tapt] + lanes[0]
        S[k] = {"release": "c5-r1", "kind": "tapt", "lanes": [lane_order(x) for x in lanes], "tapt_wait": t}
    for k, part in enumerate(_spread(backbone_jobs("gl") + backbone_jobs("se"), 2, V1), start=11):
        S[k] = {"release": "c5-r1", "kind": "enc", "lanes": [lane_order(x) for x in balance(part, table=V1)]}
    q, ll, ay, ta = "qwen3_8b", "llama31_8b", "ayaexp_8b", "tinyaya"
    fs = J("fewshot", "llm_qwen3_8b_fewshot8", 42, 0)
    llm_lanes = {
        13: [[_e5(), _llm(q, "cv", 0), _llm(q, "cv", 1)], [_llm(q, "cv", 2), _llm(q, "cv", 3)]],
        14: [[_e5(), _llm(q, "cv", 4), _llm(ta, "cv", 0), _llm(ta, "cv", 1)], [_llm(q, "dev"), fs, _llm(ta, "cv", 2)]],
        15: [[_e5(), _llm(ll, "cv", 0), _llm(ll, "cv", 1)], [_llm(ll, "cv", 2), _llm(ll, "cv", 3)]],
        16: [[_e5(), _llm(ll, "cv", 4), _llm(ta, "cv", 3)], [_llm(ll, "dev"), _llm(ta, "cv", 4)]],
        17: [[_e5(), _llm(ay, "cv", 0), _llm(ay, "cv", 1)], [_llm(ay, "cv", 2), _llm(ay, "cv", 3)]],
        18: [[_e5(), _llm(ay, "cv", 4)], [_llm(ay, "dev"), _llm(ta, "dev")]],
    }
    for k, lanes in llm_lanes.items():
        S[k] = {"release": "c5-r2", "kind": "llm", "lanes": lanes}
    S[19] = {"release": "c5-r2", "kind": "mono", "lanes": [lane_order(x) for x in balance(_mono_jobs(), table=V1)]}
    S[20] = {"release": "c5-r2", "kind": "enc",
             "lanes": [lane_order(x) for x in balance(cell_jobs("mmbert_plain_l192", SEEDS3, SEEDS3), table=V1)]}
    s21 = (cell_jobs("labse_plain_l96", (42,), (42,)) + cell_jobs("labse_lare_l96", (42,), (42,))
           + cell_jobs("mdeberta_plain_l96", (42,), (42,)))
    head = [_e5()] + [J("probes", a, 0) for a in PROBE_ARMS] + [J("knn", a, 0) for a in KNN_ARMS]
    lanes = balance(s21, 2, start=[lane_wall(head, V1), 0.0], table=V1)
    lanes[0] = head + lanes[0]
    S[21] = {"release": "c5-r2", "kind": "enc", "lanes": [lane_order(x) for x in lanes]}
    S[22] = {"release": "c5-r2-cpu", "kind": "cpu", "lanes": [[J("cpu", a, 0) for a in CPU_ARMS]]}
    S.update(repair_sessions(S))
    return S


# ---------------------------------------------------------------- repair round c5-rep (sessions 23-30)
# Every pre-registered cell that c5-r1 / c5-r2 did not deliver (cycles.md C5 'Repair'; PROTOCOL amendment c):
#   r1 s1  cv:xl_lare_l96:s123_f1   first attempt failed K4, the retry OOMed (net not freed) -> the RETRY only (seed 1123)
#   r1 s5  cv:xl_lare_l96:s123_f0, s2024_f0   replaced by K1 (in-session fire) -> rerun, K1 reported only
#   r1 s6  cv:af_lare_tapt_l96:s2024_f1   HARD_STOP gate (TAPT wait counted as job time) -> rerun (+ TAPT)
#   r1 s11 every Serengeti job (tokenizer TypeError); r1 s12 never ran (queued behind a 2nd version of the slug)
#   r2 s13-s18 every 8B LLM job (s13/s17 never ran; s14/s15/s16/s18 smoke loss guard dropped Qwen/Llama/Aya)
#   r2 s21 mdeberta_plain_l96 (fp16 checkpoint -> 'Attempting to unscale FP16 gradients')
REPAIR = tuple(range(23, 31))
REPAIR_RELEASE = "c5-rep"


def _rep(j, **kw):
    """A repair job: K1 is reported, never acted on (amendment c); extra keys ride along in the jobs file."""
    return dict(j, k1="report", **kw)


def repair_sessions(S):
    R = {}
    xl = [_rep(J("cv", "xl_lare_l96", 123, 1), retry_only=True, retry_of="c5-r1 s1"),
          _rep(J("cv", "xl_lare_l96", 123, 0)), _rep(J("cv", "xl_lare_l96", 2024, 0))]
    tapt = J("tapt", "af_lare_tapt_l96", 42)
    af = _rep(J("cv", "af_lare_tapt_l96", 2024, 1))
    # lane 0: TAPT, then the AF job (no wait) and one XL job; lane 1: two XL jobs (no AF job: never waits for TAPT)
    R[23] = {"release": REPAIR_RELEASE, "kind": "tapt", "tapt_wait": 0.0,
             "lanes": [[tapt, af, xl[2]], [xl[0], xl[1]]]}
    s11 = [j for lane in S[11]["lanes"] for j in lane if j["arm"].startswith("se_")]
    s12 = [j for lane in S[12]["lanes"] for j in lane]
    gs = [_rep(j) for j in s11 + s12]
    md = [_rep(j) for j in cell_jobs("mdeberta_plain_l96", (42,), (42,))]
    # units: plain/LARE pairs of the same backbone, seed and fold together (as in r1); dev jobs alone
    by = {}
    for j in gs:
        if j["kind"] == "cv":
            by.setdefault((ARMS[j["arm"]]["backbone"], j["seed"], j["fold"]), []).append(j)
    units = [[j] for j in gs if j["kind"] == "dev"] + list(by.values()) + [[j] for j in md]
    for k, part in enumerate(_spread(units, 2), start=24):
        R[k] = {"release": REPAIR_RELEASE, "kind": "enc", "lanes": [lane_order(x) for x in balance(part)]}
    q, ll, ay = "qwen3_8b", "llama31_8b", "ayaexp_8b"
    L = lambda m, kind, f=None: _rep(_llm(m, kind, f))
    e5 = _rep(_e5())
    llm = {26: [[e5, L(q, "cv", 0), L(q, "cv", 1)], [L(q, "cv", 2), L(q, "cv", 3)]],
           27: [[e5, L(ll, "cv", 0), L(ll, "cv", 1)], [L(ll, "cv", 2), L(ll, "cv", 3)]],
           28: [[e5, L(ay, "cv", 0), L(ay, "cv", 1)], [L(ay, "cv", 2), L(ay, "cv", 3)]],
           29: [[e5, L(q, "cv", 4), L(ll, "cv", 4)], [L(q, "dev"), L(ll, "dev")]],
           30: [[e5, L(ay, "cv", 4)], [L(ay, "dev")]]}
    for k, lanes in llm.items():
        R[k] = {"release": REPAIR_RELEASE, "kind": "llm", "lanes": lanes}
    return R


# ---------------------------------------------------------------- round c6-r1 (sessions 31-32; PROTOCOL 2026-12-16 C6)
# H6 needs af_plain_tapt_l96 on 5 seeds with dev fits for every seed. In hand (c5-r1 s6-s10): CV seeds 42/123/2024,
# dev seed 42. c6-r1 adds CV seeds 7/99 (10 folds) and the train-only dev fits of seeds 123/2024/7/99, with the c5
# code, arm, TAPT (in-session, lane 0 first; lane 1 waits for it) and pins unchanged. floor / e5 come from c4-r1.
C6 = (31, 32)
C6_RELEASE = "c6-r1"
C6_ARM = "af_plain_tapt_l96"
# MEASURED AF+TAPT times (c5-r1 s6-s10 job_times.jsonl, waits excluded): TAPT 5022-5117 s (1.39-1.42 h), cv
# af_plain 5151-5512 s (1.43-1.53 h), cv af_lare up to 5889 s (1.64 h), dev af_plain s42 6833 s (1.90 h), dev af_lare
# 6403-6650 s; setup + self-smoke 0.05-0.07 h. Planning table = the maxima rounded up (~5 %).
COST_H_C6 = dict(COST_H)
COST_H_C6.update({("cv", "large96"): 1.6, ("dev", "large96"): 2.0, ("tapt", "tapt"): 1.45})


def c6_sessions():
    """s31: TAPT + 9 CV folds (seed 7 all, seed 99 f0-f2); s32: TAPT + seed 99 f3-f4 + the 4 dev fits."""
    cv = lambda s, f: J("cv", C6_ARM, s, f)
    dev = lambda s: J("dev", C6_ARM, s)
    tapt = J("tapt", C6_ARM, 42)
    t = COST_H_C6[("tapt", "tapt")]
    lanes = {31: [[tapt, cv(7, 0), cv(7, 1), cv(7, 2), cv(99, 0)], [cv(7, 3), cv(7, 4), cv(99, 1), cv(99, 2)]],
             32: [[tapt, cv(99, 3), dev(123), dev(2024)], [cv(99, 4), dev(7), dev(99)]]}
    return {k: {"release": C6_RELEASE, "kind": "tapt", "tapt_wait": t, "lanes": v} for k, v in lanes.items()}


SESSIONS = build_sessions()
SESSIONS.update(c6_sessions())


def session_arms(k):
    return sorted({j["arm"] for lane in SESSIONS[k]["lanes"] for j in lane})


def planned_wall(k):
    """Planned wall (h) of a session: setup + smoke + the slowest lane (lane 1 of a TAPT session starts after TAPT)."""
    s = SESSIONS[k]
    lanes = s["lanes"]
    table = {REPAIR_RELEASE: COST_H, C6_RELEASE: COST_H_C6}.get(s["release"], COST_H_V1)   # r1/r2: their own plan
    walls = []
    for i, lane in enumerate(lanes):
        w = lane_wall(lane, table)
        if s["kind"] == "tapt" and i == 1:
            w += s.get("tapt_wait", 0.0)
        walls.append(w)
    return SETUP_H[s["kind"]] + SMOKE_H[s["kind"]] + max(walls)


def plan_table():
    rows = []
    for k, s in SESSIONS.items():
        w = planned_wall(k)
        rows.append({"session": k, "release": s["release"], "kind": s["kind"], "arms": session_arms(k),
                     "jobs": sum(len(x) for x in s["lanes"]), "planned_wall_h": round(w, 2),
                     "t4_gpu_h": 0.0 if s["kind"] == "cpu" else round(2 * w, 1)})
    return rows


# ================================================================ sizes, sanity
SIZES = {"smoke": dict(n_paintings=240, max_steps=3, loss_max=None, min_classes=1, max_top_share=1.0),
         "full": dict(n_paintings=None, max_steps=None, loss_max=1.5, min_classes=4, max_top_share=0.8)}


def train_ok(stats, size):
    """K4: finite losses, final-epoch mean (combined for LARE) loss below the size's limit, and a non-zero encoder /
    LoRA gradient at some optimiser step (the LARE encoder gets its first gradient at step 2)."""
    lim = SIZES[size]["loss_max"]
    el = stats.get("epoch_loss") or []
    if not el or not np.all(np.isfinite(el)) or not np.isfinite(stats.get("first_loss", np.nan)):
        return False, f"non-finite or missing loss {el}"
    if size == "full" and el[-1] >= lim:   # a smoke run (3 steps) is never judged on its loss level (c5-r2
        return False, f"final-epoch loss {el[-1]:.4f} >= {lim}"   # s14-s18: an untrained head starts above ln 8)
    if not stats.get("enc_grad_ok"):
        return False, "the encoder / adapters never received a gradient"
    if size == "full":   # 'a fold that never trained': the LARE start (= the floor) can already be below the limit
        steps, sk = int(stats.get("steps") or 0), int(stats.get("skipped_steps") or 0)
        if steps and sk > 0.5 * steps:
            return False, f"GradScaler skipped {sk}/{steps} optimiser steps (fp16 overflow): the model barely trained"
        if stats.get("lare") and not el[-1] < stats["first_loss"]:
            return False, f"LARE combined loss did not fall below its start ({el[-1]:.4f} >= {stats['first_loss']:.4f})"
    return True, (f"final-epoch loss {el[-1]:.4f} < {lim}" if size == "full" else
                  f"smoke: finite loss {el[-1]:.4f}, gradients ok (loss level not judged)")


def pred_ok(logp, size):
    lp = np.asarray(logp)
    if not np.isfinite(lp).all():
        return False, "non-finite predictions"
    sh = np.bincount(lp.argmax(1), minlength=8) / max(len(lp), 1)
    if (sh > 0).sum() < SIZES[size]["min_classes"] or sh.max() > SIZES[size]["max_top_share"]:
        return False, f"collapse: {int((sh > 0).sum())} classes predicted, top share {sh.max():.2f}"
    return True, f"{int((sh > 0).sum())} classes, top share {sh.max():.2f}"


def smoke_lanes(k):
    """The self-smoke of session k: fold 0 + the dev fit (seed 42) of every arm of the session, TAPT / probes / kNN /
    few-shot / CPU jobs at smoke size; arms alternate over the two lanes; TAPT first on lane 0."""
    s = SESSIONS[k]
    arms = session_arms(k)
    lanes = [[], []]
    if s["kind"] == "cpu":
        return [[J("cpu", a, 0) for a in CPU_ARMS]]
    first = [j for lane in s["lanes"] for j in lane if j["kind"] in ("tapt", "probes", "knn")]
    lanes[0].extend([dict(j, seed=42 if j["kind"] == "tapt" else j["seed"]) for j in first if j["kind"] == "tapt"])
    lanes[0].extend([j for j in first if j["kind"] in ("probes", "knn")])
    i = 0
    for a in arms:
        fam = ARMS[a]["fam"]
        if fam in ("enc", "llm"):
            lanes[i % 2].extend([J("cv", a, 42, 0), J("dev", a, 42)])
            i += 1
        elif fam == "fewshot":
            lanes[0].append(J("fewshot", a, 42, 0))
    return [x for x in lanes if x] or [[]]


def lanes_for(k, size):
    return smoke_lanes(k) if size == "smoke" else SESSIONS[k]["lanes"]


# ================================================================ data helpers
def train_frame(w, size):
    return c4.train_frame(w, "smoke" if size == "smoke" else "full")


def rows_of_arm(frame, arm):
    ls = ARMS[arm].get("languages")
    return frame[frame["language"].isin(ls)] if ls else frame


def langs_of(w):
    return sorted(w.rows1["language"].unique())


# ================================================================ anchors and floors (CPU, background, setsid)
def floor_path(out, seed, f):
    return Path(out) / "floor" / "text" / f"s{seed}_f{f}.npz"


def anchor_path(out, seed, f):
    return Path(out) / "anchors" / f"s{seed}_f{f}.npz"


def devfloor_path(out):
    return Path(out) / "dev" / "floor_text" / "s0.npz"


def anchor_tasks(lanes):
    """Ordered CPU tasks for the session's lanes: anchors of LARE cv jobs (by expected start), the dev anchor inputs of
    LARE dev jobs (all floor folds of the seed + the dev floor), then the floors of every other cv / dev job."""
    first, rest = [], []
    starts = []
    for lane in lanes:
        t = 0.0
        for j in lane:
            starts.append((t, j))
            t += job_cost(j) if j["kind"] in ("cv", "dev", "tapt", "fewshot") else 0.1
    for t, j in sorted(starts, key=lambda x: x[0]):
        a = ARMS.get(j["arm"], {})
        if j["kind"] == "cv" and a.get("lare"):
            first.append(("anchor", j["seed"], j["fold"]))
        elif j["kind"] == "dev" and a.get("lare"):
            first += [("floor", j["seed"], f) for f in range(K)] + [("devfloor", 0, None)]
        elif j["kind"] == "cv" and a.get("fam") in ("enc", "llm"):
            rest.append(("floor", j["seed"], j["fold"]))
        elif j["kind"] == "dev" and a.get("fam") in ("enc", "llm"):
            rest.append(("devfloor", 0, None))
        elif j["kind"] == "fewshot":
            rest.append(("floor", 42, 0))
    out, seen = [], set()
    for t in first + rest:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _floor_models(fit_df, langs, jobs):
    from . import st1
    present = sorted(fit_df["language"].unique())
    return st1.fit_all(fit_df, present, 3.0, None, 0.0, jobs)


def _floor_predict(models, frame):
    from . import st1
    missing = set(frame["language"]) - set(models)
    if missing:
        raise RuntimeError(f"floor has no model for {sorted(missing)}")
    return st1.predict_logp(models, frame)


def build_floor(out, tr, langs, seed, f, jobs, folds):
    p = floor_path(out, seed, f)
    if p.exists():
        return
    trp, tep = folds[seed][f]
    fit_df, te = tr[tr["painting"].isin(trp)], tr[tr["painting"].isin(tep)]
    lp = _floor_predict(_floor_models(fit_df, langs, jobs), te)
    lang_of = {lg: i for i, lg in enumerate(langs)}
    ft._atomic_npz(p, idx=te.index.to_numpy(), lang_idx=te["language"].map(lang_of).to_numpy(),
                   log_prior=ft.log_prior_matrix(fit_df, langs), logp=lp, logp_wrong=lp)


def build_anchor(out, tr, langs, seed, f, jobs, folds):
    """Cross-fitted anchor of the fit rows of outer fold (seed, f): inner 5-fold painting folds of the fit paintings,
    seeded by the outer seed. The held-out part is the floor fitted on the whole fit set (= floor OOF file)."""
    build_floor(out, tr, langs, seed, f, jobs, folds)
    p = anchor_path(out, seed, f)
    if p.exists():
        return
    trp, _ = folds[seed][f]
    fit_df = tr[tr["painting"].isin(trp)]
    lp, inner = lare.crossfit_anchor(fit_df, seed, lambda fr: _floor_models(fr, langs, jobs), _floor_predict)
    ft._atomic_npz(p, fit_idx=fit_df.index.to_numpy(), fit_logp=lp, inner_fold=inner)


def build_devfloor(out, w, tr, langs, jobs):
    from . import experiments as ex
    p = devfloor_path(out)
    if p.exists():
        return
    inp = ex.dev_st1_inputs(w, "dev")
    lp = _floor_predict(_floor_models(tr, langs, jobs), inp)
    ft._atomic_npz(p, ids=inp["id"].to_numpy().astype(str), logp=lp, log_prior=ft.log_prior_matrix(tr, langs))


def cmd_anchors(a):
    from . import experiments as ex
    out, size = Path(a.out), a.size
    log = out / "ft_progress.log"
    try:
        w = ex.World()
        tr = train_frame(w, size)
        langs = langs_of(w)
        folds = {}
        dropped = dropped_arms(out)   # arms dropped by prefetch / the smoke: no CPU time for their anchors
        tasks = anchor_tasks([[j for j in lane if j["arm"] not in dropped] for lane in lanes_for(int(a.session), size)])
        ck = harness.JobClock(out / "job_times.jsonl", {"anchor": 600.0, "floor": 120.0, "devfloor": 150.0})
        for kind, seed, f in tasks:
            if size == "full" and not ck.can_start(kind):
                harness.heartbeat(f"[anchors] HARD_STOP gate before {kind} s{seed} f{f}", log)
                break
            if seed not in folds and kind != "devfloor":
                folds[seed] = list(cv.painting_folds(tr["painting"], seed))
            t = time.time()
            try:
                if kind == "anchor":
                    build_anchor(out, tr, langs, seed, f, a.jobs, folds)
                elif kind == "floor":
                    build_floor(out, tr, langs, seed, f, a.jobs, folds)
                else:
                    build_devfloor(out, w, tr, langs, a.jobs)
                ck.record(kind, time.time() - t, True, f"s{seed} f{f}")
                ft._log(out, f"[anchors] {kind} s{seed} f{f} done in {time.time() - t:.0f}s")
            except Exception as e:  # noqa: BLE001
                ck.record(kind, time.time() - t, False, f"s{seed} f{f} {type(e).__name__}")
                ft._log(out, f"[anchors] {kind} s{seed} f{f} FAILED: {type(e).__name__}: {e}")
                (out / "anchors").mkdir(parents=True, exist_ok=True)
                (out / "anchors" / f"{kind}_s{seed}_f{f}.failed").write_text(f"{type(e).__name__}: {e}\n")
            harness.partial_zip(out if size == "full" else out.parent)
    finally:
        (out / "anchors").mkdir(parents=True, exist_ok=True)
        (out / "anchors" / "done").write_text(time.strftime("%F %T"))
    return 0


WAITED = [0.0]   # seconds this process spent in wait_for since the worker's last reset (excluded from job times)


def wait_for(paths, out, what, poll=15, builder=True, fail=()):
    """Block until every path exists. builder=True: the paths are anchors-builder outputs, so fail as soon as the builder
    has finished without them; fail=(marker paths): fail as soon as one exists (the producing job failed). Never past
    10 min before HARD_STOP (harness.Deadline)."""
    paths = [Path(p) for p in paths]
    done = Path(out) / "anchors" / "done"
    t0 = time.time()
    while not all(p.exists() for p in paths):
        if builder and done.exists() and not all(p.exists() for p in paths):
            raise RuntimeError(f"{what}: the anchors builder finished without {[str(p) for p in paths if not p.exists()]}")
        bad = [str(f) for f in fail if Path(f).exists()]
        if bad:
            raise RuntimeError(f"{what}: the producing job failed ({bad})")
        harness.check_deadline(600)
        time.sleep(poll)
    WAITED[0] += time.time() - t0
    if time.time() - t0 > 30:
        ft._log(out, f"[wait] {what}: waited {time.time() - t0:.0f}s")


def load_cv_anchor(out, seed, f, fit_df, te):
    """(anchor rows aligned with fit_df, anchor rows aligned with te)."""
    wait_for([anchor_path(out, seed, f), floor_path(out, seed, f)], out, f"anchor s{seed} f{f}")
    a = np.load(anchor_path(out, seed, f))
    fl = np.load(floor_path(out, seed, f))
    return align(a["fit_idx"], a["fit_logp"], fit_df.index), align(fl["idx"], fl["logp"], te.index)


def load_dev_anchor(out, seed, fit_df, inp):
    paths = [floor_path(out, seed, f) for f in range(K)] + [devfloor_path(out)]
    wait_for(paths, out, f"dev anchor s{seed}")
    zs = [np.load(floor_path(out, seed, f)) for f in range(K)]
    idx = np.concatenate([z["idx"] for z in zs])
    lp = np.concatenate([z["logp"] for z in zs])
    d = np.load(devfloor_path(out))
    return align(idx, lp, fit_df.index), align(d["ids"].astype(str), d["logp"], inp["id"].astype(str))


def align(keys, values, want):
    pos = {k: i for i, k in enumerate(np.asarray(keys).tolist())}
    want = np.asarray(want).tolist()
    miss = [x for x in want if x not in pos]
    if miss:
        raise RuntimeError(f"anchor misses {len(miss)} rows (e.g. {miss[:3]})")
    return np.asarray(values)[[pos[x] for x in want]]


# ================================================================ GPU jobs
class Ctx:
    def __init__(self, out, size):
        from . import experiments as ex
        self.out, self.size = Path(out), size
        self.w = ex.World()
        self.tr = train_frame(self.w, size)
        self.langs = langs_of(self.w)
        c4._LANGS[:] = self.langs
        self.lang_of = {lg: i for i, lg in enumerate(self.langs)}
        self._folds = {}
        self._inp = None
        self.probed = set()
        self.llm_plan = {}

    def folds(self, seed):
        if seed not in self._folds:
            self._folds[seed] = list(cv.painting_folds(self.tr["painting"], seed))
        return self._folds[seed]

    def inp(self):
        from . import experiments as ex
        if self._inp is None:
            self._inp = ex.dev_st1_inputs(self.w, "dev")
        return self._inp

    def log(self, msg):
        ft._log(self.out, msg)


def dropped_arms(out):
    p = Path(out) / "dropped_arms.json"
    return json.loads(p.read_text()) if p.exists() else {}


def drop_arm(out, arm, why):
    Path(out).mkdir(parents=True, exist_ok=True)
    d = dropped_arms(out)
    d[arm] = why
    tmp = Path(out) / f".dropped.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, Path(out) / "dropped_arms.json")


CONF_DROP = "CONFIRMATORY backbone failed"


def drop_backbone(out, arm, why):
    """A confirmatory smoke / download failure drops BOTH cells of that backbone (H5a needs the pair), so a session
    holding two confirmatory backbones (s11-s12: Glot500 + Serengeti) keeps the other one. The session still exits
    non-zero (report(): every confirmatory arm dropped -> smoke fails; any dropped -> full run fails)."""
    bb = ARMS[arm].get("backbone")
    for a in (CELL[bb] if bb in CELL else (arm,)):
        drop_arm(out, a, f"{CONF_DROP} ({arm}): {why}")


def conf_state(out, arms):
    """(confirmatory arms of the list, those still live)."""
    conf = [a for a in arms if is_confirmatory(a)]
    d = dropped_arms(out)
    return conf, [a for a in conf if a not in d]


def hf_path_of(ctx, arm):
    """The backbone path: the TAPT-adapted model when TAPT passed K2 (else the base id, logged); waits for TAPT."""
    spec = ARMS[arm]
    if not spec.get("tapt"):
        return spec["hf"], None
    res = Path(ctx.out) / "tapt" / "result.json"
    wait_for([res], ctx.out, "TAPT result", builder=False, fail=[res.with_suffix(".failed")])
    r = json.loads(res.read_text())
    return r["path"], r.get("used")


_SEGMENTERS = {}


def segmenter_for(spec):
    if spec.get("segment") != "vncorenlp":
        return None
    if "vncorenlp" in _SEGMENTERS:   # one JVM per process
        return _SEGMENTERS["vncorenlp"]
    import py_vncorenlp   # noqa: F401  (installed in session 19 only; absence drops the arm)
    d = Path(os.environ.get("VNCORENLP_DIR", "/kaggle/temp/vncorenlp"))
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "VnCoreNLP-1.2.jar").exists():
        py_vncorenlp.download_model(save_dir=str(d))
    cwd = os.getcwd()
    seg = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(d))
    os.chdir(cwd)   # VnCoreNLP changes the working directory
    _SEGMENTERS["vncorenlp"] = lambda caps: [" ".join(seg.word_segment(c)) if c.strip() else c for c in caps]
    return _SEGMENTERS["vncorenlp"]


def fit_checked(run, fit_df, anchor, seed, ctx, tag, retry_only=False):
    """K4 training sanity with one retry at seed + 1000, else FAILED_TRAINING. retry_only: the first attempt already
    failed K4 in an earlier session (logged there), so only the retry runs (repair round, amendment c)."""
    why = ""
    offs = (1000,) if retry_only and ctx.size == "full" else (0, 1000)
    for off in offs:
        st = {}
        net, dev = run.fit(fit_df, seed + off, ctx.out, anchor=anchor, max_steps=SIZES[ctx.size]["max_steps"], stats=st)
        ok, why = train_ok(st, ctx.size)
        if ok:
            return net, dev, dict(st, seed_used=seed + off, sanity=why, retry_only=bool(retry_only))
        ctx.log(f"[{tag}] training sanity failed (seed {seed + off}): {why}" + ("; retrying" if off != offs[-1] else ""))
        # c5-r1 s1: `ft.free(net)` only dropped free()'s own reference; this frame still held the model, so the retry
        # built a second XLM-R-large next to it -> CUDA OOM. Drop OUR reference, then collect.
        net = None
        _gc()
    raise RuntimeError(f"FAILED_TRAINING: {why}")


def enc_runner(ctx, arm):
    from . import enc5
    path, used = hf_path_of(ctx, arm)
    run = enc5.EncRunner(arm, ARMS[arm], ctx.langs, path)
    run.segment = segmenter_for(ARMS[arm])
    if (arm, path) not in ctx.probed:   # memory probe once per arm and process: fails the job at once on OOM
        enc5.memory_probe(run, rows_of_arm(ctx.tr, arm), ctx.out)
        ctx.probed.add((arm, path))
    return run, used


def k1_path(out, bb):
    return Path(out) / f"k1_{bb}.json"


def k1_state(out, bb):
    p = k1_path(out, bb)
    return json.loads(p.read_text()) if p.exists() else None


def k1_record(out, bb, rec):
    """First LARE CV job of a backbone in the session writes the K1 check (first writer wins)."""
    p = k1_path(out, bb)
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return
    with os.fdopen(fd, "w") as h:
        h.write(json.dumps(rec, indent=1, default=float))


def k1_replacement(job):
    """K1: a LARE job after a failed K1 check becomes the plain job of the same backbone at seed 7 (dev: seed 7)."""
    plain = CELL[ARMS[job["arm"]]["backbone"]][0]
    return dict(job, arm=plain, seed=7, k1_replaces=job_id(job))


def f1_rows(gold, logp, prior, tau=TAU):
    return blend.FastF1(gold)(blend.decide_rows(logp, prior, tau))


def enc_cv_job(ctx, job):
    arm, seed, f = job["arm"], job["seed"], job["fold"]
    spec = ARMS[arm]
    trp, tep = ctx.folds(seed)[f]
    fit_df = rows_of_arm(ctx.tr[ctx.tr["painting"].isin(trp)], arm)
    te = rows_of_arm(ctx.tr[ctx.tr["painting"].isin(tep)], arm)
    a_fit = a_te = None
    if spec["lare"]:
        a_fit, a_te = load_cv_anchor(ctx.out, seed, f, fit_df, te)
    run, used = enc_runner(ctx, arm)
    net, dev, st = fit_checked(run, fit_df.reset_index(drop=True), a_fit, seed, ctx, job_id(job),
                               retry_only=bool(job.get("retry_only")))
    try:
        comb, dense = run.predict(net, dev, te, a_te)
    finally:
        ft.free(net)
    ok, why = pred_ok(comb, ctx.size)
    if not ok:
        raise RuntimeError(f"FAILED_PREDICTION: {why}")
    prior = ft.log_prior_matrix(fit_df, ctx.langs)
    li = te["language"].map(ctx.lang_of).to_numpy()
    d = ctx.out / "cv" / arm
    ft._atomic_npz(d / f"s{seed}_f{f}.npz", idx=te.index.to_numpy(), lang_idx=li, log_prior=prior, logp=comb,
                   logp_wrong=comb, logp_dense=dense)
    meta = {**st, **job, "n_fit": len(fit_df), "n_test": len(te), "pred_check": why, "backbone_path": run.hf, "tapt": used}
    gold = te
    meta["f1"] = f1_rows(gold, comb, prior[li])
    if spec["lare"]:
        fl = np.load(floor_path(ctx.out, seed, f))
        meta["floor_f1_same_rows"] = f1_rows(gold, align(fl["idx"], fl["logp"], te.index), prior[li])
        meta["dense_f1"] = f1_rows(gold, dense, prior[li])
        bb = spec["backbone"]
        if bb:
            rec = {"job": job_id(job), "lare_f1": meta["f1"], "floor_f1": meta["floor_f1_same_rows"],
                   "pass": bool(meta["f1"] >= meta["floor_f1_same_rows"]), "size": ctx.size}
            k1_record(ctx.out, bb, rec)
    (d / f"s{seed}_f{f}.json").write_text(json.dumps(meta, indent=1, default=float))


def enc_dev_job(ctx, job):
    arm, seed = job["arm"], job["seed"]
    spec = ARMS[arm]
    inp = rows_of_arm(ctx.inp(), arm)
    fit_df = rows_of_arm(ctx.tr, arm)
    a_fit = a_te = None
    if spec["lare"]:
        a_fit, a_te = load_dev_anchor(ctx.out, seed, fit_df, inp)
    run, used = enc_runner(ctx, arm)
    net, dev, st = fit_checked(run, fit_df.reset_index(drop=True), a_fit, seed, ctx, job_id(job),
                               retry_only=bool(job.get("retry_only")))
    try:
        comb, dense = run.predict(net, dev, inp, a_te)
    finally:
        ft.free(net)
    ok, why = pred_ok(comb, ctx.size)
    if not ok:
        raise RuntimeError(f"FAILED_PREDICTION: {why}")
    d = ctx.out / "dev" / arm
    ft._atomic_npz(d / f"s{seed}.npz", ids=inp["id"].to_numpy().astype(str), logp=comb, logp_dense=dense,
                   log_prior=ft.log_prior_matrix(fit_df, ctx.langs))
    meta = {**st, **job, "n_fit": len(fit_df), "n_dev": len(inp), "pred_check": why, "backbone_path": run.hf, "tapt": used}
    meta["dev_check"] = dev_check(ctx, inp, comb, ft.log_prior_matrix(fit_df, ctx.langs))
    (d / f"s{seed}.json").write_text(json.dumps(meta, indent=1, default=float))


def dev_check(ctx, inp, logp, log_prior):
    """Official-style dev scoring of one prediction (real rows F1, the organisers' decoys: text agreement)."""
    from . import experiments as ex
    li = inp["language"].map(ctx.lang_of).to_numpy()
    lab = np.array(data.EMOTIONS)[blend.decide_rows(logp, np.asarray(log_prior)[li])]
    s = ex.score_st1_dev(inp, lab, lab)
    return {"f1": s["f1_text"], "text_agreement": s["text_agreement"], "pairs": s["pairs"]}


def tapt_job(ctx, job):
    from . import tapt
    hf = ARMS[job["arm"]]["hf"]
    texts = ctx.w.df["caption"].astype(str)
    if ctx.size == "smoke":
        texts = texts.sample(n=3000, random_state=0)
    save = Path(os.environ.get("TAPT_DIR", "/kaggle/temp/tapt")) / ctx.size
    try:
        res = tapt.run(hf, list(texts.unique()), save, ctx.out, seed=42,
                       max_steps=3 if ctx.size == "smoke" else None, log=ctx.out / "ft_progress.log")
    except Exception as e:  # noqa: BLE001
        if ctx.size == "smoke" or isinstance(e, harness.Deadline):
            raise
        # full run only (the smoke passed the same code): fall back to the un-adapted backbone, loudly, so the 7 AF jobs
        # of the session still run; the event is reported like K2
        res = {"used": "base", "path": hf, "k2": f"TAPT CRASHED ({type(e).__name__}: {str(e)[:300]}); un-adapted backbone used"}
        (ctx.out / "tapt").mkdir(parents=True, exist_ok=True)
        tmp = ctx.out / "tapt" / ".result.json.tmp"
        tmp.write_text(json.dumps(res, indent=1))
        os.replace(tmp, ctx.out / "tapt" / "result.json")
    if ctx.size == "smoke":   # exercise the adapted-model load path even though K2 is not applied to 3 steps
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        m = AutoModelForMaskedLM.from_pretrained(hf)
        m.save_pretrained(save)
        AutoTokenizer.from_pretrained(hf).save_pretrained(save)
        del m
        res.update(used="tapt_smoke", path=str(save))
        tmp = ctx.out / "tapt" / ".result.json.tmp"
        tmp.write_text(json.dumps(res, indent=1, default=float))
        os.replace(tmp, ctx.out / "tapt" / "result.json")
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if res["used"] == "base":
        ctx.log(f"[tapt] {res.get('k2')}")


# ---------------------------------------------------------------- LLM jobs
def llm_frames(ctx, job):
    if job["kind"] == "cv":
        trp, tep = ctx.folds(job["seed"])[job["fold"]]
        return ctx.tr[ctx.tr["painting"].isin(trp)], ctx.tr[ctx.tr["painting"].isin(tep)]
    return ctx.tr, ctx.inp()


def llm_job(ctx, job):
    import torch
    from . import llmcls
    arm, seed = job["arm"], job["seed"]
    model = ARMS[arm]["model"]
    t_job = time.time()
    fit_df, te = llm_frames(ctx, job)
    m = llmcls.LLMCls(llmcls.LLMS[model], len(ctx.langs))
    try:
        if model not in ctx.llm_plan:   # probe once per model and process (train mode, longest prompts)
            pool = pd.concat([fit_df, te[["language", "caption"]] if "emotion" not in te else te])
            cand = pool.iloc[np.argsort(-pool["caption"].astype(str).str.len().to_numpy(), kind="stable")[:256]]
            seqs = sorted(m.encode(cand), key=len, reverse=True)
            total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            p = m.probe(seqs, total_gb)
            t = time.time()
            m.predict(cand.head(2 * p["bs"] * 2), bs=2 * p["bs"])
            p["row_s"] = (time.time() - t) / (4 * p["bs"])
            p["worst_prompt_tokens"] = len(seqs[0])
            p["bos_prefix"] = list(m.bos)
            ctx.llm_plan[model] = p
            llmcls.save_json(ctx.out / "llm" / f"plan_{model}.json", p)
        p = ctx.llm_plan[model]
        n_pred = int(te[["language", "caption"]].astype(str).drop_duplicates().shape[0])
        sample = fit_df.sample(n=min(4000, len(fit_df)), random_state=seed)
        lens = [len(s) for s in m.encode(sample)]
        padded = llmcls.expected_padded_tokens(lens, p["bs"])
        rows, det = llmcls.plan_rows(len(fit_df), llmcls.JOB_CAP_S - (time.time() - t_job), m.load_s, n_pred,
                                     p["row_s"], p["tok_s"], padded, p["bs"], p["accum"])
        if ctx.size == "smoke":
            rows = p["bs"] * p["accum"] * 3
        sub = llmcls.stratified_subsample(fit_df, rows, seed).sample(frac=1.0, random_state=seed)
        seqs = m.encode(sub)
        y = sub["emotion"].map(data.EMOTIONS.index).to_numpy()
        stop_at = t_job + llmcls.JOB_CAP_S - det["pred_s_est"] - 300
        st = m.fit(seqs, y, p["bs"], p["accum"], stop_at, seed, ctx.out / "ft_progress.log",
                   max_steps=3 if ctx.size == "smoke" else None)
        ok, why = train_ok(st, ctx.size)
        if not ok:
            raise RuntimeError(f"FAILED_TRAINING: {why}")
        lp = m.predict(te, bs=min(32, 2 * p["bs"]))
    finally:
        llmcls.free(m)
    ok, why2 = pred_ok(lp, ctx.size)
    if not ok:
        raise RuntimeError(f"FAILED_PREDICTION: {why2}")
    prior = ft.log_prior_matrix(fit_df, ctx.langs)
    meta = {**st, **job, "model": llmcls.LLMS[model], "n_fit": len(fit_df), "rows_planned": rows, "plan": det,
            "cap_s": llmcls.JOB_CAP_S, "sanity": why, "pred_check": why2, "job_secs": time.time() - t_job}
    if job["kind"] == "cv":
        li = te["language"].map(ctx.lang_of).to_numpy()
        d = ctx.out / "cv" / arm
        ft._atomic_npz(d / f"s{seed}_f{job['fold']}.npz", idx=te.index.to_numpy(), lang_idx=li, log_prior=prior,
                       logp=lp, logp_wrong=lp)
        meta["f1"] = f1_rows(te, lp, prior[li])
        (d / f"s{seed}_f{job['fold']}.json").write_text(json.dumps(meta, indent=1, default=float))
        if job["fold"] == 0:
            try:
                k3_check(ctx, arm, seed)
            except Exception as e:  # noqa: BLE001  the fold-0 result is valid; K3 is a budget rule
                ctx.log(f"[K3] {arm}: could not be evaluated ({type(e).__name__}: {e}); no stop")
                (ctx.out / f"k3_{arm}.json").write_text(json.dumps({"arm": arm, "error": f"{type(e).__name__}: {e}",
                                                                     "stop": False}, indent=1))
    else:
        d = ctx.out / "dev" / arm
        ft._atomic_npz(d / f"s{seed}.npz", ids=te["id"].to_numpy().astype(str), logp=lp, log_prior=prior)
        meta["dev_check"] = dev_check(ctx, te, lp, prior)
        (d / f"s{seed}.json").write_text(json.dumps(meta, indent=1, default=float))


def inner_groups(paintings, k=5, seed=0):
    """Painting-grouped inner folds of a set of rows (the fold-0 nested blend of K3 / the smoke)."""
    fold = np.full(len(paintings), -1)
    pt = np.asarray(paintings)
    for g, (_, tep) in enumerate(cv.painting_folds(pt, seed, k)):
        fold[np.isin(pt, list(tep))] = g
    return fold


def fold_blend_gain(gold, comps_ref, comp_new, prior):
    """Inner-nested blend gain on one outer fold's rows: F1({ref..., new}) - F1({ref...})."""
    fold = inner_groups(gold["painting"].to_numpy())
    a = c4.multi_blend(gold, list(comps_ref) + [comp_new], prior, fold)["nested_f1"]
    b = c4.multi_blend(gold, list(comps_ref), prior, fold)["nested_f1"] if len(comps_ref) > 1 else \
        blend.FastF1(gold)(blend.decide_rows(comps_ref[0], prior))
    return a, b, a - b


K3_MIN_F1, K3_MIN_GAIN = 0.45, 0.002


def k3_check(ctx, arm, seed):
    """K3 (PROTOCOL 2026-12-05; operational form in cycles.md C5): fold-0 F1 < .45, or the fold-0 inner-nested gain
    of {floor, e5, LLM} over {floor, e5} < .002 -> the remaining jobs of this LLM in the session stop."""
    d = ctx.out / "cv" / arm
    z = np.load(d / f"s{seed}_f0.npz")
    e5p = ctx.out / "cv" / "fe_e5l_perlang_text" / f"s{seed}_f0.npz"
    wait_for([floor_path(ctx.out, seed, 0)], ctx.out, "K3 input: floor fold 0")
    if _e5()["arm"] in dropped_arms(ctx.out):
        raise RuntimeError("the e5 probe was dropped by the smoke: K3 cannot be evaluated")
    e5m = job_file(ctx.out, _e5())
    wait_for([e5p], ctx.out, "K3 input: e5 fold 0", builder=False, fail=[e5m.with_suffix(".failed")])
    fl, e5 = np.load(floor_path(ctx.out, seed, 0)), np.load(e5p)
    idx = z["idx"]
    gold = ctx.tr.loc[idx]
    prior = z["log_prior"][z["lang_idx"]]
    ref = [align(fl["idx"], fl["logp"], idx), align(e5["idx"], e5["logp"], idx)]
    f1 = f1_rows(gold, z["logp"], prior)
    with_llm, without, gain = fold_blend_gain(gold, ref, z["logp"], prior)
    stop = bool(f1 < K3_MIN_F1 or gain < K3_MIN_GAIN)
    rec = {"arm": arm, "fold0_f1": f1, "blend_floor_e5_llm": with_llm, "blend_floor_e5": without, "gain": gain,
           "stop": stop and ctx.size == "full", "would_stop": stop, "size": ctx.size}
    (ctx.out / f"k3_{arm}.json").write_text(json.dumps(rec, indent=1, default=float))
    ctx.log(f"[K3] {arm}: fold-0 F1 {f1:.4f}, gain over floor+e5 {gain:+.4f} -> {'STOP' if rec['stop'] else 'continue'}")


def fewshot_job(ctx, job):
    from . import experiments as ex
    from . import llmcls
    arm = job["arm"]
    fs = llmcls.FewShot(llmcls.LLMS[ARMS[arm]["model"]])
    try:
        feats = features(ctx)
        E = np.asarray(feats.text_emb("e5l"), dtype="float32")
        row = lambda fr: E[fr["caption"].astype(str).map(feats.row_of).to_numpy()]
        trp, tep = ctx.folds(42)[0]
        pool, te = ctx.tr[ctx.tr["painting"].isin(trp)], ctx.tr[ctx.tr["painting"].isin(tep)]
        n_per = 2 if ctx.size == "smoke" else 100
        te = pd.concat([g.sample(n=min(n_per, len(g)), random_state=i)
                        for i, (_, g) in enumerate(te.groupby("language", sort=True))])
        out = {}
        for part, q, pl in (("cv", te, pool), ("dev", ex.dev_st1_inputs(ctx.w, "dev"), ctx.tr)):
            if part == "dev":
                first, inv = ft.unique_keys(q[["language", "caption"]].astype(str), ["language", "caption"])
                qq = q.iloc[first] if ctx.size == "full" else q.iloc[first].head(16)
            else:
                qq = te
            shots = llmcls.retrieve_shots(row(qq), qq["language"].to_numpy(), row(pl), pl["language"].to_numpy(),
                                          pl["caption"].astype(str).to_numpy(), pl["emotion"].to_numpy())
            texts = [fs.text(lg, c, s) for (lg, c), s in zip(qq[["language", "caption"]].astype(str).itertuples(index=False), shots)]
            lp, mass = fs.score(texts)
            if float(mass.mean()) < llmcls.MIN_VALID_MASS:
                raise RuntimeError(f"few-shot: mean valid-letter mass {mass.mean():.3f} < {llmcls.MIN_VALID_MASS}")
            out[part] = (qq, lp, mass)
            if part == "dev" and ctx.size == "smoke":
                break
        d = ctx.out / "fewshot" / arm
        qq, lp, mass = out["cv"]
        prior = ft.log_prior_matrix(pool, ctx.langs)
        li = qq["language"].map(ctx.lang_of).to_numpy()
        ft._atomic_npz(d / "cv_s42_f0.npz", idx=qq.index.to_numpy(), lang_idx=li, log_prior=prior, logp=lp, mass=mass)
        meta = {"n_cv": len(qq), "mass_cv": float(mass.mean()), "f1_tau0": f1_rows(qq, lp, prior[li], 0.0),
                "f1_tau0.5": f1_rows(qq, lp, prior[li])}
        if "dev" in out and ctx.size == "full":
            q = ex.dev_st1_inputs(ctx.w, "dev")
            first, inv = ft.unique_keys(q[["language", "caption"]].astype(str), ["language", "caption"])
            qq, lpd, md = out["dev"]
            ft._atomic_npz(d / "dev_s42.npz", ids=q["id"].to_numpy().astype(str), logp=lpd[inv],
                           log_prior=ft.log_prior_matrix(ctx.tr, ctx.langs))
            meta["mass_dev"] = float(md.mean())
            meta["dev_check"] = dev_check(ctx, q, lpd[inv], ft.log_prior_matrix(ctx.tr, ctx.langs))
        (d / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    finally:
        llmcls.free(fs)


# ---------------------------------------------------------------- probes and kNN (session 21; e5 for K3)
def probes_job(ctx, job):
    arm = job["arm"]
    seeds = "42" if (ctx.size == "smoke" or arm == "fe_e5l_perlang_text") else "42,123,2024"
    env = dict(os.environ)
    rc = subprocess.call([sys.executable, "-m", "artemotion.c4", "probes", "--out", str(ctx.out), "--arms", arm,
                          "--seeds", seeds, "--size", ctx.size], env=env)
    if rc != 0:
        raise RuntimeError(f"probes {arm} exited {rc}")


def features(ctx):
    """frozen.Features over the same caption universe as c4.cmd_probes at this size (so the cached embeddings of the
    session's probes job are reused, never recomputed)."""
    from . import frozen
    if ctx.size == "smoke":
        texts = sorted(set(ctx.tr["caption"].astype(str)) | set(ctx.inp()["caption"].astype(str)))
    else:
        texts = frozen.text_universe(ctx.w)
        tp = data.root() / "phase_inputs" / "test" / "st1_test.csv"
        if tp.exists():
            texts = sorted(set(texts) | set(data.phase_input("test", "st1")["caption"].astype(str)))
    return frozen.Features(ctx.w, texts)


def knn_logp(q, pool, pool_y, prior_logp, k=32, alpha=1.0):
    """log of (neighbour label counts + alpha * prior) / (k + alpha), neighbours by dot product (unit vectors)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    P = torch.as_tensor(pool, device=dev, dtype=torch.float32)
    Y = torch.as_tensor(pool_y, device=dev)
    out = np.zeros((len(q), len(data.EMOTIONS)))
    kk = min(k, len(pool))
    for s in range(0, len(q), 2048):
        Q = torch.as_tensor(q[s:s + 2048], device=dev, dtype=torch.float32)
        top = (Q @ P.T).topk(kk, dim=1).indices
        cnt = torch.nn.functional.one_hot(Y[top], len(data.EMOTIONS)).sum(1).float().cpu().numpy()
        out[s:s + 2048] = np.log((cnt + alpha * np.exp(prior_logp)) / (kk + alpha))
    return out


def knn_job(ctx, job):
    arm = job["arm"]
    feats = features(ctx)
    E = np.asarray(feats.text_emb(KNN_ARMS[arm]), dtype="float32")
    row = lambda fr: E[fr["caption"].astype(str).map(feats.row_of).to_numpy()]
    seeds = (42,) if ctx.size == "smoke" else SEEDS3
    y_all = ctx.tr["emotion"].map(data.EMOTIONS.index).to_numpy()

    def predict(fit_df, te):
        pri = ft.log_prior_matrix(fit_df, ctx.langs)
        lp = np.zeros((len(te), 8))
        for lg in te["language"].unique():
            fm, tm = (fit_df["language"] == lg).to_numpy(), (te["language"] == lg).to_numpy()
            lp[tm] = knn_logp(row(te[tm]), row(fit_df[fm]), fit_df["emotion"][fm].map(data.EMOTIONS.index).to_numpy(),
                              pri[ctx.lang_of[lg]])
        return lp, pri

    for s in seeds:
        for f in range(K):
            p = ctx.out / "cv" / arm / f"s{s}_f{f}.npz"
            if p.exists():
                continue
            trp, tep = ctx.folds(s)[f]
            fit_df, te = ctx.tr[ctx.tr["painting"].isin(trp)], ctx.tr[ctx.tr["painting"].isin(tep)]
            lp, pri = predict(fit_df, te)
            ft._atomic_npz(p, idx=te.index.to_numpy(), lang_idx=te["language"].map(ctx.lang_of).to_numpy(),
                           log_prior=pri, logp=lp, logp_wrong=lp)
    inp = ctx.inp()
    lp, pri = predict(ctx.tr, inp)
    for s in seeds:
        ft._atomic_npz(ctx.out / "dev" / arm / f"s{s}.npz", ids=inp["id"].to_numpy().astype(str), logp=lp, log_prior=pri)
    _ = y_all


# ---------------------------------------------------------------- dispatch, markers, worker
def job_file(out, j):
    o = Path(out)
    if j["kind"] == "cv":
        return o / "cv" / j["arm"] / f"s{j['seed']}_f{j['fold']}.npz"
    if j["kind"] == "dev":
        return o / "dev" / j["arm"] / f"s{j['seed']}.npz"
    if j["kind"] == "tapt":
        return o / "tapt" / "result.json"
    if j["kind"] == "fewshot":
        return o / "fewshot" / j["arm"] / "meta.json"
    if j["kind"] == "probes":
        return o / "markers" / f"probes_{j['arm']}.done"
    if j["kind"] == "knn":
        return o / "markers" / f"knn_{j['arm']}.done"
    return o / "markers" / f"{j['kind']}_{j['arm']}.done"


def job_done(out, j):
    return job_file(out, j).exists()


def kind_of(j):
    """JobClock kind = the cost-table key (so every job kind has a prior)."""
    return "tapt_tapt" if j["kind"] == "tapt" else f"{j['kind']}_{ARMS[j['arm']]['cost']}"


PRIOR_SECS = {f"{k}_{c}": h * 3600 / 1.3 for (k, c), h in COST_H.items()}   # cost table already includes margin


def run_job(ctx, j):
    fam = ARMS[j["arm"]]["fam"]
    if j["kind"] == "tapt":
        return tapt_job(ctx, j)
    if j["kind"] == "fewshot":
        return fewshot_job(ctx, j)
    if j["kind"] == "probes":
        probes_job(ctx, j)
    elif j["kind"] == "knn":
        knn_job(ctx, j)
    elif fam == "llm":
        return llm_job(ctx, j)
    elif j["kind"] == "cv":
        return enc_cv_job(ctx, j)
    elif j["kind"] == "dev":
        return enc_dev_job(ctx, j)
    else:
        raise ValueError(f"unknown job {j}")
    m = job_file(ctx.out, j)
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(time.strftime("%F %T"))


def resolve(ctx, j):
    """Apply the in-session kill rules before a job starts: K1 (LARE -> plain seed 7), K3 (LLM stop), dropped arms."""
    a = ARMS[j["arm"]]
    if j["arm"] in dropped_arms(ctx.out):
        return None, f"arm dropped: {dropped_arms(ctx.out)[j['arm']]}"
    if ctx.size == "full" and a.get("lare") and a.get("backbone") and j["kind"] in ("cv", "dev") \
            and j.get("k1", "act") == "act":   # repair jobs: K1 reported, never acted on (amendment c)
        st = k1_state(ctx.out, a["backbone"])
        if st and not st["pass"]:
            return k1_replacement(j), f"K1 fired ({st}): replaced"
    if ctx.size == "full" and a["fam"] == "llm":
        p = ctx.out / f"k3_{j['arm']}.json"
        if p.exists() and json.loads(p.read_text()).get("stop"):
            return None, "K3: this LLM stops after fold 0"
    return j, ""


def _gc():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def job_secs(t0):
    """A job's own duration: wall time minus the time spent waiting for the anchors builder / TAPT / e5 (c5-r1 s6:
    the TAPT wait was counted, the cv_large96 estimate became 1.3 x 3.03 h and the HARD_STOP gate skipped a job
    that needed 1.6 h with 3.9 h left)."""
    return max(0.0, time.time() - t0 - WAITED[0])


def cmd_worker(a):
    out, size = Path(a.out), a.size
    jobs = json.loads(Path(a.jobs_file).read_text())
    ctx = Ctx(out, size)
    ck = harness.JobClock(out / "job_times.jsonl", PRIOR_SECS)
    log = out / "ft_progress.log"
    failed_conf = 0
    for i, j0 in enumerate(jobs):
        j, why = resolve(ctx, j0)
        if j is None:
            ctx.log(f"[worker] skip {job_id(j0)}: {why}")
            mk = out / "markers" / f"skip_{job_id(j0).replace(':', '_')}"
            mk.parent.mkdir(parents=True, exist_ok=True)
            mk.write_text(why + "\n")
            continue
        if why:
            ctx.log(f"[worker] {job_id(j0)} -> {job_id(j)}: {why}")
            mk = out / "markers" / f"skip_{job_id(j0).replace(':', '_')}"
            mk.parent.mkdir(parents=True, exist_ok=True)
            mk.write_text(why + "\n")
        if job_done(out, j):
            continue
        if size == "full" and not ck.can_start(kind_of(j)):
            harness.heartbeat(f"[worker] HARD_STOP gate: {kind_of(j)} estimate {ck.estimate(kind_of(j)):.0f}s does not fit", log)
            break
        harness.heartbeat(f"[worker] start {job_id(j)}", log, i, len(jobs))
        _gc()
        t = time.time()
        WAITED[0] = 0.0
        try:
            run_job(ctx, j)
            ck.record(kind_of(j), job_secs(t), True, job_id(j))
        except Exception as e:  # noqa: BLE001  recorded with its time; the session report checks completeness
            ck.record(kind_of(j), job_secs(t), False, f"{job_id(j)} {type(e).__name__}")
            import traceback
            tb = traceback.format_exc()
            f = job_file(out, j).with_suffix(".failed")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"{type(e).__name__}: {e}\nsecs {time.time() - t:.0f}\n\n{tb}")
            ctx.log(f"[worker] {job_id(j)} FAILED after {time.time() - t:.0f}s: {type(e).__name__}: {e}\n"
                    + "".join("    | " + x + "\n" for x in tb.strip().splitlines()[-25:]))
            if isinstance(e, harness.Deadline):
                break
            if size == "smoke":
                if j["kind"] == "tapt":
                    failed_conf += 1
                    break
                if is_confirmatory(j["arm"]):   # the other confirmatory backbone of the session (if any) goes on
                    drop_backbone(out, j["arm"], f"smoke: {type(e).__name__}: {str(e)[:300]}")
                else:
                    drop_arm(out, j["arm"], f"smoke: {type(e).__name__}: {str(e)[:300]}")
        harness.heartbeat(f"[worker] end {job_id(j)}", log, i + 1, len(jobs))
        harness.partial_zip(out if size == "full" else out.parent)
    sys.exit(1 if failed_conf else 0)


# ================================================================ session
def _py(args, gpu=None, new_session=False, extra_env=None):
    env = dict(os.environ, **(extra_env or {}))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return subprocess.Popen([sys.executable, "-m", "artemotion.c5"] + args, env=env, start_new_session=new_session)


def kill_group(p):
    if p is not None and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(10)
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def cmd_session(a):
    k, size = int(a.session), a.size
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = SESSIONS[k]
    log = out / "ft_progress.log"
    if size == "full":   # arms dropped by the self-smoke (exploratory only) stay dropped
        sm = out / "smoke" / "dropped_arms.json"
        if sm.exists() and not (out / "dropped_arms.json").exists():
            (out / "dropped_arms.json").write_text(sm.read_text())
    harness.heartbeat(f"[c5 s{k} {size}] start: {s['kind']}, arms {session_arms(k)}", log)
    if s["kind"] == "cpu":
        return cmd_cpu(a)
    lanes = lanes_for(k, size)
    ng = max(1, min(2, int(os.environ.get("NUM_GPUS", "2"))))
    if ng == 1 and len(lanes) > 1:
        lanes = [[j for lane in lanes for j in lane]]
    cpu_env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    anc = _py(["anchors", "--session", str(k), "--size", size, "--out", str(out), "--jobs", "2"],
              new_session=True, extra_env=cpu_env)
    procs = []
    for g, lane in enumerate(lanes):
        if lane:
            jf = out / f"jobs_{size}_{g}.json"
            jf.write_text(json.dumps(lane))
            procs.append(_py(["worker", "--out", str(out), "--jobs-file", str(jf), "--size", size], gpu=g))
    from . import c2
    c2.wait_procs(out, procs)
    rcs = [p.returncode for p in procs]
    while anc.poll() is None and harness.seconds_left() > 900 and not (out / "anchors" / "done").exists():
        time.sleep(15)
    kill_group(anc)
    rc = report(out, k, size)
    if size == "smoke" and any(rcs):
        harness.heartbeat(f"SMOKE FAIL s{k}: a worker failed on a confirmatory job (exit codes {rcs})", log)
        return 1
    return rc


# ================================================================ session report
def job_metrics(out, j):
    p = job_file(out, j).with_suffix(".json")
    if j["kind"] in ("cv", "dev") and p.exists():
        m = json.loads(p.read_text())
        keep = ("f1", "floor_f1_same_rows", "dense_f1", "epoch_loss", "steps", "secs", "seed_used", "tapt", "beta",
                "rows_planned", "rows_seen", "stopped", "dev_check", "job_secs")
        return {k: m[k] for k in keep if k in m}
    return {}


def report(out, k, size):
    """report_c5_s<k>.json + one PASS/FAIL line per family (smoke) / arm (full); the return code is the verdict."""
    from . import experiments as ex
    out = Path(out)
    w = ex.World()
    c4._LANGS[:] = langs_of(w)
    tr = train_frame(w, size)
    lanes = lanes_for(k, size)
    dropped = dropped_arms(out)
    rep = {"session": k, "size": size, "release": SESSIONS[k]["release"], "dropped": dropped, "arms": {}}
    lines, rc = [], 0
    arms = sorted({j["arm"] for lane in lanes for j in lane})
    for arm in arms:
        js = [j for lane in lanes for j in lane if j["arm"] == arm]
        done = [j for j in js if job_done(out, j)]
        skipped = [j for j in js if (out / "markers" / f"skip_{job_id(j).replace(':', '_')}").exists()]
        e = {"planned": len(js), "done": len(done), "skipped": len(skipped),
             "jobs": {job_id(j): job_metrics(out, j) for j in done}}
        if size == "smoke" and ARMS[arm]["fam"] in ("enc", "llm") and arm not in dropped:
            e["smoke_checks"] = smoke_checks(out, tr, arm)
        rep["arms"][arm] = e
        conf = is_confirmatory(arm) or any(j["kind"] == "tapt" for j in js)
        if arm in dropped:
            lines.append(f"{'SMOKE ' if size == 'smoke' else ''}DROPPED ({'CONFIRMATORY' if conf else 'exploratory'}) "
                         f"{arm}: {dropped[arm][:200]}")
            continue
        ok = len(done) + len(skipped) == len(js)
        if size == "smoke" and "smoke_checks" in e:
            ok = ok and e["smoke_checks"].get("ok", False)
        lines.append(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} {arm}: {len(done)}/{len(js)} jobs"
                     + (f" ({len(skipped)} skipped by K1/K3)" if skipped else ""))
        if not ok and size == "smoke" and is_confirmatory(arm):
            drop_backbone(out, arm, "smoke: incomplete " + json.dumps(e.get("smoke_checks", {}))[:300])
        elif not ok and (conf or size == "full"):
            rc = 1 if conf or size == "smoke" else rc
        if not ok and size == "smoke" and not conf:
            drop_arm(out, arm, "smoke: incomplete " + json.dumps(e.get("smoke_checks", {}))[:300])
    live = [a for a in arms if a not in dropped_arms(out) and a != _e5()["arm"]]   # e5 alone is only a K3 helper
    if not live:
        lines.append("FAIL: every arm of the session was dropped")
        rc = 1
    conf_all, conf_live = conf_state(out, arms)
    if conf_all and len(conf_live) < len(conf_all):
        lost = sorted(set(conf_all) - set(conf_live))
        lines.append(f"FAIL: confirmatory arms dropped {lost}" + (f"; continuing with {conf_live}" if conf_live else ""))
        if size == "full" or not conf_live:   # smoke: fail only when no confirmatory backbone is left
            rc = 1
    k1_acts = any(j.get("k1", "act") == "act" for lane in lanes for j in lane)
    for bb in ("xl", "af", "gl", "se"):
        st = k1_state(out, bb)
        if st:
            rep[f"k1_{bb}"] = st
            lines.append(f"K1 {bb}: LARE {st['lare_f1']:.4f} vs floor {st['floor_f1']:.4f} -> "
                         f"{'pass' if st['pass'] else ('FIRED' if size == 'full' and k1_acts else 'would fire (' + ('smoke' if size == 'smoke' else 'repair') + ': not acted on)')}")
    for p in sorted(out.glob("k3_*.json")):
        rep[p.stem] = json.loads(p.read_text())
    tp = out / "tapt" / "result.json"
    if tp.exists():
        rep["tapt"] = json.loads(tp.read_text())
    rep["verdict_lines"] = lines
    rep["dropped"] = dropped_arms(out)
    (out / f"report_c5_s{k}.json").write_text(json.dumps(rep, indent=1, default=c4._jsonable))
    for ln in lines:
        harness.heartbeat(ln, out / "ft_progress.log")
    harness.partial_zip(out if size == "full" else out.parent)
    return rc


def smoke_checks(out, tr, arm):
    """The smoke's end-to-end checks of one arm: fold-0 predictions scored with the real scorer, the inner-nested
    blend with the floor on the fold-0 rows, the dev fit's official-style decoy agreement (>= .99)."""
    res = {"ok": False}
    try:
        z = np.load(Path(out) / "cv" / arm / "s42_f0.npz")
        fl = np.load(floor_path(out, 42, 0))
        idx = z["idx"]
        gold = tr.loc[idx]
        prior = z["log_prior"][z["lang_idx"]]
        flp = align(fl["idx"], fl["logp"], idx)
        both, floor_only, gain = fold_blend_gain(gold, [flp], z["logp"], prior)
        res.update(f1=f1_rows(gold, z["logp"], prior), floor_f1=floor_only, blend_floor_arm=both, blend_gain=gain)
        dm = json.loads((Path(out) / "dev" / arm / "s42.json").read_text())
        res["dev_check"] = dm["dev_check"]
        res["ok"] = bool(np.isfinite(both) and dm["dev_check"]["text_agreement"] >= 0.99)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    return res


# ================================================================ CPU session (22): rows 4 and 5
def fampool_fit(fit_df, langs):
    """Row 5: one TF-IDF (char 2-4 + word 1-2) + LR per language GROUP on the pooled rows of its languages, with a
    one-hot language block (per-language bias); C 3 as the floor."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.linear_model import LogisticRegression
    from . import st1
    models = {}
    for g, ls in lare.GROUPS.items():
        part = fit_df[fit_df["language"].isin(ls)]
        if part.empty:
            continue
        vec = st1._vectorizer().fit(part["caption"].astype(str))
        L = list(ls)

        def X(fr, vec=vec, L=L):
            oh = np.zeros((len(fr), len(L)))
            oh[np.arange(len(fr)), [L.index(x) for x in fr["language"]]] = 1.0
            return hstack([vec.transform(fr["caption"].astype(str)), csr_matrix(oh)]).tocsr()
        y = part["emotion"].map(data.EMOTIONS.index).to_numpy()
        clf = LogisticRegression(C=3.0, max_iter=500).fit(X(part), y)
        models[g] = (X, clf)
    return models


def fampool_predict(models, frame):
    out = np.full((len(frame), 8), -30.0)
    for g, (X, clf) in models.items():
        m = frame["language"].isin(lare.GROUPS[g]).to_numpy()
        if m.any():
            out[np.ix_(m, clf.classes_)] = clf.predict_log_proba(X(frame[m]))
    return out


def nfc_frame(fr):
    return fr.assign(caption=[lare.nfc(c) for c in fr["caption"].astype(str)])


def cmd_cpu(a):
    from . import experiments as ex
    from . import st1
    out, size = Path(a.out), a.size
    out.mkdir(parents=True, exist_ok=True)
    w = ex.World()
    tr = train_frame(w, size)
    langs = langs_of(w)
    lang_of = {lg: i for i, lg in enumerate(langs)}
    seeds = (42,) if size == "smoke" else SEEDS5
    inp = ex.dev_st1_inputs(w, "dev")
    fits = {"floor_nfc_text": (lambda fr: _floor_models(nfc_frame(fr), langs, 4), lambda m, fr: _floor_predict(m, nfc_frame(fr))),
            "floor_fampool_text": (lambda fr: fampool_fit(fr, langs), fampool_predict)}
    log = out / "ft_progress.log"
    rep = {"arms": {}}
    for arm, (fit, pred) in fits.items():
        per_seed = {}
        for s in seeds:
            for f, (trp, tep) in enumerate(cv.painting_folds(tr["painting"], s)):
                p = out / "cv" / arm / f"s{s}_f{f}.npz"
                if p.exists():
                    continue
                if size == "full" and harness.seconds_left() < 1800:
                    raise harness.Deadline("cpu session")
                fit_df, te = tr[tr["painting"].isin(trp)], tr[tr["painting"].isin(tep)]
                lp = pred(fit(fit_df), te)
                ft._atomic_npz(p, idx=te.index.to_numpy(), lang_idx=te["language"].map(lang_of).to_numpy(),
                               log_prior=ft.log_prior_matrix(fit_df, langs), logp=lp, logp_wrong=lp)
                harness.partial_zip(out if size == "full" else out.parent)
            o = blend.load_seed(out / "cv" / arm, s)
            per_seed[str(s)] = {"f1": blend.FastF1(tr.loc[o["idx"]])(blend.decide_rows(o["logp"], o["prior"]))}
            harness.heartbeat(f"[cpu] {arm} seed {s}: F1 {per_seed[str(s)]['f1']:.4f}", log)
        dp = out / "dev" / arm / "s0.npz"
        if not dp.exists():
            lp = pred(fit(tr), inp)
            ft._atomic_npz(dp, ids=inp["id"].to_numpy().astype(str), logp=lp, log_prior=ft.log_prior_matrix(tr, langs))
        z = np.load(dp)
        li = inp["language"].map(lang_of).to_numpy()
        lab = np.array(data.EMOTIONS)[blend.decide_rows(z["logp"], z["log_prior"][li])]
        rep["arms"][arm] = {"per_seed": per_seed, "dev": ex.score_st1_dev(inp, lab, lab)}
    _ = st1
    ok = all(len(v["per_seed"]) == len(seeds) and np.isfinite([x["f1"] for x in v["per_seed"].values()]).all()
             and v["dev"]["text_agreement"] >= 0.99 for v in rep["arms"].values())
    rep["deferred"] = DEFERRED
    (out / "report_c5_s22.json").write_text(json.dumps(rep, indent=1, default=c4._jsonable))
    harness.heartbeat(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} cpu rows 4-5", log)
    return 0 if ok else 1


# ================================================================ prefetch (with HF_TOKEN; then offline)
EXTRA_MODELS = {"llm": ["intfloat/multilingual-e5-large"],
                21: ["intfloat/multilingual-e5-large", "McGill-NLP/AfriE5-Large-instruct", "BAAI/bge-m3",
                     "Qwen/Qwen3-Embedding-4B", "intfloat/multilingual-e5-large-instruct"]}
IGNORE = ["*.h5", "*.msgpack", "*.ot", "*.onnx", "onnx/*", "*.gguf", "original/*", "*.pth", "openvino/*", "coreml/*",
          "*.tflite", "tf_model*", "flax_model*", "rust_model*", "*.mlmodel", "*.zip"]


def session_models(k):
    from . import llmcls
    ids = []
    for a in session_arms(k):
        s = ARMS[a]
        if s.get("hf"):
            ids.append((s["hf"], a))
        elif s["fam"] in ("llm", "fewshot"):
            ids.append((llmcls.LLMS[s["model"]], a))
    for x in EXTRA_MODELS.get(SESSIONS[k]["kind"], []) + EXTRA_MODELS.get(k, []):
        ids.append((x, None))
    out, seen = [], set()
    for hf, a in ids:
        out.append((hf, a))
        seen.add(hf)
    return out


def ignore_patterns(files):
    """Skip duplicate weight formats: keep .safetensors when present, else the .bin files."""
    pats = list(IGNORE)
    if any(f.endswith(".safetensors") for f in files):
        pats += ["*.bin", "*.pt"]
    return pats


def cmd_prefetch(a):
    from huggingface_hub import HfApi, snapshot_download
    k = int(a.session)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    res, fatal = {}, []
    by_hf = {}
    for hf, arm in session_models(k):
        by_hf.setdefault(hf, []).append(arm)
    for hf, arms in by_hf.items():
        t = time.time()
        try:
            files = api.list_repo_files(hf)
            snapshot_download(hf, ignore_patterns=ignore_patterns(files))
            res[hf] = {"ok": True, "secs": time.time() - t}
        except Exception as e:  # noqa: BLE001
            res[hf] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            arms_ = [x for x in arms if x]
            if not arms_:   # a shared model (e5 for K3 / the probes)
                fatal.append(hf)
            for x in arms_:
                if is_confirmatory(x):
                    drop_backbone(out / "smoke", x, f"download failed: {res[hf]['error']}")
                else:
                    drop_arm(out / "smoke", x, f"download failed: {res[hf]['error']}")
        print(f"prefetch {hf}: {'ok' if res[hf]['ok'] else 'FAILED ' + res[hf]['error']}", flush=True)
    (out / "prefetch.json").write_text(json.dumps(res, indent=1))
    live = [x for x in session_arms(k) if x not in dropped_arms(out / "smoke")]
    conf_all, conf_live = conf_state(out / "smoke", session_arms(k))
    if conf_all and not conf_live:
        fatal.append("every confirmatory backbone of the session")
    if fatal or not live:
        print(f"FATAL prefetch: confirmatory / shared models failed {fatal} or no arm left", flush=True)
        return 7
    return 0


# ================================================================ merge (CPU, at ingest): H5a, H5b, H5c
C4_DIRS = {"floor": "floor/text", "e5": "cv/fe_e5l_perlang_text", "ft": "cv/text_base", "large": "cv/text_large",
           "floor_mm": "floor/mm", "e5_mm": "cv/fe_e5l_perlang_mm", "ft_mm": "cv/mm_base"}
C4_DEV = {"floor": "floor_text", "e5": "fe_e5l_perlang_text", "ft": "text_base", "large": "text_large",
          "floor_mm": "floor_mm", "e5_mm": "fe_e5l_perlang_mm", "ft_mm": "mm_base"}
ARM_SEEDS = {**{a: SEEDS3 for a in ARMS}, "xl_lare_l96": SEEDS5, "af_lare_tapt_l96": SEEDS5, "se_lare_l64_afr": SEEDS5,
             "floor": SEEDS5, "e5": SEEDS5, "ft": SEEDS5, "floor_mm": SEEDS5, "e5_mm": SEEDS5, "ft_mm": SEEDS5,
             "large": SEEDS3, "r_route_lare": SEEDS5, "r_route_plain": SEEDS3, "r_nested_lare": SEEDS3}


def comp_dir(c):
    return C4_DIRS.get(c) or (f"cv/{c}" if c in ARMS else f"cv/{c}")


def dev_dir(c):
    return C4_DEV.get(c, c)


class Merger:
    def __init__(self, roots, c4_roots, out):
        from . import experiments as ex
        self.roots = [Path(r) for r in roots] + [Path(out) / "compose"]
        self.c4_roots = [Path(r) for r in c4_roots]
        self.all_roots = self.roots + self.c4_roots
        self.out = Path(out)
        self.w = ex.World()
        self.langs = langs_of(self.w)
        c4._LANGS[:] = self.langs
        self.tr, _ = self.w.train_val(self.w.rows1)
        self.inp = ex.dev_st1_inputs(self.w, "dev")
        self.incomplete = []
        self.sets = lare.lang_sets(self.langs)

    def seed(self, c, s):
        """Pooled OOF of component c at seed s across every root; None if absent; partial folds -> recorded."""
        try:
            return c4.find_seed(self.all_roots, comp_dir(c), s)
        except c4.IncompleteSeed as e:
            if s in ARM_SEEDS.get(c, SEEDS3):
                self.incomplete.append(str(e))
            return None

    def dev(self, c, s):
        z = c4.find_dev(self.all_roots, dev_dir(c), s)
        if z is None:
            return None
        return z["ids"].astype(str), z["logp"], z["log_prior"]

    def floor_equality(self):
        """The floor is deterministic: c5 in-session floors must equal the c4-r1 floors (same folds, same rows)."""
        res = {}
        for r in [x for x in self.roots if x.name != "compose"]:
            for p in sorted((r / "floor" / "text").glob("s*_f*.npz")):
                for c4r in self.c4_roots:
                    q = c4r / "floor" / "text" / p.name
                    if q.exists():
                        a, b = np.load(p), np.load(q)
                        same_rows = len(a["idx"]) == len(b["idx"]) and (a["idx"] == b["idx"]).all()
                        d = float(np.abs(a["logp"] - b["logp"]).max()) if same_rows else None
                        res[f"{r.name}/{p.name}"] = {"same_rows": bool(same_rows), "max_abs_diff": d,
                                                    "bit_equal": bool(same_rows and d == 0.0)}
                        break
        bad = [k for k, v in res.items() if not v["same_rows"] or (v["max_abs_diff"] or 0) > 1e-6]
        return {"checked": len(res), "bad": bad, "all_bit_equal": all(v["bit_equal"] for v in res.values()), "files": res}

    # ---------------------------------------------------------------- composition of R
    def compose_all(self):
        """R (a-priori), R-plain (routed plain backbones, the fallback) and the nested routing (row 31) per seed."""
        rep = {}
        langs_of_idx = lambda idx: self.tr.loc[idx, "language"].to_numpy()
        for name, arms, seeds in (("r_route_lare", {b: CELL[b][1] for b in CELL}, SEEDS5),
                                  ("r_route_plain", {b: CELL[b][0] for b in CELL}, SEEDS3)):
            rep[name] = {}
            for s in seeds:
                need = {b: arms[b] for b in set(route.ROUTE.values())}
                parts = {b: self.seed(a, s) for b, a in need.items()}
                if any(v is None for v in parts.values()):
                    rep[name][str(s)] = {"missing": [need[b] for b, v in parts.items() if v is None]}
                    continue
                pooled = route.compose(parts, langs_of_idx)
                pooled["seed"] = s
                self._write(name, pooled, parts["xl"], s, arms["xl"])
                rep[name][str(s)] = {"rows": int(len(pooled["idx"])),
                                     "source_counts": {b: int((pooled["source"] == b).sum()) for b in set(pooled["source"])}}
                dparts = {b: self.dev(a, s) for b, a in need.items()}
                if all(v is not None for v in dparts.values()):
                    lang_of_id = dict(zip(self.inp["id"].astype(str), self.inp["language"]))
                    ids, lp, pri = route.compose_dev(dparts, lambda ids: [lang_of_id[i] for i in ids])
                    ft._atomic_npz(self.out / "compose" / "dev" / name / f"s{s}.npz", ids=ids, logp=lp, log_prior=pri)
        rep["r_nested_lare"] = {}
        for s in SEEDS3:
            parts = {b: self.seed(CELL[b][1], s) for b in CELL}
            if any(v is None for v in parts.values()):
                continue
            gold = self.tr.loc[parts["xl"]["idx"]]
            lp, choice = route.nested_route(parts, gold, parts["xl"]["prior"])
            pooled = dict(parts["xl"], logp=lp, logp_wrong=lp, seed=s)
            self._write("r_nested_lare", pooled, parts["xl"], s, CELL["xl"][1])
            rep["r_nested_lare"][str(s)] = choice
        return rep

    def _write(self, name, pooled, base, s, base_arm):
        lp_of = {}
        for r in self.all_roots:
            for f in range(K):
                p = r / "cv" / base_arm / f"s{s}_f{f}.npz"
                if f not in lp_of and p.exists():
                    lp_of[f] = np.load(p)["log_prior"]
        lang_index = {lg: i for i, lg in enumerate(self.langs)}
        route.write_pooled(self.out / "compose" / "cv" / name, pooled,
                           lambda idx: self.tr.loc[idx, "language"].to_numpy(), lang_index, lp_of)
        blend._CACHE.clear()

    # ---------------------------------------------------------------- blends
    def blend_seed(self, comps, s, langs=None, mm=False):
        """Nested blend of the components at seed s, restricted to rows of `langs` (and to rows every component has).
        Returns dict(gold, pred, pred_wrong, res) or None."""
        os_ = [self.seed(c, s) for c in comps]
        if any(o is None for o in os_):
            return None
        idx = os_[0]["idx"]
        for o in os_[1:]:
            idx = np.intersect1d(idx, o["idx"])
        gold_all = self.tr.loc[idx]
        if langs is not None:
            idx = idx[gold_all["language"].isin(langs).to_numpy()]
        gold = self.tr.loc[idx]
        sel = [np.searchsorted(o["idx"], idx) for o in os_]
        lps = [o["logp"][p] for o, p in zip(os_, sel)]
        wr = [o.get("logp_wrong", o["logp"])[p] for o, p in zip(os_, sel)]
        prior, fold = os_[0]["prior"][sel[0]], os_[0]["fold"][sel[0]]
        r = c4.multi_blend(gold, lps, prior, fold, wr)
        return {"gold": gold, "pred": r["nested_pred"], "pred_wrong": r["nested_pred_wrong"], "res": r, "prior": prior,
                "lp0": lps[0]}

    def group_f1(self, gold, pred):
        f1 = blend.FastF1(gold)
        langs = gold["language"].to_numpy()
        out = {}
        for name, ls in self.sets.items():
            m = np.isin(langs, ls)
            if m.any():
                out[name] = blend.FastF1(gold[m])(np.asarray(pred)[m])
        _ = f1
        return out

    def dev_blend(self, comps, s, wv, mm=False, langs=None):
        zs = [self.dev(c, s) for c in comps]
        if any(z is None for z in zs):
            return {"missing": [c for c, z in zip(comps, zs) if z is None]}
        ids = self.inp["id"].astype(str).to_numpy()
        keep = np.ones(len(ids), bool) if langs is None else self.inp["language"].isin(langs).to_numpy()
        for (zid, _, _) in zs:   # components that cover a language subset (Serengeti) restrict the rows
            keep &= np.isin(ids, zid)
        inp = self.inp[keep]
        lps = [align(zid, lp, inp["id"].astype(str)) for zid, lp, _ in zs]
        li = inp["language"].map({lg: i for i, lg in enumerate(self.langs)}).to_numpy()
        prior = zs[0][2][li]
        lab = np.array(data.EMOTIONS)[blend.decide_rows(c4.mix(lps, wv), prior)]
        from . import experiments as ex
        sc = ex.score_st1_dev(inp, lab, lab)
        o = {"f1": sc["f1_mm" if mm else "f1_text"], "pairs": sc["pairs"]}
        if mm:
            o.update(decoy_real_wins=sc["decoy_real_wins"], decoy_wrong_wins=sc["decoy_wrong_wins"], decoy_p=sc["decoy_p"],
                     decoy_pass=bool(sc["decoy_p"] < 0.05 and sc["decoy_real_wins"] > sc["decoy_wrong_wins"]))
        else:
            o["text_agreement"] = sc["text_agreement"]
        return o

    def paired(self, comps_a, comps_b, seeds, langs=None, n_boot=2000, mm=False):
        """Per-seed nested F1 of two blends on the same rows, their differences, the painting bootstrap per seed."""
        per = {}
        for s in seeds:
            a, b = self.blend_seed(comps_a, s, langs, mm), self.blend_seed(comps_b, s, langs, mm)
            if a is None or b is None:
                continue
            if len(a["gold"]) != len(b["gold"]) or not (a["gold"].index == b["gold"].index).all():
                raise RuntimeError(f"paired blends on different rows: {comps_a} vs {comps_b} seed {s}")
            e = {"a": a["res"]["nested_f1"], "b": b["res"]["nested_f1"], "diff": a["res"]["nested_f1"] - b["res"]["nested_f1"],
                 "groups_a": self.group_f1(a["gold"], a["pred"]), "groups_b": self.group_f1(b["gold"], b["pred"]),
                 "w_a": a["res"]["w_all_rows"], "w_b": b["res"]["w_all_rows"]}
            if n_boot:
                e["boot"] = c4.bootstrap_diff(a["gold"], a["pred"], b["pred"], n_boot, seed=s)
            if mm:
                x, y, p = blend.decoy_wins(a["gold"], a["pred"], a["pred_wrong"])
                e["decoy_cv_a"] = {"real_wins": x, "wrong_wins": y, "p": p, "pass": bool(p < 0.05 and x > y)}
            else:
                e["agreement_cv_a"] = float((a["pred"] == a["pred_wrong"]).mean())
            e["dev_a"] = self.dev_blend(comps_a, s, a["res"]["w_all_rows"], mm, langs)
            e["dev_b"] = self.dev_blend(comps_b, s, b["res"]["w_all_rows"], mm, langs)
            per[str(s)] = e
        d = [v["diff"] for v in per.values()]
        out = {"a": list(comps_a), "b": list(comps_b), "seeds": [int(x) for x in per], "per_seed": per}
        if len(d) >= 2:
            m, sd = cv.mean_sd(d)
            out.update(mean_diff=m, sd_diff=sd, threshold=max(sd, SD_FLOOR))
            if n_boot:
                out["all_ci_lo_gt_0"] = bool(all(v["boot"]["ci_lo"] > 0 for v in per.values()))
                out["any_ci_hi_lt_0"] = bool(any(v["boot"]["ci_hi"] < 0 for v in per.values()))
                out["max_p_le_0"] = float(max(v["boot"]["p_le_0"] for v in per.values()))
        return out


def h5a_verdict(pairs):
    """PROTOCOL 2026-12-05 H5a: supported if on >= 3 of the 4 encoder backbones mean diff > max(SD, .0003) and every
    seed's CI excludes 0 (lo > 0), and no backbone shows a CI entirely below 0 (operational: no seed of any backbone
    has its CI entirely below 0). Needs 3 complete seeds per backbone, else 'incomplete'."""
    per, inc = {}, []
    for bb, p in pairs.items():
        if len(p.get("seeds", [])) < 3:
            inc.append(bb)
            continue
        per[bb] = {"mean_diff": p["mean_diff"], "threshold": p["threshold"],
                   "pass": bool(p["mean_diff"] > p["threshold"] and p.get("all_ci_lo_gt_0")),
                   "harm": bool(p.get("any_ci_hi_lt_0"))}
    if inc:
        return {"verdict": "incomplete", "missing_backbones": inc, "per_backbone": per}
    n = sum(v["pass"] for v in per.values())
    harm = [b for b, v in per.items() if v["harm"]]
    ok = n >= 3 and not harm
    return {"verdict": "supported" if ok else "not supported", "n_pass": n, "harm": harm, "per_backbone": per}


def holm(pvals, alpha):
    """Holm step-down: dict name -> reject (bool)."""
    order = sorted(pvals, key=lambda k: pvals[k])
    out, m, go = {}, len(pvals), True
    for i, k in enumerate(order):
        go = go and pvals[k] < alpha / (m - i)
        out[k] = bool(go)
    return out


def h5b_verdict(pairs):
    """H5b per group (AfrIn, AfrNot): mean gain > SD, >= .010, every seed's CI excludes 0, Holm over the 2 groups
    (operational: the group p-value is the largest per-seed one-sided bootstrap p; CI excludes 0 <=> p < .025, so Holm
    is applied at alpha .025)."""
    per, ps = {}, {}
    for g, p in pairs.items():
        if len(p.get("seeds", [])) < 3:
            per[g] = {"verdict": "incomplete"}
            continue
        ps[g] = p["max_p_le_0"]
        per[g] = {"mean_gain": p["mean_diff"], "sd": p["sd_diff"], "gain_gt_sd": bool(p["mean_diff"] > p["threshold"]),
                  "gain_ge_010": bool(p["mean_diff"] >= H5B_MIN), "p": p["max_p_le_0"]}
    rej = holm(ps, 0.025) if ps else {}
    for g in ps:
        per[g]["holm_reject"] = rej[g]
        per[g]["verdict"] = "supported" if (per[g]["gain_gt_sd"] and per[g]["gain_ge_010"] and rej[g]) else "not supported"
    return per


def h5c_verdict(p, mm):
    """H5c: S replaces b3 under the C4 rules with b3 as the reference (5 seeds): paired gain > SD and >= .005, every
    seed CI > 0, dev gain > 0 (mean over seeds), decoy gate on CV and dev every seed (mm) / agreement >= .99 (text)."""
    if len(p.get("seeds", [])) < 5:
        return {"verdict": "incomplete", "seeds": p.get("seeds", []),
                "note": "needs 5 seeds of R (XL/AF/SE-LARE seeds 7/99 come in c5-r3)"}
    per = p["per_seed"].values()
    devs = [(v["dev_a"].get("f1"), v["dev_b"].get("f1")) for v in per]
    if any(a is None or b is None for a, b in devs):
        return {"verdict": "incomplete", "note": "dev predictions missing for some seed"}
    dev_gain = float(np.mean([a - b for a, b in devs]))
    if mm:
        gate = all(v["decoy_cv_a"]["pass"] and v["dev_a"].get("decoy_pass") for v in per)
    else:
        gate = all(v["agreement_cv_a"] >= 0.99 and v["dev_a"].get("text_agreement", 0) >= 0.99 for v in per)
    rules = {"gain_gt_sd": bool(p["mean_diff"] > p["threshold"]), "gain_ge_005": bool(p["mean_diff"] >= MIN_EFFECT),
             "every_ci_gt_0": bool(p.get("all_ci_lo_gt_0")), "dev_gain_gt_0": bool(dev_gain > 0), "gate": bool(gate)}
    return {"verdict": "S replaces b3" if all(rules.values()) else "b3 stays", "rules": rules, "dev_gain": dev_gain,
            "mean_gain": p["mean_diff"]}


def select_llm(adds):
    """PROPOSAL-v2 §4 r3 selection: the LLM whose seed-42 OOF adds most to the nested b3 blend at 28L; ties -> the larger
    25L gain."""
    llm = {a: v["42"] for a, v in adds.items() if a.startswith("llm_") and "fewshot" not in a and "42" in v}
    if not llm:
        return {"gains_28L": {}, "selected": None}
    sel = max(sorted(llm), key=lambda a: (round(llm[a]["gain"], 6), llm[a]["group_gains"].get("25L", -1.0)))
    return {"gains_28L": {a: v["gain"] for a, v in llm.items()},
            "gains_25L": {a: v["group_gains"].get("25L") for a, v in llm.items()}, "selected": sel}


def cmd_merge(a):
    roots = [r for r in a.roots.split(",") if r]
    c4_roots = [r for r in a.c4_roots.split(",") if r]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    M = Merger(roots, c4_roots, out)
    n_boot = int(a.n_boot)
    rep = {"roots": roots, "c4_roots": c4_roots, "floor_equality": M.floor_equality(), "route": route.ROUTE}
    rep["compose"] = M.compose_all()
    # H5a: per backbone, {floor, e5, b-LARE} vs {floor, e5, b-plain}, paired per seed, on b's language set
    h5a = {}
    for bb, (pl, lr) in CELL.items():
        langs = BACKBONES[bb][4]
        h5a[bb] = M.paired(("floor", "e5", lr), ("floor", "e5", pl), SEEDS3, langs, n_boot)
    rep["h5a_pairs"] = h5a
    rep["H5a"] = h5a_verdict(h5a)
    # H5b: {floor, e5, R} vs {floor, e5, XL-LARE} on AfrIn and AfrNot separately (blend fitted within the group)
    h5b = {g: M.paired(("floor", "e5", "r_route_lare"), ("floor", "e5", "xl_lare_l96"), SEEDS5, lare.GROUPS[g], n_boot)
           for g in ("AfrIn", "AfrNot")}
    rep["h5b_pairs"] = h5b
    rep["H5b"] = h5b_verdict(h5b)
    # H5c: S = {floor, e5, R} vs b3 = {floor, e5, ft} (text) and the mm pool, 5 seeds
    for fam, comps_s, comps_b, mm in (("text", ("floor", "e5", "r_route_lare"), ("floor", "e5", "ft"), False),
                                      ("mm", ("floor_mm", "e5_mm", "r_route_lare"), ("floor_mm", "e5_mm", "ft_mm"), True)):
        p = M.paired(comps_s, comps_b, SEEDS5, None, n_boot, mm)
        rep[f"h5c_{fam}"] = p
        rep[f"H5c_{fam}"] = h5c_verdict(p, mm)
    # exploratory: S vs x3 (3 seeds), nested routing, routed plain, every c5 arm added to b3 (seed-wise), LLM selection
    rep["expl_S_vs_x3"] = M.paired(("floor", "e5", "r_route_lare"), ("floor", "e5", "large"), SEEDS3, None, n_boot)
    rep["expl_nested_vs_apriori"] = M.paired(("floor", "e5", "r_nested_lare"), ("floor", "e5", "r_route_lare"), SEEDS3,
                                             None, n_boot)
    rep["expl_R_plain_vs_b3"] = M.paired(("floor", "e5", "r_route_plain"), ("floor", "e5", "ft"), SEEDS3, None, n_boot)
    adds = {}
    for arm, spec in ARMS.items():
        if spec["fam"] in ("enc", "llm", "probe", "knn", "cpu") and not spec.get("confirmatory") and arm != "fe_e5l_perlang_text":
            p = M.paired(("floor", "e5", "ft", arm), ("floor", "e5", "ft"), (42,) if arm.startswith(("mono_", "llm_", "labse", "mdeberta")) else SEEDS3,
                         spec.get("languages"), 0)
            if p["seeds"]:
                adds[arm] = {s: {"b3_plus": v["a"], "b3": v["b"], "gain": v["diff"], "groups": v["groups_a"],
                                 "group_gains": {g: v["groups_a"][g] - v["groups_b"].get(g, np.nan) for g in v["groups_a"]}}
                             for s, v in p["per_seed"].items()}
    rep["expl_added_to_b3"] = adds
    rep["llm_selection"] = select_llm(adds)
    for arm in [a for a in ARMS if is_confirmatory(a)]:   # a pre-registered r1 seed absent from EVERY root
        for s in SEEDS3:
            if M.seed(arm, s) is None:
                M.incomplete.append(f"cv/{arm} seed {s}: no fold in any root")
    rep["incomplete"] = sorted(set(M.incomplete))
    (out / "report_c5_merged.json").write_text(json.dumps(rep, indent=1, default=c4._jsonable))
    for key in ("H5a", "H5b", "H5c_text", "H5c_mm"):
        print(key, json.dumps(rep[key], default=c4._jsonable)[:600])
    print("floor equality:", {k: v for k, v in rep["floor_equality"].items() if k != "files"})
    if rep["incomplete"]:
        print("FAIL merge: incomplete pre-registered seeds (partial folds):\n  " + "\n  ".join(rep["incomplete"]), flush=True)
        return 2
    if rep["floor_equality"]["bad"]:
        print(f"FAIL merge: in-session floors differ from the c4-r1 floors: {rep['floor_equality']['bad'][:5]}", flush=True)
        return 3
    return 0


# ================================================================ CLI
def cmd_kind(a):
    print(SESSIONS[int(a.session)]["kind"])
    return 0


def cmd_plan(a):
    rows = plan_table()
    for r in rows:
        print(f"s{r['session']:>2} {r['release']:<10} {r['kind']:<5} jobs {r['jobs']:>3}  wall {r['planned_wall_h']:>5.2f} h  "
              f"T4-GPU-h {r['t4_gpu_h']:>5.1f}  {','.join(r['arms'])}")
    for rel in ("c5-r1", "c5-r2", "c5-r2-cpu", REPAIR_RELEASE, C6_RELEASE):
        print(rel, "total T4-GPU-h", round(sum(r["t4_gpu_h"] for r in rows if r["release"] == rel), 1))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for name, fn in (("session", cmd_session), ("worker", cmd_worker), ("anchors", cmd_anchors), ("cpu", cmd_cpu),
                     ("prefetch", cmd_prefetch), ("merge", cmd_merge), ("kind", cmd_kind), ("plan", cmd_plan)):
        c = sp.add_parser(name)
        c.add_argument("--out", default=".")
        c.add_argument("--session", default="1")
        c.add_argument("--size", default="full", choices=list(SIZES))
        c.add_argument("--jobs-file", dest="jobs_file")
        c.add_argument("--jobs", type=int, default=2)
        c.add_argument("--roots", default="")
        c.add_argument("--c4-roots", dest="c4_roots", default="")
        c.add_argument("--n-boot", dest="n_boot", default="2000")
        c.set_defaults(fn=fn)
    a = p.parse_args(argv)
    rc = a.fn(a)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
