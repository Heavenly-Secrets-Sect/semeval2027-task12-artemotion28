"""C4 (c4-r1): confirmatory 3-way blend (TF-IDF floor + frozen e5-large probe + C1-config XLM-R fine-tune), 5 seeds,
grouped CV AND the official dev, plus exploratory blend components (XLM-R-large text fine-tune at the C1 config,
image-only probes on multilingual SigLIP and CLIP L/14 features). See cycles.md C4 and PROTOCOL.md (2026-12-04).

    python -m artemotion.c4 session --session K --out DIR [--size smoke|full]   self-smoke (size smoke) or the real work
    python -m artemotion.c4 merge   --roots D1,D2,... --out DIR                 final 5-seed report over several zips (CPU)
    internal: worker --jobs-file F | probes --arms a,b --seeds .. | floor --fams text --seeds ..

Every session starts with a SELF-SMOKE of exactly its own arms (run_kaggle.sh: `--size smoke` into $PACK/smoke):
the same code as the real run on a tiny painting subset: load -> a memory probe in TRAIN mode at the real micro-batch
and the real max length (64 tokens) -> a few optimiser steps -> predict (real and wrong images) -> the real scorer
(nested blend, decoy gate / text agreement, official-style dev scoring with the organisers' decoys) -> files ->
partial zip. It prints one `SMOKE PASS|FAIL <family>` line per family and exits non-zero on any FAIL.

Sessions (each <= ~5 h of planned work; seeds split so every session finishes well before HARD_STOP):
  1 text: text_base seeds 42,123   + e5 text probe + text floor (same seeds) + dev fits + per-seed blends
  2 text: text_base seeds 2024,7,99 (same)
  3 mm:   mm_base seeds 42,123     + e5 mm probe + img_siglip / img_l14 probes + mm floor + dev + blends
  4 mm:   mm_base seeds 2024,7,99  (same)
  5-10 large: text_large (C1 config: lr 1.2e-5, bs 32 x 2, grad. checkpointing) CV seeds 42/123/2024 + dev fits,
         18 jobs sliced over 6 sessions (3 each); blended at merge time with sessions 1-2 (exploratory)
  (11 VLM and 12 CPU ST2/ST3 reuse c3.py; see run_kaggle.sh)
"""
import argparse
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import blend, c2, cv, data, ft, harness

SEEDS5 = (42, 123, 2024, 7, 99)
_LANGS = []   # sorted ST1 languages (index of every stored log_prior); set by the commands before scoring
SEEDS_LARGE = (42, 123, 2024)
E5 = {"text": "fe_e5l_perlang_text", "mm": "fe_e5l_perlang_mm"}
FT = {"text": "text_base", "mm": "mm_base"}
IMG_ARMS = {"img_siglip_perlang": dict(text=None, img="siglip", mode="perlang", inter=False, family="mm"),
            "img_l14_perlang": dict(text=None, img="l14", mode="perlang", inter=False, family="mm")}
GPU_SESSIONS = {
    1: dict(kind="family", fam="text", seeds=(42, 123)),
    2: dict(kind="family", fam="text", seeds=(2024, 7, 99)),
    3: dict(kind="family", fam="mm", seeds=(42, 123)),
    4: dict(kind="family", fam="mm", seeds=(2024, 7, 99)),
    **{k: dict(kind="large", slice=k - 5, n_slices=6) for k in range(5, 11)},
}
# job-time priors (s): C1 measured base CV text 1500 / mm 1850; dev fits use 100 % of train (x1.25); large guessed x4
PRIOR_SECS = {"cv_text_base": 1500.0, "cv_mm_base": 1850.0, "dev_text_base": 1900.0, "dev_mm_base": 2350.0,
              "cv_text_large": 6000.0, "dev_text_large": 7500.0, "probe": 60.0}
SIZES = {
    # self-smoke: tiny painting subset, 1 seed, 3 optimiser steps at the real micro-batch; sanity thresholds that a
    # 3-step model can meet (finite, not diverged); collapse is reported, not enforced
    "smoke": dict(n_paintings=240, max_steps=3, loss_max=3.0, min_classes=1, max_top_share=1.0, seeds=(42,)),
    # real: final-epoch mean training loss must be < 1.5 nats (language-prior-only NLL 1.76; C1 reached ~0.85)
    "full": dict(n_paintings=None, max_steps=None, loss_max=1.5, min_classes=4, max_top_share=0.8, seeds=None),
}
STEP = 10   # simplex grid step 1/10 for every blend (pre-registered, PROTOCOL 2026-12-04)


# ---------------------------------------------------------------- blend definitions (pre-registered)
# Components of later rounds (c6: the c5 arm af_plain_tapt_l96), registered by their module: name -> arm dir, the same
# for both families (text models store logp_wrong = logp). Empty for c4 itself.
EXTRA_COMPS = {}


def comp_dirs(fam):
    """Component name -> OOF dir relative to a session root."""
    d = {"floor": f"floor/{fam}", "e5": f"cv/{E5[fam]}", "ft": f"cv/{FT[fam]}"}
    if fam == "text":
        d["large"] = "cv/text_large"
    else:
        d.update({"img_siglip": "cv/img_siglip_perlang", "img_l14": "cv/img_l14_perlang"})
    d.update({c: f"cv/{arm}" for c, arm in EXTRA_COMPS.items()})
    return d


def dev_name(comp, fam):
    """Dev prediction dir name of a component (under <root>/dev/)."""
    if comp in EXTRA_COMPS:
        return EXTRA_COMPS[comp]
    return {"floor": f"floor_{fam}", "e5": E5[fam], "ft": FT[fam], "large": "text_large",
            "img_siglip": "img_siglip_perlang", "img_l14": "img_l14_perlang"}[comp]


BLENDS = {
    "text": {"b3_primary": ("floor", "e5", "ft"), "b2_floor_e5": ("floor", "e5"), "b2_floor_ft": ("floor", "ft"),
             "x4_large": ("floor", "e5", "ft", "large"), "x3_floor_e5_large": ("floor", "e5", "large")},
    "mm": {"b3_primary": ("floor", "e5", "ft"), "b2_floor_e5": ("floor", "e5"), "b2_floor_ft": ("floor", "ft"),
           "x5_img": ("floor", "e5", "ft", "img_siglip", "img_l14"), "x4_siglip": ("floor", "e5", "ft", "img_siglip")},
}
PRIMARY, SECOND = "b3_primary", "b2_floor_e5"


def simplex(m, step=STEP):
    """Every weight vector with m non-negative entries that are multiples of 1/step and sum to 1."""
    out = [c for c in itertools.product(range(step + 1), repeat=m) if sum(c) == step]
    return np.array(out, float) / step


def _tie_key(wv):
    return float(((wv - 1.0 / len(wv)) ** 2).sum())


def pick(scores, grid):
    """Index of the best grid point: highest F1, ties -> closest to equal weights, then the first in grid order."""
    best = max(scores)
    cands = [i for i, s in enumerate(scores) if s >= best - 1e-12]
    return min(cands, key=lambda i: (_tie_key(grid[i]), i))


def mix(lps, wv):
    return sum(w * lp for w, lp in zip(wv, lps) if w)


def multi_blend(gold, lps, prior, fold, lps_wrong=None, tau=blend.TAU, step=STEP):
    """Nested log-linear blend of m components. For each outer fold g the weights are chosen on the other folds' rows
    only (max ST1 F1), then applied to fold g. Also returns the weights chosen on ALL rows (used for dev, train only)."""
    grid = simplex(len(lps), step)
    f1 = blend.FastF1(gold)
    fold = np.asarray(fold)
    preds = [blend.decide_rows(mix(lps, wv), prior, tau) for wv in grid]
    folds = np.unique(fold)
    nested = np.zeros(len(gold), int)
    nested_wrong = np.zeros(len(gold), int) if lps_wrong is not None else None
    chosen = {}
    for g in folds:
        tr_m, te_m = fold != g, fold == g
        i = pick([f1(p, mask=tr_m) for p in preds], grid)
        chosen[int(g)] = grid[i].tolist()
        nested[te_m] = preds[i][te_m]
        if nested_wrong is not None:
            nested_wrong[te_m] = blend.decide_rows(mix([x[te_m] for x in lps_wrong], grid[i]), prior[te_m], tau)
    pooled = [f1(p) for p in preds]
    ia = pick(pooled, grid)
    single = {f"only_{j}": pooled[int(np.where(grid[:, j] == 1.0)[0][0])] for j in range(len(lps))}
    return {"nested_f1": f1(nested), "chosen_w": chosen, "w_all_rows": grid[ia].tolist(), "f1_all_rows_best": pooled[ia],
            "nested_pred": nested, "nested_pred_wrong": nested_wrong, **single}


def bootstrap_diff(gold, pred_a, pred_b, n_boot=2000, seed=0):
    """Painting-level bootstrap of F1(a) - F1(b): resample paintings with replacement (row weight = painting count)."""
    f1 = blend.FastF1(gold)
    pcode, _ = pd.factorize(gold["painting"].to_numpy())
    P = int(pcode.max()) + 1
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        wts = np.bincount(rng.integers(0, P, P), minlength=P)[pcode]
        d[b] = f1(pred_a, wts) - f1(pred_b, wts)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {"mean": float(f1(pred_a) - f1(pred_b)), "ci_lo": float(lo), "ci_hi": float(hi), "p_le_0": float((d <= 0).mean()),
            "n_boot": n_boot, "paintings": P}


# ---------------------------------------------------------------- locating results across session roots
class IncompleteSeed(RuntimeError):
    """Some but not all folds of a seed exist across the roots: never silently dropped."""


def find_seed(roots, rel, seed, k=ft.K_FOLDS):
    """Pooled OOF of one seed, its folds gathered across every root (the large-model folds are spread over sessions
    5-10). None when no fold exists anywhere; IncompleteSeed when only some folds exist."""
    files, missing = [], []
    for f in range(k):
        hit = next((Path(r) / rel / f"s{seed}_f{f}.npz" for r in roots if (Path(r) / rel / f"s{seed}_f{f}.npz").exists()), None)
        (files.append(hit) if hit is not None else missing.append(f))
    if len(missing) == k:
        return None
    if missing:
        raise IncompleteSeed(f"{rel} seed {seed}: folds {missing} missing in every root")
    key = ("multi",) + tuple((str(p), p.stat().st_mtime_ns) for p in files)
    if key not in blend._CACHE:
        blend._CACHE[key] = blend._load_seed(files)
    return blend._CACHE[key]


def find_dev(roots, name, seed):
    for r in roots:
        for s in (seed, 0):
            p = Path(r) / "dev" / name / f"s{s}.npz"
            if p.exists():
                return np.load(p, allow_pickle=False)
    return None


def seeds_available(roots, fam, comps, seeds=SEEDS5, incomplete=None):
    """Seeds with every component complete. A seed with partial folds of any component is listed in `incomplete`
    (and logged), never silently skipped."""
    dirs = comp_dirs(fam)
    out = []
    for s in seeds:
        try:
            if all(find_seed(roots, dirs[c], s) is not None for c in comps):
                out.append(s)
        except IncompleteSeed as e:
            print(f"INCOMPLETE {e}", flush=True)
            if incomplete is not None:
                incomplete.append(str(e))
    return out


# ---------------------------------------------------------------- evaluation of one family (CV + dev)
def eval_family(roots, fam, tr, inp=None, n_boot=2000, blends=None, preds_out=None):
    """Per-seed nested blends on grouped CV, the dev score of each blend (weights chosen on train OOF only), decoy /
    agreement checks, verdicts. `inp` = official dev input frame (ex.dev_st1_inputs) or None. `preds_out` (dict, optional)
    receives {blend: {seed: (gold, nested_pred)}} for further paired comparisons (c6)."""
    dirs = comp_dirs(fam)
    rep = {"family": fam, "blends": {}}
    preds = {} if preds_out is None else preds_out
    for bname, comps in (blends or BLENDS[fam]).items():
        inc = []
        seeds = seeds_available(roots, fam, comps, SEEDS5, inc)
        e = {"components": list(comps), "seeds": seeds, "per_seed": {}, "incomplete": inc}
        for s in seeds:
            os_ = [find_seed(roots, dirs[c], s) for c in comps]
            idx = os_[0]["idx"]
            if not all(len(o["idx"]) == len(idx) and (o["idx"] == idx).all() for o in os_):
                e["per_seed"][str(s)] = {"error": "OOF rows of the components are not aligned"}
                continue
            gold = tr.loc[idx]
            wrong = [o.get("logp_wrong") for o in os_]
            r = multi_blend(gold, [o["logp"] for o in os_], os_[0]["prior"], os_[0]["fold"],
                            wrong if all(x is not None for x in wrong) else None)
            preds.setdefault(bname, {})[s] = (gold, r["nested_pred"])
            ps = {k: v for k, v in r.items() if not k.startswith("nested_pred")}
            ps["floor_f1"] = r["only_0"]   # component 0 is always the floor
            if r["nested_pred_wrong"] is not None:
                if fam == "mm":
                    a, b, p = blend.decoy_wins(gold, r["nested_pred"], r["nested_pred_wrong"])
                    ps["decoy_cv"] = {"real_wins": a, "wrong_wins": b, "p": p, "pass": bool(p < 0.05 and a > b)}
                else:
                    ps["text_agreement_cv"] = float((r["nested_pred"] == r["nested_pred_wrong"]).mean())
            if n_boot:
                fl = blend.decide_rows(os_[0]["logp"], os_[0]["prior"])
                ps["bootstrap_vs_floor"] = bootstrap_diff(gold, r["nested_pred"], fl, n_boot, seed=s)
            if inp is not None:
                ps["dev"] = dev_score(roots, fam, comps, s, r["w_all_rows"], inp)
            e["per_seed"][str(s)] = ps
        ok = [v for v in e["per_seed"].values() if "nested_f1" in v]
        if ok:
            nf = [v["nested_f1"] for v in ok]
            fl = [v["floor_f1"] for v in ok]
            e["nested_f1"] = dict(zip(("mean", "sd"), cv.mean_sd(nf)))
            e["floor_f1"] = dict(zip(("mean", "sd"), cv.mean_sd(fl)))
            if len(ok) >= 2:
                e["vs_floor"] = ft.verdict(e["nested_f1"]["mean"], e["nested_f1"]["sd"], e["floor_f1"]["mean"])
            devs = [v["dev"] for v in ok if v.get("dev") and "f1" in v["dev"]]
            e["dev_seeds"] = len(devs)
            if devs:
                e["dev_f1"] = dict(zip(("mean", "sd"), cv.mean_sd([d["f1"] for d in devs])))
                e["dev_floor_f1"] = devs[0]["floor_f1"]
                e["dev_gain_vs_floor"] = e["dev_f1"]["mean"] - devs[0]["floor_f1"]
                if fam == "mm":
                    e["dev_decoy_pass_all_seeds"] = bool(all(d["decoy_pass"] for d in devs))
                else:
                    e["dev_text_agreement_min"] = float(min(d["text_agreement"] for d in devs))
            if fam == "mm":
                e["cv_decoy_pass_all_seeds"] = bool(all(v.get("decoy_cv", {}).get("pass") for v in ok))
            else:
                ag = [v["text_agreement_cv"] for v in ok if "text_agreement_cv" in v]
                e["cv_text_agreement_min"] = float(min(ag)) if ag else None
            boots = [v["bootstrap_vs_floor"] for v in ok if "bootstrap_vs_floor" in v]
            if boots:
                e["bootstrap_all_seeds_ci_excludes_0"] = bool(all(b["ci_lo"] > 0 for b in boots))
        rep["blends"][bname] = e
    rep["primary_vs_second"] = paired_compare(rep["blends"], preds, n_boot)
    rep["decision"] = decide(rep["blends"], fam, rep["primary_vs_second"])
    return rep


def paired_compare(blends_rep, preds, n_boot=2000, a=PRIMARY, b=SECOND):
    """PROTOCOL amendment 2026-12-04b: 3-way vs floor+e5 on the SAME seeds, paired. Per-seed differences of the nested
    F1: passes when mean > SD of the differences (never below the floor SD 0.0003) AND mean >= MIN_EFFECT, and every
    seed's painting bootstrap CI of F1(3-way) - F1(2-way) excludes 0."""
    pa, pb = blends_rep.get(a, {}).get("per_seed", {}), blends_rep.get(b, {}).get("per_seed", {})
    seeds = [s for s in SEEDS5 if "nested_f1" in pa.get(str(s), {}) and "nested_f1" in pb.get(str(s), {})]
    if len(seeds) < 2:
        return {"seeds": seeds, "pass": None}
    d = [pa[str(s)]["nested_f1"] - pb[str(s)]["nested_f1"] for s in seeds]
    m, sd = cv.mean_sd(d)
    thr = max(sd, ft.FLOOR["sd"])
    out = {"seeds": seeds, "diff_per_seed": d, "mean": m, "sd_of_diffs": sd, "exceeds_1sd": bool(m > thr),
           "meets_min_effect": bool(m >= ft.MIN_EFFECT)}
    if n_boot and all(s in preds.get(a, {}) and s in preds.get(b, {}) for s in seeds):
        out["bootstrap"] = {str(s): bootstrap_diff(preds[a][s][0], preds[a][s][1], preds[b][s][1], n_boot, seed=s)
                            for s in seeds}
        out["bootstrap_all_seeds_ci_excludes_0"] = bool(all(x["ci_lo"] > 0 for x in out["bootstrap"].values()))
    out["pass"] = bool(out["exceeds_1sd"] and out["meets_min_effect"] and out.get("bootstrap_all_seeds_ci_excludes_0"))
    return out


def dev_score(roots, fam, comps, seed, wv, inp):
    """Dev F1 (real rows) of one seed's blend with weights wv chosen on train OOF; organisers' decoy / agreement."""
    from . import experiments as ex
    zs = [find_dev(roots, dev_name(c, fam), seed) for c in comps]
    if any(z is None for z in zs):
        return {"missing": [c for c, z in zip(comps, zs) if z is None]}
    ids = inp["id"].to_numpy().astype(str)
    for c, z in zip(comps, zs):
        if not (z["ids"].astype(str) == ids).all():
            return {"error": f"dev id order mismatch in {c}"}
    langs = _LANGS or sorted(inp["language"].unique())
    assert len(langs) == zs[0]["log_prior"].shape[0], "language list does not match the stored prior"
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    prior_rows = zs[0]["log_prior"][li]
    lab = blend.decide_rows(mix([z["logp"] for z in zs], wv), prior_rows)
    fl = blend.decide_rows(zs[0]["logp"], prior_rows)
    names = np.array(data.EMOTIONS)
    s = ex.score_st1_dev(inp, names[lab], names[lab])
    s0 = ex.score_st1_dev(inp, names[fl], names[fl])
    out = {"f1": s["f1_text"], "floor_f1": s0["f1_text"], "weights": list(wv), "pairs": s["pairs"]}
    if fam == "mm":
        out.update(decoy_real_wins=s["decoy_real_wins"], decoy_wrong_wins=s["decoy_wrong_wins"], decoy_p=s["decoy_p"],
                   decoy_pass=bool(s["decoy_p"] < 0.05 and s["decoy_real_wins"] > s["decoy_wrong_wins"]))
    else:
        out["text_agreement"] = s["text_agreement"]
    return out


def decide(blends_rep, fam, paired=None):
    """Pre-registered decision (PROTOCOL 2026-12-04). The 3-way blend is the submission candidate of its family only if
    (1) it beats the floor (gain > 1 SD and >= 0.005, 5 seeds), (2) every seed's painting bootstrap CI vs the floor
    excludes 0, (3) the dev gain over the dev floor is > 0, (4) the decoy gate (mm) / text agreement >= 0.99 (text)
    passes on CV and dev, and (5) it beats the floor+e5 2-way blend in the PAIRED comparison (paired_compare, amendment
    2026-12-04b) (else the cheaper 2-way blend is the candidate if it passes (1)-(4); else the floor stays). Fewer than
    5 seeds, or dev predictions for fewer than 5 seeds -> 'incomplete'."""
    def passes(e):
        if not e or len(e.get("seeds", [])) < 5 or "vs_floor" not in e or e.get("dev_seeds", 0) < 5:
            return None
        gate = (e.get("cv_decoy_pass_all_seeds") and e.get("dev_decoy_pass_all_seeds")) if fam == "mm" else \
            ((e.get("cv_text_agreement_min") or 0) >= 0.99 and (e.get("dev_text_agreement_min") or 0) >= 0.99)
        return bool(e["vs_floor"]["beats_floor"] and e.get("bootstrap_all_seeds_ci_excludes_0")
                    and (e.get("dev_gain_vs_floor") or -1) > 0 and gate)
    p3, p2 = passes(blends_rep.get(PRIMARY)), passes(blends_rep.get(SECOND))
    if p3 is None:
        return {"candidate": None, "text": "incomplete: the 3-way blend needs 5 complete seeds and dev predictions for all 5"}
    v32 = paired or {}
    if p3 and v32.get("pass"):
        return {"candidate": PRIMARY, "vs_2way": v32, "text": "3-way blend passes every rule and beats floor+e5"}
    if p2:
        return {"candidate": SECOND, "vs_2way": v32, "text": "3-way does not beat floor+e5 by the rule (or fails a gate); floor+e5 passes"}
    if p3:
        return {"candidate": PRIMARY, "vs_2way": v32, "text": "3-way passes; floor+e5 fails a gate"}
    return {"candidate": "floor", "vs_2way": v32, "text": "no blend passes every rule: the floor stays"}


# ---------------------------------------------------------------- GPU jobs (fine-tunes)
def train_ok(stats, size, ckpt):
    """Training sanity (hardening rule 5): finite losses, final-epoch mean loss below the size's threshold and, with
    gradient checkpointing, non-zero encoder gradients."""
    lim = SIZES[size]["loss_max"]
    el = stats.get("epoch_loss") or []
    if not el or not np.all(np.isfinite(el)) or not np.isfinite(stats.get("first_loss", np.nan)):
        return False, f"non-finite or missing loss {el}"
    if el[-1] >= lim:
        return False, f"final-epoch loss {el[-1]:.4f} >= {lim}"
    if ckpt and not stats.get("enc_grad_ok"):
        return False, "encoder received no gradient (checkpointing)"
    return True, f"final-epoch loss {el[-1]:.4f} < {lim}"


def pred_ok(logp, size):
    lp = np.asarray(logp)
    if not np.isfinite(lp).all():
        return False, "non-finite predictions"
    sh = np.bincount(lp.argmax(1), minlength=8) / max(len(lp), 1)
    if (sh > 0).sum() < SIZES[size]["min_classes"] or sh.max() > SIZES[size]["max_top_share"]:
        return False, f"collapse: {int((sh > 0).sum())} classes predicted, top share {sh.max():.2f}"
    return True, f"{int((sh > 0).sum())} classes, top share {sh.max():.2f}"


def train_frame(w, size):
    """Train split rows; for the self-smoke a fixed subset of paintings (original index kept, so OOF idx stay valid)."""
    tr, _ = w.train_val(w.rows1)
    n = SIZES[size]["n_paintings"]
    if n:
        ps = np.array(sorted(tr["painting"].unique()))
        keep = set(ps[np.random.default_rng(0).permutation(len(ps))[:n]])
        tr = tr[tr["painting"].isin(keep)]
        missing = set(w.rows1["language"]) - set(tr["language"])
        assert not missing, f"smoke subset lacks languages {missing}"
    return tr


def memory_probe(run, out, size):
    """One optimiser step in TRAIN mode at the real micro-batch and the real max length (64 tokens), with the arm's
    checkpointing setting; asserts a finite loss and encoder gradients; logs the peak memory."""
    torch = ft._torch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = run.cfg
    tok, enc = ft.load_encoder(cfg["enc"], cfg["ckpt"])
    run.tok = tok
    net = ft.make_net(enc, len(run.langs), 512 if cfg["mm"] else 0).to(dev)
    tr = run.w.rows1.head(cfg["bs"])
    caps = [(" ".join([str(c)] * 40)) for c in tr["caption"]]
    ids = run.tokenize(caps)
    assert max(len(s) for s in ids) == ft.MAX_LEN, "memory probe did not reach the max length"
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net.train()
    x, m = ft._collate(torch, ids, list(range(len(ids))), tok.pad_token_id, dev)
    lang = torch.tensor(tr["language"].map(run.lang_of).to_numpy()).to(dev)
    img = torch.tensor(run.img_matrix(tr["image_name"])).to(dev) if cfg["mm"] else None
    y = torch.tensor(tr["emotion"].map(data.EMOTIONS.index).to_numpy()).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
        loss = torch.nn.functional.cross_entropy(net(x, m, lang, img).float(), y)
    assert torch.isfinite(loss), "memory probe: non-finite loss"
    scaler.scale(loss).backward()
    grad_ok = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in net.enc.parameters())
    assert grad_ok, "memory probe: the encoder got no gradient (checkpointing?)"
    scaler.step(opt)
    scaler.update()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0.0
    ft._log(out, f"[probe {run.arm}] train-mode step at bs {cfg['bs']} x len {ft.MAX_LEN}: loss {loss.item():.3f}, "
                 f"peak {peak:.2f} GB, encoder grad ok")
    del opt
    ft.free(net)
    return peak


def kind_of(job):
    return f"{job['kind']}_{job['arm']}"


def fit_checked(run, fit_df, seed, out, size, tag):
    """Fit with the training sanity rule: one retry with seed offset 1000, else FAILED_TRAINING (raised)."""
    why = ""
    for off in (0, 1000):
        stats = {}
        net, dev = run.fit(fit_df, seed + off, out, max_steps=SIZES[size]["max_steps"], stats=stats, deadline=True)
        ok, why = train_ok(stats, size, run.cfg["ckpt"])
        if ok:
            return net, dev, dict(stats, seed_used=seed + off, sanity=why)
        ft._log(out, f"[{tag}] training sanity failed (seed {seed + off}): {why}" + ("; retrying" if off == 0 else ""))
        ft.free(net)
    raise RuntimeError(f"FAILED_TRAINING: {why}")


def cv_job(run, w, tr, folds, job, out, size):
    from . import experiments as ex
    arm, seed, f = job["arm"], job["seed"], job["fold"]
    d = Path(out) / "cv" / arm
    trp, tep = folds[seed][f]
    fit_df = tr[tr["painting"].isin(trp)].reset_index(drop=True)
    te = tr[tr["painting"].isin(tep)]
    net, dev, st = fit_checked(run, fit_df, seed, out, size, f"{arm} s{seed} f{f}")
    try:
        lp = run.predict(net, dev, te)
        lpw = run.predict(net, dev, te, ex.wrong_images(te, w.image, seed))   # text too: agreement check
    finally:
        ft.free(net)
    ok, why = pred_ok(lp, size)
    if not ok:
        raise RuntimeError(f"FAILED_PREDICTION: {why}")
    li = te["language"].map(run.lang_of).to_numpy()
    prior = ft.log_prior_matrix(fit_df, run.langs)
    ft._atomic_npz(d / f"s{seed}_f{f}.npz", idx=te.index.to_numpy(), lang_idx=li, log_prior=prior, logp=lp, logp_wrong=lpw)
    meta = dict(job, n_fit=len(fit_df), n_test=len(te), pred_check=why, **st)
    if not run.cfg["mm"]:
        meta["text_agreement"] = c2.text_agreement(lp, lpw, prior[li])
    (d / f"s{seed}_f{f}.json").write_text(json.dumps(meta, indent=1, default=float))


def dev_job(run, w, tr, job, out, size):
    from . import experiments as ex
    arm, seed = job["arm"], job["seed"]
    inp = ex.dev_st1_inputs(w, "dev")
    if run.cfg["mm"]:
        run.emb = w.emb("b32", inp["image_name"])
    fit_df = tr.reset_index(drop=True)
    net, dev, st = fit_checked(run, fit_df, seed, out, size, f"dev {arm} s{seed}")
    try:
        lp = run.predict(net, dev, inp)
    finally:
        ft.free(net)
    ok, why = pred_ok(lp, size)
    if not ok:
        raise RuntimeError(f"FAILED_PREDICTION: {why}")
    d = Path(out) / "dev" / arm
    ft._atomic_npz(d / f"s{seed}.npz", ids=inp["id"].to_numpy().astype(str), logp=lp,
                   log_prior=ft.log_prior_matrix(fit_df, run.langs))
    (d / f"s{seed}.json").write_text(json.dumps(dict(job, n_fit=len(fit_df), pred_check=why, **st), indent=1, default=float))


def job_done(out, job):
    if job["kind"] == "cv":
        return (Path(out) / "cv" / job["arm"] / f"s{job['seed']}_f{job['fold']}.npz").exists()
    return (Path(out) / "dev" / job["arm"] / f"s{job['seed']}.npz").exists()


def cmd_worker(a):
    from . import experiments as ex
    out, size = Path(a.out), a.size
    jobs = json.loads(Path(a.jobs_file).read_text())
    w = ex.World()
    tr = train_frame(w, size)
    ck = harness.JobClock(out / "job_times.jsonl", PRIOR_SECS)
    log = out / "ft_progress.log"
    runs, folds, failed = {}, {}, 0
    for i, job in enumerate(jobs):
        if job_done(out, job):
            continue
        if size == "full" and not ck.can_start(kind_of(job)):
            harness.heartbeat(f"[worker] HARD_STOP gate: {kind_of(job)} estimate {ck.estimate(kind_of(job)):.0f}s does not fit", log)
            break
        if job["arm"] not in runs:
            runs[job["arm"]] = ft.Runner(job["arm"], w)
            memory_probe(runs[job["arm"]], out, size)   # fails the worker at once on OOM / no gradient
        if job["seed"] not in folds:
            folds[job["seed"]] = list(cv.painting_folds(tr["painting"], job["seed"]))
        harness.heartbeat(f"[worker] start {job}", log, i, len(jobs))
        t = time.time()
        try:
            if job["kind"] == "cv":
                cv_job(runs[job["arm"]], w, tr, folds, job, out, size)
            else:
                dev_job(runs[job["arm"]], w, tr, job, out, size)
            ck.record(kind_of(job), time.time() - t, True, json.dumps(job))
        except Exception as e:  # noqa: BLE001  recorded with its time; the session verdict checks completeness
            failed += 1
            ck.record(kind_of(job), time.time() - t, False, f"{json.dumps(job)} {type(e).__name__}")
            d = Path(out) / job["kind"] / job["arm"]
            d.mkdir(parents=True, exist_ok=True)
            name = f"s{job['seed']}_f{job['fold']}.failed" if job["kind"] == "cv" else f"s{job['seed']}.failed"
            (d / name).write_text(f"{type(e).__name__}: {e}\nsecs {time.time() - t:.0f}\n")
            ft._log(out, f"[worker] {job} FAILED after {time.time() - t:.0f}s: {type(e).__name__}: {e}")
            if isinstance(e, harness.Deadline) or size == "smoke":
                break
        harness.heartbeat(f"[worker] end {job}", log, i + 1, len(jobs))
        harness.partial_zip(out if size == "full" else Path(out).parent)
    sys.exit(1 if (failed and size == "smoke") else 0)


# ---------------------------------------------------------------- probes (e5 text, image-only) on one GPU
def probe_spec(arm):
    from . import frozen
    return IMG_ARMS[arm] if arm in IMG_ARMS else frozen.ALL_LP_ARMS[arm]


def cmd_probes(a):
    """CV OOF + per-seed dev predictions of linear-probe arms (e5 text embeddings, image-only probes)."""
    import torch
    from . import experiments as ex
    from . import frozen
    out, size = Path(a.out), a.size
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = ex.World()
    tr = train_frame(w, size)
    langs = sorted(w.rows1["language"].unique())
    _LANGS[:] = langs
    inp = ex.dev_st1_inputs(w, "dev")
    texts = None
    if size == "smoke":   # embed only what the smoke needs (same code path)
        texts = sorted(set(tr["caption"].astype(str)) | set(inp["caption"].astype(str)))
    else:
        texts = frozen.text_universe(w)
        tp = data.root() / "phase_inputs" / "test" / "st1_test.csv"
        if tp.exists():   # e5 test-caption embeddings, once the ST1 test input is released (17 Jan)
            texts = sorted(set(texts) | set(data.phase_input("test", "st1")["caption"].astype(str)))
    feats = frozen.Features(w, texts)
    for kind in sorted({probe_spec(x)["img"] for x in a.arms.split(",") if probe_spec(x)["img"]}):
        feats.img[kind] = w.emb(kind, inp["image_name"])   # train/val + dev images, built once
    seeds = tuple(int(s) for s in a.seeds.split(","))
    folds = {s: list(cv.painting_folds(tr["painting"], s)) for s in seeds}
    ck = harness.JobClock(out / "job_times.jsonl", PRIOR_SECS)
    log = out / "ft_progress.log"
    trd = tr.reset_index(drop=True)
    for arm in a.arms.split(","):
        spec = probe_spec(arm)
        for s in seeds:
            for f in range(ft.K_FOLDS):
                if not ck.can_start("probe"):
                    raise harness.Deadline("probe gate")
                t = time.time()
                frozen.lp_job(feats, spec, arm, tr, folds, s, f, out, langs, dev)
                ck.record("probe", time.time() - t, True, f"{arm} s{s} f{f}")
            p = out / "dev" / arm / f"s{s}.npz"
            if not p.exists():
                lab, st, lp = _probe_dev(feats, spec, w, trd, inp, langs, dev, s)
                ok, why = pred_ok(lp, size)
                if not ok:
                    raise RuntimeError(f"{arm} dev s{s}: {why}")
                ft._atomic_npz(p, ids=inp["id"].to_numpy().astype(str), logp=lp, log_prior=ft.log_prior_matrix(trd, langs))
            harness.heartbeat(f"[probes] {arm} seed {s} done", log)
        harness.partial_zip(out if size == "full" else Path(out).parent)


def _probe_dev(feats, spec, w, trd, inp, langs, dev, seed):
    """frozen.lp_dev on an arbitrary train frame (the smoke subset or all of train), inner split seeded by `seed`."""
    import torch
    from . import frozen
    fit_p, val_p = c2.inner_split(trd["painting"].unique(), seed, 99)
    p, st, (mu, sd) = frozen.fit_select(feats, spec, trd[trd["painting"].isin(fit_p)].reset_index(drop=True),
                                        trd[trd["painting"].isin(val_p)].reset_index(drop=True), langs, dev)
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    x = (feats.rows(spec, inp) - mu) / sd
    lp = frozen.lp_logp(p, torch.as_tensor(x, device=dev), torch.as_tensor(li, device=dev))
    return None, st, lp


# ---------------------------------------------------------------- floor (CPU)
def cmd_floor(a):
    from . import experiments as ex
    from . import st1
    out, size = Path(a.out), a.size
    try:
        w = ex.World()
        tr = train_frame(w, size)
        seeds = tuple(int(s) for s in a.seeds.split(","))
        for fam in a.fams.split(","):
            spec = c2.FLOOR_SPEC[fam]
            c2.floor_oof(out, w, tr, [(fam, spec["C"], spec["scale"], "b32")], seeds, a.jobs)
            p = out / "dev" / f"floor_{fam}" / "s0.npz"
            if not p.exists() and harness.seconds_left() > 1200:
                inp = ex.dev_st1_inputs(w, "dev")
                langs = sorted(w.rows1["language"].unique())
                e = w.emb("b32", inp["image_name"]) if spec["scale"] else None
                models = st1.fit_all(tr, langs, spec["C"], e, spec["scale"], a.jobs)
                ft._atomic_npz(p, ids=inp["id"].to_numpy().astype(str), logp=st1.predict_logp(models, inp, e),
                               log_prior=ft.log_prior_matrix(tr, langs))
                ft._log(out, f"[floor {fam}] dev predictions written")
    finally:
        (out / "floor.done").write_text(time.strftime("%F %T"))


# ---------------------------------------------------------------- one session (smoke or full)
def _py(args, gpu=None, new_session=False, extra_env=None):
    env = dict(os.environ, **(extra_env or {}))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return subprocess.Popen([sys.executable, "-m", "artemotion.c4"] + args, env=env, start_new_session=new_session)


def large_jobs(slice_, n_slices, seeds=SEEDS_LARGE):
    jobs = [{"kind": "cv", "arm": "text_large", "seed": s, "fold": f} for s in seeds for f in range(ft.K_FOLDS)]
    jobs += [{"kind": "dev", "arm": "text_large", "seed": s, "fold": None} for s in seeds]
    return jobs[slice_::n_slices]


def family_jobs(fam, seeds):
    arm = FT[fam]
    jobs = [{"kind": "cv", "arm": arm, "seed": s, "fold": f} for s in seeds for f in range(ft.K_FOLDS)]
    return jobs + [{"kind": "dev", "arm": arm, "seed": s, "fold": None} for s in seeds]


def session_jobs(k, size):
    cfg = GPU_SESSIONS[k]
    if cfg["kind"] == "large":
        jobs = large_jobs(cfg["slice"], cfg["n_slices"])
        if size == "smoke":   # one CV job and one dev job of the session's own arm
            jobs = [{"kind": "cv", "arm": "text_large", "seed": 42, "fold": 0},
                    {"kind": "dev", "arm": "text_large", "seed": 42, "fold": None}]
        return jobs
    seeds = SIZES[size]["seeds"] or cfg["seeds"]
    return family_jobs(cfg["fam"], seeds)   # smoke: all 5 folds of seed 42 (the blend needs them) + its dev fit


def run_gpu_jobs(out, jobs, size, ng):
    """Two GPU workers; jobs balanced by their prior cost (dev jobs first, so the dev check is never the one cut)."""
    jobs = sorted(jobs, key=lambda j: j["kind"] != "dev")
    parts = c2.balance(jobs, ng, cost=lambda j: PRIOR_SECS[kind_of(j)])
    procs = []
    for g, part in enumerate(parts):
        if part:
            jf = Path(out) / f"jobs_{int(time.time())}_{g}.json"
            jf.write_text(json.dumps(part))
            procs.append(_py(["worker", "--out", str(out), "--jobs-file", str(jf), "--size", size], gpu=g))
    c2.wait_procs(out, procs)
    return [p.returncode for p in procs]


def kill_group(p):
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(10)
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def cmd_session(a):
    """The work of one session at a given size. Exit code != 0 when the session produced nothing usable."""
    k, size = int(a.session), a.size
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = GPU_SESSIONS[k]
    ng = max(1, min(2, int(os.environ.get("NUM_GPUS", "2"))))
    log = out / "ft_progress.log"
    harness.heartbeat(f"[c4 s{k} {size}] start {cfg}", log)
    floor = None
    if cfg["kind"] == "family":
        fam = cfg["fam"]
        seeds = SIZES[size]["seeds"] or cfg["seeds"]
        ss = ",".join(map(str, seeds))
        cpu_env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        floor = _py(["floor", "--out", str(out), "--fams", fam, "--seeds", ss, "--size", size, "--jobs", "2"],
                    new_session=True, extra_env=cpu_env)
        arms = [E5[fam]] + (list(IMG_ARMS) if fam == "mm" else [])
        rc = _py(["probes", "--out", str(out), "--arms", ",".join(arms), "--seeds", ss, "--size", size], gpu=0).wait()
        if rc != 0:
            ft._log(out, f"[c4 s{k}] probes exited {rc}")
            if size == "smoke":
                kill_group(floor)
                return 1
    rcs = run_gpu_jobs(out, session_jobs(k, size), size, ng)
    if size == "smoke" and any(rcs):
        if floor:
            kill_group(floor)
        return 1
    if floor is not None:
        while floor.poll() is None and harness.seconds_left() > 900:
            time.sleep(15)
        kill_group(floor)
    return report(out, k, size)


def report(out, k, size):
    """Per-session report (report_c4_s<k>.json) + completeness verdict; non-zero when a required output is missing."""
    from . import experiments as ex
    w = ex.World()
    _LANGS[:] = sorted(w.rows1["language"].unique())
    tr = train_frame(w, size)
    cfg = GPU_SESSIONS[k]
    rep = {"session": k, "size": size, "min_effect": ft.MIN_EFFECT, "jobs": {}}
    missing = [j for j in session_jobs(k, size) if not job_done(out, j)]
    rep["jobs"] = {"planned": len(session_jobs(k, size)), "missing": missing}
    lines, rc = [], 0
    if cfg["kind"] == "family":
        fam = cfg["fam"]
        inp = ex.dev_st1_inputs(w, "dev")
        r = eval_family([out], fam, tr, inp, n_boot=200 if size == "smoke" else 2000,
                        blends={b: c for b, c in BLENDS[fam].items() if "large" not in c})
        rep["family"] = r
        prim = r["blends"].get(PRIMARY, {})
        seeds = SIZES[size]["seeds"] or cfg["seeds"]
        ok = len(prim.get("seeds", [])) == len(seeds) and all(
            "nested_f1" in v and np.isfinite(v["nested_f1"]) and v.get("dev", {}).get("f1") is not None
            for v in prim["per_seed"].values())
        if size == "smoke":   # the smoke must have exercised every component and every blend
            for b, e in r["blends"].items():
                good = len(e.get("seeds", [])) == 1 and all("nested_f1" in v and "dev" in v and "f1" in v["dev"]
                                                             for v in e["per_seed"].values())
                lines.append(f"SMOKE {'PASS' if good else 'FAIL'} {fam}:{b}")
                ok = ok and good
        lines.append(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} {fam} primary 3-way blend "
                     f"seeds {prim.get('seeds')} F1 {prim.get('nested_f1')}")
        rc = 0 if ok else 1
    else:
        done = [j for j in session_jobs(k, size) if job_done(out, j)]
        ok = len(done) == len(session_jobs(k, size)) if size == "smoke" else len(done) > 0
        lines.append(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} large: {len(done)}/{len(session_jobs(k, size))} jobs written")
        rc = 0 if ok else 1
    rep["verdict_lines"] = lines
    (out / f"report_c4_s{k}.json").write_text(json.dumps(rep, indent=1, default=_jsonable))
    for ln in lines:
        harness.heartbeat(ln, out / "ft_progress.log")
    return rc


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def cmd_merge(a):
    """Final pre-registered report over every session root (run at ingest on the unzipped results; CPU, minutes)."""
    from . import experiments as ex
    roots = [Path(r) for r in a.roots.split(",")]
    w = ex.World()
    _LANGS[:] = sorted(w.rows1["language"].unique())
    tr, _ = w.train_val(w.rows1)
    inp = ex.dev_st1_inputs(w, "dev")
    rep = {"roots": [str(r) for r in roots], "text": eval_family(roots, "text", tr, inp),
           "mm": eval_family(roots, "mm", tr, inp)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report_c4_merged.json").write_text(json.dumps(rep, indent=1, default=_jsonable))
    inc = [x for fam in ("text", "mm") for e in rep[fam]["blends"].values() for x in e.get("incomplete", [])]
    for fam in ("text", "mm"):
        print(fam, json.dumps(rep[fam]["decision"], default=_jsonable))
    if inc:
        print("FAIL merge: incomplete seeds (partial folds):\n  " + "\n  ".join(inc), flush=True)
        return 2
    return 0


# ---------------------------------------------------------------- session 12 (CPU): ST2 seed-42 check, ST2/ST3 rows
ST2_C4 = {"st2_shrink": dict(model="shrink", C=1.0), "st2_shrink_n": dict(model="shrink_n", C=1.0),
          "st2_shrink_sim": dict(model="shrink_sim", C=1.0),
          "st2_shrink_n_clip5": dict(model="shrink_n", C=1.0, clip=5.0),
          "st2_shrink_sim_clip5": dict(model="shrink_sim", C=1.0, clip=5.0), "st2_gbm": dict(model="gbm")}


def st2_fold_diag(w, spec, seed, paintings=None):
    """Per-fold log loss of one ST2 spec plus the extrapolation diagnostics (max |z| of the test features, q range),
    and the reference rows copy-source / target-prior on the same evaluation triples. Answers 'bug or real' for the
    c3-r1 seed-42 jump of shrink_n / shrink_sim: a jump confined to one fold with a huge max |z| that disappears with
    the clipped variant is an extrapolation of the logistic model, not a code bug."""
    from . import experiments as ex
    from . import metrics, st2
    tr, _ = w.train_val(w.shares)
    if paintings is not None:
        tr = tr[tr["painting"].isin(paintings)]
    rows, evals = [], []
    for f, (trp, tep) in enumerate(cv.painting_folds(tr["painting"], seed)):
        a, b = tr[tr["painting"].isin(trp)], tr[tr["painting"].isin(tep)]
        e = st2.make_triples(b, seed + 999)
        m = ex.st2_model(spec).fit(ex.st2_train_triples(a, seed), a)
        q = np.asarray(m.predict(e))
        pa, ov = st2.prior_of(a)
        e = e.assign(q=q, q_copy=e["source_p"], q_prior=e["target_language"].map(pa).fillna(ov), fold=f)
        evals.append(e)
        rows.append({"fold": f, "logloss": metrics.st2_score(e, e["q"]), "q_min": float(q.min()), "q_max": float(q.max()),
                     "max_abs_z": getattr(m, "max_abs_z", None), "n": len(e)})
    o = pd.concat(evals)
    return {"seed": seed, "logloss": metrics.st2_score(o, o["q"]), "copy_source": metrics.st2_score(o, o["q_copy"]),
            "prior_only": metrics.st2_score(o, o["q_prior"]), "folds": rows}


def st3_prior_cv(w, seed):
    """ST3 language-prior row on grouped CV (constant within a language -> contrast is the README's 0.36 reference)."""
    from . import metrics, st3
    sh, _ = w.train_val(w.shares)
    q = np.zeros(len(sh))
    for trp, tep in cv.painting_folds(sh["painting"], seed):
        m = sh["painting"].isin(tep).to_numpy()
        q[m] = sh.loc[m, "language"].map(st3.language_prior(sh[sh["painting"].isin(trp)])).to_numpy()
    return {"seed": seed, "contrast": metrics.st3_contrast(sh, q), "logloss": metrics.st3_logloss(sh, q)}


def cmd_cpu(a):
    """Session 12. size smoke: every ST2 spec and the ST3 prior row on 150 paintings, one seed (fail fast)."""
    from . import experiments as ex
    out, size = Path(a.out), a.size
    out.mkdir(parents=True, exist_ok=True)
    w = ex.World()
    seeds = (42,) if size == "smoke" else SEEDS5
    pts = None
    if size == "smoke":
        sh, _ = w.train_val(w.shares)
        pts = set(sh["painting"].unique()[:150])
    res = {"st2": {}, "st3_language_prior": []}
    path = out / "cpu_c4.json"
    if path.exists():
        res = json.loads(path.read_text())
    for nm, spec in ST2_C4.items():
        for s in seeds:
            key = f"{nm}|{s}"
            if key in res["st2"]:
                continue
            if size == "full" and harness.seconds_left() < 1800:
                res["st2"][key] = {"skipped": "HARD_STOP"}
                continue
            t = time.time()
            r = st2_fold_diag(w, spec, s, pts)
            assert np.isfinite(r["logloss"]), f"{nm} s{s}: non-finite log loss"
            res["st2"][key] = dict(r, secs=time.time() - t)
            ft._log(out, f"[st2] {key}: {r['logloss']:.4f} folds {[round(x['logloss'], 3) for x in r['folds']]}")
            path.write_text(json.dumps(res, indent=1, default=_jsonable))
            harness.partial_zip(out if size == "full" else out.parent)
    if not res["st3_language_prior"]:
        res["st3_language_prior"] = [st3_prior_cv(w, s) for s in seeds]
    summ = {}
    for nm in ST2_C4:
        v = [res["st2"][f"{nm}|{s}"]["logloss"] for s in seeds if "logloss" in res["st2"].get(f"{nm}|{s}", {})]
        if v:
            summ[nm] = dict(zip(("mean", "sd"), cv.mean_sd(v)), n=len(v))
    res["summary"] = summ
    path.write_text(json.dumps(res, indent=1, default=_jsonable))
    ok = len(summ) == len(ST2_C4) and all(x["n"] == len(seeds) for x in summ.values())
    harness.heartbeat(f"{'SMOKE ' if size == 'smoke' else ''}{'PASS' if ok else 'FAIL'} cpu: ST2 {len(summ)}/{len(ST2_C4)} specs, "
                      f"ST3 prior {len(res['st3_language_prior'])} seeds", out / "ft_progress.log")
    return 0 if ok else 1


# ---------------------------------------------------------------- session 11: VLM (c3.py s5 code) self-smoke gate
def cmd_vlmsmoke(a):
    """vlm.smoke on GPU 0 (load, 4 real steps, scoring with real and wrong images, plan.json). Unlike c3-r1, a skip
    is a FAIL here (exit 1): the session then stops within minutes instead of idling."""
    from . import experiments as ex
    from . import vlm
    out = Path(a.out)
    w = ex.World()
    plan = vlm.smoke(out, w)
    ok = not plan.get("skip")
    harness.heartbeat(f"SMOKE {'PASS' if ok else 'FAIL'} vlm: {plan.get('skip') or 'bs %s steps %s' % (plan.get('bs'), plan.get('steps'))}",
                      out / "ft_progress.log")
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for name, fn in (("session", cmd_session), ("worker", cmd_worker), ("probes", cmd_probes), ("floor", cmd_floor),
                     ("merge", cmd_merge), ("cpu", cmd_cpu), ("vlmsmoke", cmd_vlmsmoke)):
        c = sp.add_parser(name)
        c.add_argument("--out", required=True)
        c.add_argument("--session", default="1")
        c.add_argument("--size", default="full", choices=list(SIZES))
        c.add_argument("--jobs-file", dest="jobs_file")
        c.add_argument("--arms", default="")
        c.add_argument("--seeds", default="42")
        c.add_argument("--fams", default="text")
        c.add_argument("--jobs", type=int, default=2)
        c.add_argument("--roots", default="")
        c.set_defaults(fn=fn)
    a = p.parse_args(argv)
    rc = a.fn(a)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
