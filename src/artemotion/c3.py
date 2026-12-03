"""C3 round 1 (c3-r1): new paradigm rows, four independent Kaggle sessions (3-6). See cycles.md C3.

    python -m artemotion.c3 smoke  --session K --out DIR     fail-fast gate per arm family (s5: VLM gate is non-fatal)
    python -m artemotion.c3 gpu    --session K --out DIR     GPU part (s3 text encoders + probes, s4 SigLIP + probes, s5 VLM)
    python -m artemotion.c3 cpu    --session K --out DIR     CPU part (floors; s4 ST3 on new image features; s6 ST2/ST3/floor rerun)
    python -m artemotion.c3 report --session K --out DIR     one JSON report per session (report_c3_s<K>.json)
    internal: embed --encs a,b | lpworker --arms a,b --seeds 42,... | devcheck --arms ... | vlmarm --arm vlm_mm

Sessions:
  s3  frozen text encoders (multilingual-e5-large, LaBSE, XLM-R-large, XLM-R-base; mean-pool / CLS) + linear probe per
      language and pooled, text-only and + CLIP B/32; seeds 42/123/2024 (+7/99 for the best arm per family);
      TF-IDF floor OOF (5 seeds) on the CPU for the nested blend; dev second check (organisers' decoys).
  s4  image features: TF-IDF floor with CLIP B/32 (reference), L/14, B/32+L/14, multilingual SigLIP image blocks (CPU);
      SigLIP text tower + {B/32, L/14, SigLIP} image features (+ text x image interaction) linear probes (GPU);
      ST3 two-stage ridge on L/14, SigLIP, B/32+L/14 (C0), B/32+L/14+SigLIP with a painting-level bootstrap (CPU).
  s5  EXPLORATORY LoRA VLM (Qwen2-VL-2B-Instruct), 1 seed, 1 fold, mm and text arms in parallel (vlm.py) + floor fold 0.
  s6  CPU: TF-IDF floor rerun for noise (seeds 42/123/2024 must reproduce C0 exactly; + 7/99), language-prior row,
      ST2 variants (annotator-aware, language similarity, boosted trees), ST3 shared-only vs language-specific
      (PROTOCOL H3) with bootstrap, ST2 source x target analysis (PAPER_PLAN F2).
Every multimodal arm reports the decoy gate; every text-only arm (and the text run paired with each mm arm) reports the
text-agreement check. HARD_STOP, partial zips and heartbeats come from harness.py; run_kaggle.sh wraps everything.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import blend, c2, cv, data, ft, harness, metrics

S3_ENCODERS = (("e5l", "labse"), ("xlmrl", "xlmrb"))  # GPU 0 / GPU 1
S4_FLOORS = [("text", 3.0, 0.0, None), ("mm", 3.0, 1.0, "b32"), ("mm_l14", 3.0, 1.0, "l14"),
             ("mm_cat", 3.0, 1.0, "cat"), ("mm_siglip", 3.0, 1.0, "siglip")]
ST3_S4 = {"st3_ridge_cat": "cat", "st3_ridge_l14": "l14", "st3_ridge_siglip": "siglip", "st3_ridge_cat3": "cat3"}
ST3_S6 = {"st3_ridge_cat": dict(model="ridge", emb="cat", lam_shared=10, lam_lang=10),
          "st3_shared_only_cat": dict(model="ridge", emb="cat", lam_shared=10, lam_lang=1e9),
          "st3_lang_only_cat": dict(model="ridge", emb="cat", lam_shared=1e9, lam_lang=10),
          "st3_official_b32": dict(model="official", emb="b32")}
ST2_S6 = {"st2_shrink": dict(model="shrink", C=1.0), "st2_shrink_n": dict(model="shrink_n", C=1.0),
          "st2_shrink_sim": dict(model="shrink_sim", C=1.0), "st2_gbm": dict(model="gbm")}


def _log(out, msg):
    ft._log(out, msg)


def _spawn(out, args, gpu):
    return subprocess.Popen([sys.executable, "-m", "artemotion.c3"] + args + ["--out", str(out)],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))


def _ng():
    return max(1, min(2, int(os.environ.get("NUM_GPUS", "2"))))


def _world():
    from . import experiments as ex
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    return w, tr


def split_arms(arms, ng):
    """Interleave arms over the GPU workers (text/mm pairs land on different GPUs, so both progress)."""
    return [list(arms)[g::ng] for g in range(ng)]


def best_arm(rep_arms, family):
    """Name of the arm of this family with the highest mean CV F1 (None if none evaluable)."""
    cands = [(v["f1_tau0.5"]["mean"], k) for k, v in rep_arms.items()
             if v.get("family") == family and "f1_tau0.5" in v and len(v.get("complete_seeds", [])) >= 3]
    return max(cands)[1] if cands else None


# ---------------------------------------------------------------- smoke
def cmd_smoke(a):
    import torch
    out = Path(a.out)
    k = int(a.session)
    log = out / "ft_progress.log"
    assert torch.cuda.is_available(), "no CUDA device"
    w, tr = _world()
    assert len(w.rows1) > 100_000 and w.rows1["language"].nunique() >= 20, "annotations look wrong"
    w.emb("b32")   # builds the CLIP B/32 cache for every train/val image (needed by every session)
    from . import frozen, st1
    big = tr[tr["language"] == tr["language"].value_counts().index[0]].head(900)
    m = st1.fit_language(big, 3.0)
    assert m(big.head(10)).shape == (10, 8), "floor fit failed"
    if k in (3, 4):
        encs = [e for pair in S3_ENCODERS for e in pair] if k == 3 else ["siglip"]
        caps = sorted(tr["caption"].astype(str).sample(n=8, random_state=0))
        for enc in encs:
            emb = frozen.embed_texts(enc, caps)
            assert emb.shape[0] == 8 and np.isfinite(np.asarray(emb, "float32")).all(), f"{enc} embedding failed"
            harness.heartbeat(f"smoke {enc} ok dim {emb.shape[1]}", log)
        if k == 4:
            for kind in ("l14", "siglip"):
                e = w.emb(kind)
                v = next(iter(e.values()))
                assert np.isfinite(v).all(), f"{kind} image features failed"
                harness.heartbeat(f"smoke image {kind} ok dim {len(v)}", log)
            w.emb("cat"), w.emb("cat3")
        # linear probe: both modes on a random problem must fit and beat chance on its own training data
        rng = np.random.default_rng(0)
        X = torch.tensor(rng.normal(size=(600, 16)), dtype=torch.float32, device="cuda")
        y = torch.tensor(rng.integers(0, 8, 600), device="cuda")
        X[:, :8] += 3 * torch.nn.functional.one_hot(y, 8)
        lang = torch.tensor(rng.integers(0, 3, 600), device="cuda")
        for mode in ("perlang", "pooled"):
            p = frozen.lp_fit(X, y, lang, 3, mode, 1e-3, "cuda", iters=50)
            lp = frozen.lp_logp(p, X, lang)
            assert np.isfinite(lp).all() and (lp.argmax(1) == y.cpu().numpy()).mean() > 0.8, f"probe {mode} failed"
        harness.heartbeat("smoke linear probes ok", log)
    if k == 5:
        from . import vlm
        plan = vlm.smoke(out, w)   # never raises; plan.json says skip on failure
        harness.heartbeat(f"smoke VLM: {'SKIP ' + str(plan['skip']) if plan.get('skip') else 'ok'}", log)
    if k == 6:
        w.emb("l14"), w.emb("cat")
        from . import experiments as ex
        sh, _ = w.train_val(w.shares)
        small = sh[sh["painting"].isin(sh["painting"].unique()[:150])]
        trip = ex.st2_train_triples(small, 1, draws=1)
        for name, spec in ST2_S6.items():
            q = ex.st2_model(spec).fit(trip, small).predict(trip)
            assert np.isfinite(q).all() and ((q > 0) & (q < 1)).all(), f"{name} failed"
        for name, spec in ST3_S6.items():
            from . import st3
            qq = st3.fit_predict(ex.st3_model(spec), w.emb(spec["emb"]), w.image, small, small)
            assert np.isfinite(qq).all(), f"{name} failed"
        harness.heartbeat("smoke ST2/ST3 variants ok", log)
    assert harness.seconds_left() > 3600, f"less than 1 h before HARD_STOP after the smoke gate ({harness.seconds_left():.0f}s)"
    harness.heartbeat(f"SMOKE C3 s{k} OK", log)


# ---------------------------------------------------------------- GPU part
def cmd_embed(a):
    from . import frozen
    out = Path(a.out)
    w, _ = _world()
    texts = frozen.text_universe(w)
    for enc in a.encs.split(","):
        t = time.time()
        try:
            e = frozen.embed_texts(enc, texts, log=out / "ft_progress.log")
            harness.heartbeat(f"[embed] {enc} done: {e.shape} in {time.time() - t:.0f}s", out / "ft_progress.log")
            c2.clock(out).record("embed", time.time() - t, True, enc)
        except Exception as err:  # noqa: BLE001
            _log(out, f"[embed] {enc} FAILED: {type(err).__name__}: {err}")
            (out / f"embed_{enc}.failed").write_text(f"{type(err).__name__}: {err}\n")


def cmd_lpworker(a):
    from . import frozen
    frozen.cmd_lpworker(a.out, a.arms.split(","), tuple(int(s) for s in a.seeds.split(",")), os.environ.get("CUDA_VISIBLE_DEVICES", "0"))


def cmd_devcheck(a):
    from . import frozen
    frozen.cmd_devcheck(a.out, a.arms.split(","))


def cmd_vlmarm(a):
    from . import vlm
    try:
        vlm.run_arm(a.out, a.arm)
    except Exception as e:  # noqa: BLE001  exploratory arm: record and leave the session alive
        d = Path(a.out) / "vlm" / a.arm
        d.mkdir(parents=True, exist_ok=True)
        (d / "FAILED.txt").write_text(f"{type(e).__name__}: {e}\n")
        _log(a.out, f"[{a.arm}] FAILED: {type(e).__name__}: {e}")


def _lp_phase(out, arms, seeds):
    ng = _ng()
    procs = [_spawn(out, ["lpworker", "--arms", ",".join(part), "--seeds", ",".join(map(str, seeds))], g)
             for g, part in enumerate(split_arms(arms, ng)) if part]
    c2.wait_procs(out, procs)


def cmd_gpu(a):
    from . import frozen
    out = Path(a.out)
    k = int(a.session)
    log = out / "ft_progress.log"
    if k == 5:
        if _ng() > 1:   # both arms in parallel, one T4 each
            c2.wait_procs(out, [_spawn(out, ["vlmarm", "--arm", "vlm_mm"], 0), _spawn(out, ["vlmarm", "--arm", "vlm_text"], 1)])
        else:           # one GPU: one after the other (the text arm then has less time and stops early)
            for arm in ("vlm_mm", "vlm_text"):
                c2.wait_procs(out, [_spawn(out, ["vlmarm", "--arm", arm], 0)])
        return
    if k == 3:
        procs = [_spawn(out, ["embed", "--encs", ",".join(encs)], g) for g, encs in enumerate(S3_ENCODERS[:_ng()])]
        if _ng() == 1:
            procs.append(_spawn(out, ["embed", "--encs", ",".join(S3_ENCODERS[1])], 0))
        c2.wait_procs(out, procs)
        arms = list(frozen.lp_arms_s3())
        failed = {p.name[6:-7] for p in out.glob("embed_*.failed")}
        arms = [x for x in arms if frozen.ALL_LP_ARMS[x]["text"] not in failed]
    else:
        procs = [_spawn(out, ["embed", "--encs", "siglip"], 0)]
        c2.wait_procs(out, procs)
        arms = [] if (out / "embed_siglip.failed").exists() else list(frozen.lp_arms_s4())
    harness.heartbeat(f"[gpu s{k}] embeddings done; {len(arms)} probe arms", log)
    _lp_phase(out, arms, data.SEEDS)
    harness.partial_zip(out)
    # 5-seed rule: seeds 7 and 99 for the best arm of each family (by 3-seed mean CV F1)
    _, tr = _world()
    rep = c2.build_report(out, tr, [(x, frozen.ALL_LP_ARMS[x]["family"], frozen.lp_dir(out, x)) for x in arms])
    for x in rep["arms"]:
        rep["arms"][x]["family"] = frozen.ALL_LP_ARMS[x]["family"]
    best = [b for b in (best_arm(rep["arms"], "text"), best_arm(rep["arms"], "mm")) if b]
    c2._save_decision(out, f"s{k}_best_arms_for_seeds_7_99", best)
    if best:
        _lp_phase(out, best, c2.EXTRA_SEEDS)
    # dev second check (once, after CV, never used for selection): every text/mm pair, organisers' decoys
    mm_arms = [x for x in arms if frozen.ALL_LP_ARMS[x]["family"] == "mm"]
    # build every image-feature cache the dev check needs ONCE here, before the two workers start (no concurrent writes)
    from . import experiments as ex
    w_, _ = _world()
    dev_imgs = ex.dev_st1_inputs(w_, "dev")["image_name"]
    for kind in sorted({frozen.ALL_LP_ARMS[x]["img"] for x in mm_arms}):
        w_.emb(kind, dev_imgs)
    procs = [_spawn(out, ["devcheck", "--arms", ",".join(part)], g) for g, part in enumerate(split_arms(mm_arms, _ng())) if part]
    c2.wait_procs(out, procs)
    harness.heartbeat(f"[gpu s{k}] done", log)


# ---------------------------------------------------------------- CPU part
def st3_oof(w, spec, seed):
    from . import experiments as ex
    from . import st3
    sh, _ = w.train_val(w.shares)
    emb = w.emb(spec["emb"])
    oof = np.zeros(len(sh))
    for trp, tep in cv.painting_folds(sh["painting"], seed):
        m = sh["painting"].isin(tep).to_numpy()
        oof[m] = st3.fit_predict(ex.st3_model(spec), emb, w.image, sh[sh["painting"].isin(trp)], sh[m])
    return sh, oof


def st3_variants(w, specs, ref, seeds, out, name):
    """Contrast / log loss per seed for each spec, plus a painting-level paired bootstrap against `ref`
    (per-painting difference averaged over seeds; descriptive: the C0 lambdas were chosen on the same folds)."""
    res, per_p = {}, {}
    for nm, spec in specs.items():
        if harness.seconds_left() < 1200:
            res[nm] = {"skipped": "HARD_STOP"}
            continue
        t = time.time()
        scores, pp = [], []
        for s in seeds:
            sh, q = st3_oof(w, spec, s)
            scores.append({"seed": s, "contrast": metrics.st3_contrast(sh, q), "logloss": metrics.st3_logloss(sh, q)})
            pp.append(blend.per_painting_contrast(sh, q))
        per_p[nm] = pp
        c = [x["contrast"] for x in scores]
        res[nm] = {"spec": spec, "per_seed": scores, "contrast": dict(zip(("mean", "sd"), cv.mean_sd(c))),
                   "logloss_mean": float(np.mean([x["logloss"] for x in scores])), "secs": time.time() - t}
        _log(out, f"[{name}] {nm}: contrast {res[nm]['contrast']}")
        (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    if ref in per_p:
        for nm, pp in per_p.items():
            if nm == ref:
                continue
            keys = sorted(set.intersection(*[set(d) for d in pp + per_p[ref]]))
            diff = np.array([np.mean([pp[i][p] - per_p[ref][i][p] for i in range(len(pp))]) for p in keys])
            res[nm]["bootstrap_vs_" + ref] = blend.paired_bootstrap(diff)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def lang_prior_row(w, tr, seeds):
    """PAPER_PLAN Table 1 row 1: predict each language's majority emotion of the fit set (pooled OOF F1 per seed)."""
    langs = sorted(tr["language"].unique())
    res = []
    for s in seeds:
        pred = pd.Series(index=tr.index, dtype=object)
        for trp, tep in cv.painting_folds(tr["painting"], s):
            fit = tr[tr["painting"].isin(trp)]
            maj = fit.groupby("language")["emotion"].agg(lambda x: x.value_counts().idxmax())
            te = tr[tr["painting"].isin(tep)]
            pred.loc[te.index] = te["language"].map(maj).to_numpy()
        res.append(metrics.st1_score(tr, pred.to_numpy()))
    m, sd = cv.mean_sd(res)
    return {"per_seed": dict(zip(map(str, seeds), res)), "mean": m, "sd": sd, "languages": len(langs)}


def st2_variants(w, specs, seeds, out):
    from . import experiments as ex
    res = {}
    for nm, spec in specs.items():
        if harness.seconds_left() < 1800:
            res[nm] = {"skipped": "HARD_STOP"}
            continue
        t = time.time()
        try:
            r = ex.cv_st2(w, spec, seeds)
            ll = [x["logloss"] for x in r]
            res[nm] = {"spec": spec, "per_seed": r, "logloss": dict(zip(("mean", "sd"), cv.mean_sd(ll))), "secs": time.time() - t}
        except Exception as e:  # noqa: BLE001
            res[nm] = {"spec": spec, "error": f"{type(e).__name__}: {e}"}
        _log(out, f"[st2] {nm}: {json.dumps(res[nm], default=float)[:200]}")
        (out / "st2_variants.json").write_text(json.dumps(res, indent=1, default=float))
        harness.partial_zip(out)
    ref = res.get("st2_shrink", {}).get("per_seed")
    if ref:
        for nm, r in res.items():
            if nm != "st2_shrink" and "per_seed" in r:
                d = [a["logloss"] - b["logloss"] for a, b in zip(r["per_seed"], ref)]
                res[nm]["delta_vs_shrink_per_seed"] = d   # negative = better (lower log loss)
    (out / "st2_variants.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def st2_pair_analysis(w, out, seed=42):
    """PAPER_PLAN F2 inputs: anomaly correlation between languages (train) and, from the reference shrinkage OOF,
    the mean per-annotator log-loss gain over the target prior for every (source, target) pair."""
    from . import experiments as ex
    from . import st2
    tr, _ = w.train_val(w.shares)
    prior, _ = st2.prior_of(tr)
    langs, R = st2.anomaly_corr(tr, prior)
    pd.DataFrame(R, index=langs, columns=langs).round(4).to_csv(out / "st2_anomaly_corr.csv")
    evals = []
    for trp, tep in cv.painting_folds(tr["painting"], seed):
        a, b = tr[tr["painting"].isin(trp)], tr[tr["painting"].isin(tep)]
        e = st2.make_triples(b, seed + 999)
        pa, ov = st2.prior_of(a)
        e = e.assign(q=ex.st2_model({"model": "shrink"}).fit(ex.st2_train_triples(a, seed), a).predict(e),
                     q_prior=e["target_language"].map(pa).fillna(ov))
        evals.append(e)
    o = pd.concat(evals)
    o["gain"] = metrics.log_loss_bits(o["q_prior"], o["k"], o["n"]) - metrics.log_loss_bits(o["q"], o["k"], o["n"])
    pair = o.groupby(["source_language", "target_language"])["gain"].agg(["mean", "size"]).reset_index()
    pair.to_csv(out / "st2_pair_gain.csv", index=False)
    return {"languages": len(langs), "pairs": len(pair), "mean_gain_bits": float(o["gain"].mean())}


def cmd_cpu(a):
    out = Path(a.out)
    k = int(a.session)
    w, tr = _world()
    log = out / "ft_progress.log"
    try:
        if k == 3:
            specs = [(fam, c2.FLOOR_SPEC[fam]["C"], c2.FLOOR_SPEC[fam]["scale"], "b32") for fam in ("text", "mm")]
            c2.floor_oof(out, w, tr, specs, c2.ALL_SEEDS, a.jobs)
        elif k == 4:
            st3_variants(w, {nm: dict(model="ridge", emb=kind, lam_shared=10, lam_lang=10) for nm, kind in ST3_S4.items()},
                         "st3_ridge_cat", data.SEEDS, out, "st3_image_features")
            harness.partial_zip(out)
            c2.floor_oof(out, w, tr, S4_FLOORS, data.SEEDS, a.jobs)
        elif k == 5:
            specs = [(fam, c2.FLOOR_SPEC[fam]["C"], c2.FLOOR_SPEC[fam]["scale"], "b32") for fam in ("text", "mm")]
            c2.floor_oof(out, w, tr, specs, (42,), a.jobs, fold_ids={0})
        elif k == 6:
            res = {"lang_prior": lang_prior_row(w, tr, c2.ALL_SEEDS)}
            (out / "lang_prior.json").write_text(json.dumps(res, indent=1, default=float))
            st3_variants(w, ST3_S6, "st3_ridge_cat", data.SEEDS, out, "st3_variants")
            harness.partial_zip(out)
            try:
                (out / "st2_pairs.json").write_text(json.dumps(st2_pair_analysis(w, out), indent=1, default=float))
            except Exception as e:  # noqa: BLE001
                _log(out, f"[st2 pairs] FAILED: {type(e).__name__}: {e}")
            st2_variants(w, ST2_S6, data.SEEDS, out)
            # floor rerun for noise: seeds 42/123/2024 must reproduce the C0 numbers; 7/99 complete the 5-seed SD
            specs = [(fam, c2.FLOOR_SPEC[fam]["C"], c2.FLOOR_SPEC[fam]["scale"], "b32") for fam in ("text", "mm")]
            c2.floor_oof(out, w, tr, specs, c2.ALL_SEEDS, a.jobs)
    finally:
        (out / f"cpu_s{k}.done").write_text(time.strftime("%F %T"))
        harness.heartbeat(f"[cpu s{k}] done", log)
        harness.partial_zip(out)


# ---------------------------------------------------------------- reports
def floor_summary(out, tr, tag, fam):
    """Per-seed F1 of a floor OOF dir, decoy gate (mm) / text agreement (text), per-language F1 (seed mean)."""
    res = {"per_seed": {}, "decoy": {}, "text_agreement": {}}
    per_lang = []
    for s in c2.ALL_SEEDS:
        o = blend.load_seed(c2.floordir(out, tag), s)
        if o is None:
            continue
        gold = tr.loc[o["idx"]]
        pr = blend.decide_rows(o["logp"], o["prior"])
        res["per_seed"][str(s)] = blend.f1_of(gold, pr)
        if "logp_wrong" in o:
            pw = blend.decide_rows(o["logp_wrong"], o["prior"])
            if fam == "mm":
                a_, b_, p_ = blend.decoy_wins(gold, pr, pw)
                res["decoy"][str(s)] = {"real_wins": a_, "wrong_wins": b_, "p": p_}
            else:
                res["text_agreement"][str(s)] = float((pr == pw).mean())
        g = gold.assign(pred=[data.EMOTIONS[i] for i in pr])
        per_lang.append({lg: metrics.macro_f1(x["emotion"], x["pred"]) for lg, x in g.groupby("language")})
    v = list(res["per_seed"].values())
    if v:
        res["mean"], res["sd"] = cv.mean_sd(v)
        three = [res["per_seed"][str(s)] for s in data.SEEDS if str(s) in res["per_seed"]]
        if len(three) == 3:
            res["mean_3seeds"] = float(np.mean(three))
            res["reproduces_C0"] = bool(abs(res["mean_3seeds"] - c2.FLOORS.get(fam, np.nan)) < 5e-4) if tag in ("text", "mm") else None
    if per_lang:
        res["f1_per_language_seed_mean"] = pd.DataFrame(per_lang).mean().round(4).to_dict()
    return res


def cmd_report(a):
    from . import frozen
    out = Path(a.out)
    k = int(a.session)
    w, tr = _world()
    rep = {"session": k, "frozen_tau": ft.TAU_FROZEN, "min_effect": ft.MIN_EFFECT}
    if k in (3, 4):
        arms = [x for x in (frozen.lp_arms_s3() if k == 3 else frozen.lp_arms_s4()) if frozen.lp_dir(out, x).exists()]
        extra = [(x, frozen.ALL_LP_ARMS[x]["family"], frozen.lp_dir(out, x)) for x in arms]
        if k == 4:
            extra += [(f"floor_{t}", "mm", c2.floordir(out, t)) for t, _, _, kind in S4_FLOORS if t.startswith("mm_")]
        r = c2.build_report(out, tr, extra)
        for x, v in r["arms"].items():
            v["family"] = frozen.ALL_LP_ARMS[x]["family"] if x in frozen.ALL_LP_ARMS else "mm"
            pt = frozen.paired_text_arm(x)
            if pt and pt in r["arms"]:
                v["paired_text_arm"] = pt
                v["paired_text_agreement_cv"] = r["arms"][pt].get("text_agreement_cv")
        rep.update(r)
        rep["floors"] = {t: floor_summary(out, tr, t, "text" if t == "text" else "mm")
                         for t in [s[0] for s in (S4_FLOORS if k == 4 else [("text",), ("mm",)])] if c2.floordir(out, t).exists()}
        rep["dev_check"] = frozen.merge_dev_checks(out)
        for fn in ("st3_image_features.json",):
            if (out / fn).exists():
                rep[fn[:-5]] = json.loads((out / fn).read_text())
    elif k == 5:
        from . import vlm
        rep["vlm"] = vlm.report(out, w)
    elif k == 6:
        rep["floor_rerun"] = {fam: floor_summary(out, tr, fam, fam) for fam in ("text", "mm")}
        for fn in ("lang_prior.json", "st3_variants.json", "st2_variants.json", "st2_pairs.json"):
            if (out / fn).exists():
                rep[fn[:-5]] = json.loads((out / fn).read_text())
    try:
        rep["decisions"] = json.loads((out / "decisions.json").read_text())
    except Exception:  # noqa: BLE001
        rep["decisions"] = {}
    (out / f"report_c3_s{k}.json").write_text(json.dumps(rep, indent=1, default=float))
    _log(out, f"report_c3_s{k}.json written")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for name, fn in (("smoke", cmd_smoke), ("gpu", cmd_gpu), ("cpu", cmd_cpu), ("report", cmd_report), ("embed", cmd_embed),
                     ("lpworker", cmd_lpworker), ("devcheck", cmd_devcheck), ("vlmarm", cmd_vlmarm)):
        c = sp.add_parser(name)
        c.add_argument("--out", required=True)
        c.add_argument("--session", default="0")
        c.add_argument("--jobs", type=int, default=2)
        c.add_argument("--encs", default="")
        c.add_argument("--arms", default="")
        c.add_argument("--seeds", default="42,123,2024")
        c.add_argument("--arm", default="vlm_mm")
        c.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
