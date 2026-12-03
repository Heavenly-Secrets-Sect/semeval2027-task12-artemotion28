"""C2: corrected fine-tune of XLM-R-base (text-only and multimodal) + blend with the TF-IDF/CLIP floor, ONE session.

    python -m artemotion.c2 smoke  --out DIR
    python -m artemotion.c2 floor  --out DIR [--jobs N]          floor OOF log-probs (CPU), resume-safe, same folds
    python -m artemotion.c2 night  --out DIR                     the whole GPU plan with in-session kill rules
    python -m artemotion.c2 worker --out DIR --jobs-file F       (internal) one GPU worker
    python -m artemotion.c2 report --out DIR [--extra name:family:dir ...]   verdict + nested blend

What changed against C1 (cycles.md C2): lr 1e-5 (and 2e-5, exploratory), 2 epochs, an inner grouped validation
split (10 % of the FIT paintings of every fold) used for early stopping / epoch choice, held-out loss logged every
epoch (inner validation = selection, outer test fold = diagnostic only, never used to choose anything), the same
folds and seeds as C0/C1, language-prior logit adjustment with the OUTER fit set prior and frozen tau 0.5.
The kill rule is computed from this session's own CV (decisions.json), so a session never depends on another.
Dev is not used. Everything is resume-safe: one .npz (+ .json) per job, written atomically, skipped when present.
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

from . import blend, cv, data, ft, st1

PRIMARY = ("text_lr1e-5", "mm_lr1e-5")
_BASE = dict(enc="xlm-roberta-base", seeds=data.SEEDS, epochs=2, bs=64, accum=1, lr_head=5e-4, ckpt=False)
C2_ARMS = {
    "text_lr1e-5": dict(_BASE, mm=False, lr=1e-5, family="text"),
    "mm_lr1e-5": dict(_BASE, mm=True, lr=1e-5, family="mm"),
    "mm_lr2e-5": dict(_BASE, mm=True, lr=2e-5, family="mm"),
    "text_lr2e-5": dict(_BASE, mm=False, lr=2e-5, family="text"),
}
ft.ARMS.update(C2_ARMS)  # ft.Runner looks its config up in ft.ARMS
FLOORS = {"text": ft.FLOOR["text"], "mm": ft.FLOOR["mm"]}
FLOOR_SPEC = {"text": dict(C=3.0, scale=0.0), "mm": dict(C=3.0, scale=1.0)}
COST = {"text": 1.0, "mm": 1.17}  # relative job cost (C1: mm jobs about 17 % slower); only used to balance GPUs
PILOT_TOL = 0.010          # an arm continues past seed 42 only if its seed-42 F1 is within 0.010 of its floor ...
PILOT_MIN_BLEND = 0.0012   # ... or its seed-42 nested blend beats the floor by this much (C1 fine-tune seed SD)
VAL_FRAC = 0.10


# ---------------------------------------------------------------- pure logic (unit-tested)
def inner_split(paintings, seed, fold, frac=VAL_FRAC):
    """(fit paintings, validation paintings): a seeded grouped split of the fold's FIT paintings."""
    ps = np.array(sorted(set(paintings)))
    n_val = max(1, int(round(frac * len(ps))))
    pick = np.random.default_rng(seed * 100 + fold + 7).permutation(len(ps))[:n_val]
    val = set(ps[pick])
    return set(ps) - val, val


def best_epoch(val_losses):
    return int(np.argmin(val_losses))


def stop_early(val_losses, patience=1):
    """True when the best validation loss is `patience` or more epochs old."""
    return len(val_losses) - 1 - best_epoch(val_losses) >= patience


def nll_of(logp, frame):
    y = frame["emotion"].map(data.EMOTIONS.index).to_numpy()
    return float(-np.asarray(logp)[np.arange(len(y)), y].mean())


def balance(jobs, workers, cost=lambda j: 1.0):
    """Greedy assignment of jobs to workers by cumulative cost (longest-first not needed: jobs are similar)."""
    load, out = [0.0] * workers, [[] for _ in range(workers)]
    for j in jobs:
        g = int(np.argmin(load))
        out[g].append(j)
        load[g] += cost(j)
    return out


def pending_jobs(out, arms, seeds, k=ft.K_FOLDS):
    """Seed-major list of (arm, seed, fold) with no result and no failure marker yet."""
    jobs = []
    for s in seeds:
        for f in range(k):
            for a in arms:
                d = cvdir(out, a)
                if not (d / f"s{s}_f{f}.npz").exists() and not (d / f"s{s}_f{f}.failed").exists():
                    jobs.append((a, s, f))
    return jobs


def retry_failed(out, arms, seeds, k=ft.K_FOLDS):
    """Drop the .failed markers of these (arm, seed) CV jobs so run_phase tries them once more; returns how many were cleared."""
    n = 0
    for s in seeds:
        for f in range(k):
            for a in arms:
                m = cvdir(out, a) / f"s{s}_f{f}.failed"
                if m.exists():
                    m.unlink()
                    n += 1
    return n


def pilot_decision(f1, floor, blend_gain=None, tol=PILOT_TOL, min_blend=PILOT_MIN_BLEND, floor_ready=True):
    """Does an arm continue past its seed-42 pilot? f1 None = pilot incomplete -> stop (cannot judge).
    floor_ready False: the blend gain cannot be computed, so an arm that fails only the gap test is NOT ruled out
    (c1-night-001 lost an arm to 'text_base missing'); the final in-session verdict still judges it on all seeds."""
    if f1 is None:
        return {"continue": False, "reason": "pilot incomplete (failed or out of budget)"}
    gap = f1 - floor
    if gap >= -tol:
        return {"continue": True, "reason": f"seed-42 gap to floor {gap:+.4f} within -{tol}", "gap": gap}
    if blend_gain is not None and blend_gain > min_blend:
        return {"continue": True, "reason": f"gap {gap:+.4f} too large but blend gain {blend_gain:+.4f} > {min_blend}",
                "gap": gap, "blend_gain": blend_gain}
    if not floor_ready:
        return {"continue": True, "reason": f"seed-42 gap {gap:+.4f} < -{tol} but the floor OOF is not ready: cannot judge the blend, keep the arm",
                "gap": gap, "blend_gain": None}
    return {"continue": False, "reason": f"seed-42 gap {gap:+.4f} < -{tol} and no blend gain "
            f"({'n/a' if blend_gain is None else f'{blend_gain:+.4f}'}): arm ruled out in-session",
            "gap": gap, "blend_gain": blend_gain}


def overall_verdict(arm_verdicts, blend_verdicts):
    """KILL only when every evaluable fine-tune arm AND every evaluable blend fails the 1-SD rule."""
    ft_pass = [a for a, v in arm_verdicts.items() if v.get("beats_floor")]
    bl_pass = [a for a, v in blend_verdicts.items() if v.get("beats_floor")]
    if ft_pass or bl_pass:
        return {"kill": False, "text": f"PASS: fine-tune {ft_pass or 'none'}, blend {bl_pass or 'none'} beat the floor by > 1 seed SD "
                "(selection among arms: confirm with 5 seeds before relying on it)"}
    if not arm_verdicts and not blend_verdicts:
        return {"kill": None, "text": "UNDECIDED: nothing evaluable (needs >= 2 complete seeds)"}
    return {"kill": True, "text": "KILL: neither the corrected fine-tune nor the blend beats the TF-IDF+CLIP floor by > 1 seed SD; "
            "stop fine-tuning, keep the floors + the ST3 analysis as the main result"}


# ---------------------------------------------------------------- paths and logging
def cvdir(out, arm):
    return Path(out) / "cv" / arm


def floordir(out, fam):
    return Path(out) / "floor" / fam


def _log(out, msg):
    ft._log(out, msg)


def longest_seen(out):
    best = 0.0
    for p in (Path(out) / "cv").glob("*/*.json"):
        try:
            best = max(best, float(json.loads(p.read_text()).get("secs", 0)))
        except Exception:
            pass
    return best


# ---------------------------------------------------------------- training with per-epoch evaluation
def train_eval(run, fit_df, evals, seed, out, wrong_images=None, val_key="val"):
    """Fine-tune on fit_df; after every epoch score each frame in `evals` (name -> frame). Returns (history, net, dev).
    history[e] = {epoch, train_loss, logp: {name: (n,8)}, logp_wrong: (n_test,8)|None}. Stops early when the
    validation loss has not improved for 1 epoch (never triggers for 2 epochs)."""
    import math
    torch = ft._torch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = run.cfg
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tok, enc = ft.load_encoder(cfg["enc"], cfg["ckpt"])
    run.tok = tok
    net = ft.make_net(enc, len(run.langs), 512 if cfg["mm"] else 0).to(dev)
    ids = run.tokenize(fit_df["caption"])
    lang = torch.tensor(fit_df["language"].map(run.lang_of).to_numpy())
    y = torch.tensor(fit_df["emotion"].map(data.EMOTIONS.index).to_numpy())
    img = torch.tensor(run.img_matrix(fit_df["image_name"])) if cfg["mm"] else None
    n, bs = len(y), cfg["bs"]
    steps_epoch = math.ceil(n / bs)
    total = max(1, (cfg["epochs"] * steps_epoch) // cfg["accum"])
    enc_params = list(net.enc.parameters())
    enc_ids = {id(p) for p in enc_params}
    rest = [p for p in net.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": cfg["lr"]}, {"params": rest, "lr": cfg["lr_head"]}],
                            weight_decay=0.01)
    warm = max(1, int(0.06 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad = run.tok.pad_token_id
    bad, t0, hist, vlosses = 0, time.time(), [], []
    for ep in range(cfg["epochs"]):
        net.train()
        perm = rng.permutation(n)
        tl, tn = 0.0, 0
        for bi, s in enumerate(range(0, n, bs)):
            b = perm[s:s + bs]
            x, m = ft._collate(torch, ids, b, pad, dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = net(x, m, lang[b].to(dev), img[b].to(dev) if img is not None else None)
            loss = torch.nn.functional.cross_entropy(logits.float(), y[b].to(dev))
            if not torch.isfinite(loss):
                bad += 1
                if bad > 50:
                    raise FloatingPointError("loss non-finite more than 50 times")
                opt.zero_grad(set_to_none=True)
                continue
            tl, tn = tl + float(loss.item()), tn + 1
            scaler.scale(loss / cfg["accum"]).backward()
            if (bi + 1) % cfg["accum"] == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if bi % 400 == 0:
                _log(out, f"  ep{ep} batch {bi}/{steps_epoch} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
        rec = {"epoch": ep + 1, "train_loss": tl / max(tn, 1),
               "logp": {k: run.predict(net, dev, fr) for k, fr in evals.items()}, "logp_wrong": None}
        if wrong_images is not None:
            rec["logp_wrong"] = run.predict(net, dev, evals["test"], wrong_images)
        hist.append(rec)
        vlosses.append(nll_of(rec["logp"][val_key], evals[val_key]))
        _log(out, f"  epoch {ep + 1}: train {rec['train_loss']:.4f} val {vlosses[-1]:.4f} "
                  f"test(diagnostic) {nll_of(rec['logp']['test'], evals['test']):.4f}")
        if stop_early(vlosses):
            _log(out, "  early stop: validation loss did not improve")
            break
    return hist, net, dev


def run_job(run, w, tr, folds, arm, seed, f, out):
    """One (arm, seed, fold) job. Files: s{seed}_f{f}.npz (+ .json). Failures write a .failed marker."""
    from . import experiments as ex
    d = cvdir(out, arm)
    path = d / f"s{seed}_f{f}.npz"
    t = time.time()
    trp, tep = folds[seed][f]
    outer_fit = tr[tr["painting"].isin(trp)].reset_index(drop=True)
    te = tr[tr["painting"].isin(tep)]
    fit_p, val_p = inner_split(trp, seed, f)
    fit_df = outer_fit[outer_fit["painting"].isin(fit_p)].reset_index(drop=True)
    val_df = outer_fit[outer_fit["painting"].isin(val_p)].reset_index(drop=True)
    _log(out, f"[{arm}] job s{seed} f{f}: fit {len(fit_df)} val {len(val_df)} test {len(te)}")
    net = None
    try:
        wrong = ex.wrong_images(te, w.image, seed) if run.cfg["mm"] else None
        hist, net, dev = train_eval(run, fit_df, {"val": val_df, "test": te}, seed, out, wrong)
        vl = [nll_of(h["logp"]["val"], val_df) for h in hist]
        be = best_epoch(vl)
        lang_idx = te["language"].map(run.lang_of).to_numpy()
        prior = ft.log_prior_matrix(outer_fit, run.langs)  # outer fit-set prior, identical to the floor's
        arrs = dict(idx=te.index.to_numpy(), lang_idx=lang_idx, log_prior=prior, logp=hist[be]["logp"]["test"],
                    logp_ep=np.stack([h["logp"]["test"] for h in hist]), best_epoch=np.array(be))
        if run.cfg["mm"]:
            arrs["logp_wrong"] = hist[be]["logp_wrong"]
        meta = {"arm": arm, "seed": seed, "fold": f, "n_fit": len(fit_df), "n_val": len(val_df), "n_test": len(te),
                "best_epoch": be + 1, "secs": time.time() - t, "epochs": []}
        for e, h in enumerate(hist):
            lab = blend.decide_rows(h["logp"]["test"], prior[lang_idx], ft.TAU_FROZEN)
            meta["epochs"].append({"epoch": e + 1, "train_loss": h["train_loss"], "val_loss": vl[e],
                                   "test_loss_diagnostic": nll_of(h["logp"]["test"], te),
                                   "test_f1_diagnostic": blend.f1_of(te, lab)})
        ft._atomic_npz(path, **arrs)
        (d / f"s{seed}_f{f}.json").write_text(json.dumps(meta, indent=1))
        _log(out, f"[{arm}] job s{seed} f{f} done in {meta['secs']:.0f}s, best epoch {be + 1}")
    except Exception as e:  # keep the session alive; the failure is recorded and the arm judged on what exists
        d.mkdir(parents=True, exist_ok=True)
        (d / f"s{seed}_f{f}.failed").write_text(f"{type(e).__name__}: {e}\n")
        _log(out, f"[{arm}] job s{seed} f{f} FAILED: {type(e).__name__}: {e}")
    finally:
        if net is not None:
            try:
                ft.free(net)
            except Exception:
                pass


def cmd_worker(a):
    from . import experiments as ex
    out = Path(a.out)
    jobs = json.loads(Path(a.jobs_file).read_text())
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    folds, runs = {}, {}
    longest = longest_seen(out)
    for arm, seed, f in jobs:
        if (cvdir(out, arm) / f"s{seed}_f{f}.npz").exists():
            continue
        if not ft.can_start(time.time() - ft._t0(), ft._budget_h(), longest):
            _log(out, f"[worker] budget reached; stop before {arm} s{seed} f{f}")
            break
        if seed not in folds:
            folds[seed] = list(cv.painting_folds(tr["painting"], seed))
        if arm not in runs:
            runs[arm] = ft.Runner(arm, w)
        t = time.time()
        run_job(runs[arm], w, tr, folds, arm, seed, f, out)
        longest = max(longest, time.time() - t)


# ---------------------------------------------------------------- floor OOF (CPU)
def cmd_floor(a):
    from . import experiments as ex
    out = Path(a.out)
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    langs = sorted(w.rows1["language"].unique())
    lang_of = {lg: i for i, lg in enumerate(langs)}
    emb = w.emb("b32")
    for seed in data.SEEDS:
        folds = list(cv.painting_folds(tr["painting"], seed))
        for fam in ("text", "mm"):
            spec = FLOOR_SPEC[fam]
            for f, (trp, tep) in enumerate(folds):
                path = floordir(out, fam) / f"s{seed}_f{f}.npz"
                if path.exists():
                    continue
                t = time.time()
                try:
                    fit_df, te = tr[tr["painting"].isin(trp)], tr[tr["painting"].isin(tep)]
                    e = emb if spec["scale"] else None
                    models = st1.fit_all(fit_df, langs, spec["C"], e, spec["scale"], a.jobs)
                    arrs = dict(idx=te.index.to_numpy(), lang_idx=te["language"].map(lang_of).to_numpy(),
                                log_prior=ft.log_prior_matrix(fit_df, langs), logp=st1.predict_logp(models, te, e))
                    if e is not None:
                        arrs["logp_wrong"] = st1.predict_logp(models, te, e, ex.wrong_images(te, w.image, seed))
                    ft._atomic_npz(path, **arrs)
                    _log(out, f"[floor {fam}] s{seed} f{f} done in {time.time() - t:.0f}s")
                except Exception as err:
                    _log(out, f"[floor {fam}] s{seed} f{f} FAILED: {type(err).__name__}: {err}")
    (Path(out) / "floor.done").write_text(time.strftime("%F %T"))


def wait_floor(out, seeds, fams, timeout_s):
    """Block until the floor OOF for these seeds exists, floor.done appears, or the timeout passes."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        ok = all((floordir(out, fam) / f"s{s}_f{f}.npz").exists() for fam in fams for s in seeds for f in range(ft.K_FOLDS))
        if ok or (Path(out) / "floor.done").exists():
            return ok
        time.sleep(30)
    return False


# ---------------------------------------------------------------- analysis
def _gold(tr, idx):
    return tr.loc[idx]


def arm_seed_f1(out, arm, seed, tr):
    """(F1 at frozen tau of the early-stopped model, loaded OOF) or (None, None) if the seed is incomplete."""
    o = blend.load_seed(cvdir(out, arm), seed)
    if o is None:
        return None, None
    return blend.f1_of(_gold(tr, o["idx"]), blend.decide_rows(o["logp"], o["prior"])), o


def blend_seed(out, arm, fam, seed, tr, ft_dir=None):
    """Nested blend of one seed, or None when the fine-tune or the floor OOF is missing."""
    o = blend.load_seed(ft_dir or cvdir(out, arm), seed)
    fl = blend.load_seed(floordir(out, fam), seed)
    if o is None or fl is None or len(o["idx"]) != len(fl["idx"]) or not (o["idx"] == fl["idx"]).all():
        return None
    gold = _gold(tr, o["idx"])
    kw = {}
    if "logp_wrong" in o and "logp_wrong" in fl:
        kw = dict(lp_ft_wrong=o["logp_wrong"], lp_floor_wrong=fl["logp_wrong"])
    r = blend.nested_blend(gold, o["logp"], fl["logp"], o["prior"], o["fold"], **kw)
    if kw:
        a, b, p = blend.decoy_wins(gold, r["nested_pred"], r["nested_pred_wrong"])
        r["decoy"] = {"real_wins": a, "wrong_wins": b, "p": p}
    r.pop("nested_pred"), r.pop("nested_pred_wrong")
    return r


def _summ(vals):
    m, s = cv.mean_sd(vals)
    return {"mean": m, "sd": s, "per_seed": [float(v) for v in vals]}


def build_report(out, tr, extra=()):
    """The in-session verdict. `extra` = [(name, family, dir)] of OOF dirs from older rounds (e.g. C1 zips)."""
    rep = {"floor_constants": FLOORS, "frozen_tau": ft.TAU_FROZEN, "arms": {}, "blend": {}}
    entries = [(a, c["family"], cvdir(out, a), c["seeds"]) for a, c in C2_ARMS.items() if cvdir(out, a).exists()]
    entries += [(n, fam, Path(p), data.SEEDS) for n, fam, p in extra]
    arm_v, bl_v = {}, {}
    for name, fam, d, seeds in entries:
        f1s, per_epoch, metas, decoy = {}, {}, [], {}
        for s in seeds:
            o = blend.load_seed(d, s)
            if o is None:
                continue
            gold = _gold(tr, o["idx"])
            f1s[s] = blend.f1_of(gold, blend.decide_rows(o["logp"], o["prior"]))
            if "logp_wrong" in o:
                pr, pw = blend.decide_rows(o["logp"], o["prior"]), blend.decide_rows(o["logp_wrong"], o["prior"])
                a_, b_, p_ = blend.decoy_wins(gold, pr, pw)
                decoy[s] = {"real_wins": a_, "wrong_wins": b_, "p": p_, "f1_wrong_images": blend.f1_of(gold, pw)}
            if "logp_ep" in o:
                per_epoch[s] = [blend.f1_of(gold, blend.decide_rows(lp, o["prior"])) for lp in o["logp_ep"]]
        for p in sorted(d.glob("*.json")):
            metas.append(json.loads(p.read_text()))
        e = {"complete_seeds": sorted(f1s), "failed_jobs": sorted(p.name for p in d.glob("*.failed"))}
        if decoy:
            e["decoy_gate_cv"] = decoy
        if f1s:
            e["f1_tau0.5"] = _summ([f1s[s] for s in sorted(f1s)])
            e["f1_by_epoch_pooled"] = per_epoch
        if metas:  # held-out loss per epoch (inner validation = selection; outer test = diagnostic), averaged over jobs
            ne = max(len(m["epochs"]) for m in metas)
            e["per_epoch_mean_over_jobs"] = [
                {k: float(np.mean([m["epochs"][i][k] for m in metas if len(m["epochs"]) > i]))
                 for k in ("train_loss", "val_loss", "test_loss_diagnostic", "test_f1_diagnostic")} | {"epoch": i + 1}
                for i in range(ne)]
            e["best_epoch_counts"] = {str(k): int(sum(m["best_epoch"] == k for m in metas)) for k in range(1, ne + 1)}
            e["secs_per_job_mean"] = float(np.mean([m["secs"] for m in metas]))
        # floor reproduced in-session (w=0 of the blend) is the reference when available, else the C0 constant
        bs = {s: blend_seed(out, name, fam, s, tr, d) for s in sorted(f1s)}
        bs = {s: b for s, b in bs.items() if b is not None}
        floor_ref = float(np.mean([b["f1_floor"] for b in bs.values()])) if bs else FLOORS[fam]
        e["floor_used"] = floor_ref
        e["floor_source"] = "in-session OOF (w=0)" if bs else "C0 constant"
        if len(f1s) >= 2:
            e["vs_floor"] = ft.verdict(e["f1_tau0.5"]["mean"], e["f1_tau0.5"]["sd"], floor_ref)
            arm_v[name] = e["vs_floor"]
        rep["arms"][name] = e
        if bs:
            nested = [bs[s]["nested_f1"] for s in sorted(bs)]
            be = {"seeds": sorted(bs), "nested_f1": _summ(nested), "floor_f1": _summ([bs[s]["f1_floor"] for s in sorted(bs)]),
                  "ft_f1_w1": _summ([bs[s]["f1_ft"] for s in sorted(bs)]),
                  "best_fixed_w_nonnested": {str(s): bs[s]["best_fixed_w"] for s in sorted(bs)},
                  "chosen_w_per_outer_fold": {str(s): bs[s]["chosen_w"] for s in sorted(bs)},
                  "curve_seed_mean": {str(w_): float(np.mean([bs[s]["curve"][w_] for s in bs])) for w_ in blend.GRID}}
            if "decoy" in bs[sorted(bs)[0]]:
                be["decoy_gate"] = {str(s): bs[s]["decoy"] for s in sorted(bs)}
            if len(bs) >= 2:
                be["vs_floor"] = ft.verdict(be["nested_f1"]["mean"], be["nested_f1"]["sd"], be["floor_f1"]["mean"])
                bl_v[name] = be["vs_floor"]
            rep["blend"][name] = be
    rep["verdict"] = overall_verdict(arm_v, bl_v)
    return rep


def cmd_report(a):
    from . import experiments as ex
    out = Path(a.out)
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    extra = [tuple(x.split(":", 2)) for x in (a.extra or [])]
    rep = build_report(out, tr, extra)
    try:
        rep["decisions"] = json.loads((out / "decisions.json").read_text())
    except Exception:
        rep["decisions"] = {}
    (out / "report_c2.json").write_text(json.dumps(rep, indent=2, default=float))
    (out / "KILL_VERDICT.txt").write_text(rep["verdict"]["text"] + "\n")
    _log(out, "report_c2.json written; verdict: " + rep["verdict"]["text"])


# ---------------------------------------------------------------- orchestration
def run_phase(out, arms, seeds, ng):
    jobs = pending_jobs(out, arms, seeds)
    if not jobs:
        return
    parts = balance(jobs, ng, cost=lambda j: COST[C2_ARMS[j[0]]["family"]])
    procs = []
    for g, part in enumerate(parts):
        if not part:
            continue
        jf = Path(out) / f"jobs_{int(time.time())}_{g}.json"
        jf.write_text(json.dumps(part))
        procs.append(subprocess.Popen([sys.executable, "-m", "artemotion.c2", "worker", "--out", str(out), "--jobs-file", str(jf)],
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))))
    for p in procs:
        if p.wait() != 0:
            _log(out, "WARN a GPU worker exited non-zero")


def _decisions(out):
    p = Path(out) / "decisions.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _save_decision(out, key, val):
    d = _decisions(out)
    d[key] = val
    (Path(out) / "decisions.json").write_text(json.dumps(d, indent=2, default=float))
    _log(out, f"decision {key}: {json.dumps(val, default=float)}")


def pilot(out, arm, tr, floor_ready):
    """In-session judgement of one arm from its seed-42 CV (recomputed from files, so resume-safe)."""
    fam = C2_ARMS[arm]["family"]
    f1, _ = arm_seed_f1(out, arm, 42, tr)
    gain = None
    if f1 is not None and floor_ready:
        b = blend_seed(out, arm, fam, 42, tr)
        if b is not None:
            gain = b["nested_f1"] - b["f1_floor"]
    return pilot_decision(f1, FLOORS[fam], gain, floor_ready=floor_ready) | {"f1_seed42": f1}


def cmd_night(a):
    from . import experiments as ex
    out = Path(a.out)
    ng = max(1, min(2, int(os.environ.get("NUM_GPUS", "2"))))
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    left = lambda: ft._budget_h() * 3600 - (time.time() - ft._t0())
    _log(out, f"night start; budget {ft._budget_h()} h, {ng} GPUs")
    # phase A: seed-42 pilot of both primary arms
    run_phase(out, PRIMARY, (42,), ng)
    cleared = retry_failed(out, PRIMARY, (42,))   # a failed fold would stop its arm in the pilot: try each once more
    if cleared:
        _log(out, f"retrying {cleared} failed seed-42 fold(s) once")
        run_phase(out, PRIMARY, (42,), ng)
    floor_ready = wait_floor(out, (42,), ("text", "mm"), 45 * 60)
    dec = {arm: pilot(out, arm, tr, floor_ready) for arm in PRIMARY}
    for arm, d in dec.items():
        _save_decision(out, f"pilot_{arm}", d)
    # phase B: remaining seeds for the arms that survived
    alive = [arm for arm in PRIMARY if dec[arm]["continue"]]
    if alive:
        run_phase(out, alive, data.SEEDS[1:], ng)
    else:
        _save_decision(out, "phase_B", "skipped: both primary arms ruled out at the seed-42 pilot")
    # phase C (exploratory): lr 2e-5 multimodal, seed 42 first; more seeds / text only if it beats lr 1e-5 at seed 42
    if left() > 1.8 * 3600 and dec["mm_lr1e-5"]["continue"]:
        run_phase(out, ("mm_lr2e-5",), (42,), ng)
        f2, _ = arm_seed_f1(out, "mm_lr2e-5", 42, tr)
        f1_ = dec["mm_lr1e-5"]["f1_seed42"]
        better = f2 is not None and f1_ is not None and f2 > f1_
        _save_decision(out, "lr2e-5_mm_seed42", {"f1": f2, "f1_lr1e-5_seed42": f1_, "continue": bool(better)})
        if better:
            run_phase(out, ("mm_lr2e-5",), data.SEEDS[1:], ng)
            if left() > 1.5 * 3600:
                run_phase(out, ("text_lr2e-5",), (42,), ng)
    else:
        _save_decision(out, "phase_C", f"skipped: {left() / 3600:.2f} h left or mm_lr1e-5 ruled out")
    cmd_report(argparse.Namespace(out=str(out), extra=None))


# ---------------------------------------------------------------- smoke
def cmd_smoke(a):
    """Fail fast (minutes): the C1 smoke gate (imports, data, CLIP table, tokenizer, 2 real steps, zip) plus the C2 loop
    (per-epoch eval, inner split, npz round trip) and one real floor fit on one language."""
    from . import experiments as ex
    out = Path(a.out)
    ft.cmd_smoke(argparse.Namespace(out=str(out)))
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    sample = tr.groupby("language", group_keys=False).head(2).head(48).reset_index(drop=True)
    for arm in ("text_lr1e-5", "mm_lr1e-5"):
        run = ft.Runner(arm, w)
        run.cfg = dict(run.cfg, bs=8)
        small, val = sample.head(24), sample.iloc[24:36]
        # the wrong-image decoy needs at least two different paintings in the test slice (c2-night-001 died here: the slice held one painting)
        tp = tr["painting"].unique()
        test = pd.concat([tr[tr["painting"] == p].head(6) for p in tp[:2]]).reset_index(drop=True)
        wrong = ex.wrong_images(test, w.image, 42) if run.cfg["mm"] else None
        hist, net, _ = train_eval(run, small, {"val": val, "test": test}, 42, out, wrong)
        assert len(hist) == 2 and all(np.isfinite(h["logp"]["test"]).all() and h["logp"]["test"].shape == (12, 8) for h in hist)
        assert (hist[0]["logp_wrong"] is not None) == run.cfg["mm"]
        ft.free(net)
        _log(out, f"smoke c2 {arm} ok")
    fit_p, val_p = inner_split(tr["painting"].unique(), 42, 0)
    assert fit_p and val_p and not fit_p & val_p
    big = tr[tr["language"] == tr["language"].value_counts().index[0]].head(900)
    m = st1.fit_language(big, 3.0)
    assert m(big.head(10)).shape == (10, 8), "floor fit failed"
    _log(out, "SMOKE C2 OK")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for name, fn in (("smoke", cmd_smoke), ("floor", cmd_floor), ("night", cmd_night), ("worker", cmd_worker),
                     ("report", cmd_report)):
        c = sp.add_parser(name)
        c.add_argument("--out", required=True)
        c.add_argument("--jobs", type=int, default=2)
        c.add_argument("--jobs-file", dest="jobs_file")
        c.add_argument("--extra", action="append", help="name:family:dir of an older OOF dir (family text|mm)")
        c.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
