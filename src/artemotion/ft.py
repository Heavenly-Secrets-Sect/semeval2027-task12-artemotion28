"""C1: fine-tuned XLM-R for ST1 (text-only, and text + frozen CLIP image with language-conditioned fusion).

    python -m artemotion.ft smoke   --out DIR
    python -m artemotion.ft cv      --arm text_base|mm_base|text_large --out DIR [--worker i --workers n]
    python -m artemotion.ft final   --arm ... --out DIR [--worker i --workers n]
    python -m artemotion.ft report  --out DIR            (aggregate CV jobs, kill-criterion verdict)
    python -m artemotion.ft zip     --out DIR --phase dev  (candidate ST1 zip + dev second check)

Design: one multilingual model for all 28 languages. A learned language embedding conditions the head
(text-only) and the FiLM gate on the image branch (multimodal). Decisions use per-language logit adjustment
with the training prior of the fit set (same grid and frozen tau 0.5 as the C0 floor). The CV protocol is
the frozen one: 5-fold grouped by painting on the train split, seeds 42/123/2024, same folds as C0.
Everything is resume-safe: one .npz per (seed, fold) job, written atomically, skipped when present.
Torch / transformers are imported lazily so the pure logic is unit-testable without them.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import cv, data, metrics, submission

TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)
TAU_FROZEN = 0.5  # chosen on grouped CV at C0; not re-tuned on dev
FLOOR = {"text": 0.5514, "mm": 0.5532, "sd": 0.0003}  # C0 grouped-CV floors (PROTOCOL.md / STATUS.md)
ENCODERS = {"xlm-roberta-base": ["xlm-roberta-base", "FacebookAI/xlm-roberta-base"],
            "xlm-roberta-large": ["xlm-roberta-large", "FacebookAI/xlm-roberta-large"]}
ARMS = {
    "text_base": dict(enc="xlm-roberta-base", mm=False, seeds=data.SEEDS, epochs=3, bs=64, accum=1, lr=3e-5,
                      lr_head=5e-4, ckpt=False),
    "mm_base": dict(enc="xlm-roberta-base", mm=True, seeds=data.SEEDS, epochs=3, bs=64, accum=1, lr=3e-5,
                    lr_head=5e-4, ckpt=False),
    # large: one seed (42) only, fp16 + gradient checkpointing, budget-gated; failures are logged, not fatal
    "text_large": dict(enc="xlm-roberta-large", mm=False, seeds=(42,), epochs=3, bs=32, accum=2, lr=1.2e-5,
                       lr_head=3e-4, ckpt=True),
}
MAX_LEN = 64
K_FOLDS = 5


# ---------------------------------------------------------------- pure logic (unit-tested)
def cv_jobs(seeds, k=K_FOLDS):
    return [(s, f) for s in seeds for f in range(k)]


def shard(jobs, worker, workers):
    """Round-robin shard so the two GPU workers get a balanced mix."""
    return [j for i, j in enumerate(jobs) if i % workers == worker]


def can_start(elapsed_s, budget_h, longest_job_s, margin_h=0.6):
    """Start a new job only if it should finish (1.2x the longest job seen so far) before budget - margin."""
    limit = budget_h * 3600 - margin_h * 3600
    return elapsed_s + 1.2 * longest_job_s <= limit


def decide(logp, lang_idx, log_prior, tau):
    """Per-language logit adjustment: argmax(log p - tau * log prior_language). log_prior is (L, 8)."""
    return (np.asarray(logp) - tau * np.asarray(log_prior)[np.asarray(lang_idx)]).argmax(1)


def unique_keys(frame, cols):
    """(index of the first row of every distinct key, inverse mapping back to all rows)."""
    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(frame[list(cols)]))
    first = np.full(len(uniques), -1)
    for i in range(len(codes) - 1, -1, -1):
        first[codes[i]] = i
    return first, codes


MIN_EFFECT = 0.005  # minimum effect size in ST1 F1 (PROTOCOL change log 2026-12-03, set before any c2-r3/c3-r1 result)


def verdict(mean, sd, floor, floor_sd=FLOOR["sd"], min_effect=MIN_EFFECT):
    """Decision rule: the gain must exceed 1 seed SD (of the compared runs; never below the floor's SD) AND be at
    least MIN_EFFECT (0.005 F1). C1 was judged before MIN_EFFECT existed (its gains were negative either way)."""
    gain = mean - floor
    thr = max(sd, floor_sd)
    return {"gain": gain, "threshold_1sd": thr, "min_effect": min_effect, "exceeds_1sd": bool(gain > thr),
            "meets_min_effect": bool(gain >= min_effect), "beats_floor": bool(gain > thr and gain >= min_effect)}


def log_prior_matrix(frame, langs):
    """(L, 8) log prior of the 8 emotions per language in `frame` (rows with language, emotion)."""
    out = np.zeros((len(langs), len(data.EMOTIONS)))
    ei = {e: i for i, e in enumerate(data.EMOTIONS)}
    for li, lg in enumerate(langs):
        c = np.bincount(frame.loc[frame["language"] == lg, "emotion"].map(ei).to_numpy(), minlength=len(data.EMOTIONS))
        out[li] = np.log(np.maximum(c / max(c.sum(), 1), 1e-6))
    return out


def aggregate_seed(gold, logp, lang_idx, log_prior_rows, logp_wrong=None, taus=TAUS):
    """One seed's pooled OOF scores. gold: frame with language/emotion. log_prior_rows: (N, 8) per-row prior
    (each row carries the prior of the fold that predicted it)."""
    y = gold["emotion"].map(data.EMOTIONS.index).to_numpy()
    res = {}
    for tau in taus:
        pred = (logp - tau * log_prior_rows).argmax(1)
        res[f"f1_tau{tau}"] = metrics.st1_score(gold, [data.EMOTIONS[i] for i in pred])
        if logp_wrong is not None:
            pw = (logp_wrong - tau * log_prior_rows).argmax(1)
            a, b, p = metrics.mcnemar_one_sided(pred == y, pw == y)
            res[f"decoy_real_wins_tau{tau}"], res[f"decoy_wrong_wins_tau{tau}"], res[f"decoy_p_tau{tau}"] = a, b, p
            res[f"f1_wrong_tau{tau}"] = metrics.st1_score(gold, [data.EMOTIONS[i] for i in pw])
    return res


def summarize_seeds(per_seed, taus=TAUS):
    out = {}
    for tau in taus:
        m, s = cv.mean_sd([r[f"f1_tau{tau}"] for r in per_seed])
        out[f"f1_tau{tau}"] = {"mean": m, "sd": s}
    return out


# ---------------------------------------------------------------- files
def _atomic_npz(path, **arrs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def _log(out, msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "ft_progress.log", "a") as h:
        h.write(line + "\n")


def _t0():
    return float(os.environ.get("SESSION_T0", time.time()))


def _budget_h():
    return float(os.environ.get("BUDGET_HOURS", "8"))


# ---------------------------------------------------------------- torch part
def _torch():
    import torch
    return torch


def load_encoder(name, ckpt):
    from transformers import AutoModel, AutoTokenizer
    last = None
    for ident in ENCODERS.get(name, [name]):
        try:
            tok = AutoTokenizer.from_pretrained(ident)
            enc = AutoModel.from_pretrained(ident)
            if ckpt:  # non-reentrant: reentrant checkpointing gives no encoder grads when inputs need no grad (Task 10)
                try:
                    enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    enc.gradient_checkpointing_enable()
            return tok, enc
        except Exception as e:  # model id / network fallback
            last = e
    raise RuntimeError(f"cannot load encoder {name}: {last}")


def make_net(enc, n_lang, img_dim, d_lang=64):
    torch = _torch()
    nn = torch.nn
    h = enc.config.hidden_size

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = enc
            self.lang = nn.Embedding(n_lang, d_lang)
            self.use_img = img_dim > 0
            width = h + d_lang
            if self.use_img:
                self.img = nn.Sequential(nn.Linear(img_dim, h), nn.LayerNorm(h), nn.Dropout(0.1))
                self.film = nn.Linear(d_lang, 2 * h)  # language-conditioned scale and shift of the image vector
                nn.init.zeros_(self.film.weight)
                nn.init.zeros_(self.film.bias)
                width += h
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(width, h), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(h, len(data.EMOTIONS)))

        def forward(self, ids, mask, lang, img=None):
            hs = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            m = mask.unsqueeze(-1).float()
            pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1)
            le = self.lang(lang)
            z = [pooled, le]
            if self.use_img:
                g, b = self.film(le).chunk(2, dim=-1)
                z.append(self.img(img) * (1 + g) + b)
            return self.head(torch.cat(z, -1))

    return Net()


def _collate(torch, token_ids, idx, pad_id, dev):
    seqs = [token_ids[i] for i in idx]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        mask[r, :len(s)] = 1
    return ids.to(dev), mask.to(dev)


class Runner:
    """Holds the tokenizer, frozen image table and language index for one process."""

    def __init__(self, arm, w):
        self.arm, self.cfg, self.w = arm, ARMS[arm], w
        self.langs = sorted(w.rows1["language"].unique())
        self.lang_of = {lg: i for i, lg in enumerate(self.langs)}
        self.emb = w.emb("b32") if self.cfg["mm"] else None
        self.tok = None

    def tokenize(self, captions):
        if self.tok is None:
            self.tok, _ = load_encoder(self.cfg["enc"], False)
        enc = self.tok(list(map(str, captions)), truncation=True, max_length=MAX_LEN, add_special_tokens=True)
        return enc["input_ids"]

    def img_matrix(self, names):
        return np.stack([self.emb[n] for n in names]).astype("float32")

    def fit(self, fit_df, seed, out, max_steps=None, stats=None, deadline=False):
        """Train one model on fit_df; returns (net, device). Raises on non-finite divergence.
        c4 additions (defaults keep the C1 behaviour): max_steps caps the optimiser steps (self-smoke), `stats` (dict)
        receives the mean training loss per epoch, the first-50-batch loss and the step count; deadline=True checks
        HARD_STOP every 100 batches (raises harness.Deadline 5 min before it)."""
        torch = _torch()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = self.cfg
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        tok, enc = load_encoder(cfg["enc"], cfg["ckpt"])
        self.tok = tok
        net = make_net(enc, len(self.langs), 512 if cfg["mm"] else 0).to(dev)
        ids = self.tokenize(fit_df["caption"])
        lang = torch.tensor(fit_df["language"].map(self.lang_of).to_numpy())
        y = torch.tensor(fit_df["emotion"].map(data.EMOTIONS.index).to_numpy())
        img = torch.tensor(self.img_matrix(fit_df["image_name"])) if cfg["mm"] else None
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
        pad = self.tok.pad_token_id
        net.train()
        bad, step, t0 = 0, 0, time.time()
        ep_losses, first = [], []
        for ep in range(cfg["epochs"]):
            perm = rng.permutation(n)
            tl, tn = 0.0, 0
            for bi, s in enumerate(range(0, n, bs)):
                if max_steps is not None and step >= max_steps:
                    break
                if deadline and bi % 100 == 0:
                    from . import harness
                    harness.check_deadline(300)
                b = perm[s:s + bs]
                x, m = _collate(torch, ids, b, pad, dev)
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
                if len(first) < 50:
                    first.append(float(loss.item()))
                scaler.scale(loss / cfg["accum"]).backward()
                if (bi + 1) % cfg["accum"] == 0:
                    if stats is not None and "enc_grad_ok" not in stats:  # checkpointing must still give encoder grads
                        stats["enc_grad_ok"] = any(p.grad is not None and float(p.grad.abs().sum()) > 0
                                                   for p in net.enc.parameters())
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
                if bi % 400 == 0:
                    _log(out, f"  ep{ep} batch {bi}/{steps_epoch} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
            ep_losses.append(tl / max(tn, 1))
            if max_steps is not None and step >= max_steps:
                break
        if stats is not None:
            stats.update(epoch_loss=ep_losses, first_loss=float(np.mean(first)) if first else float("nan"),
                         steps=step, nonfinite_batches=bad, secs=time.time() - t0)
        return net, dev

    def predict(self, net, dev, frame, image_names=None, batch=256):
        """(len(frame), 8) log-probs. Identical (language, caption[, image]) rows are scored once, so a real row
        and its decoy get exactly the same text-only prediction regardless of batching or padding."""
        torch = _torch()
        names = frame["image_name"].to_numpy() if image_names is None else np.asarray(image_names)
        key = frame[["language", "caption"]].assign(img=names if self.cfg["mm"] else "")
        first, inv = unique_keys(key, ["language", "caption", "img"])
        sub = frame.iloc[first]
        ids = self.tokenize(sub["caption"])
        lang = torch.tensor(sub["language"].map(self.lang_of).to_numpy())
        img = torch.tensor(self.img_matrix(names[first])) if self.cfg["mm"] else None
        order = np.argsort([len(s) for s in ids])
        out = np.zeros((len(sub), len(data.EMOTIONS)), dtype="float32")
        net.eval()
        pad = self.tok.pad_token_id
        with torch.no_grad():
            for s in range(0, len(order), batch):
                b = order[s:s + batch]
                x, m = _collate(torch, ids, b, pad, dev)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    lg = net(x, m, lang[b].to(dev), img[b].to(dev) if img is not None else None)
                out[b] = torch.log_softmax(lg.float(), -1).cpu().numpy()
        net.train()
        return out[inv]


def free(net):
    torch = _torch()
    del net
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- stages
def cmd_cv(a):
    from . import experiments as ex
    out = Path(a.out)
    w = ex.World()
    run = Runner(a.arm, w)
    tr, _ = w.train_val(w.rows1)
    jobs = shard(cv_jobs(run.cfg["seeds"]), a.worker, a.workers)
    folds = {s: list(cv.painting_folds(tr["painting"], s)) for s in run.cfg["seeds"]}
    longest = 0.0
    for seed, f in jobs:
        path = out / "cv" / a.arm / f"s{seed}_f{f}.npz"
        if path.exists():
            continue
        if not can_start(time.time() - _t0(), _budget_h(), longest):
            _log(out, f"[{a.arm}] budget reached; stop before s{seed} f{f}")
            break
        t = time.time()
        trp, tep = folds[seed][f]
        fit_df, te = tr[tr["painting"].isin(trp)].reset_index(drop=True), tr[tr["painting"].isin(tep)]
        _log(out, f"[{a.arm}] job s{seed} f{f}: fit {len(fit_df)} test {len(te)}")
        try:
            net, dev = run.fit(fit_df, seed, out)
            lp = run.predict(net, dev, te)
            arrs = dict(idx=te.index.to_numpy(), logp=lp, lang_idx=te["language"].map(run.lang_of).to_numpy(),
                        log_prior=log_prior_matrix(fit_df, run.langs))
            if run.cfg["mm"]:
                arrs["logp_wrong"] = run.predict(net, dev, te, ex.wrong_images(te, w.image, seed))
            free(net)
        except Exception as e:  # keep the session alive; the failure is recorded for the report
            _log(out, f"[{a.arm}] job s{seed} f{f} FAILED: {type(e).__name__}: {e}")
            (out / "cv" / a.arm).mkdir(parents=True, exist_ok=True)
            (out / "cv" / a.arm / f"s{seed}_f{f}.failed").write_text(f"{type(e).__name__}: {e}\n")
            try:
                free(net)
            except Exception:
                pass
            continue
        _atomic_npz(path, **arrs)
        longest = max(longest, time.time() - t)
        _log(out, f"[{a.arm}] job s{seed} f{f} done in {time.time() - t:.0f}s")


def collect_cv(out, arm, rows_tr, langs, seeds):
    """Per-seed pooled OOF scores for the seeds with all five folds present."""
    per_seed, missing = [], []
    for seed in seeds:
        files = [Path(out) / "cv" / arm / f"s{seed}_f{f}.npz" for f in range(K_FOLDS)]
        if not all(p.exists() for p in files):
            missing.append(seed)
            continue
        z = [np.load(p) for p in files]
        idx = np.concatenate([x["idx"] for x in z])
        logp = np.concatenate([x["logp"] for x in z])
        li = np.concatenate([x["lang_idx"] for x in z])
        pri = np.concatenate([x["log_prior"][x["lang_idx"]] for x in z])
        wrong = np.concatenate([x["logp_wrong"] for x in z]) if "logp_wrong" in z[0].files else None
        gold = rows_tr.loc[idx]
        r = aggregate_seed(gold, logp, li, pri, wrong)
        r["seed"] = seed
        per_seed.append((r, gold, logp, pri))
    return per_seed, missing


def cmd_report(a):
    from . import experiments as ex
    out = Path(a.out)
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    langs = sorted(w.rows1["language"].unique())
    report = {"floor": FLOOR, "frozen_tau": TAU_FROZEN, "arms": {}}
    for arm, cfg in ARMS.items():
        if not (out / "cv" / arm).exists():
            continue
        got, missing = collect_cv(out, arm, tr, langs, cfg["seeds"])
        if not got:
            report["arms"][arm] = {"complete_seeds": [], "missing_seeds": missing}
            continue
        per_seed = [g[0] for g in got]
        summ = summarize_seeds(per_seed)
        key = f"f1_tau{TAU_FROZEN}"
        floor = FLOOR["mm" if cfg["mm"] else "text"]
        entry = {"complete_seeds": [r["seed"] for r in per_seed], "missing_seeds": missing,
                 "failed_jobs": sorted(p.name for p in (out / "cv" / arm).glob("*.failed")),
                 "per_seed": per_seed, "summary": summ,
                 "vs_floor_at_frozen_tau": verdict(summ[key]["mean"], summ[key]["sd"], floor)
                 if len(per_seed) > 1 else {"note": "need >= 2 seeds for an SD"}}
        if cfg["mm"]:
            entry["decoy_gate_cv"] = {f"seed{r['seed']}": {"real_wins": r[f"decoy_real_wins_tau{TAU_FROZEN}"],
                                                            "wrong_wins": r[f"decoy_wrong_wins_tau{TAU_FROZEN}"],
                                                            "p": r[f"decoy_p_tau{TAU_FROZEN}"]} for r in per_seed}
        report["arms"][arm] = entry
        for r, gold, logp, pri in got:  # OOF labels for the later painting-level paired bootstrap
            lab = (logp - TAU_FROZEN * pri).argmax(1)
            pd.DataFrame({"painting": gold["painting"].to_numpy(), "language": gold["language"].to_numpy(),
                          "gold": gold["emotion"].to_numpy(), "pred": [data.EMOTIONS[i] for i in lab]}
                         ).to_csv(out / f"oof_{arm}_s{r['seed']}.csv", index=False)
    tb = report["arms"].get("text_base", {}).get("vs_floor_at_frozen_tau")
    report["kill_criterion"] = ("text_base missing" if not tb else
                                ("pass: continue fine-tuning" if tb.get("beats_floor") else
                                 "KILL: fine-tuned text-only does not beat the TF-IDF floor by > 1 seed SD; park fine-tuning"))
    (out / "report_cv.json").write_text(json.dumps(report, indent=2, default=float))
    _log(out, "report_cv.json written; kill_criterion: " + report["kill_criterion"])


def phase_frames(w, phase):
    """(fit rows, scoring frame) for a phase; None when the phase input does not exist yet."""
    from . import experiments as ex
    if phase != "dev" and not (data.root() / "phase_inputs" / phase / "st1_test.csv").exists():
        return None
    inp = ex.dev_st1_inputs(w, phase)
    fit = w.rows1[w.rows1["split"] == "train"] if phase == "dev" else w.rows1
    return fit.reset_index(drop=True), inp


def cmd_final(a):
    """Fit on train (dev) or train+val (test), predict the phase input for every seed. One file per (phase, seed)."""
    from . import experiments as ex
    out = Path(a.out)
    w = ex.World()
    run = Runner(a.arm, w)
    jobs = [(p, s) for p in ("dev", "test") for s in run.cfg["seeds"]]
    longest = 0.0
    for p, s in shard(jobs, a.worker, a.workers):
        path = out / "final" / a.arm / f"{p}_s{s}.npz"
        if path.exists():
            continue
        pf = phase_frames(w, p)
        if pf is None:
            continue
        fit_df, inp = pf
        if run.cfg["mm"]:
            run.emb = w.emb("b32", inp["image_name"])
        if not can_start(time.time() - _t0(), _budget_h(), longest):
            _log(out, f"[final {a.arm}] budget reached; stop before {p} s{s}")
            break
        t = time.time()
        try:
            net, dev = run.fit(fit_df, s, out)
            lp = run.predict(net, dev, inp)
            free(net)
        except Exception as e:
            _log(out, f"[final {a.arm}] {p} s{s} FAILED: {type(e).__name__}: {e}")
            continue
        _atomic_npz(path, logp=lp, ids=inp["id"].to_numpy().astype(str),
                    log_prior=log_prior_matrix(fit_df, run.langs))
        longest = max(longest, time.time() - t)
        _log(out, f"[final {a.arm}] {p} s{s} done in {time.time() - t:.0f}s")


def load_final(out, arm, phase, seeds):
    zs = [np.load(Path(out) / "final" / arm / f"{phase}_s{s}.npz") for s in seeds
          if (Path(out) / "final" / arm / f"{phase}_s{s}.npz").exists()]
    if not zs:
        return None
    return np.mean([z["logp"] for z in zs], 0), zs[0]["log_prior"], zs[0]["ids"], len(zs)


def labels_from(logp, inp, langs, log_prior, tau):
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    return [data.EMOTIONS[i] for i in decide(logp, li, log_prior, tau)]


def build_candidate(text, mm, inp, langs, tau):
    """Frames for the official ST1 zip. text / mm are (mean_logp, log_prior) tuples (mm may be None)."""
    ft = pd.DataFrame({"id": inp["id"], "label": labels_from(text[0], inp, langs, text[1], tau)})
    fm = pd.DataFrame({"id": inp["id"], "label": labels_from(mm[0], inp, langs, mm[1], tau)})
    return {"predictions_text.csv": ft, "predictions_multimodal.csv": fm}


def cmd_zip(a):
    from . import experiments as ex
    out = Path(a.out)
    w = ex.World()
    langs = sorted(w.rows1["language"].unique())
    pf = phase_frames(w, a.phase)
    if pf is None:
        raise SystemExit(f"no phase input for {a.phase}")
    _, inp = pf
    rep = {"phase": a.phase, "tau": a.tau}
    fin = {arm: load_final(out, arm, a.phase, ARMS[arm]["seeds"]) for arm in a.arms.split(",")}
    t, m = fin.get("text_base"), fin.get("mm_base")
    for arm, f in fin.items():
        if f:
            assert (f[2] == inp["id"].to_numpy().astype(str)).all(), "id order mismatch"
            rep[f"{arm}_seeds"] = f[3]
    if a.phase == "dev":
        for arm, f in fin.items():
            if f:
                lab = labels_from(f[0], inp, langs, f[1], a.tau)
                real = inp[inp["real"]]
                rep[f"{arm}_f1_dev_real_rows"] = metrics.st1_score(real, np.asarray(lab)[inp["real"].to_numpy()])
    if t and m:
        frames = build_candidate((t[0], t[1]), (m[0], m[1]), inp, langs, a.tau)
        z = out / f"st1_{a.phase}_c1_candidate.zip"
        submission.write_zip(z, frames)
        rep["zip_problems"] = submission.validate_zip(z, "st1", a.phase)
        if a.phase == "dev":
            rep["official_style_dev_scores"] = ex.score_st1_dev(inp, list(frames["predictions_text.csv"]["label"]),
                                                                list(frames["predictions_multimodal.csv"]["label"]))
            s = rep["official_style_dev_scores"]
            rep["gate"] = {"text_agreement_ge_99": bool(s["text_agreement"] >= 0.99),
                           "decoy_p_lt_05": bool(s["decoy_p"] < 0.05)}
    else:
        rep["note"] = "both text_base and mm_base final fits are needed for the candidate zip"
    (out / f"zip_report_{a.phase}.json").write_text(json.dumps(rep, indent=2, default=float))
    _log(out, f"zip report {a.phase}: " + json.dumps(rep, default=float)[:600])


def cmd_smoke(a):
    """Fail fast (minutes): imports, data, tokenizer, 2 real training steps, prediction, CLIP table, zip format."""
    from . import experiments as ex
    out = Path(a.out)
    torch = _torch()
    assert torch.cuda.is_available(), "no CUDA device"
    w = ex.World()
    assert len(w.rows1) > 100_000 and w.rows1["language"].nunique() >= 20, "annotations look wrong"
    tr, _ = w.train_val(w.rows1)
    sample = tr.groupby("language", group_keys=False).head(2).head(48).reset_index(drop=True)
    for arm in ("text_base", "mm_base"):
        run = Runner(arm, w)
        if run.cfg["mm"]:
            imgs = sample["image_name"].unique()[:8]
            assert all((data.root() / "images" / n).exists() for n in imgs), "image files missing"
            assert len(run.emb) >= 1000, "CLIP table too small"
        cfg = dict(run.cfg, epochs=1, bs=8)
        run.cfg = cfg
        small = sample.head(16)
        net, dev = run.fit(small, 42, out)
        lp = run.predict(net, dev, small.head(8))
        assert lp.shape == (8, 8) and np.isfinite(lp).all(), "bad predictions"
        # dedupe check: duplicating a row must give a bit-identical prediction
        dup = pd.concat([small.head(2), small.head(2)]).reset_index(drop=True)
        d = run.predict(net, dev, dup)
        assert (d[:2] == d[2:]).all(), "duplicate rows differ"
        free(net)
        _log(out, f"smoke {arm} ok")
    # zip format on the dev input ids with constant labels
    inp = ex.dev_st1_inputs(w, "dev")
    fr = pd.DataFrame({"id": inp["id"], "label": "awe"})
    z = out / "smoke_st1.zip"
    submission.write_zip(z, {"predictions_text.csv": fr, "predictions_multimodal.csv": fr})
    pr = submission.validate_zip(z, "st1", "dev")
    assert not pr, pr
    z.unlink()
    _log(out, "SMOKE OK")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for name, fn in (("smoke", cmd_smoke), ("cv", cmd_cv), ("final", cmd_final), ("report", cmd_report),
                     ("zip", cmd_zip)):
        c = sp.add_parser(name)
        c.add_argument("--out", required=True)
        c.add_argument("--arm", default="text_base", choices=list(ARMS))
        c.add_argument("--worker", type=int, default=0)
        c.add_argument("--workers", type=int, default=1)
        c.add_argument("--phase", default="dev", choices=["dev", "test"])
        c.add_argument("--tau", type=float, default=TAU_FROZEN)
        c.add_argument("--arms", default="text_base,mm_base")
        c.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
