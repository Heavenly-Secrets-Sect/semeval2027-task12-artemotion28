"""C2 zero-GPU analysis: blend of out-of-fold log-probs (fine-tuned model + TF-IDF/CLIP floor) and the
painting-level paired bootstrap. Pure numpy/pandas; no model, no download.

OOF file layout (written by ft.py for C1, by c2.py for C2 and for the floor): one `s{seed}_f{fold}.npz` per job with
idx (row index into the train rows), logp (n, 8), lang_idx, log_prior (L, 8) and, for image models, logp_wrong.
Blend = log-linear mixture z = w*lp_ft + (1-w)*lp_floor followed by the frozen logit adjustment (tau 0.5,
per-language prior of the fit set), exactly the decision rule of the floors.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import data, metrics

K_FOLDS = 5
TAU = 0.5
GRID = tuple(round(0.1 * i, 1) for i in range(11))  # weight on the fine-tuned model; 0 = floor, 1 = fine-tuned


def blend_logp(lp_ft, lp_floor, w):
    z = w * np.asarray(lp_ft) + (1.0 - w) * np.asarray(lp_floor)
    return z - logsumexp(z, axis=1, keepdims=True)


_CACHE = {}


def load_seed(dirpath, seed, k=K_FOLDS):
    """Pooled OOF of one seed from per-fold files, rows sorted by idx. None if a fold file is missing.
    Cached per (files, mtimes) in this process: c3-r1 s4's report reloaded the same npz files for 89 min."""
    files = [Path(dirpath) / f"s{seed}_f{f}.npz" for f in range(k)]
    if not all(p.exists() for p in files):
        return None
    key = tuple((str(p), p.stat().st_mtime_ns) for p in files)
    if key not in _CACHE:
        _CACHE[key] = _load_seed(files)
    return _CACHE[key]


def _load_seed(files):
    z = [np.load(p, allow_pickle=False) for p in files]
    idx = np.concatenate([x["idx"] for x in z])
    out = {"idx": idx,
           "fold": np.concatenate([np.full(len(x["idx"]), f) for f, x in enumerate(z)]),
           "logp": np.concatenate([x["logp"] for x in z]),
           "prior": np.concatenate([x["log_prior"][x["lang_idx"]] for x in z])}
    if "logp_wrong" in z[0].files:
        out["logp_wrong"] = np.concatenate([x["logp_wrong"] for x in z])
    order = np.argsort(idx, kind="stable")
    res = {key: v[order] for key, v in out.items()}
    try:  # per-epoch log-probs (E, N, 8) of the C2 fine-tunes; dropped if folds ran a different number of epochs
        res["logp_ep"] = np.concatenate([x["logp_ep"] for x in z], axis=1)[:, order]
    except (KeyError, ValueError):
        pass
    return res


def decide_rows(logp, prior_rows, tau=TAU):
    return (np.asarray(logp) - tau * np.asarray(prior_rows)).argmax(1)


def f1_of(gold, pred_idx):
    return metrics.st1_score(gold, [data.EMOTIONS[i] for i in pred_idx])


class FastF1:
    """ST1 score (per-language macro-F1 over the classes present in gold, mean over languages) for many prediction
    vectors on the same gold rows, via weighted confusion counts. Equal to metrics.st1_score (unit-tested);
    optional row weights (painting bootstrap = multiplicity of each row's painting)."""

    def __init__(self, gold):
        self.lang = pd.factorize(gold["language"].to_numpy())[0]
        self.y = gold["emotion"].map(data.EMOTIONS.index).to_numpy()
        self.L, self.K = int(self.lang.max()) + 1, len(data.EMOTIONS)

    def __call__(self, pred, weights=None, mask=None):
        lang, y, p = self.lang, self.y, np.asarray(pred)
        w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
        if mask is not None:
            lang, y, p, w = lang[mask], y[mask], p[mask], w[mask]
        K, L = self.K, self.L
        gold_c = np.bincount(lang * K + y, w, L * K).reshape(L, K)
        pred_c = np.bincount(lang * K + p, w, L * K).reshape(L, K)
        tp = np.bincount(lang * K + y, w * (p == y), L * K).reshape(L, K)
        present = gold_c > 0
        f1 = np.where(tp > 0, 2 * tp / np.maximum(gold_c + pred_c, 1e-12), 0.0)
        langs = present.any(1)
        per_lang = (f1 * present).sum(1)[langs] / present.sum(1)[langs]
        return float(per_lang.mean())


def nested_blend(gold, lp_ft, lp_floor, prior_rows, fold, tau=TAU, grid=GRID, lp_ft_wrong=None, lp_floor_wrong=None):
    """gold: frame with language, emotion (row-aligned with the arrays). For every outer fold g the weight is
    chosen on the other folds' rows only (max F1-macro), then applied to fold g. Returns the pooled F1 of the
    nested choice, the chosen weights, the non-nested curve over the grid and the pooled F1 at w=0 and w=1."""
    fold = np.asarray(fold)
    preds = {w: decide_rows(blend_logp(lp_ft, lp_floor, w), prior_rows, tau) for w in grid}
    f1 = FastF1(gold)   # same numbers as f1_of, much faster (c3-r1 s4 report: 89 min)
    curve = {w: f1(preds[w]) for w in grid}
    nested = np.zeros(len(gold), int)
    nested_wrong = np.zeros(len(gold), int) if lp_ft_wrong is not None else None
    chosen = {}
    for g in np.unique(fold):
        tr_m, te_m = fold != g, fold == g
        scores = {w: f1(preds[w], mask=tr_m) for w in grid}
        best = max(grid, key=lambda w: (scores[w], -abs(w - 0.5)))  # ties: closer to 0.5
        chosen[int(g)] = best
        nested[te_m] = preds[best][te_m]
        if nested_wrong is not None:  # same weight, wrong-image scores: decoy gate of the blended system
            zw = blend_logp(np.asarray(lp_ft_wrong)[te_m], np.asarray(lp_floor_wrong)[te_m], best)
            nested_wrong[te_m] = decide_rows(zw, np.asarray(prior_rows)[te_m], tau)
    return {"nested_pred_wrong": nested_wrong, "nested_f1": f1(nested), "chosen_w": chosen, "curve": curve,
            "f1_floor": curve[0.0], "f1_ft": curve[1.0], "best_fixed_w": max(grid, key=lambda w: curve[w]),
            "nested_pred": nested}


def decoy_wins(gold, pred_real, pred_wrong):
    y = gold["emotion"].map(data.EMOTIONS.index).to_numpy()
    return metrics.mcnemar_one_sided(np.asarray(pred_real) == y, np.asarray(pred_wrong) == y)


def per_painting_contrast(frame, q):
    """ST3 contrast per painting (same eligibility rules as metrics.st3_contrast). Returns {painting: r}."""
    f = frame.assign(q=np.asarray(q, float))
    out = {}
    for p, g in f.groupby("painting"):
        if len(g) < 3 or g["p"].nunique() == 1:
            continue
        out[p] = 0.0 if g["q"].nunique() == 1 else float(np.corrcoef(g["q"], g["p"])[0, 1])
    return out


def paired_bootstrap(diff, n_boot=10000, seed=0, alpha=0.05):
    """Resample paintings with replacement; CI of the mean paired difference and the one-sided share <= 0."""
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = d[rng.integers(0, len(d), len(d))].mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"n": int(len(d)), "mean": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_le_0": float((means <= 0).mean())}
