"""Scorers re-implemented from the task README / baselines (not the Codabench scorer itself)."""
from math import comb

import numpy as np


def macro_f1(gold, pred):
    """Macro-F1 over the classes present in gold (same rule as baselines/st1/summarize.py)."""
    gold, pred = np.asarray(gold), np.asarray(pred)
    scores = []
    for c in np.unique(gold):
        tp = ((gold == c) & (pred == c)).sum()
        fp = ((gold != c) & (pred == c)).sum()
        fn = ((gold == c) & (pred != c)).sum()
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def st1_score(frame, pred):
    """Per-language macro-F1, then the unweighted mean over languages. `frame` has language, emotion."""
    f = frame.assign(pred=np.asarray(pred))
    return float(np.mean([macro_f1(g["emotion"], g["pred"]) for _, g in f.groupby("language")]))


def log_loss_bits(q, k, n):
    """Per-annotator log loss in bits, q clipped to [0.01, 0.99]. Returns an array."""
    q = np.clip(np.asarray(q, float), 0.01, 0.99)
    k, n = np.asarray(k, float), np.asarray(n, float)
    return -(k * np.log2(q) + (n - k) * np.log2(1 - q)) / n


def st2_score(frame, q, min_partners=5, min_paintings=3):
    """Hierarchical ST2 log loss. `frame` has painting, source_language, target_language, k, n.

    mean per (source, target) pair -> mean over a target's source partners -> mean over targets
    with >= min_partners partners on >= min_paintings paintings. The wording of the eligibility
    rule is ambiguous in the README; this is our reading (UNVERIFIED against Codabench).
    """
    f = frame.assign(ll=log_loss_bits(q, frame["k"], frame["n"]))
    pair = f.groupby(["target_language", "source_language"]).agg(ll=("ll", "mean")).reset_index()
    per_target = pair.groupby("target_language").agg(ll=("ll", "mean"), partners=("ll", "size"))
    per_target["paintings"] = f.groupby("target_language")["painting"].nunique()
    ok = per_target[(per_target["partners"] >= min_partners) & (per_target["paintings"] >= min_paintings)]
    return float(ok["ll"].mean())


def st3_contrast(frame, q):
    """Mean over paintings (>= 3 languages, non-constant gold) of Pearson(q, p); constant q scores 0."""
    f = frame.assign(q=np.asarray(q, float))
    scores = []
    for _, g in f.groupby("painting"):
        if len(g) < 3 or g["p"].nunique() == 1:
            continue
        scores.append(0.0 if g["q"].nunique() == 1 else np.corrcoef(g["q"], g["p"])[0, 1])
    return float(np.mean(scores))


def st3_logloss(frame, q):
    """Per-language mean log loss, then mean over languages with >= 20 pairs."""
    f = frame.assign(ll=log_loss_bits(q, frame["k"], frame["n"]))
    g = f.groupby("language")["ll"].agg(["mean", "size"])
    return float(g[g["size"] >= 20]["mean"].mean())


def mcnemar_one_sided(real_right, wrong_right):
    """Exact one-sided McNemar p: real-image wins (a) vs wrong-image wins (b), H1: a > b."""
    r, w = np.asarray(real_right, bool), np.asarray(wrong_right, bool)
    a, b = int((r & ~w).sum()), int((w & ~r).sum())
    n = a + b
    if n == 0:
        return a, b, 1.0
    return a, b, float(sum(comb(n, i) for i in range(a, n + 1)) / 2 ** n)
