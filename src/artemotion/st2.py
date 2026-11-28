"""ST2: predict a target language's positive share from revealed languages of the same painting.

Triples frame columns: painting, pid (simulated-draw id, optional), source_language, target_language, source_p (+ k, n gold when known).
Calibrated shrinkage = binomial logistic regression on the *anomaly* of the revealed shares
(share minus that language's prior) plus a free offset per target language.
"""
import numpy as np
import pandas as pd


def make_triples(shares, seed, frac_revealed=0.5, tag=""):
    """Simulate the released split: per painting, random revealed languages are sources, the rest targets."""
    rng = np.random.default_rng(seed)
    rows = []
    for painting, g in shares.groupby("painting"):
        if len(g) < 2:
            continue
        reveal = rng.random(len(g)) < frac_revealed
        if reveal.all() or not reveal.any():
            reveal[rng.integers(len(g))] = not reveal[0]
        src, tgt = g[reveal], g[~reveal]
        s = src[["language", "p"]].rename(columns={"language": "source_language", "p": "source_p"})
        t = tgt[["language", "k", "n"]].rename(columns={"language": "target_language"})
        rows.append(s.merge(t, how="cross").assign(painting=painting, pid=f"{painting}#{tag}{seed}"))
    return pd.concat(rows, ignore_index=True)


def prior_of(shares):
    g = shares.groupby("language")[["k", "n"]].sum()
    return (g["k"] / g["n"]).to_dict(), float(shares["k"].sum() / shares["n"].sum())


def features(tr, prior, overall, targets, slope_by_target=False):
    """Row features: target one-hot, source anomaly, mean revealed anomaly (all sources of the painting)."""
    anom = tr["source_p"] - tr["source_language"].map(prior).fillna(overall)
    key = "pid" if "pid" in tr else "painting"   # one revealed set per simulated draw, never pooled
    rev = tr.assign(a=anom).drop_duplicates([key, "source_language"]).groupby(key)["a"].mean()
    mean_a = tr[key].map(rev).to_numpy()
    oh = np.zeros((len(tr), len(targets)))
    idx = {t: i for i, t in enumerate(targets)}
    for r, t in enumerate(tr["target_language"]):
        if t in idx:
            oh[r, idx[t]] = 1
    cols = [oh, anom.to_numpy()[:, None], mean_a[:, None]]
    if slope_by_target:
        cols += [oh * anom.to_numpy()[:, None], oh * mean_a[:, None]]
    return np.hstack(cols)


class Shrink:
    """q = sigmoid(offset_target + b1*anomaly_source + b2*mean_anomaly_revealed [+ per-target slopes])."""

    def __init__(self, C=1.0, slope_by_target=False):
        self.C, self.slope_by_target = C, slope_by_target

    def fit(self, tr, shares):
        from sklearn.linear_model import LogisticRegression
        self.prior, self.overall = prior_of(shares)
        self.targets = sorted(self.prior)
        X = features(tr, self.prior, self.overall, self.targets, self.slope_by_target)
        k, n = tr["k"].to_numpy(), tr["n"].to_numpy()
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit(
            np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[k, n - k])
        return self

    def predict(self, tr):
        X = features(tr, self.prior, self.overall, self.targets, self.slope_by_target)
        return self.m.predict_proba(X)[:, 1]


class Blend:
    """Official baseline port: q = w*source_p + (1-w)*prior[target], w grid-searched on training pairs."""

    def fit(self, tr, shares):
        from .metrics import log_loss_bits
        self.prior, self.overall = prior_of(shares)
        pairs = shares.merge(shares, on="painting", suffixes=("_source", "_target"))
        pairs = pairs[pairs["language_source"] != pairs["language_target"]]
        tp = pairs["language_target"].map(self.prior)
        ws = np.linspace(0, 1, 21)
        losses = [log_loss_bits(w * pairs["p_source"] + (1 - w) * tp, pairs["k_target"], pairs["n_target"]).mean()
                  for w in ws]
        self.w = float(ws[int(np.argmin(losses))])
        return self

    def predict(self, tr):
        return self.w * tr["source_p"] + (1 - self.w) * tr["target_language"].map(self.prior).fillna(self.overall)
