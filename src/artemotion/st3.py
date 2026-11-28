"""ST3: image embedding -> per-language positive share.

Two-stage ridge on frozen embeddings: (1) shared ridge on the image with a free offset per language,
(2) one small ridge per language on the stage-1 residual (language-specific image weights).
"""
import numpy as np
import pandas as pd

from .data import pair_shares  # noqa: F401  (re-exported for callers)


def _ridge(X, y, w, lam):
    """Weighted ridge with an unpenalised intercept; returns (coef, intercept)."""
    sw = w.sum()
    xm, ym = (X * w[:, None]).sum(0) / sw, (y * w).sum() / sw
    Xc = (X - xm) * np.sqrt(w)[:, None]
    yc = (y - ym) * np.sqrt(w)
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    coef = np.linalg.solve(A, Xc.T @ yc)
    return coef, ym - xm @ coef


class Ridge2:
    def __init__(self, lam_shared=1.0, lam_lang=30.0, weight="n"):
        self.lam_shared, self.lam_lang, self.weight = lam_shared, lam_lang, weight

    def fit(self, X, langs, y, n):
        langs = np.asarray(langs)
        w = np.asarray(n, float) if self.weight == "n" else np.ones(len(y))
        self.offset = {}
        yc = np.asarray(y, float).copy()
        for lg in np.unique(langs):                      # per-language offset first
            m = langs == lg
            self.offset[lg] = np.average(yc[m], weights=w[m])
            yc[m] -= self.offset[lg]
        self.shared = _ridge(X, yc, w, self.lam_shared)
        res = yc - X @ self.shared[0] - self.shared[1]
        self.per_lang = {lg: _ridge(X[langs == lg], res[langs == lg], w[langs == lg], self.lam_lang)
                         for lg in np.unique(langs)}
        self.mean = float(np.average(y, weights=w))
        return self

    def predict(self, X, langs):
        out = np.full(len(X), np.nan)
        base = X @ self.shared[0] + self.shared[1]
        for i, lg in enumerate(langs):
            if lg in self.offset:
                c, b = self.per_lang[lg]
                out[i] = self.offset[lg] + base[i] + X[i] @ c + b
            else:
                out[i] = self.mean + base[i]
        return np.clip(out, 0.02, 0.98)


def design(emb, paintings, image_of):
    return np.stack([emb[image_of[p]] for p in paintings])


def language_prior(shares):
    g = shares.groupby("language")[["k", "n"]].sum()
    return (g["k"] / g["n"]).to_dict()


def fit_predict(model, emb, image_of, train, test):
    """Fit `model` on pair-share rows `train`, predict for rows `test` (painting, language)."""
    model.fit(design(emb, train["painting"], image_of), train["language"].to_numpy(), train["p"].to_numpy(),
              train["n"].to_numpy())
    return model.predict(design(emb, test["painting"], image_of), test["language"].tolist())


class OfficialLR:
    """Port of baselines/st3/clip_language_lr.py: logistic regression on [img, onehot, onehot (x) img]."""

    def __init__(self, C=0.3):
        self.C = C

    def _feat(self, X, langs):
        oh = np.zeros((len(X), len(self.langs)))
        for i, lg in enumerate(langs):
            if lg in self.idx:
                oh[i, self.idx[lg]] = 1
        return np.hstack([X, oh, (oh[:, :, None] * X[:, None, :]).reshape(len(X), -1)])

    def fit(self, X, langs, y, n):
        from sklearn.linear_model import LogisticRegression
        self.langs = sorted(set(langs))
        self.idx = {l: i for i, l in enumerate(self.langs)}
        F, k = self._feat(X, langs), np.asarray(y) * np.asarray(n)
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(
            np.vstack([F, F]), np.r_[np.ones(len(F)), np.zeros(len(F))], sample_weight=np.r_[k, np.asarray(n) - k])
        return self

    def predict(self, X, langs):
        return self.m.predict_proba(self._feat(X, langs))[:, 1]
