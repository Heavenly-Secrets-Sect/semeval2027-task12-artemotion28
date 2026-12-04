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


# ---------------------------------------------------------------- c3-r1 (session 6) variants, EXPLORATORY
def infer_n(p, n_min=5, n_max=60, tol=1e-4):
    """Smallest annotator count n in [n_min, n_max] with p*n within tol of an integer: the reduced denominator of a
    share given as k/n rounded to 6 decimals (a lower bound of the true count; n_max when nothing fits)."""
    p = np.asarray(p, float)
    out = np.full(len(p), n_max, dtype=float)
    todo = np.ones(len(p), bool)
    for n in range(n_min, n_max + 1):
        hit = todo & (np.abs(p * n - np.round(p * n)) < tol)
        out[hit] = n
        todo &= ~hit
        if not todo.any():
            break
    return out


def anomaly_corr(shares, prior, min_common=20):
    """(languages, R): Pearson correlation of per-painting anomalies (p - language prior) between language pairs,
    over paintings annotated in both (0 when fewer than min_common); diagonal 1."""
    a = shares.assign(a=shares["p"] - shares["language"].map(prior))
    m = a.pivot_table(index="painting", columns="language", values="a")
    langs = list(m.columns)
    R = np.eye(len(langs))
    vals = m.to_numpy()
    for i in range(len(langs)):
        for j in range(i + 1, len(langs)):
            ok = ~np.isnan(vals[:, i]) & ~np.isnan(vals[:, j])
            if ok.sum() >= min_common:
                r = np.corrcoef(vals[ok, i], vals[ok, j])[0, 1]
                R[i, j] = R[j, i] = 0.0 if np.isnan(r) else r
    return langs, R


def rich_features(tr, prior, overall, targets, kappa=10.0, R=None, R_langs=None):
    """Annotator-aware row features (columns documented in FEATURE_NAMES):
    target one-hot, source anomaly, reliability-weighted source anomaly (n/(n+kappa) with n inferred from the share),
    mean anomaly of the revealed set, n-weighted mean anomaly of the revealed set, log of the inferred source n,
    number of revealed languages and, when R is given, the target-specific similarity-weighted revealed anomaly."""
    key = "pid" if "pid" in tr else "painting"
    src_prior = tr["source_language"].map(prior).fillna(overall).to_numpy()
    anom = tr["source_p"].to_numpy() - src_prior
    n_src = infer_n(tr["source_p"].to_numpy())
    rel = n_src / (n_src + kappa)
    rev = tr.assign(a=anom, n=n_src).drop_duplicates([key, "source_language"])
    g = rev.groupby(key)
    mean_a = tr[key].map(g["a"].mean()).to_numpy()
    wsum = rev.assign(an=rev["a"] * rev["n"]).groupby(key)["an"].sum() / g["n"].sum()
    mean_an = tr[key].map(wsum).to_numpy()
    n_rev = tr[key].map(g.size()).to_numpy().astype(float)
    oh = np.zeros((len(tr), len(targets)))
    idx = {t: i for i, t in enumerate(targets)}
    for r, t in enumerate(tr["target_language"]):
        if t in idx:
            oh[r, idx[t]] = 1
    cols = [oh, anom[:, None], (anom * rel)[:, None], mean_a[:, None], mean_an[:, None], np.log(n_src)[:, None],
            np.log(n_rev)[:, None]]
    if R is not None:
        cols.append(similarity_anomaly(tr, rev, key, R, R_langs)[:, None])
    return np.hstack(cols)


def similarity_anomaly(tr, rev, key, R, R_langs, eps=1e-6):
    """For each row: sum_s max(R[target, s], 0) * a_s / sum_s max(R[target, s], 0) over the revealed set s of its draw."""
    li = {l: i for i, l in enumerate(R_langs)}
    Rp = np.maximum(R, 0)
    by_key = {k: (np.array([li.get(l, -1) for l in g["source_language"]]), g["a"].to_numpy())
              for k, g in rev.groupby(key)}
    out = np.zeros(len(tr))
    keys, tgts = tr[key].to_numpy(), tr["target_language"].map(li).fillna(-1).astype(int).to_numpy()
    cache = {}
    for r in range(len(tr)):
        ck = (keys[r], tgts[r])
        if ck not in cache:
            s_idx, a = by_key[keys[r]]
            if tgts[r] < 0:
                cache[ck] = float(a.mean())
            else:
                wts = np.where(s_idx >= 0, Rp[tgts[r], np.maximum(s_idx, 0)], 0.0)
                cache[ck] = float((wts * a).sum() / (wts.sum() + eps)) if wts.sum() > eps else float(a.mean())
        out[r] = cache[ck]
    return out


class ShrinkRich:
    """Logistic shrinkage on rich_features. annotator-aware (sim=False) or + language-similarity anomaly (sim=True)."""

    def __init__(self, C=1.0, sim=False, kappa=10.0, clip=None):
        self.C, self.sim, self.kappa, self.clip = C, sim, kappa, clip   # clip: |z| cap at predict time (c4 diagnostic)
        self.max_abs_z = None

    def _X(self, tr):
        return rich_features(tr, self.prior, self.overall, self.targets, self.kappa,
                             self.R if self.sim else None, self.R_langs if self.sim else None)

    def fit(self, tr, shares):
        from sklearn.linear_model import LogisticRegression
        self.prior, self.overall = prior_of(shares)
        self.targets = sorted(self.prior)
        self.R_langs, self.R = anomaly_corr(shares, self.prior) if self.sim else (None, None)
        X = self._X(tr)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        k, n = tr["k"].to_numpy(), tr["n"].to_numpy()
        Z = (X - self.mu) / self.sd
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(
            np.vstack([Z, Z]), np.r_[np.ones(len(Z)), np.zeros(len(Z))], sample_weight=np.r_[k, n - k])
        return self

    def predict(self, tr):
        Z = (self._X(tr) - self.mu) / self.sd
        self.max_abs_z = float(np.abs(Z).max()) if len(Z) else 0.0   # extrapolation diagnostic (c3-r1 seed-42 blow-up)
        if self.clip:
            Z = np.clip(Z, -self.clip, self.clip)
        return self.m.predict_proba(Z)[:, 1]


class GBMShrink(ShrinkRich):
    """Gradient-boosted trees on the rich features + language-similarity anomaly (binomial loss via k / n-k weights)."""

    def __init__(self, sim=True, kappa=10.0, max_iter=200, lr=0.05, seed=0):
        super().__init__(1.0, sim, kappa)
        self.max_iter, self.lr, self.seed = max_iter, lr, seed

    def fit(self, tr, shares):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.prior, self.overall = prior_of(shares)
        self.targets = sorted(self.prior)
        self.R_langs, self.R = anomaly_corr(shares, self.prior) if self.sim else (None, None)
        X = self._X(tr)
        self.mu, self.sd = np.zeros(X.shape[1]), np.ones(X.shape[1])
        k, n = tr["k"].to_numpy(), tr["n"].to_numpy()
        self.m = HistGradientBoostingClassifier(max_iter=self.max_iter, learning_rate=self.lr, max_leaf_nodes=31,
                                                l2_regularization=1.0, early_stopping=False, random_state=self.seed).fit(
            np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[k, n - k])
        return self
