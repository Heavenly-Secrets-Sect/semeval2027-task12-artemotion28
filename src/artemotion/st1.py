"""ST1: per-language TF-IDF + logistic regression, optional frozen-CLIP image block, logit adjustment.

Text-only is deterministic and ignores the image. The multimodal model appends `img_scale * clip(image)`
to the sparse text features, so the same caption gets different scores for different images.
"""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .data import EMOTIONS


def _vectorizer():
    return FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2, max_features=80_000)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=40_000))])


def _x(vec, captions, images, emb, scale):
    X = vec.transform(captions)
    if emb is not None:
        X = hstack([X, csr_matrix(scale * np.stack([emb[i] for i in images]))]).tocsr()
    return X


def fit_language(train, C=3.0, emb=None, scale=0.0):
    """Fit on one language's rows (caption, emotion, image_name). Returns a predictor of 8-dim log-probs."""
    vec = _vectorizer().fit(train["caption"].astype(str))
    y = train["emotion"].map({e: i for i, e in enumerate(EMOTIONS)}).to_numpy()
    clf = LogisticRegression(C=C, max_iter=500).fit(_x(vec, train["caption"].astype(str), train["image_name"], emb, scale), y)
    prior = np.bincount(y, minlength=len(EMOTIONS)) / len(y)

    def logp(test, emb_=emb, images=None):
        P = clf.predict_log_proba(_x(vec, test["caption"].astype(str), test["image_name"] if images is None else images, emb_, scale))
        out = np.full((len(test), len(EMOTIONS)), -30.0)
        out[:, clf.classes_] = P
        return out

    logp.log_prior = np.log(np.maximum(prior, 1e-6))
    return logp


def adjust(logp, log_prior, tau):
    """Logit adjustment: argmax(log p - tau * log prior_language) moves decisions toward rare classes."""
    return (logp - tau * log_prior).argmax(1)


def fit_all(train, languages, C=3.0, emb=None, scale=0.0, n_jobs=8):
    """{language: predictor} fitted in parallel, one model per language."""
    from joblib import Parallel, delayed
    fits = Parallel(n_jobs=n_jobs)(delayed(fit_language)(train[train["language"] == lg], C, emb, scale)
                                   for lg in languages)
    return dict(zip(languages, fits))


def predict_logp(models, test, emb=None, images=None):
    """(len(test), 8) log-probs, each row scored by its language's model. `images` overrides test image_name."""
    out = np.zeros((len(test), len(EMOTIONS)))
    langs = test["language"].to_numpy()
    for lg, f in models.items():
        m = langs == lg
        if m.any():
            sub = test[m]
            out[m] = f(sub, emb, None if images is None else np.asarray(images)[m])
    return out


def decisions(logp, languages, models, tau):
    """Per-language logit adjustment, vectorised over rows."""
    pri = np.zeros_like(logp)
    langs = np.asarray(languages)
    for lg, f in models.items():
        pri[langs == lg] = f.log_prior
    return (logp - tau * pri).argmax(1)
