"""C5: LARE (Lexically-Anchored Residual Encoder) and the shared pieces of the c5 factorial (PROPOSAL-v2 §2,
PROTOCOL 2026-12-05).

    z = g_theta(x) + beta_lang * log p_floor(x) + b_lang

- p_floor is the per-language TF-IDF floor (C 3, raw text). On FIT rows it is CROSS-FITTED: inner 5-fold
  painting-grouped folds of the fit paintings, seeded by the outer seed, so no fit row's anchor was produced by a model
  that saw its painting (and therefore its label). Held-out and dev rows use the floor fitted on the whole fit set.
- beta_lang = clamp(softplus(raw_lang), 0, 3), raw initialised so beta = 1; b_lang (L x 8) initialised at 0; the last
  layer of the dense head is zero-initialised, so every LARE model starts EXACTLY at the floor (log_softmax(z) =
  log p_floor at step 0).
- With the zero last layer the encoder receives no gradient on the very first backward pass (dz/dh = W_last = 0); it
  does from the second optimiser step on. The gradient checks (memory probe, training sanity) look at later steps.

Pure numpy helpers are unit-tested without torch; the torch net is built lazily (tests use a tiny fake encoder).
"""
import unicodedata

import numpy as np

from . import cv, data

# ---------------------------------------------------------------- language groups (PROPOSAL-v2 §1, D-error-analysis)
GROUPS = {
    "AfrIn": ("Hausa", "Igbo", "Yoruba", "Swahili", "Kinyarwanda", "IsiZulu", "IsiXhosa"),
    "AfrNot": ("Setswana", "IsiNdebele", "Emakhuwa"),
    "Turkic": ("Turkish", "Kazakh", "Kyrgyz", "Uzbek"),
    "S-Asia": ("Hindi", "Tamil"),
    "SE-Asia": ("Burmese", "Indonesian", "Malay", "Tagalog", "Thai", "Vietnamese"),
    "E-Asia": ("Chinese", "Korean"),
    "Ar/Ur/Da": ("Arabic", "Urdu", "Darija"),
    "Eng": ("English",),
}
GROUP_OF = {lg: g for g, ls in GROUPS.items() for lg in ls}
AFRICAN = GROUPS["AfrIn"] + GROUPS["AfrNot"]
NOT_SCORED_AT_TEST = ("English", "Arabic", "Chinese")   # 25L = the 28 languages without these three
ISO = {"Hausa": "hau", "Igbo": "ibo", "Yoruba": "yor", "Swahili": "swa", "Kinyarwanda": "kin", "IsiZulu": "zul",
       "IsiXhosa": "xho", "Setswana": "tsn", "IsiNdebele": "nbl", "Emakhuwa": "vmw", "Turkish": "tur", "Kazakh": "kaz",
       "Kyrgyz": "kir", "Uzbek": "uzb", "Hindi": "hin", "Tamil": "tam", "Burmese": "mya", "Indonesian": "ind",
       "Malay": "msa", "Tagalog": "tgl", "Thai": "tha", "Vietnamese": "vie", "Chinese": "zho", "Korean": "kor",
       "Arabic": "ara", "Urdu": "urd", "Darija": "ary", "English": "eng"}
LANG_OF_ISO = {v: k for k, v in ISO.items()}


def lang_sets(langs):
    """Reporting sets: 28L, 25L and the 8 groups (only languages present in `langs`)."""
    langs = list(langs)
    out = {"28L": tuple(langs), "25L": tuple(lg for lg in langs if lg not in NOT_SCORED_AT_TEST)}
    for g, ls in GROUPS.items():
        out[g] = tuple(lg for lg in ls if lg in langs)
    return out


# ---------------------------------------------------------------- text normalisation (F-tokenizer §4)
ZERO_WIDTH = ("​", "‌")


def nfc(text, strip_zw=False):
    """NFC (XLM-R drops Yoruba tone marks on NFD input); optionally strip U+200B / U+200C (BERT-style monolinguals)."""
    s = unicodedata.normalize("NFC", str(text))
    if strip_zw:
        for z in ZERO_WIDTH:
            s = s.replace(z, "")
    return s


# ---------------------------------------------------------------- LARE combination (numpy reference)
BETA_INIT, BETA_MAX = 1.0, 3.0


def softplus(x):
    x = np.asarray(x, float)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def softplus_inv(y):
    return float(np.log(np.expm1(y)))


def beta_of(raw):
    return np.clip(softplus(raw), 0.0, BETA_MAX)


def lare_logits_np(g, logp_floor, beta_raw, b, lang_idx):
    """z = g + beta[lang] * log p_floor + b[lang]  (numpy reference of LareNet.combine)."""
    li = np.asarray(lang_idx)
    return np.asarray(g) + beta_of(beta_raw)[li][:, None] * np.asarray(logp_floor) + np.asarray(b)[li]


def log_softmax_np(z):
    z = np.asarray(z, float)
    m = z.max(1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(1, keepdims=True))


# ---------------------------------------------------------------- cross-fitted anchor
def crossfit_anchor(fit_frame, seed, fit_fn, predict_fn, k=5):
    """Anchor log-probs for the FIT rows: inner k-fold painting-grouped folds of the fit paintings seeded by `seed`;
    every row is predicted by a model fitted on the other inner folds only (never on its own painting, so never on its
    own label). fit_fn(frame) -> model; predict_fn(model, frame) -> (n, 8). Returns ((n, 8) array, inner fold id)."""
    out = np.full((len(fit_frame), len(data.EMOTIONS)), np.nan)
    fold = np.full(len(fit_frame), -1)
    pt = fit_frame["painting"].to_numpy()
    for f, (trp, tep) in enumerate(cv.painting_folds(pt, seed, k)):
        tr_m = np.isin(pt, list(trp))
        te_m = np.isin(pt, list(tep))
        model = fit_fn(fit_frame[tr_m])
        out[te_m] = predict_fn(model, fit_frame[te_m])
        fold[te_m] = f
    if (fold < 0).any() or not np.isfinite(out).all():
        raise RuntimeError("cross-fitted anchor incomplete or non-finite")
    return out, fold


# ---------------------------------------------------------------- torch net (lazy)
def make_net(enc, n_lang, lare, d_lang=64, n_out=None):
    """Mean-pooled encoder + language embedding + MLP head (the C1 text head). lare=True adds the anchor term with
    per-language beta (softplus, clamp [0, 3], init 1) and bias (init 0) and zero-initialises the last head layer.
    forward(ids, mask, lang, anchor=None) -> (z, g): z the combined logits (= g for plain), g the dense logits."""
    import torch
    nn = torch.nn
    h = enc.config.hidden_size
    K = n_out or len(data.EMOTIONS)

    class LareNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = enc
            self.lang = nn.Embedding(n_lang, d_lang)
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h + d_lang, h), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(h, K))
            self.lare = bool(lare)
            if self.lare:
                nn.init.zeros_(self.head[-1].weight)
                nn.init.zeros_(self.head[-1].bias)
                self.beta_raw = nn.Parameter(torch.full((n_lang,), softplus_inv(BETA_INIT)))
                self.bias_lang = nn.Parameter(torch.zeros(n_lang, K))

        def beta(self):
            return torch.clamp(torch.nn.functional.softplus(self.beta_raw), 0.0, BETA_MAX)

        def dense(self, ids, mask, lang):
            hs = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            m = mask.unsqueeze(-1).float()
            pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1)
            return self.head(torch.cat([pooled, self.lang(lang)], -1)).float()

        def combine(self, g, anchor, lang):
            return g + self.beta()[lang].unsqueeze(-1) * anchor.float() + self.bias_lang[lang]

        def forward(self, ids, mask, lang, anchor=None):
            g = self.dense(ids, mask, lang)
            if not self.lare:
                return g, g
            if anchor is None:
                raise ValueError("LARE forward needs the anchor log-probs")
            return self.combine(g, anchor, lang), g

        def extra_params(self):
            """Parameters without weight decay (beta, per-language bias)."""
            return [self.beta_raw, self.bias_lang] if self.lare else []

    return LareNet()
