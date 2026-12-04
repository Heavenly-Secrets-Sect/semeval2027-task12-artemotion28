"""C3 (c3-r1, sessions 3 and 4): frozen dense encoders + linear probes for ST1 (PAPER_PLAN Table 1 row 5).

Text features: mean-pooled (or CLS) last hidden state of a frozen multilingual encoder, L2-normalised, one vector per
unique caption (cached as float16 under $ARTEMOTION_CACHE, never zipped). Image features: frozen CLIP B/32, L/14 or
multilingual SigLIP (clipfeat.py). A linear probe = multinomial logistic regression trained full-batch with L-BFGS on
the GPU, on standardised features, in two modes:
  perlang  one weight matrix per language (like the TF-IDF floor, which fits one model per language)
  pooled   one shared weight matrix + a free bias per language
The L2 strength is chosen per job on an inner 10 % grouped validation split of the fold's fit paintings (held-out NLL,
grid LAMBDAS), then the probe is refitted on the whole fit set. Same folds, seeds, prior and frozen tau 0.5 as C0-C2;
every job writes the OOF layout of blend.py (idx, lang_idx, log_prior, logp, logp_wrong), so c2.build_report gives
the verdict, the nested blend with the floor, the decoy gate (mm) and the text-agreement check (text).
Torch / transformers are imported lazily; the pure helpers are unit-tested without them.
"""
import hashlib
import json
import os
import time
import unicodedata
from pathlib import Path

import numpy as np

from . import cv, data, ft, harness

MAX_LEN = 64
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2)  # L2 on standardised features, mean CE; chosen per job on the inner split
TEXT_ENCODERS = {
    "e5l": dict(id="intfloat/multilingual-e5-large", pool="mean", prefix="query: "),
    # LaBSE sentence embedding = CLS -> trained dense + tanh -> normalise. The setu4993/LaBSE port keeps that dense layer
    # as BertModel's pooler, so pooler_output is the real LaBSE embedding; the sentence-transformers repo keeps it in
    # 2_Dense (not loaded by AutoModel), so it is only a fallback (raw CLS, logged loudly).
    "labse": dict(id="setu4993/LaBSE", pool="pooler", prefix="", fallback=("sentence-transformers/LaBSE", "cls")),
    "xlmrl": dict(id="FacebookAI/xlm-roberta-large", pool="mean", prefix=""),
    "xlmrb": dict(id="FacebookAI/xlm-roberta-base", pool="mean", prefix=""),   # the frozen version of the C1/C2 backbone
    "siglip": dict(id="google/siglip-base-patch16-256-multilingual", pool="siglip", prefix=""),
    # c5-r2 s21 probes (PAPER_PLAN row 9, exploratory): NFC text, max_len per tokenizer (F-tokenizer: XLM-R vocab 96,
    # Qwen 256), instruction prefixes from the model cards; never used by the DONE e5 rows (those stay raw, 64)
    "afrie5l": dict(id="McGill-NLP/AfriE5-Large-instruct", pool="mean", max_len=96, nfc=True,
                    prefix="Instruct: Classify the emotion a viewer felt when writing this caption about a painting\nQuery: "),
    "me5li": dict(id="intfloat/multilingual-e5-large-instruct", pool="mean", max_len=96, nfc=True,
                  prefix="Instruct: Classify the emotion a viewer felt when writing this caption about a painting\nQuery: "),
    "bgem3": dict(id="BAAI/bge-m3", pool="cls", max_len=96, nfc=True, prefix=""),
    "qwen3emb4b": dict(id="Qwen/Qwen3-Embedding-4B", pool="last", max_len=256, nfc=True, batch=32,
                       prefix="Instruct: Classify the emotion a viewer felt when writing this caption about a painting\nQuery:"),
}


def lp_arms_s3():
    """Session 3: 4 text encoders x {perlang, pooled} x {text, mm (+ CLIP B/32)} = 16 arms."""
    arms = {}
    for enc in ("e5l", "labse", "xlmrl", "xlmrb"):
        for mode in ("perlang", "pooled"):
            arms[f"fe_{enc}_{mode}_text"] = dict(text=enc, img=None, mode=mode, inter=False, family="text")
            arms[f"fe_{enc}_{mode}_mm"] = dict(text=enc, img="b32", mode=mode, inter=False, family="mm")
    return arms


def lp_arms_s4():
    """Session 4: multilingual SigLIP text tower x {perlang, pooled} with image features B/32, L/14, SigLIP and the
    SigLIP text x image interaction (exploratory) = 10 arms."""
    arms = {}
    for mode in ("perlang", "pooled"):
        arms[f"sg_{mode}_text"] = dict(text="siglip", img=None, mode=mode, inter=False, family="text")
        for img in ("b32", "l14", "siglip"):
            arms[f"sg_{mode}_mm_{img}"] = dict(text="siglip", img=img, mode=mode, inter=False, family="mm")
        arms[f"sg_{mode}_mmx_siglip"] = dict(text="siglip", img="siglip", mode=mode, inter=True, family="mm")
    return arms


def lp_arms_c5():
    """c5-r2 s21: per-language probes on four more frozen encoders (text only; PAPER_PLAN row 9, exploratory)."""
    return {f"fe_{enc}_perlang_text": dict(text=enc, img=None, mode="perlang", inter=False, family="text")
            for enc in ("afrie5l", "bgem3", "qwen3emb4b", "me5li")}


ALL_LP_ARMS = {**lp_arms_s3(), **lp_arms_s4(), **lp_arms_c5()}


def paired_text_arm(arm):
    """The text-only arm whose run would be submitted with this multimodal arm (same encoder and mode)."""
    if arm.startswith("fe_") and arm.endswith("_mm"):
        return arm[:-3] + "_text"
    if arm.startswith("sg_"):
        mode = arm.split("_")[1]
        return f"sg_{mode}_text"
    return None


# ---------------------------------------------------------------- pure helpers (unit-tested)
def text_universe(w):
    """Sorted unique captions of the ST1 rows (train+val) and of the dev phase input (decoys share captions)."""
    from . import experiments as ex
    caps = set(w.rows1["caption"].astype(str))
    try:
        caps |= set(ex.dev_st1_inputs(w, "dev")["caption"].astype(str))
    except FileNotFoundError:
        pass
    return sorted(caps)


def texts_digest(texts):
    h = hashlib.sha1()
    for t in texts:
        h.update(t.encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def standardise(fit, *others):
    mu, sd = fit.mean(0), fit.std(0) + 1e-6
    return [(x - mu) / sd for x in (fit,) + others]


def lang_segments(lang_idx):
    """(order, [(lang, start, end)]): a stable sort by language and the contiguous segment of each language."""
    lang_idx = np.asarray(lang_idx)
    order = np.argsort(lang_idx, kind="stable")
    s = lang_idx[order]
    segs, start = [], 0
    for i in range(1, len(s) + 1):
        if i == len(s) or s[i] != s[start]:
            segs.append((int(s[start]), start, i))
            start = i
    return order, segs


def build_features(spec, text_rows, img_rows):
    """Row features of one arm before standardisation. text_rows (n, Dt) unit vectors, img_rows (n, Di) or None."""
    parts = [text_rows] if text_rows is not None else []   # text None: image-only probe (c4 blend component)
    if spec["img"] is not None:
        parts.append(img_rows)
        if spec.get("inter") and text_rows is not None:
            d = min(text_rows.shape[1], img_rows.shape[1])
            parts.append(text_rows[:, :d] * img_rows[:, :d] * np.sqrt(d))
    return np.concatenate(parts, 1).astype("float32")


# ---------------------------------------------------------------- text embeddings (GPU)
def _cache_dir():
    d = Path(os.environ.get("ARTEMOTION_CACHE") or (data.root().parent / "cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def text_cache_path(enc, texts):
    return _cache_dir() / f"text_{enc}_{texts_digest(texts)}.npy"


def load_text_encoder(enc):
    """(tokenizer, model, pooling). Falls back to spec['fallback'] = (id, pooling) when the main id cannot be loaded."""
    from transformers import AutoModel, AutoTokenizer
    spec = TEXT_ENCODERS[enc]
    try:
        return AutoTokenizer.from_pretrained(spec["id"]), AutoModel.from_pretrained(spec["id"]), spec["pool"]
    except Exception as e:  # noqa: BLE001
        if not spec.get("fallback"):
            raise
        fid, fpool = spec["fallback"]
        print(f"FALLBACK {enc}: cannot load {spec['id']} ({type(e).__name__}: {e}); using {fid} with {fpool} pooling", flush=True)
        return AutoTokenizer.from_pretrained(fid), AutoModel.from_pretrained(fid), fpool


def embed_texts(enc, texts, batch=256, log=None, deadline_margin=600):
    """(len(texts), D) float16, L2-normalised, row order = `texts`. Cached; resumable only as a whole."""
    import torch
    path = text_cache_path(enc, texts)
    if path.exists():
        return np.load(path, mmap_mode="r")
    spec = TEXT_ENCODERS[enc]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, pool = load_text_encoder(enc)
    model = (model.half() if dev == "cuda" else model).to(dev).eval()
    batch = spec.get("batch", batch)
    max_len = spec.get("max_len", MAX_LEN)
    norm = (lambda t: unicodedata.normalize("NFC", t)) if spec.get("nfc") else (lambda t: t)
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = None
    t0 = time.time()
    with torch.no_grad():
        for bi, s in enumerate(range(0, len(order), batch)):
            if bi % 50 == 0:
                harness.check_deadline(deadline_margin)
                if log:
                    harness.heartbeat(f"[embed {enc}] {s}/{len(order)} ({time.time() - t0:.0f}s)", log)
            idx = order[s:s + batch]
            chunk = [spec["prefix"] + norm(texts[i]) for i in idx]
            if pool == "siglip":
                b = tok(chunk, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(dev)
                f = model.get_text_features(input_ids=b["input_ids"])
                if not torch.is_tensor(f):
                    f = f.pooler_output
            else:
                b = tok(chunk, padding=True, max_length=max_len, truncation=True, return_tensors="pt").to(dev)
                o = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
                hs = o.last_hidden_state.float()
                if pool == "last":   # last real token, whichever side the tokenizer pads on
                    am = b["attention_mask"]
                    pos = (am.shape[1] - 1) - am.flip(1).argmax(1)
                    f = hs[torch.arange(hs.shape[0], device=hs.device), pos]
                elif pool == "pooler":
                    f = o.pooler_output.float()
                elif pool == "cls":
                    f = hs[:, 0]
                else:
                    m = b["attention_mask"].unsqueeze(-1).float()
                    f = (hs * m).sum(1) / m.sum(1).clamp(min=1)
            f = torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype("float16")
            if out is None:
                out = np.zeros((len(texts), f.shape[1]), dtype="float16")
            out[idx] = f
    assert out is not None and np.isfinite(out.astype("float32")).all(), f"non-finite text features for {enc}"
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, out)
    os.replace(tmp, path)
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- linear probe (GPU, torch)
def lp_fit(X, y, lang, n_lang, mode, lam, dev, iters=150):
    """Full-batch L-BFGS softmax regression. X (n, D) standardised float32 tensor on dev. Returns params dict."""
    import torch
    n, D = X.shape
    K = len(data.EMOTIONS)
    order, segs = lang_segments(lang.cpu().numpy())
    o = torch.as_tensor(order, device=dev)
    Xs, ys = X[o], y[o]
    W = torch.zeros((n_lang, D, K) if mode == "perlang" else (D, K), device=dev, requires_grad=True)
    b = torch.zeros((n_lang, K), device=dev, requires_grad=True)
    lang_s = lang[o]
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def logits_of():
        if mode == "perlang":
            z = torch.cat([Xs[s:e] @ W[l] for l, s, e in segs])
        else:
            z = Xs @ W
        return z + b[lang_s]

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits_of(), ys) + lam * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"W": W.detach(), "b": b.detach(), "mode": mode}


def lp_logp(p, X, lang):
    import torch
    with torch.no_grad():
        if p["mode"] == "perlang":
            z = torch.einsum("nd,ndk->nk", X, p["W"][lang]) if len(X) <= 4096 else torch.cat(
                [torch.einsum("nd,ndk->nk", X[s:s + 4096], p["W"][lang[s:s + 4096]]) for s in range(0, len(X), 4096)])
        else:
            z = X @ p["W"]
        return torch.log_softmax(z + p["b"][lang], -1).cpu().numpy()


def nll(logp, y):
    return float(-np.asarray(logp)[np.arange(len(y)), np.asarray(y)].mean())


class Features:
    """Row-feature lookup for one process: text embeddings by caption, image embeddings by image name."""

    def __init__(self, w, texts=None):
        self.w = w
        self.texts = texts or text_universe(w)
        self.row_of = {t: i for i, t in enumerate(self.texts)}
        self.text = {}
        self.img = {}

    def text_emb(self, enc):
        if enc not in self.text:
            self.text[enc] = embed_texts(enc, self.texts)
        return self.text[enc]

    def img_emb(self, kind, extra=()):
        if kind not in self.img:
            e = self.w.emb(kind, extra)
            self.img[kind] = e
        return self.img[kind]

    def rows(self, spec, frame, image_names=None):
        t = None
        if spec["text"] is not None:
            t = np.asarray(self.text_emb(spec["text"]))[frame["caption"].astype(str).map(self.row_of).to_numpy()].astype("float32")
        im = None
        if spec["img"] is not None:
            e = self.img_emb(spec["img"])
            names = frame["image_name"].to_numpy() if image_names is None else np.asarray(image_names)
            im = np.stack([e[n] for n in names]).astype("float32")
        return build_features(spec, t, im)


def fit_select(feats, spec, fit_df, val_df, langs, dev):
    """Choose lambda on the inner validation paintings (held-out NLL), refit on fit+val. Returns (params, stats, mu/sd)."""
    import torch
    lang_of = {lg: i for i, lg in enumerate(langs)}
    Xf, Xv = feats.rows(spec, fit_df), feats.rows(spec, val_df)
    Xf_z, Xv_z = standardise(Xf, Xv)
    T = lambda a: torch.as_tensor(a, device=dev)
    yf = T(fit_df["emotion"].map(data.EMOTIONS.index).to_numpy())
    lf = T(fit_df["language"].map(lang_of).to_numpy())
    lv = T(val_df["language"].map(lang_of).to_numpy())
    yv = val_df["emotion"].map(data.EMOTIONS.index).to_numpy()
    scores = {}
    for lam in LAMBDAS:
        p = lp_fit(T(Xf_z), yf, lf, len(langs), spec["mode"], lam, dev)
        scores[lam] = nll(lp_logp(p, T(Xv_z), lv), yv)
    best = min(LAMBDAS, key=lambda k: scores[k])
    both = np.concatenate([Xf, Xv])
    mu, sd = both.mean(0), both.std(0) + 1e-6
    y_all = torch.cat([yf, T(yv)])
    l_all = torch.cat([lf, lv])
    p = lp_fit(T((both - mu) / sd), y_all, l_all, len(langs), spec["mode"], best, dev)
    return p, {"val_nll": {str(k): v for k, v in scores.items()}, "lambda": best}, (mu, sd)


def lp_dir(out, arm):
    return Path(out) / "cv" / arm


def lp_job(feats, spec, arm, tr, folds, seed, f, out, langs, dev):
    """One (arm, seed, fold) linear-probe job in the blend.py OOF layout. Returns True when written."""
    import torch
    from . import c2
    from . import experiments as ex
    path = lp_dir(out, arm) / f"s{seed}_f{f}.npz"
    if path.exists():
        return True
    t = time.time()
    trp, tep = folds[seed][f]
    outer_fit = tr[tr["painting"].isin(trp)].reset_index(drop=True)
    te = tr[tr["painting"].isin(tep)]
    fit_p, val_p = c2.inner_split(trp, seed, f)
    fit_df = outer_fit[outer_fit["painting"].isin(fit_p)].reset_index(drop=True)
    val_df = outer_fit[outer_fit["painting"].isin(val_p)].reset_index(drop=True)
    lang_of = {lg: i for i, lg in enumerate(langs)}
    p, st, (mu, sd) = fit_select(feats, spec, fit_df, val_df, langs, dev)
    li = te["language"].map(lang_of).to_numpy()
    T = lambda a: torch.as_tensor(a, device=dev)
    xr = (feats.rows(spec, te) - mu) / sd
    xw = (feats.rows(spec, te, ex.wrong_images(te, feats.w.image, seed)) - mu) / sd
    lt = T(li)
    prior = ft.log_prior_matrix(outer_fit, langs)
    ft._atomic_npz(path, idx=te.index.to_numpy(), lang_idx=li, log_prior=prior,
                   logp=lp_logp(p, T(xr), lt), logp_wrong=lp_logp(p, T(xw), lt))
    meta = dict(arm=arm, seed=seed, fold=f, secs=time.time() - t, n_fit=len(fit_df), n_val=len(val_df), **st)
    (lp_dir(out, arm) / f"meta_s{seed}_f{f}.json").write_text(json.dumps(meta, indent=1, default=float))
    return True


def lp_dev(feats, spec, w, langs, dev, seed=42, return_logp=False):
    """Dev second check (train-only fit, lambda chosen on an inner split of train). Returns (labels, stats), or
    (labels, stats, logp over every dev input row) with return_logp (c4: per-seed inner split, seed != 42)."""
    import torch
    from . import c2
    from . import experiments as ex
    tr, _ = w.train_val(w.rows1)
    inp = ex.dev_st1_inputs(w, "dev")
    fit_p, val_p = c2.inner_split(tr["painting"].unique(), seed, 99)
    p, st, (mu, sd) = fit_select(feats, spec, tr[tr["painting"].isin(fit_p)].reset_index(drop=True),
                                 tr[tr["painting"].isin(val_p)].reset_index(drop=True), langs, dev)
    li = inp["language"].map({lg: i for i, lg in enumerate(langs)}).to_numpy()
    if spec["img"] is not None:
        feats.img[spec["img"]] = w.emb(spec["img"], inp["image_name"])
    x = (feats.rows(spec, inp) - mu) / sd
    lp = lp_logp(p, torch.as_tensor(x, device=dev), torch.as_tensor(li, device=dev))
    prior = ft.log_prior_matrix(tr, langs)
    lab = [data.EMOTIONS[i] for i in ft.decide(lp, li, prior, ft.TAU_FROZEN)]
    return (lab, st, lp) if return_logp else (lab, st)


def cmd_lpworker(out, arms, seeds, gpu_label="0"):
    """Run every pending (arm, seed, fold) job for these arms on this process's GPU, gated by HARD_STOP."""
    import torch
    from . import c2
    from . import experiments as ex
    out = Path(out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    langs = sorted(w.rows1["language"].unique())
    feats = Features(w)
    folds = {s: list(cv.painting_folds(tr["painting"], s)) for s in seeds}
    ck = c2.clock(out, {"lp": 120.0})
    log = out / "ft_progress.log"
    jobs = [(a, s, f) for s in seeds for a in arms for f in range(ft.K_FOLDS)]
    for i, (arm, s, f) in enumerate(jobs):
        if (lp_dir(out, arm) / f"s{s}_f{f}.npz").exists() or (lp_dir(out, arm) / f"s{s}_f{f}.failed").exists():
            continue
        if not ck.can_start("lp"):
            harness.heartbeat(f"[lp gpu{gpu_label}] HARD_STOP gate: stop before {arm} s{s} f{f}", log)
            return
        t = time.time()
        harness.heartbeat(f"[lp gpu{gpu_label}] start {arm} s{s} f{f}", log, i, len(jobs))
        try:
            lp_job(feats, ALL_LP_ARMS[arm], arm, tr, folds, s, f, out, langs, dev)
            ck.record("lp", time.time() - t, True, f"{arm} s{s} f{f}")
        except Exception as e:  # noqa: BLE001
            ck.record("lp", time.time() - t, False, f"{arm} s{s} f{f} {type(e).__name__}")
            lp_dir(out, arm).mkdir(parents=True, exist_ok=True)
            (lp_dir(out, arm) / f"s{s}_f{f}.failed").write_text(f"{type(e).__name__}: {e}\n")
            ft._log(out, f"[lp] {arm} s{s} f{f} FAILED: {type(e).__name__}: {e}")
            if isinstance(e, harness.Deadline):
                return
        if f == ft.K_FOLDS - 1:
            harness.partial_zip(out)


def merge_dev_checks(out):
    """Union of the per-worker dev_check_*.json files (None when there is none)."""
    res = {}
    for p in sorted(Path(out).glob("dev_check_*.json")):
        try:
            res.update(json.loads(p.read_text()))
        except ValueError:
            res[p.name] = {"error": "unreadable"}
    return res or None


def cmd_devcheck(out, arms):
    """Dev second check for (text, mm) pairs of linear-probe arms: official-style dev scores with the real decoy and
    text-agreement checks on the organisers' dev decoys. Scored once, after CV; never used for selection."""
    import torch
    from . import experiments as ex
    out = Path(out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w = ex.World()
    langs = sorted(w.rows1["language"].unique())
    feats = Features(w)
    inp = ex.dev_st1_inputs(w, "dev")
    res = {}
    # one file per GPU worker (two workers run at once); the report merges dev_check_*.json
    path = out / f"dev_check_gpu{os.environ.get('CUDA_VISIBLE_DEVICES', '0').replace(',', '_')}.json"
    if path.exists():
        res = json.loads(path.read_text())
    for mm_arm in [a for a in arms if ALL_LP_ARMS[a]["family"] == "mm"]:
        t_arm = paired_text_arm(mm_arm)
        key = f"{t_arm}+{mm_arm}"
        if key in res or harness.seconds_left() < 900:
            continue
        try:
            lt, st_t = lp_dev(feats, ALL_LP_ARMS[t_arm], w, langs, dev)
            lm, st_m = lp_dev(feats, ALL_LP_ARMS[mm_arm], w, langs, dev)
            sc = ex.score_st1_dev(inp, lt, lm)
            sc["gate"] = {"text_agreement_ge_99": bool(sc["text_agreement"] >= 0.99),
                          "decoy_p_lt_05": bool(sc["decoy_p"] < 0.05 and sc["decoy_real_wins"] > sc["decoy_wrong_wins"])}
            res[key] = dict(sc, lambda_text=st_t["lambda"], lambda_mm=st_m["lambda"])
        except Exception as e:  # noqa: BLE001
            res[key] = {"error": f"{type(e).__name__}: {e}"}
        path.write_text(json.dumps(res, indent=1, default=float))
        ft._log(out, f"[dev] {key}: {json.dumps(res[key], default=float)[:300]}")
    return res
