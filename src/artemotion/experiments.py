"""Grouped-CV (by painting) and official-dev evaluation for the three subtasks."""
import numpy as np
import pandas as pd

from . import clipfeat, cv, data, metrics, st1, st2, st3

TAUS = (0.0, 0.25, 0.5, 0.75, 1.0)


class World:
    """Everything derived once from the annotations."""

    def __init__(self):
        self.df = data.load_annotations()
        self.split = self.df.groupby("painting")["split"].first()
        self.image = data.image_of(self.df)
        self.shares = data.pair_shares(self.df)
        self.shares["split"] = self.shares["painting"].map(self.split)
        self.rows1 = data.st1_rows(self.df)
        self._emb = {}

    def emb(self, kind, extra=()):
        """Frozen image features covering train/val and `extra` images: 'b32', 'l14', 'siglip' (multilingual SigLIP),
        'cat' (b32 + l14) or 'cat3' (b32 + l14 + siglip); concatenations are unit-scaled."""
        names = sorted(set(self.image.unique()) | set(extra))
        if kind not in self._emb or not set(names) <= set(self._emb[kind]):
            if kind in ("b32", "l14", "siglip"):
                model = {"b32": clipfeat.B32, "l14": clipfeat.L14, "siglip": clipfeat.SIGLIP}[kind]
                self._emb[kind] = clipfeat.embed(names, model)
            elif kind in ("cat", "cat3"):
                parts = [self.emb(k, extra) for k in (("b32", "l14") if kind == "cat" else ("b32", "l14", "siglip"))]
                self._emb[kind] = {n: np.concatenate([p[n] for p in parts]) / np.sqrt(len(parts)) for n in names}
            else:
                raise KeyError(f"unknown image feature kind {kind}")
        return self._emb[kind]

    def train_val(self, frame):
        return frame[frame["split"] == "train"].reset_index(drop=True), frame[frame["split"] == "val"].reset_index(drop=True)


# ---------------------------------------------------------------- ST3
def st3_model(spec):
    return st3.OfficialLR() if spec["model"] == "official" else st3.Ridge2(spec["lam_shared"], spec["lam_lang"])


def cv_st3(w, spec, seeds=data.SEEDS):
    tr, _ = w.train_val(w.shares)
    emb, out = w.emb(spec["emb"]), []
    for seed in seeds:
        oof = np.zeros(len(tr))
        for trp, tep in cv.painting_folds(tr["painting"], seed):
            m = tr["painting"].isin(tep).to_numpy()
            oof[m] = st3.fit_predict(st3_model(spec), emb, w.image, tr[tr["painting"].isin(trp)], tr[m])
        out.append({"seed": seed, "contrast": metrics.st3_contrast(tr, oof), "logloss": metrics.st3_logloss(tr, oof)})
    return out


def dev_st3(w, spec):
    tr, va = w.train_val(w.shares)
    q = st3.fit_predict(st3_model(spec), w.emb(spec["emb"]), w.image, tr, va)
    return {"contrast": metrics.st3_contrast(va, q), "logloss": metrics.st3_logloss(va, q)}


def predict_st3(w, spec, phase, test=None, fit_all=None):
    """Dev: fit on train. Test: fit on train+val (all released paintings). `test` overrides the phase input frame and
    `fit_all` the fit set (ff-r1 rehearsal: the test path, fit on train+val, run on the dev input)."""
    fit_all = (phase != "dev") if fit_all is None else fit_all
    fit = w.shares if fit_all else w.shares[w.shares["split"] == "train"]
    test = (data.phase_input(phase, "st3") if test is None else test).copy()
    emb = w.emb(spec["emb"], test["image"].str.strip())
    img = pd.concat([w.image, test.drop_duplicates("painting").set_index("painting")["image"].str.strip()])
    img = img[~img.index.duplicated()]
    test["p_positive"] = st3.fit_predict(st3_model(spec), emb, img, fit.reset_index(drop=True),
                                         test.assign(p=0.0)).round(6)
    return test[["painting", "language", "p_positive"]]


# ---------------------------------------------------------------- ST2
def st2_model(spec):
    m = spec["model"]
    if m == "blend":
        return st2.Blend()
    if m == "shrink_n":      # c3-r1 exploratory: annotator-aware (inferred source annotator counts)
        return st2.ShrinkRich(spec.get("C", 1.0), sim=False, kappa=spec.get("kappa", 10.0), clip=spec.get("clip"))
    if m == "shrink_sim":    # c3-r1 exploratory: + language-similarity-weighted revealed anomaly
        return st2.ShrinkRich(spec.get("C", 1.0), sim=True, kappa=spec.get("kappa", 10.0), clip=spec.get("clip"))
    if m == "gbm":           # c3-r1 exploratory: boosted trees on the same features
        return st2.GBMShrink(sim=True, kappa=spec.get("kappa", 10.0))
    return st2.Shrink(spec.get("C", 1.0), spec.get("slope", False))


def st2_train_triples(shares, seed, draws=3):
    return pd.concat([st2.make_triples(shares, seed * 10 + d, tag=f"t{d}") for d in range(draws)], ignore_index=True)


def cv_st2(w, spec, seeds=data.SEEDS):
    tr, _ = w.train_val(w.shares)
    out = []
    for seed in seeds:
        evals = []
        for trp, tep in cv.painting_folds(tr["painting"], seed):
            a, b = tr[tr["painting"].isin(trp)], tr[tr["painting"].isin(tep)]
            e = st2.make_triples(b, seed + 999)
            evals.append(e.assign(q=st2_model(spec).fit(st2_train_triples(a, seed), a).predict(e)))
        o = pd.concat(evals)
        out.append({"seed": seed, "logloss": metrics.st2_score(o, o["q"])})
    return out


def dev_st2_frame(w):
    va = w.shares[w.shares["split"] == "val"]
    gold = va.rename(columns={"language": "target_language"})[["painting", "target_language", "k", "n"]]
    dev = data.phase_input("dev", "st2").rename(columns={"source_p_positive": "source_p"})
    return dev.merge(gold, on=["painting", "target_language"], how="left")


def predict_st2(w, spec, phase, seed=42, test=None, fit_all=None):
    """Dev: fit on train. Test: fit on train+val. `test` / `fit_all` override the input frame and the fit set."""
    fit_all = (phase != "dev") if fit_all is None else fit_all
    fit = w.shares if fit_all else w.shares[w.shares["split"] == "train"]
    fit = fit.reset_index(drop=True)
    test = (data.phase_input(phase, "st2") if test is None else test).rename(columns={"source_p_positive": "source_p"})
    q = st2_model(spec).fit(st2_train_triples(fit, seed), fit).predict(test)
    return test.assign(p_positive=np.asarray(q).round(6))[["painting", "source_language", "target_language", "p_positive"]]


def dev_st2(w, spec, seeds=data.SEEDS):
    """Dev log loss per simulation seed (the training triples are random draws)."""
    dev = dev_st2_frame(w)
    return {"logloss_by_seed": {s: metrics.st2_score(dev, predict_st2(w, spec, "dev", s)["p_positive"]) for s in seeds}}


# ---------------------------------------------------------------- ST1
def wrong_images(test, image_of, seed):
    """For each row, the image of a different painting (cyclic shift of a shuffled painting list)."""
    ps = np.array(sorted(test["painting"].unique()))
    if len(ps) < 2:
        raise ValueError(f"wrong_images needs at least 2 different paintings, got {len(ps)}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ps))
    shift = int(rng.integers(1, len(ps)))
    to = dict(zip(ps[order], ps[np.roll(order, shift)]))
    return test["painting"].map(to).map(image_of).to_numpy()


def cv_st1(w, spec, seeds=data.SEEDS, taus=TAUS, n_jobs=8):
    """Text-only (scale 0) or multimodal CV. Returns per-seed F1 at each tau (+ decoy test if multimodal)."""
    tr, _ = w.train_val(w.rows1)
    langs = sorted(tr["language"].unique())
    emb = w.emb("b32") if spec["scale"] else None
    paintings = tr["painting"]
    out = []
    for seed in seeds:
        parts = []
        for trp, tep in cv.painting_folds(paintings, seed):
            a, b = tr[paintings.isin(trp)], tr[paintings.isin(tep)]
            models = st1.fit_all(a, langs, spec["C"], emb, spec["scale"], n_jobs)
            lp = st1.predict_logp(models, b, emb)
            row = {"b": b, "lp": lp, "models": models}
            if emb is not None:
                row["lp_wrong"] = st1.predict_logp(models, b, emb, wrong_images(b, w.image, seed))
            parts.append(row)
        gold = pd.concat([p["b"] for p in parts])
        res = {"seed": seed}
        for tau in taus:
            pred = np.concatenate([st1.decisions(p["lp"], p["b"]["language"], p["models"], tau) for p in parts])
            res[f"f1_tau{tau}"] = metrics.st1_score(gold, [data.EMOTIONS[i] for i in pred])
            if emb is not None:
                pw = np.concatenate([st1.decisions(p["lp_wrong"], p["b"]["language"], p["models"], tau) for p in parts])
                y = gold["emotion"].map(data.EMOTIONS.index).to_numpy()
                a_, b_, pv = metrics.mcnemar_one_sided(pred == y, pw == y)
                res[f"decoy_real_wins_tau{tau}"], res[f"decoy_wrong_wins_tau{tau}"], res[f"decoy_p_tau{tau}"] = a_, b_, pv
                res[f"f1_wrong_tau{tau}"] = metrics.st1_score(gold, [data.EMOTIONS[i] for i in pw])
        out.append(res)
    return out


def dev_st1_inputs(w, phase="dev"):
    """Phase input rows with image_name; on dev, `real` marks rows that are val annotations and `emotion` the gold."""
    inp = data.phase_input(phase, "st1").rename(columns={"image": "image_name"})
    inp["image_name"] = inp["image_name"].str.strip()
    if phase != "dev":
        return inp
    val = w.rows1[w.rows1["split"] == "val"][["language", "caption", "image_name", "emotion", "painting"]]
    val = val.drop_duplicates(["language", "caption", "image_name"])
    inp = inp.merge(val, on=["language", "caption", "image_name"], how="left")
    inp["real"] = inp["emotion"].notna()
    return inp


def predict_st1(w, spec_text, spec_mm, phase, n_jobs=8):
    """Returns (frame with id/lang/image, label_text, label_mm). Dev fits on train, test on train+val."""
    inp = dev_st1_inputs(w, phase)
    fit = w.rows1 if phase != "dev" else w.rows1[w.rows1["split"] == "train"]
    langs = sorted(w.rows1["language"].unique())
    emb = w.emb("b32", inp["image_name"])
    res = []
    for spec, e in ((spec_text, None), (spec_mm, emb)):
        models = st1.fit_all(fit, langs, spec["C"], e, spec["scale"], n_jobs)
        lp = st1.predict_logp(models, inp, e)
        res.append(st1.decisions(lp, inp["language"], models, spec["tau"]))
    return inp, [data.EMOTIONS[i] for i in res[0]], [data.EMOTIONS[i] for i in res[1]]


def score_st1_dev(inp, text, mm):
    """F1 on real rows for both runs plus the organisers' decoy checks (real row vs its decoy, same caption)."""
    inp = inp.assign(text=text, mm=mm)
    real = inp[inp["real"]]
    out = {"f1_text": metrics.st1_score(real, real["text"]), "f1_mm": metrics.st1_score(real, real["mm"])}
    g = inp.groupby(["language", "caption"])
    pairs = [d for _, d in g if len(d) == 2 and d["real"].sum() == 1]
    r = pd.concat([d[d["real"]] for d in pairs]).reset_index(drop=True)
    x = pd.concat([d[~d["real"]] for d in pairs]).reset_index(drop=True)
    out["pairs"] = len(pairs)
    out["text_agreement"] = float((r["text"] == x["text"]).mean())
    a, b, p = metrics.mcnemar_one_sided((r["mm"] == r["emotion"]).to_numpy(), (x["mm"] == r["emotion"]).to_numpy())
    out.update(decoy_real_wins=a, decoy_wrong_wins=b, decoy_p=p, f1_mm_on_decoys=metrics.st1_score(r, x["mm"]))
    return out


# ---------------------------------------------------------------- reference points
def reference_dev(w):
    """Trivial and official-style references on official dev (no tuning on dev)."""
    out = {}
    tr, va = w.train_val(w.shares)
    prior = st3.language_prior(tr)
    q = va["language"].map(prior)
    out["st3_language_prior"] = {"contrast": metrics.st3_contrast(va, q), "logloss": metrics.st3_logloss(va, q)}
    out["st3_official_port_b32"] = dev_st3(w, {"model": "official", "emb": "b32"})
    dev = dev_st2_frame(w)
    p2, ov = st2.prior_of(tr)
    out["st2_copy_source"] = {"logloss": metrics.st2_score(dev, dev["source_p"])}
    out["st2_prior_only"] = {"logloss": metrics.st2_score(dev, dev["target_language"].map(p2).fillna(ov))}
    out["st2_half"] = {"logloss": metrics.st2_score(dev, np.full(len(dev), 0.5))}
    out["st2_blend_official_port"] = dev_st2(w, {"model": "blend"})
    return out


def starter_st1(w):
    """Starter-kit ST1: one global char-TF-IDF LinearSVC (balanced), +CLIP for multimodal, on official dev."""
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    tr = w.rows1[w.rows1["split"] == "train"]
    inp = dev_st1_inputs(w)
    emb = w.emb("b32", inp["image_name"])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=100_000).fit(tr["caption"])
    img = lambda names: csr_matrix([2 * emb[i] for i in names])
    text = LinearSVC(class_weight="balanced").fit(vec.transform(tr["caption"]), tr["emotion"])
    mm = LinearSVC(class_weight="balanced").fit(hstack([vec.transform(tr["caption"]), img(tr["image_name"])]).tocsr(), tr["emotion"])
    return score_st1_dev(inp, text.predict(vec.transform(inp["caption"])),
                         mm.predict(hstack([vec.transform(inp["caption"]), img(inp["image_name"])]).tocsr()))
