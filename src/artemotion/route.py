"""C5: a-priori per-group backbone routing and the CPU composition of the routed component R (PROPOSAL-v2 §2,
PROTOCOL 2026-12-05). No training: R is assembled from stored LARE predictions.

Rule (fixed before any c5 result): a backbone is ELIGIBLE for a group when its tokenizer is OK on every language of the
group and it was pretrained on at least half of them; among eligible backbones the LARGEST (size class large > base)
wins; ties go to more pretrained languages, then to the lower mean fertility. LLMs and monolingual encoders are not
routed. The coverage numbers below are PROPOSAL-v2 §2's table (F-tokenizer.md coverage matrix and fertility).
"""
from pathlib import Path

import numpy as np

from . import lare

SIZE_CLASS = {"xl": 2, "af": 2, "gl": 1, "se": 1}   # large = 2, base = 1 (parameter counts are not compared)
# group -> backbone -> (tokenizer OK on every language, n languages pretrained on, mean fertility or None)
COVERAGE = {
    "AfrIn": {"af": (True, 7, 2.2), "gl": (True, 7, 1.9), "se": (True, 7, 1.6), "xl": (True, 3, 2.2)},
    "AfrNot": {"se": (True, 3, 1.94), "gl": (True, 2, 1.98), "af": (True, 0, 2.43), "xl": (True, 0, 2.43)},
    "Turkic": {"xl": (True, 4, None), "gl": (True, 4, None), "se": (False, 0, None)},
    "S-Asia": {"xl": (True, 2, None), "gl": (True, 2, None), "se": (False, 0, None)},
    "SE-Asia": {"xl": (True, 6, None), "gl": (True, 6, None), "se": (False, 0, None)},
    "E-Asia": {"xl": (True, 2, None), "gl": (True, 2, None), "se": (False, 0, None)},
    "Ar/Ur/Da": {"xl": (True, 2, None), "gl": (True, 3, None), "se": (False, 0, None)},
    "Eng": {"xl": (True, 1, None), "gl": (True, 1, None)},
}
ROUTE = {"AfrIn": "af", "AfrNot": "se", "Turkic": "xl", "S-Asia": "xl", "SE-Asia": "xl", "E-Asia": "xl",
         "Ar/Ur/Da": "xl", "Eng": "xl"}   # pre-registered (PROTOCOL 2026-12-05); equals apriori_route() (unit test)
NESTED_CANDIDATES = ("af", "gl", "se", "xl")


def eligible(group, coverage=COVERAGE):
    n = len(lare.GROUPS[group])
    return [b for b, (tok, ny, _) in coverage[group].items() if tok and ny * 2 >= n]


def apriori_route(coverage=COVERAGE):
    out = {}
    for g in lare.GROUPS:
        el = eligible(g, coverage)
        if not el:
            raise ValueError(f"no eligible backbone for {g}")
        out[g] = min(el, key=lambda b: (-SIZE_CLASS[b], -coverage[g][b][1],
                                        coverage[g][b][2] if coverage[g][b][2] is not None else 9.0))
    return out


def backbone_of_language(route=ROUTE):
    return {lg: route[g] for g, ls in lare.GROUPS.items() for lg in ls}


# ---------------------------------------------------------------- composition (pooled OOF of one seed)
def compose(parts, languages_of_rows, route=ROUTE):
    """parts: backbone -> pooled OOF dict (idx sorted, logp, fold, prior[, logp_wrong]) of one seed. The base rows are
    those of the backbone routed for 'Eng' (all 28 languages). Each row takes the logp of the backbone routed for its
    language's group. languages_of_rows(idx) -> array of language names. Returns a pooled OOF dict."""
    bl = backbone_of_language(route)
    base = parts[route["Eng"]]
    idx = base["idx"]
    langs = np.asarray(languages_of_rows(idx))
    logp = base["logp"].copy()
    src = np.array([bl[lg] for lg in langs])
    for b in set(src):
        if b == route["Eng"]:
            continue
        m = src == b
        p = parts[b]
        pos = np.searchsorted(p["idx"], idx[m])
        if (pos >= len(p["idx"])).any() or not (p["idx"][np.minimum(pos, len(p["idx"]) - 1)] == idx[m]).all():
            raise ValueError(f"backbone {b} lacks rows routed to it")
        if not (p["fold"][pos] == base["fold"][m]).all():
            raise ValueError(f"backbone {b}: fold assignment differs from the base")
        logp[m] = p["logp"][pos]
    return {"idx": idx, "fold": base["fold"], "logp": logp, "prior": base["prior"], "logp_wrong": logp.copy(),
            "source": src}


def nested_route(parts, gold, prior, candidates=NESTED_CANDIDATES, tau=0.5):
    """Row 31 (secondary, exploratory): per group and outer fold, the candidate backbone with the best F1 on the
    group's rows of the OTHER folds (all candidates must cover the group's rows); returns (logp, choice table)."""
    from . import blend
    base = parts["xl"]
    idx, fold = base["idx"], base["fold"]
    langs = gold["language"].to_numpy()
    logp = base["logp"].copy()
    choice = {}
    for g, ls in lare.GROUPS.items():
        gm = np.isin(langs, ls)
        if not gm.any():
            continue
        cands = {}
        for b in candidates:
            if b not in parts:
                continue
            p = parts[b]
            pos = np.searchsorted(p["idx"], idx[gm])
            ok = (pos < len(p["idx"])).all() and (p["idx"][np.minimum(pos, len(p["idx"]) - 1)] == idx[gm]).all()
            if ok:
                cands[b] = p["logp"][pos]
        f1 = blend.FastF1(gold[gm])
        dec = {b: blend.decide_rows(lp, prior[gm], tau) for b, lp in cands.items()}
        choice[g] = {}
        for k in np.unique(fold[gm]):
            trm, tem = fold[gm] != k, fold[gm] == k
            best = max(sorted(cands), key=lambda b: f1(dec[b], mask=trm))
            choice[g][int(k)] = best
            rows = np.where(gm)[0][tem]
            logp[rows] = cands[best][tem]
    return logp, choice


def compose_dev(parts, languages_of_ids, route=ROUTE):
    """Dev: parts backbone -> (ids, logp, log_prior); returns (ids, logp, log_prior) of R on the base ids."""
    bl = backbone_of_language(route)
    ids, lp, pri = parts[route["Eng"]]
    ids = np.asarray(ids).astype(str)
    logp = np.asarray(lp).copy()
    langs = np.asarray(languages_of_ids(ids))
    src = np.array([bl[lg] for lg in langs])
    for b in set(src):
        if b == route["Eng"]:
            continue
        bid, blp, _ = parts[b]
        where = {x: i for i, x in enumerate(np.asarray(bid).astype(str))}
        m = np.where(src == b)[0]
        miss = [ids[i] for i in m if ids[i] not in where]
        if miss:
            raise ValueError(f"dev: backbone {b} lacks {len(miss)} routed ids")
        logp[m] = np.asarray(blp)[[where[ids[i]] for i in m]]
    return ids, logp, pri


def write_pooled(dirpath, pooled, langs_of_idx, lang_index, log_prior_of_fold):
    """Write a pooled OOF dict back as per-fold files (blend.py layout) so c4.find_seed can read it."""
    from . import ft
    d = Path(dirpath)
    for k in np.unique(pooled["fold"]):
        m = pooled["fold"] == k
        idx = pooled["idx"][m]
        li = np.array([lang_index[lg] for lg in langs_of_idx(idx)])
        ft._atomic_npz(d / f"s{pooled['seed']}_f{int(k)}.npz", idx=idx, lang_idx=li, log_prior=log_prior_of_fold[int(k)],
                       logp=pooled["logp"][m], logp_wrong=pooled.get("logp_wrong", pooled["logp"])[m])
