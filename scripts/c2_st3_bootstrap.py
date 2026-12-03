"""C2: painting-level paired bootstrap of the ST3 gain (ridge cat 10/10 vs our port of the official LR, B/32).

CPU only, from cached CLIP features (data/cache). Same folds and seeds as C0 (5-fold grouped by painting on train,
seeds 42/123/2024). Per painting: contrast(ridge) - contrast(official LR), averaged over the three seeds (every
painting is out-of-fold in every seed); the bootstrap resamples paintings. Also the official-dev check (fit on train).
usage: PYTHONPATH=src python3 scripts/c2_st3_bootstrap.py OUT_JSON
"""
import json
import sys

import numpy as np

from artemotion import blend, cv, data, experiments as ex, metrics, st3

SPECS = {"ridge_cat": {"model": "ridge", "emb": "cat", "lam_shared": 10, "lam_lang": 10},
         "official_b32": {"model": "official", "emb": "b32"}}


def main(out_json):
    w = ex.World()
    tr, va = w.train_val(w.shares)
    res = {"n_train_pairs": len(tr), "specs": SPECS, "per_seed": {}}
    per_seed_diff = []
    for seed in data.SEEDS:
        q = {k: np.zeros(len(tr)) for k in SPECS}
        for trp, tep in cv.painting_folds(tr["painting"], seed):
            m = tr["painting"].isin(tep).to_numpy()
            for k, spec in SPECS.items():
                q[k][m] = st3.fit_predict(ex.st3_model(spec), w.emb(spec["emb"]), w.image,
                                          tr[tr["painting"].isin(trp)], tr[m])
        pc = {k: blend.per_painting_contrast(tr, q[k]) for k in SPECS}
        common = sorted(set(pc["ridge_cat"]) & set(pc["official_b32"]))
        d = np.array([pc["ridge_cat"][p] - pc["official_b32"][p] for p in common])
        per_seed_diff.append(dict(zip(common, d)))
        res["per_seed"][seed] = {"contrast_ridge": metrics.st3_contrast(tr, q["ridge_cat"]),
                                 "contrast_official": metrics.st3_contrast(tr, q["official_b32"]),
                                 "mean_paired_diff": float(d.mean()), "n_paintings": len(common),
                                 "bootstrap_single_seed": blend.paired_bootstrap(d, 10000, seed)}
        print(seed, res["per_seed"][seed], flush=True)
    paintings = sorted(set.intersection(*[set(x) for x in per_seed_diff]))
    d = np.array([np.mean([x[p] for x in per_seed_diff]) for p in paintings])
    res["cv_seed_averaged_bootstrap"] = blend.paired_bootstrap(d, 10000, 0)
    # official dev: 85 paintings, one fit on train
    dq = {k: st3.fit_predict(ex.st3_model(s), w.emb(s["emb"]), w.image, tr, va) for k, s in SPECS.items()}
    pc = {k: blend.per_painting_contrast(va, dq[k]) for k in SPECS}
    common = sorted(set(pc["ridge_cat"]) & set(pc["official_b32"]))
    dd = np.array([pc["ridge_cat"][p] - pc["official_b32"][p] for p in common])
    res["dev"] = {"contrast_ridge": metrics.st3_contrast(va, dq["ridge_cat"]),
                  "contrast_official": metrics.st3_contrast(va, dq["official_b32"]),
                  "bootstrap": blend.paired_bootstrap(dd, 10000, 0)}
    json.dump(res, open(out_json, "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("cv_seed_averaged_bootstrap", "dev")}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
