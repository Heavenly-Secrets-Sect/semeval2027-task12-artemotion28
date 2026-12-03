"""C2 zero-GPU analysis of the stored C1 OOF files (light numpy/pandas; no model, no download).

usage: python3 -I scripts/c2_local_analysis.py ZIP_S1 ZIP_S2 OUT_JSON
Unzips into a fresh temp dir (data is untrusted), reads npz with allow_pickle=False.
The floor OOF is not stored in the repo, so the floor blend is a separate step (c2.py floor + c2.py blend).
"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from artemotion import blend, data, experiments as ex  # noqa: E402


def main(z1, z2, out_json):
    tmp = Path(tempfile.mkdtemp(prefix="c2_oof_"))
    for name, z in (("s1", z1), ("s2", z2)):
        (tmp / name).mkdir()
        zipfile.ZipFile(z).extractall(tmp / name)
    dirs = {"text_base": tmp / "s1" / "cv" / "text_base", "mm_base": tmp / "s2" / "cv" / "mm_base"}
    w = ex.World()
    tr, _ = w.train_val(w.rows1)
    res = {}
    oof = {a: {s: blend.load_seed(d, s) for s in data.SEEDS} for a, d in dirs.items()}
    for a in dirs:
        for s in data.SEEDS:
            assert oof[a][s] is not None, (a, s)
    ref = oof["mm_base"][42]["idx"]
    for a in oof:
        for s in data.SEEDS:
            assert (oof[a][s]["idx"] == ref).all()
    gold = tr.loc[ref]
    y = gold["emotion"].map(data.EMOTIONS.index).to_numpy()
    nll = lambda lp: float(-lp[np.arange(len(y)), y].mean())
    per = {}
    for s in data.SEEDS:
        r = {}
        for a in oof:
            o = oof[a][s]
            r[a] = {"f1_tau0.5": blend.f1_of(gold, blend.decide_rows(o["logp"], o["prior"])), "oof_nll": nll(o["logp"])}
        o = oof["mm_base"][s]
        r["language_prior_only_nll"] = nll(o["prior"] - np.log(np.exp(o["prior"]).sum(1, keepdims=True)))
        per[s] = r
        # blend of the two fine-tuned models, nested over the five outer folds
        nb = blend.nested_blend(gold, oof["mm_base"][s]["logp"], oof["text_base"][s]["logp"], oof["mm_base"][s]["prior"],
                                oof["mm_base"][s]["fold"])
        r["nested_blend_mm_text"] = {"f1": nb["nested_f1"], "chosen_w": nb["chosen_w"], "best_fixed_w": nb["best_fixed_w"],
                                     "curve": nb["curve"]}
    res["per_seed"] = per
    for a in oof:  # seed ensemble: every row is out-of-fold in every seed, so the mean of the three OOF log-probs is OOF
        lp = np.mean([oof[a][s]["logp"] for s in data.SEEDS], 0)
        pr = np.mean([oof[a][s]["prior"] for s in data.SEEDS], 0)
        res[f"seed_ensemble_{a}"] = {"f1_tau0.5": blend.f1_of(gold, blend.decide_rows(lp, pr)), "oof_nll": nll(lp)}
    for k in ("f1_tau0.5", "oof_nll"):
        for a in oof:
            v = [per[s][a][k] for s in data.SEEDS]
            res[f"mean_{a}_{k}"] = [float(np.mean(v)), float(np.std(v, ddof=1))]
    v = [per[s]["nested_blend_mm_text"]["f1"] for s in data.SEEDS]
    res["mean_nested_blend_mm_text_f1"] = [float(np.mean(v)), float(np.std(v, ddof=1))]
    Path(out_json).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, indent=1, default=float))
    print(json.dumps({s: {a: per[s][a] for a in ("text_base", "mm_base")} | {"prior_nll": per[s]["language_prior_only_nll"]}
                      for s in per}, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:4])
