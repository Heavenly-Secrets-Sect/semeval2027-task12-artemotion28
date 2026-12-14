#!/usr/bin/env python3
"""Codabench DEV-phase ST1 zip from the c4-r1 TRAIN-ONLY dev predictions (CPU, no model, no inference; ~1 min).

    python3 scripts/c4_dev_zip.py --roots D1,D2,... [--text x3_floor_e5_large] [--mm b3_primary] \
        [--report outputs/c4/report_c4_merged.json] [--out results/submission/st1_dev_best.zip]

The roots are the unzipped c4-r1 session zips (the same roots as `artemotion.c4 merge`). For each run:
1. Re-runs c4.eval_family for the chosen blend (no bootstrap): per seed, blend weights chosen on train OOF only
   (`w_all_rows`) and the dev F1 of that seed; the mean must match the recorded report to 3 decimals, else exit 1.
   If the text blend does not reproduce, it falls back to b3_primary (which must reproduce).
2. Seed-averaged log-linear mixture of the dev log-probabilities, as ff.final_z does (mean over seeds of
   sum_c w_seed[c] * logp_c,seed), decided with the stored train language prior (c4 dev_score) -> labels.
3. Scores both runs with the repo scorer (experiments.score_st1_dev), writes the zip with submission.write_zip and
   checks it with submission.validate_zip (both files, every dev id once, decoys included).
Never uses the ff-r1 final-fit dev predictions (train+val fit = in-sample on dev).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from artemotion import blend, c4, data, submission  # noqa: E402
from artemotion import experiments as ex  # noqa: E402


def seed_avg_labels(roots, fam, comps, per_seed, inp):
    ids = inp["id"].to_numpy().astype(str)
    li = inp["language"].map({lg: i for i, lg in enumerate(c4._LANGS)}).to_numpy()
    zs, prior_rows = [], None
    for s, ps in per_seed.items():
        dz = [c4.find_dev(roots, c4.dev_name(c, fam), int(s)) for c in comps]
        assert all(z is not None and (z["ids"].astype(str) == ids).all() for z in dz), f"{fam} seed {s}: dev files"
        zs.append(c4.mix([z["logp"] for z in dz], ps["w_all_rows"]))
        prior_rows = dz[0]["log_prior"][li]
    return np.array(data.EMOTIONS)[blend.decide_rows(np.mean(zs, 0), prior_rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", required=True)
    ap.add_argument("--text", default="x3_floor_e5_large")
    ap.add_argument("--mm", default="b3_primary")
    ap.add_argument("--report", default=str(ROOT / "outputs/c4/report_c4_merged.json"))
    ap.add_argument("--out", default=str(ROOT / "results/submission/st1_dev_best.zip"))
    a = ap.parse_args()
    roots = [Path(r) for r in a.roots.split(",")]
    rec = json.loads(Path(a.report).read_text())
    w = ex.World()
    c4._LANGS[:] = sorted(w.rows1["language"].unique())
    tr, _ = w.train_val(w.rows1)
    inp = ex.dev_st1_inputs(w, "dev")

    def reproduce(fam, bname):
        comps = c4.BLENDS[fam][bname]
        e = c4.eval_family(roots, fam, tr, inp, n_boot=0, blends={bname: comps})["blends"][bname]
        got, want = e.get("dev_f1", {}).get("mean"), rec[fam]["blends"][bname]["dev_f1"]["mean"]
        ok = got is not None and round(got, 3) == round(want, 3)
        print(f"{fam} {bname} seeds {e['seeds']}: dev F1 mean {got:.4f} (recorded {want:.4f}) "
              f"{'REPRODUCED' if ok else 'MISMATCH'}; per-seed w {[v['w_all_rows'] for v in e['per_seed'].values()]}")
        return ok, comps, e

    sel, labels = {}, {}
    for fam, choice in (("text", a.text), ("mm", a.mm)):
        ok, comps, e = reproduce(fam, choice)
        if not ok and fam == "text" and choice != c4.PRIMARY:
            choice = c4.PRIMARY
            ok, comps, e = reproduce(fam, choice)
        if not ok:
            print(f"FAIL: {fam} {choice} does not reproduce the recorded dev F1")
            return 1
        sel[fam] = choice
        labels[fam] = seed_avg_labels(roots, fam, comps, e["per_seed"], inp)
    s = ex.score_st1_dev(inp, labels["text"], labels["mm"])
    print(f"seed-averaged dev (expected Codabench): text {s['f1_text']:.4f} ({sel['text']}), "
          f"mm {s['f1_mm']:.4f} ({sel['mm']}); text agreement {s['text_agreement']:.4f}; "
          f"decoy real/wrong wins {s['decoy_real_wins']}/{s['decoy_wrong_wins']} p={s['decoy_p']:.2e}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    submission.write_zip(out, {"predictions_text.csv": pd.DataFrame({"id": inp["id"], "label": labels["text"]}),
                               "predictions_multimodal.csv": pd.DataFrame({"id": inp["id"], "label": labels["mm"]})})
    probs = submission.validate_zip(out, "st1", "dev")
    print(f"zip {out} rows {len(inp)} (real {int(inp['real'].sum())}); validate_zip: {probs or 'OK'}")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
