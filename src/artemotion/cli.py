"""Command line: grouped-CV exploration, official-dev scoring and baseline submission zips.

    python -m artemotion.cli cv   --task st3|st2|st1 --spec '{...}' [--name X]
    python -m artemotion.cli baseline --config configs/C0_floor.json [--phase dev|test] [--out outputs]
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from . import data, experiments as ex, metrics, submission


def sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def log_runs(path, cycle, variant, split, metric, rows, notes=""):
    """Append one runs.csv row per (seed, metric value). rows: list of (seed, value)."""
    path = Path(path)
    new = not path.exists()
    with open(path, "a", newline="") as h:
        wr = csv.writer(h)
        if new:
            wr.writerow("run_id,date,commit,cycle,variant,seed,split,fold,metric,value,gpu_hours,notes,data_hash".split(","))
        for seed, v in rows:
            wr.writerow([f"{cycle}-{variant}-{metric}-{seed}", time.strftime("%Y-%m-%d"), sha(), cycle, variant, seed,
                         split, "5fold", metric, f"{v:.4f}", 0, notes, ""])


def summarize(res, key):
    v = [r[key] for r in res]
    m, s = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    return m, s


def cmd_cv(a):
    w = ex.World()
    spec = json.loads(a.spec)
    fn = {"st3": ex.cv_st3, "st2": ex.cv_st2, "st1": ex.cv_st1}[a.task]
    res = fn(w, spec)
    keys = [k for k in res[0] if k != "seed" and not k.startswith("decoy_real") and not k.startswith("decoy_wrong")]
    for k in keys:
        m, s = summarize(res, k)
        print(f"{a.task} {a.name or spec} {k}: {m:.4f} +- {s:.4f}  (seeds {[r['seed'] for r in res]})")
    print(json.dumps(res))


def cmd_baseline(a):
    cfg = json.loads(Path(a.config).read_text())
    w, out = ex.World(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"phase": a.phase, "commit": sha(), "config": cfg}
    s3 = ex.predict_st3(w, cfg["st3"], a.phase)
    submission.write_zip(out / f"st3_{a.phase}.zip", {"predictions.csv": s3})
    s2 = ex.predict_st2(w, cfg["st2"], a.phase)
    submission.write_zip(out / f"st2_{a.phase}.zip", {"predictions.csv": s2})
    inp, text, mm = ex.predict_st1(w, cfg["st1_text"], cfg["st1_mm"], a.phase)
    import pandas as pd
    submission.write_zip(out / f"st1_{a.phase}.zip", {
        "predictions_text.csv": pd.DataFrame({"id": inp["id"], "label": text}),
        "predictions_multimodal.csv": pd.DataFrame({"id": inp["id"], "label": mm})})
    problems = {t: submission.validate_zip(out / f"{t}_{a.phase}.zip", t, a.phase) for t in ("st1", "st2", "st3")}
    report["zip_problems"] = problems
    if a.phase == "dev":
        report["st3"] = ex.dev_st3(w, cfg["st3"])
        report["st2"] = ex.dev_st2(w, cfg["st2"])
        v = list(report["st2"]["logloss_by_seed"].values())
        report["st2"].update(logloss_mean=float(np.mean(v)), logloss_sd=float(np.std(v, ddof=1)))
        report["st1"] = ex.score_st1_dev(inp, text, mm)
    (out / f"report_{a.phase}.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    if any(problems.values()):
        raise SystemExit("invalid submission zip(s)")


def cmd_reference(a):
    w = ex.World()
    res = ex.reference_dev(w)
    res["st1_starter_kit_svm"] = ex.starter_st1(w)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "reference_dev.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    c = sp.add_parser("cv")
    c.add_argument("--task", required=True, choices=["st1", "st2", "st3"])
    c.add_argument("--spec", required=True)
    c.add_argument("--name", default="")
    c.set_defaults(fn=cmd_cv)
    b = sp.add_parser("baseline")
    b.add_argument("--config", default="configs/C0_floor.json")
    b.add_argument("--phase", default="dev", choices=["dev", "test"])
    b.add_argument("--out", default="outputs")
    b.set_defaults(fn=cmd_baseline)
    r = sp.add_parser("reference")
    r.add_argument("--out", default="outputs")
    r.set_defaults(fn=cmd_reference)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
