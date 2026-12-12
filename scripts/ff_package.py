#!/usr/bin/env python3
"""Package and validate a final-fit submission zip LOCALLY (no model, no inference, no download; seconds).

    python3 scripts/ff_package.py --result <ff_test_s8.zip | ff_test_s8_FAILED.zip | dir | st1_test.zip> --task st1 \
        [--phase test] [--out outputs/submissions]

1. Finds `submission/<task>_<phase>.zip` inside the Kaggle result zip (or takes a submission zip / directory directly)
   and the session report (report_ff_*.json: system used, fallback, gates).
2. Validates it with artemotion.submission.validate_zip against data/task-repo/phase_inputs/<phase>/<task>_test.csv
   (on release day first run `git -C data/task-repo pull` so the test file is there).
3. Checks the layout (exactly the required files at the zip root, nothing else), row counts, label shares (ST1),
   p range (ST2/ST3), and for ST1 the gold-free decoy checks (text agreement on real/decoy pairs >= .99, the
   multimodal run must change some labels across pairs).
4. Copies the zip to <out>/<task>_<phase>_<UTC date>.zip, prints its sha256 and the Codabench competition URL.
Exit code 0 only when every check passes. Uploading stays a manual owner step (3/day, 5 total; only the final counts).
"""
import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from artemotion import data, ff, submission  # noqa: E402

URL = {"st1": "https://www.codabench.org/competitions/18466/", "st2": "https://www.codabench.org/competitions/18467/",
       "st3": "https://www.codabench.org/competitions/18468/"}


def find(result, task, phase):
    """(submission zip bytes, report dict or None) from a Kaggle result zip, a directory or a submission zip."""
    result = Path(result)
    names = [f"submission/{task}_{phase}.zip", f"submission/{task}_{phase}_ffdry.zip"]
    if result.is_dir():
        sub = next((result / n for n in names if (result / n).exists()), None)
        rep = next(iter(sorted(result.glob("report_ff_*.json"))), None)
        return (sub.read_bytes() if sub else None), (json.loads(rep.read_text()) if rep else None)
    with zipfile.ZipFile(result) as z:
        members = z.namelist()
        hit = next((n for n in names if n in members), None)
        if hit is None and set(members) <= set(submission.SPEC[task][0]):
            return result.read_bytes(), None          # already the submission zip itself
        rep = next((n for n in members if n.startswith("report_ff_") and n.endswith(".json")), None)
        return (z.read(hit) if hit else None), (json.loads(z.read(rep)) if rep else None)


def check(blob, task, phase):
    files = submission.SPEC[task][0]
    out = {"problems": []}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        out["members"] = z.namelist()
        frames = {n: pd.read_csv(z.open(n)) for n in z.namelist() if n.endswith(".csv")}
    tmp = ROOT / "outputs" / ".ff_package_tmp.zip"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(blob)
    try:
        out["problems"] += submission.validate_zip(tmp, task, phase)
    finally:
        tmp.unlink()
    if sorted(out["members"]) != sorted(files):
        out["problems"].append(f"members {out['members']} != {files}")
        return out
    inp = data.phase_input(phase, task)
    out["input_rows"] = len(inp)
    if task == "st1":
        t, m = frames["predictions_text.csv"], frames["predictions_multimodal.csv"]
        j = inp.rename(columns={"image": "image_name"}).merge(t.rename(columns={"label": "text"}), on="id") \
            .merge(m.rename(columns={"label": "mm"}), on="id")
        out["pairs"] = ff.pair_checks(j, j["text"], j["mm"])
        if (out["pairs"]["text_agreement"] or 0) < 0.99:
            out["problems"].append(f"text run agreement on real/decoy pairs {out['pairs']['text_agreement']} < .99")
        if not (out["pairs"]["mm_differs_share"] or 0) > 0:
            out["problems"].append("multimodal run never changes a label across a real/decoy pair (ignores the image?)")
        for n, f in (("text", t), ("mm", m)):
            sh = f["label"].value_counts(normalize=True)
            out[f"label_share_{n}"] = sh.round(3).to_dict()
            if sh.max() > 0.8 or len(sh) < 4:
                out["problems"].append(f"{n} run looks collapsed: {sh.round(3).to_dict()}")
    else:
        p = frames["predictions.csv"]["p_positive"]
        out["p_range"] = [float(p.min()), float(p.max())]
        if p.nunique() < 2:
            out["problems"].append("constant p_positive")
    return out


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--result", required=True)
    a.add_argument("--task", required=True, choices=["st1", "st2", "st3"])
    a.add_argument("--phase", default="test", choices=["dev", "test"])
    a.add_argument("--out", default=str(ROOT / "outputs" / "submissions"))
    x = a.parse_args(argv)
    blob, rep = find(x.result, x.task, x.phase)
    if blob is None:
        print(f"FAIL: no submission/{x.task}_{x.phase}.zip in {x.result}")
        return 2
    res = check(blob, x.task, x.phase)
    if rep:
        res["session_report"] = {k: rep.get(k) for k in ("sha", "system", "seeds_used", "fallback", "gates", "zip_problems")
                                 if k in rep}
        if rep.get("fallback"):
            res["problems"].append(f"session used the fallback system {rep.get('system')} (pre-registered; owner decides)")
    print(json.dumps(res, indent=1, default=str))
    if res["problems"]:
        print("FAIL:", *res["problems"], sep="\n  ")
        return 1
    dest = Path(x.out) / f"{x.task}_{x.phase}_{time.strftime('%Y%m%d', time.gmtime())}.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    print(f"OK {dest}  sha256 {hashlib.sha256(blob).hexdigest()}  -> upload by hand to {URL[x.task]} "
          f"(evaluation: 3/day, 5 total, only the final submission counts)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
