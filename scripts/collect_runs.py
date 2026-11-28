"""Turn outputs/cv/*.log (last JSON line) and outputs/baseline/report_dev.json into runs.csv rows.

    python3 scripts/collect_runs.py CYCLE COMMIT   # appends; rerun only after deleting the old rows
"""
import csv
import json
import sys
import time
from pathlib import Path

cycle, commit = sys.argv[1], sys.argv[2]
root = Path(__file__).resolve().parents[1]
rows = []
for log in sorted((root / "outputs" / "cv").glob("*.log")):
    res = json.loads(log.read_text().strip().splitlines()[-1])
    for r in res:
        for k, v in r.items():
            if k == "seed" or k.startswith("decoy_real") or k.startswith("decoy_wrong"):
                continue
            rows.append((log.stem, r["seed"], "cv5-train", k, v, "grouped CV by painting, 5 folds"))
rep = json.loads((root / "outputs" / "baseline" / "report_dev.json").read_text())
for task, d in rep.items():
    if task not in ("st1", "st2", "st3"):
        continue
    for k, v in d.items():
        if k == "logloss_by_seed":
            rows += [(f"{cycle}_floor_{task}", int(s), "dev", "logloss", x, "official dev, train-only fit") for s, x in v.items()]
        elif isinstance(v, float):
            rows.append((f"{cycle}_floor_{task}", "det", "dev", k, v, "official dev, deterministic fit"))
path = root / "runs.csv"
with open(path, "a", newline="") as h:
    w = csv.writer(h)
    for variant, seed, split, metric, value, note in rows:
        w.writerow([f"{cycle}-{variant}-{metric}-{seed}", time.strftime("%Y-%m-%d"), commit, cycle, variant, seed,
                    split, "", metric, f"{value:.5g}", 0, note, ""])
print(len(rows), "rows ->", path)
