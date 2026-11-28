"""Score a dev prediction CSV (or zip member) against the val gold.

    python -m artemotion.score st3 path/to/predictions.csv
"""
import sys

import pandas as pd

from . import experiments as ex, metrics


def main(task, path):
    w = ex.World()
    pred = pd.read_csv(path)
    if task == "st3":
        va = w.shares[w.shares["split"] == "val"]
        m = va.merge(pred, on=["painting", "language"])
        assert len(m) == len(pred), "predictions do not match the val pairs"
        return {"contrast": metrics.st3_contrast(m, m["p_positive"]), "logloss": metrics.st3_logloss(m, m["p_positive"])}
    if task == "st2":
        d = ex.dev_st2_frame(w).merge(pred, on=["painting", "source_language", "target_language"])
        return {"logloss": metrics.st2_score(d, d["p_positive"])}
    raise SystemExit("ST1 official baseline needs a GPU; score with baselines/st1/summarize.py")


if __name__ == "__main__":
    print(main(sys.argv[1], sys.argv[2]))
