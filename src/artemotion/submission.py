"""Write and validate Codabench submission zips (layout from the task README, 'Submission format')."""
import zipfile

import numpy as np
import pandas as pd

from .data import EMOTIONS, phase_input

SPEC = {
    "st1": (["predictions_text.csv", "predictions_multimodal.csv"], ["id", "label"], ["id"]),
    "st2": (["predictions.csv"], ["painting", "source_language", "target_language", "p_positive"],
            ["painting", "source_language", "target_language"]),
    "st3": (["predictions.csv"], ["painting", "language", "p_positive"], ["painting", "language"]),
}


def write_zip(path, frames):
    """frames: {filename: DataFrame}. Files go at the zip top level, nothing else is added."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, f in frames.items():
            z.writestr(name, f.to_csv(index=False))


def validate_zip(path, task, phase="dev", expected=None):
    """Return a list of problems (empty = valid). `expected` overrides the phase input file (tests)."""
    files, header, key = SPEC[task]
    exp = phase_input(phase, task) if expected is None else expected
    problems = []
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(files):
            return [f"zip must contain exactly {files} at top level, got {z.namelist()}"]
        for name in files:
            with z.open(name) as h:
                df = pd.read_csv(h)
            if list(df.columns) != header:
                problems.append(f"{name}: header {list(df.columns)} != {header}")
                continue
            if df.duplicated(key).any():
                problems.append(f"{name}: duplicate keys")
            merged = exp[key].merge(df[key].drop_duplicates(), on=key, how="outer", indicator=True)
            if (merged["_merge"] != "both").any():
                problems.append(f"{name}: ids differ from the {phase} input file ({(merged['_merge'] != 'both').sum()} rows)")
            if task == "st1":
                bad = ~df["label"].isin(EMOTIONS)
                if bad.any():
                    problems.append(f"{name}: {bad.sum()} labels outside the eight emotions")
            elif not np.isfinite(df["p_positive"]).all() or not df["p_positive"].between(0, 1).all():
                problems.append(f"{name}: p_positive outside [0, 1] or not finite")
    return problems
