"""Load ArtEmotion-28 annotations and derive per-(painting, language) shares.

The task repo is cloned (git-ignored) under data/task-repo; override with
ARTEMOTION_DATA. Identify a painting by `painting`, never by `image_id`.
"""
import os
from pathlib import Path

import pandas as pd

POSITIVE = ("amusement", "awe", "contentment", "excitement")
NEGATIVE = ("anger", "disgust", "fear", "sadness")
EMOTIONS = ["amusement", "anger", "awe", "contentment", "disgust", "excitement", "fear", "sadness"]
MIN_ANNOTATORS = 5
SEEDS = (42, 123, 2024)  # exploration seeds (PROTOCOL.md)


def root():
    return Path(os.environ.get("ARTEMOTION_DATA", Path(__file__).resolve().parents[2] / "data" / "task-repo"))


def load_annotations():
    """All annotations, cleaned. `emotion` may still hold 'something else'/'other'."""
    df = pd.read_csv(root() / "annotations" / "artelingo28_train_val.csv")
    for col in ("language", "emotion", "image_name", "painting"):
        df[col] = df[col].str.strip()
    df["emotion"] = df["emotion"].str.lower()
    df["language"] = df["language"].replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    return df


def st1_rows(df):
    """Rows with one of the eight ST1 emotions (160,504 in the full release)."""
    return df[df["emotion"].isin(EMOTIONS)].reset_index(drop=True)


def pair_shares(df):
    """One row per (painting, language) with >= 5 binary annotators: k positive of n, p = k/n."""
    b = df[df["emotion"].isin(POSITIVE + NEGATIVE)]
    g = (b.assign(pos=b["emotion"].isin(POSITIVE).astype(int))
          .groupby(["painting", "language"])["pos"].agg(k="sum", n="size").reset_index())
    g = g[g["n"] >= MIN_ANNOTATORS].reset_index(drop=True)
    return g.assign(p=g["k"] / g["n"])


def image_of(df):
    """painting -> image path relative to images/."""
    return df.groupby("painting")["image_name"].first()


def phase_input(phase, name):
    return pd.read_csv(root() / "phase_inputs" / phase / f"{name}_test.csv")
