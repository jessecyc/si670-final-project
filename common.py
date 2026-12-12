"""Shared constants and helpers.

Everything that has to be the same for all models is here: paths, label order, the model
selection rule, the tie rule and the format of the prediction files.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "processed"
PRED_DIR = ROOT / "predictions"
OUTPUT_DIR = ROOT / "outputs"
HF_CACHE = ROOT / ".si670-hf-cache" / "hub"

SEED = 670

# 0 = model A preferred, 1 = model B preferred, 2 = tie (includes "both bad")
LABELS = [0, 1, 2]
CLASS_NAMES = ["A", "B", "tie"]
PROB_COLUMNS = ["p_a", "p_b", "p_tie"]

# Arena task tags: our column name -> (group, key) in the raw category_tag dict
CATEGORIES = {
    "cat_creative_writing": ("creative_writing_v0.1", "creative_writing"),
    "cat_complexity": ("criteria_v0.1", "complexity"),
    "cat_creativity": ("criteria_v0.1", "creativity"),
    "cat_domain_knowledge": ("criteria_v0.1", "domain_knowledge"),
    "cat_problem_solving": ("criteria_v0.1", "problem_solving"),
    "cat_real_world": ("criteria_v0.1", "real_world"),
    "cat_specificity": ("criteria_v0.1", "specificity"),
    "cat_technical_accuracy": ("criteria_v0.1", "technical_accuracy"),
    "cat_instruction_following": ("if_v0.1", "if"),
    "cat_math": ("math_v0.1", "math"),
}
CATEGORY_COLUMNS = list(CATEGORIES)

ATTRIBUTES = ["provider", "tier", "reasoning", "open_weight"]


def pretrained_path(checkpoint, revision, files):
    """Download (once) the given files of a pinned Hugging Face checkpoint and return the local folder."""
    from huggingface_hub import snapshot_download

    return snapshot_download(checkpoint, revision=revision, cache_dir=HF_CACHE, allow_patterns=files)


def swap_sides(df):
    """Mirror every vote: *_a and *_b columns trade places and the A/B labels flip."""
    swapped = df.copy()
    for col in df.columns:
        if col.endswith("_a"):
            twin = col[:-2] + "_b"
            swapped[col] = df[twin].to_numpy()
            swapped[twin] = df[col].to_numpy()
    swapped["label"] = df["label"].map({0: 1, 1: 0, 2: 2})
    swapped["winner"] = df["winner"].replace({"model_a": "model_b", "model_b": "model_a"})
    swapped["swapped"] = True
    return swapped


def load_split(split, mirrored=True):
    """Load 'train', 'val', 'test' or 'trainval' (train + val, used for the final refit).

    train has every vote twice, as shown and mirrored (swapped=True). Use mirrored=False to get
    each vote once, for models that are symmetric in A and B anyway.
    """
    if split == "trainval":
        val = load_split("val").drop(columns=["new_model", "prompt_in_train"])
        df = pd.concat([load_split("train"), val, swap_sides(val)], ignore_index=True)
    else:
        path = DATA_DIR / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run preprocessing.py first")
        df = pd.read_parquet(path)
    return df if mirrored else df[~df["swapped"]].reset_index(drop=True)


def feature_columns(df):
    return [c for c in df.columns if c.startswith("feat_")]


def feature_groups(columns):
    """Split feature columns into (side A, side B, shared), with side B in the same order as side A."""
    side_a = [c for c in columns if c.endswith("_a") and c[:-2] + "_b" in columns]
    side_b = [c[:-2] + "_b" for c in side_a]
    shared = [c for c in columns if c not in side_a and c not in side_b]
    return side_a, side_b, shared


def load_embeddings(df):
    """Sentence embeddings for the rows of df, matched by row_id."""
    path = DATA_DIR / "embeddings.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run preprocessing.py first")
    saved = np.load(path)
    position = pd.Series(np.arange(len(saved["row_id"])), index=saved["row_id"])
    wanted = df["row_id"].to_numpy(dtype=str)
    if not pd.Index(wanted).isin(position.index).all():
        raise ValueError("embeddings are out of date - rerun preprocessing.py")
    return saved["embedding"][position[wanted].to_numpy()]


# candidate tie weights, 1.0 = plain argmax
TIE_WEIGHTS = np.round(np.arange(0.5, 3.001, 0.01), 2)


def predict_labels(probs, tie_weight=1.0):
    """Predict a tie when tie_weight * p_tie beats both sides, otherwise the more likely side.

    With calibrated probabilities the plain argmax rarely predicts a tie (6-11% of the votes for
    our models, against 27% true ties), which hurts macro-F1. tie_weight > 1 moves the threshold
    without changing the probabilities.
    """
    probs = np.asarray(probs)
    side = np.where(probs[:, 0] >= probs[:, 1], 0, 1)
    return np.where(tie_weight * probs[:, 2] > probs[:, :2].max(axis=1), 2, side)


def macro_f1(y_true, y_pred):
    # same number as sklearn's f1_score(average="macro"); written out because the bootstrap calls it thousands of times
    counts = np.bincount(np.asarray(y_true) * 3 + np.asarray(y_pred), minlength=9).reshape(3, 3)
    tp = np.diag(counts)
    precision = tp / np.maximum(counts.sum(axis=0), 1)
    recall = tp / np.maximum(counts.sum(axis=1), 1)
    return float((2 * precision * recall / np.maximum(precision + recall, 1e-12)).mean())


def fit_tie_weight(y_true, probs):
    """Tie weight with the best smoothed macro-F1 on validation predictions."""
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    curve = np.array([macro_f1(y_true, predict_labels(probs, w)) for w in TIE_WEIGHTS])
    # macro-F1 is jumpy, so average over 11 neighbouring weights before taking the max. mode="same"
    # pads with zeros, so the five weights at each end cannot win; ours are all between 1.3 and 1.5
    smooth = np.convolve(curve, np.ones(11) / 11, mode="same")
    return float(TIE_WEIGHTS[int(np.argmax(smooth))])


def ab_correct(y_true, probs):
    """(was the more likely side the winner, does the vote have a winner), one entry per vote."""
    y_true = np.asarray(y_true)
    picked = np.where(probs[:, 0] >= probs[:, 1], 0, 1)
    return picked == y_true, y_true < 2


def score(y_true, probs, tie_weight=1.0):
    """Log loss, macro-F1, accuracy and A-vs-B accuracy (on votes with a winner)."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)  # float32 softmax rows are off by ~1e-7
    pred = predict_labels(probs, tie_weight)
    correct, decisive = ab_correct(y_true, probs)
    return {
        "log_loss": float(log_loss(y_true, probs, labels=LABELS)),
        "macro_f1": macro_f1(y_true, pred),
        "accuracy": float((pred == y_true).mean()),
        "ab_accuracy": float(correct[decisive].mean()) if decisive.any() else float("nan"),
    }


def is_better(new, best):
    """Selection rule for settings and epochs: lower validation log loss wins."""
    return best is None or new["log_loss"] < best["log_loss"]


def sample_settings(space, n=None):
    """All combinations of `space` (n=None), or n random ones drawn with the fixed seed."""
    from sklearn.model_selection import ParameterGrid, ParameterSampler

    grid = list(ParameterGrid(space))
    if n is None or n >= len(grid):
        return grid
    return list(ParameterSampler(space, n_iter=n, random_state=SEED))


def output_dir(model_name):
    out_dir = OUTPUT_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_predictions(model_name, split, df, probs, folder=PRED_DIR):
    """Write <folder>/<model_name>_<split>.csv with row_id, p_a, p_b, p_tie.

    evaluation.py only reads these files. Extra runs (other seeds, ablations) go to
    outputs/<model>/runs/ through `folder`.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (len(df), len(LABELS)):
        raise ValueError(f"expected {len(df)} x {len(LABELS)} probabilities, got {probs.shape}")
    if not np.allclose(probs.sum(axis=1), 1, atol=1e-4):
        raise ValueError("every row of probabilities has to sum to 1")
    out = pd.DataFrame(probs, columns=PROB_COLUMNS)
    out.insert(0, "row_id", df["row_id"].to_numpy())
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{model_name}_{split}.csv"
    out.to_csv(path, index=False)
    print(f"saved {path}")
    return path
