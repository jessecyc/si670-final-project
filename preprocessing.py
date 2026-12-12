"""Build the train / val / test files from the raw Arena votes.

    python preprocessing.py

Steps:
1. read the raw parquet files (downloaded from Hugging Face on the first run)
2. keep first-turn, single-turn, text-only votes with a valid winner
3. add provider / tier / reasoning / open-weight from model_attributes.csv
4. embed every prompt and group prompts that are the same or nearly the same
5. random split into train / val / test, stratified by label, each prompt group in one part
6. add an A/B-swapped copy of every training vote (not for val or test)
7. build the feat_* columns shared by all models

Writes train.parquet, val.parquet, test.parquet, embeddings.npz and split_summary.json to
data/processed/.
"""
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold

from common import (ATTRIBUTES, CATEGORIES, CATEGORY_COLUMNS, CLASS_NAMES, DATA_DIR, RAW_DIR, ROOT, SEED,
                    swap_sides)
from embeddings import prompt_vectors

DATASET = "lmarena-ai/arena-human-preference-140k"
DATASET_REVISION = "6322995ab34d7c2693e3f47dd13fa5caa0789a74"  # pinned

# test = 1 fold of 7 (14%), val = 1 fold of 8 of the rest (11%), train = 75%
TEST_FOLDS = 7
VAL_FOLDS = 8
# prompts with embedding cosine similarity >= this count as the same prompt
NEAR_DUPLICATE = 0.95

N_LANGUAGES = 10  # top training languages get their own feature, the rest are "other"

WINNER_TO_LABEL = {"model_a": 0, "model_b": 1, "tie": 2, "both_bad": 2}

RAW_COLUMNS = ["id", "model_a", "model_b", "winner", "evaluation_order",
               "conversation_a", "conversation_b", "category_tag", "language", "is_code", "timestamp"]


def download_raw():
    from huggingface_hub import snapshot_download

    print(f"downloading {DATASET} (about 1.6 GB) ...")
    snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION,
                      local_dir=RAW_DIR, allow_patterns=["data/*.parquet"])


def user_turns(conversation):
    """Text of each user message, and whether any of them had an image."""
    texts, has_image = [], False
    for message in conversation:
        if message["role"] != "user":
            continue
        parts = message["content"] or []
        texts.append("\n".join(p["text"] or "" for p in parts if p["type"] == "text"))
        has_image = has_image or any(p["type"] != "text" or p["image"] for p in parts)
    return texts, has_image


def parse_vote(r):
    turns_a, image_a = user_turns(r["conversation_a"])
    turns_b, image_b = user_turns(r["conversation_b"])
    tags = r["category_tag"] or {}
    row = {
        "row_id": r["id"],
        "timestamp": r["timestamp"],
        "evaluation_order": r["evaluation_order"],
        "model_a": r["model_a"],
        "model_b": r["model_b"],
        "winner": r["winner"],
        "prompt": turns_a[0].replace("\r\n", "\n").replace("\r", "\n") if turns_a else "",
        "n_user_turns": max(len(turns_a), len(turns_b)),
        "has_image": image_a or image_b,
        "same_prompt": turns_a == turns_b,
        "language": r["language"] or "unknown",
        "is_code": bool(r["is_code"]),
    }
    for col, (group, key) in CATEGORIES.items():
        row[col] = bool((tags.get(group) or {}).get(key, False))
    return row


def read_raw():
    files = sorted(RAW_DIR.glob("data/*.parquet"))
    if not files:
        download_raw()
        files = sorted(RAW_DIR.glob("data/*.parquet"))
    rows = []
    for path in files:
        # read in batches, the conversations hold the full answers and are large
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=RAW_COLUMNS):
            rows.extend(parse_vote(r) for r in batch.to_pylist())
        print(f"read {path.name}")
    raw = pd.DataFrame(rows)
    # timestamps are UTC but stored without a time zone
    raw["timestamp"] = pd.to_datetime(raw["timestamp"]).dt.tz_localize("UTC")
    return raw


def clean(raw):
    """Apply the filters in order and count how many votes each one removes."""
    rules = [
        # we only model the first vote of a session, after a single user turn
        ("follow-up turn in a session (evaluation_order > 1)", raw["evaluation_order"] != 1),
        ("more than one user turn", raw["n_user_turns"] != 1),
        ("prompt includes an image", raw["has_image"]),
        ("the two sides saw different prompts", ~raw["same_prompt"]),
        ("empty prompt", raw["prompt"].str.strip() == ""),
        ("unrecognized winner", ~raw["winner"].isin(WINNER_TO_LABEL)),
        ("same model on both sides", raw["model_a"] == raw["model_b"]),
        ("duplicate vote id", raw["row_id"].duplicated()),
    ]
    keep = pd.Series(True, index=raw.index)
    removed = {}
    for reason, drop in rules:
        removed[reason] = int((keep & drop).sum())
        keep &= ~drop
    votes = raw[keep].drop(columns=["evaluation_order", "n_user_turns", "has_image", "same_prompt"])
    votes = votes.reset_index(drop=True)
    votes["label"] = votes["winner"].map(WINNER_TO_LABEL)
    votes["prompt_chars"] = votes["prompt"].str.len()
    return votes, removed


def add_attributes(votes):
    catalog = pd.read_csv(ROOT / "model_attributes.csv", dtype=str, keep_default_na=False)
    catalog = catalog.set_index("model")
    missing = sorted((set(votes["model_a"]) | set(votes["model_b"])) - set(catalog.index))
    if missing:
        raise ValueError(f"add these models to model_attributes.csv first: {missing}")
    for side in ["a", "b"]:
        for attr in ATTRIBUTES:
            votes[f"{attr}_{side}"] = votes[f"model_{side}"].map(catalog[attr])
    # one-hot levels come from the csv, not from the data
    levels = {attr: sorted(catalog[attr].unique()) for attr in ATTRIBUTES}
    return votes, levels


def identity_columns(models):
    """Feature-name stem per model, e.g. 'gpt-4.1-2025-04-14' -> 'model_gpt_4_1_2025_04_14'."""
    stems = {m: "model_" + re.sub(r"[^0-9a-zA-Z]+", "_", m).strip("_") for m in sorted(models)}
    if len(set(stems.values())) != len(stems):
        raise ValueError("two model names collapse to the same feature name")
    return stems


def build_features(df, levels, identity, languages, length_mean, length_std):
    """The tabular features. Everything here is known before either model answers."""
    feats = {}
    for side in ["a", "b"]:
        for model, stem in identity.items():
            feats[f"feat_{stem}_{side}"] = df[f"model_{side}"] == model
        for attr in ATTRIBUTES:
            for value in levels[attr]:
                feats[f"feat_{attr}_{value}_{side}"] = df[f"{attr}_{side}"] == value
    feats["feat_same_provider"] = df["provider_a"] == df["provider_b"]
    feats["feat_same_tier"] = (df["tier_a"] == df["tier_b"]) & (df["tier_a"] != "unknown")
    for col in CATEGORY_COLUMNS:
        feats[f"feat_{col}"] = df[col]
    # is_code is left out on purpose: the Arena sets it from the whole conversation including
    # the answers, so it is not known in advance (see eda.ipynb, section 7)
    for lang in languages + ["other"]:
        feats[f"feat_lang_{lang}"] = df["language_group"] == lang
    # standardized with the training mean and sd
    feats["feat_log_prompt_chars"] = (np.log1p(df["prompt_chars"]) - length_mean) / length_std
    return pd.DataFrame(feats, index=df.index).astype("float32")


def prompt_key(prompts):
    """Lower-cased prompt with whitespace collapsed."""
    return prompts.str.split().str.join(" ").str.lower()


def prompt_groups(votes, vectors):
    """Group id per vote. Votes on the same or nearly the same prompt get the same id.

    Two prompts are linked if their cosine similarity is at least NEAR_DUPLICATE or if they have
    the same prompt_key. Groups are the connected components (union-find).
    """
    first = ~votes["prompt"].duplicated().to_numpy()  # one row per distinct text
    texts = votes["prompt"][first]
    unit = vectors[first] / np.linalg.norm(vectors[first], axis=1, keepdims=True)
    parent = np.arange(len(unit))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        if root(a) != root(b):
            parent[root(b)] = root(a)

    # same text up to case and spacing (the embeddings can differ slightly, the tokenizer is cased)
    same_key = pd.Series(np.arange(len(unit))).groupby(prompt_key(texts).to_numpy())
    for members in same_key.agg(list):
        for other in members[1:]:
            join(members[0], other)
    # similarity in chunks of 2000 rows so the matrix fits in memory
    for start in range(0, len(unit), 2000):
        rows, cols = np.nonzero(unit[start:start + 2000] @ unit.T >= NEAR_DUPLICATE)
        for a, b in zip(rows + start, cols):
            if a < b:
                join(a, b)
    group_of_text = pd.Series([root(i) for i in range(len(unit))], index=texts.to_numpy())
    return group_of_text[votes["prompt"].to_numpy()].to_numpy()


def one_fold(votes, n_folds):
    """Boolean mask of one random fold, stratified by label and with prompt groups kept together."""
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    _, held_out = next(folds.split(votes, votes["label"], groups=votes["prompt_group"]))
    mask = np.zeros(len(votes), dtype=bool)
    mask[held_out] = True
    return mask


def main():
    raw = read_raw()
    votes, removed = clean(raw)
    del raw
    votes, levels = add_attributes(votes)
    votes = votes.sort_values(["timestamp", "row_id"]).reset_index(drop=True)
    votes["swapped"] = False

    # random split, each prompt group stays in one part
    votes["prompt_group"] = prompt_groups(votes, prompt_vectors(votes))
    in_test = one_fold(votes, TEST_FOLDS)
    test, rest = votes[in_test].copy(), votes[~in_test].reset_index(drop=True)
    in_val = one_fold(rest, VAL_FOLDS)
    val, train = rest[in_val].copy(), rest[~in_val].copy()

    # anything that is fitted (language list, length scaling) uses training votes only
    languages = train["language"].value_counts().index[:N_LANGUAGES].tolist()
    log_chars = np.log1p(train["prompt_chars"])
    length_mean, length_std = float(log_chars.mean()), float(log_chars.std())

    # flags for the evaluation breakdowns. val is predicted by a model fitted on train,
    # test by the final model fitted on train + val
    for df, fitted_on in [(val, [train]), (test, [train, val])]:
        seen_models = set().union(*(set(d["model_a"]) | set(d["model_b"]) for d in fitted_on))
        seen_prompts = set().union(*(set(d["prompt_group"]) for d in fitted_on))
        df["new_model"] = ~df["model_a"].isin(seen_models) | ~df["model_b"].isin(seen_models)
        df["prompt_in_train"] = df["prompt_group"].isin(seen_prompts)

    # identity columns for every model in train or val (the refit uses both)
    identity = identity_columns(set(train["model_a"]) | set(train["model_b"])
                                | set(val["model_a"]) | set(val["model_b"]))

    train = pd.concat([train, swap_sides(train)], ignore_index=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset": DATASET, "dataset_revision": DATASET_REVISION,
        "raw_votes": int(sum(removed.values()) + len(votes)),
        "removed": removed, "kept_votes": len(votes),
        "split": {"kind": "random, stratified by label, grouped by near-duplicate prompt", "seed": SEED,
                  "test_folds": TEST_FOLDS, "val_folds": VAL_FOLDS, "near_duplicate_similarity": NEAR_DUPLICATE,
                  "prompt_groups": int(votes["prompt_group"].nunique()),
                  "votes_sharing_a_group": int(votes["prompt_group"].duplicated(keep=False).sum())},
        "language_groups": languages + ["other"],
        "log_prompt_chars_mean": length_mean, "log_prompt_chars_sd": length_std,
        "identity_models": list(identity),
        "splits": {},
    }
    for name, df in [("train", train), ("val", val), ("test", test)]:
        df["language_group"] = df["language"].where(df["language"].isin(languages), "other")
        features = build_features(df, levels, identity, languages, length_mean, length_std)
        df = pd.concat([df, features], axis=1)
        df.to_parquet(DATA_DIR / f"{name}.parquet", index=False)

        original = df[~df["swapped"]]
        info = {
            "votes": len(original), "rows": len(df),
            "first_vote": str(original["timestamp"].min()), "last_vote": str(original["timestamp"].max()),
            "class_share": dict(zip(CLASS_NAMES, np.bincount(original["label"], minlength=3) / len(original))),
        }
        if name != "train":
            info["votes_with_new_model"] = int(df["new_model"].sum())
            info["votes_with_prompt_seen_in_train"] = int(df["prompt_in_train"].sum())
        summary["splits"][name] = info
        print(f"{name}: {info['votes']:,} votes ({len(df):,} rows) "
              f"{info['first_vote'][:10]} to {info['last_vote'][:10]}")
    summary["feature_columns"] = features.columns.tolist()

    with open(DATA_DIR / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"raw votes: {summary['raw_votes']:,}, kept: {len(votes):,}")
    for reason, n in removed.items():
        print(f"  removed {n:>6,}  {reason}")
    print(f"{len(summary['feature_columns'])} feature columns; files in {DATA_DIR}")


if __name__ == "__main__":
    main()
