"""Evaluation shared by all models.

In a model notebook, after common.save_predictions(...) has written the val and test files:

    import evaluation as ev
    ev.report("LightGBM", "test")     # one model in detail
    ev.compare("test")                # all models with predictions, plus the two baselines

Everything is computed the same way for every model: log loss (also split into a tie part and
a winner part), macro-F1 and accuracy with a tie threshold fitted on validation, A-vs-B
accuracy, paired bootstrap intervals, calibration, subgroups and the routing simulation.
Tables and plots are shown in the notebook, nothing is written to disk.
"""
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from common import (CATEGORY_COLUMNS, CLASS_NAMES, LABELS, OUTPUT_DIR, PRED_DIR, PROB_COLUMNS, SEED, ab_correct,
                    fit_tie_weight, is_better, load_embeddings, load_split, macro_f1, predict_labels, score)

# column order of the bootstrap draws (tie_loss + winner_loss = log_loss)
METRICS = ["macro_f1", "log_loss", "accuracy", "ab_accuracy", "tie_loss", "winner_loss"]
BASELINES = ["Baseline_prior", "Baseline_names"]


@cache
def truth(split):
    return load_split(split)


def read_file(path, split):
    """Probabilities from one prediction file, in the row order of load_split(split)."""
    df = truth(split)
    pred = pd.read_csv(path, dtype={"row_id": str})
    missing = {"row_id", *PROB_COLUMNS} - set(pred.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
    if pred["row_id"].duplicated().any():
        raise ValueError(f"{path.name} has duplicated row_ids")
    if set(pred["row_id"]) != set(df["row_id"]):
        n_missing = len(set(df["row_id"]) - set(pred["row_id"]))
        n_extra = len(set(pred["row_id"]) - set(df["row_id"]))
        raise ValueError(f"{path.name}: {n_missing} rows missing, {n_extra} unknown row_ids. "
                         f"Predict every row of load_split('{split}').")
    probs = pred.set_index("row_id").loc[df["row_id"], PROB_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(1), 1, atol=1e-3):
        raise ValueError(f"{path.name}: probabilities must be finite, non-negative and sum to 1")
    return probs / probs.sum(axis=1, keepdims=True)


def read_predictions(model, split):
    """A model's saved predictions, predictions/<model>_<split>.csv."""
    return read_file(PRED_DIR / f"{model}_{split}.csv", split)


def read_runs(model, split="test", prefix=""):
    """Extra runs of a model (other seeds, ablations) from outputs/<model>/runs/, as {tag: probabilities}."""
    folder = OUTPUT_DIR / model / "runs"
    return {path.stem.removesuffix(f"_{split}"): read_file(path, split)
            for path in sorted(folder.glob(f"{prefix}*_{split}.csv"))}


def available_models(split):
    return sorted(p.stem.removesuffix(f"_{split}") for p in PRED_DIR.glob(f"*_{split}.csv"))


def fit_davidson(frame, penalty):
    """Bradley-Terry with ties (Davidson, 1970), fitted by penalized maximum likelihood.

    Logits are s_a for A, s_b for B and log(nu) + (s_a + s_b) / 2 for a tie. `penalty` is a ridge
    penalty on the strengths, and a model that is not in `frame` gets strength 0.
    Returns a function that maps a data frame of votes to probabilities.
    """
    names = sorted(set(frame["model_a"]) | set(frame["model_b"]))
    position = {name: k for k, name in enumerate(names)}

    def sides(d):
        # the last slot stays at 0 and is used for unseen models
        return (d["model_a"].map(position).fillna(len(names)).to_numpy(int),
                d["model_b"].map(position).fillna(len(names)).to_numpy(int))

    def probabilities(params, a, b):
        strength = np.append(params[:-1], 0.0)
        logits = np.column_stack([strength[a], strength[b], params[-1] + (strength[a] + strength[b]) / 2])
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    a, b = sides(frame)
    y = frame["label"].to_numpy()
    onehot = np.eye(len(LABELS))[y]

    def loss(params):
        p = probabilities(params, a, b)
        error = (p - onehot) / len(y)  # gradient of the mean log loss w.r.t. the three logits
        slots = len(names) + 1
        d_strength = (np.bincount(a, error[:, 0] + error[:, 2] / 2, minlength=slots)
                      + np.bincount(b, error[:, 1] + error[:, 2] / 2, minlength=slots))[:-1]
        value = -np.log(p[np.arange(len(y)), y]).mean() + penalty * (params[:-1] ** 2).sum() / len(y)
        return value, np.append(d_strength + 2 * penalty * params[:-1] / len(y), error[:, 2].sum())

    fitted = minimize(loss, np.zeros(len(names) + 1), jac=True, method="L-BFGS-B").x
    return lambda d: probabilities(fitted, *sides(d))


@cache
def baselines(split):
    """The two baselines for `split`.

    Baseline_prior predicts the class shares of the data it is fitted on. Baseline_names is
    Davidson's model with the penalty chosen on validation. For test both are fitted on
    train + val, like every other model.
    """
    train, val = load_split("train", mirrored=False), truth("val")
    best, best_penalty, chosen = None, None, None
    for penalty in [0.1, 1.0, 10.0]:
        predict = fit_davidson(train, penalty)
        val_scores = score(val["label"], predict(val))
        if is_better(val_scores, best):
            best, best_penalty, chosen = val_scores, penalty, predict
    fitted_on = train
    if split == "test":
        fitted_on = load_split("trainval", mirrored=False)
        chosen = fit_davidson(fitted_on, best_penalty)
    df = truth(split)
    prior = np.bincount(fitted_on["label"], minlength=len(LABELS)) / len(fitted_on)
    return {"Baseline_prior": np.tile(prior, (len(df), 1)), "Baseline_names": chosen(df)}


def collect(split, models=None):
    """Baselines first, then the requested models (default: everything in predictions/)."""
    models = available_models(split) if models is None else models
    return {**baselines(split), **{m: read_predictions(m, split) for m in models}}


def val_predictions(name):
    """A model's validation probabilities (None if it has no validation file)."""
    if name in BASELINES:
        return baselines("val")[name]
    try:
        return read_predictions(name, "val")
    except FileNotFoundError:
        return None


def tie_weights(models):
    """Tie threshold of each model, fitted on its own validation predictions."""
    y = truth("val")["label"].to_numpy()
    weights = {}
    for name in models:
        val_probs = val_predictions(name)
        weights[name] = 1.0 if val_probs is None else fit_tie_weight(y, val_probs)
    return weights


def decompose(y, probs):
    """Split each vote's log loss into a tie part and a winner part (they add up exactly).

    Tie part: binary log loss of p_tie. Winner part: log loss of p_a / (p_a + p_b) on votes with a
    winner, 0 on ties.
    """
    p = np.clip(np.asarray(probs, dtype=float), 1e-15, 1)
    tie = y == 2
    tie_part = -np.log(np.where(tie, p[:, 2], 1 - p[:, 2]))
    winner = p[np.arange(len(y)), np.minimum(y, 1)]
    winner_part = np.where(tie, 0.0, -np.log(winner / (p[:, 0] + p[:, 1])))
    return tie_part, winner_part


def full_score(y, probs, tie_weight=1.0):
    """common.score plus the two parts of the log loss."""
    tie_part, winner_part = decompose(np.asarray(y), probs)
    return {**score(y, probs, tie_weight), "tie_loss": float(tie_part.mean()), "winner_loss": float(winner_part.mean())}


def fit_temperature(probs, y):
    """Temperature T that minimizes the log loss of softmax(log p / T) on (probs, y)."""
    logp = np.log(np.clip(probs, 1e-12, 1))

    def nll(log_t):
        return -np.log(apply_temperature_logp(logp, np.exp(log_t))[np.arange(len(y)), y] + 1e-12).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def apply_temperature_logp(logp, t):
    z = logp / t
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def apply_temperature(probs, t):
    return apply_temperature_logp(np.log(np.clip(probs, 1e-12, 1)), t)


def binned_gap(confidence, correct, bins=10):
    """Average |share correct - mean confidence| over equal-width bins, weighted by bin size."""
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        in_bin = which == b
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return total


def ece(y, probs):
    """Top-label expected calibration error."""
    return binned_gap(probs.max(axis=1), probs.argmax(axis=1) == y)


def tie_ece(y, probs):
    """Calibration error of the tie probability."""
    return binned_gap(probs[:, 2], y == 2)


def bootstrap(y, all_probs, weights, n_boot=1000, groups=None):
    """Paired bootstrap: every model is scored on the same resampled rows.

    With `groups` (one label per row, e.g. the day of the vote) whole groups are resampled.
    """
    rng = np.random.default_rng(SEED)
    members = None if groups is None else [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    pred = {name: predict_labels(p, weights[name]) for name, p in all_probs.items()}
    parts = {name: decompose(y, p) for name, p in all_probs.items()}
    ab_row = {name: ab_correct(y, p)[0] for name, p in all_probs.items()}  # counted on rows with a winner
    decisive = y < 2
    draws = {name: np.zeros((n_boot, len(METRICS))) for name in all_probs}
    for b in range(n_boot):
        if members is None:
            i = rng.integers(0, len(y), len(y))
        else:
            i = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        kept = i[decisive[i]]
        for name in all_probs:
            tie_part, winner_part = parts[name][0][i].mean(), parts[name][1][i].mean()
            draws[name][b] = [macro_f1(y[i], pred[name][i]), tie_part + winner_part,
                              (pred[name][i] == y[i]).mean(), ab_row[name][kept].mean(), tie_part, winner_part]
    return draws


def summary_table(split, all_probs, weights, draws):
    y = truth(split)["label"].to_numpy()
    rows = []
    for name, p in all_probs.items():
        row = {"model": name, **full_score(y, p, weights[name]), "tie_weight": weights[name],
               "ece": ece(y, p), "tie_ece": tie_ece(y, p)}
        for k, metric in enumerate(METRICS):
            row[f"{metric}_low"], row[f"{metric}_high"] = np.percentile(draws[name][:, k], [2.5, 97.5])
        val_probs = val_predictions(name)
        if split == "test" and val_probs is not None:
            t = fit_temperature(val_probs, truth("val")["label"].to_numpy())
            calibrated = apply_temperature(p, t)
            row.update({"temperature": t, "log_loss_calibrated": score(y, calibrated)["log_loss"],
                        "ece_calibrated": ece(y, calibrated)})
        rows.append(row)
    order = ["model", "log_loss", "log_loss_low", "log_loss_high", "tie_loss", "winner_loss",
             "macro_f1", "macro_f1_low", "macro_f1_high", "accuracy", "accuracy_low", "accuracy_high",
             "ab_accuracy", "ab_accuracy_low", "ab_accuracy_high", "tie_weight", "ece", "tie_ece",
             "temperature", "log_loss_calibrated", "ece_calibrated"]
    table = pd.DataFrame(rows)
    return table[[c for c in order if c in table]].sort_values("log_loss", ignore_index=True)


def per_class_table(y, all_probs, weights):
    rows = []
    for name, p in all_probs.items():
        pred = predict_labels(p, weights[name])
        precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
        for k, cls in enumerate(CLASS_NAMES):
            rows.append({"model": name, "class": cls, "precision": precision[k], "recall": recall[k],
                         "f1": f1[k], "support": support[k], "predicted_share": (pred == k).mean()})
    return pd.DataFrame(rows)


def tie_rule_table(split, all_probs, weights):
    """Decisions with the plain argmax and with the tie threshold, on validation and on `split`."""
    rows = []
    for name, p in all_probs.items():
        shown = [(split, p)]
        if split != "val" and val_predictions(name) is not None:
            shown.insert(0, ("val", val_predictions(name)))
        for where, probs in shown:
            y = truth(where)["label"].to_numpy()
            for rule, weight in [("argmax", 1.0), ("threshold", weights[name])]:
                pred = predict_labels(probs, weight)
                precision, recall, _, _ = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
                rows.append({"model": name, "split": where, "rule": rule, "tie_weight": weight,
                             "true_tie_share": (y == 2).mean(), "predicted_tie_share": (pred == 2).mean(),
                             "tie_precision": precision[2], "tie_recall": recall[2],
                             "macro_f1": macro_f1(y, pred), "accuracy": (pred == y).mean()})
    return pd.DataFrame(rows)


def matchup_novelty(split):
    """For every vote of `split`: had the model that predicts it seen this pairing and these models?

    Returns (group, name of the new model or ""). val is predicted by a model fitted on train,
    test by one fitted on train + val.
    """
    df = truth(split)
    earlier = [load_split("train", mirrored=False)] + ([truth("val")] if split == "test" else [])
    earlier = pd.concat(earlier, ignore_index=True)
    seen = set(earlier["model_a"]) | set(earlier["model_b"])
    seen_pairs = set(map(frozenset, zip(earlier["model_a"], earlier["model_b"])))
    a_new, b_new = ~df["model_a"].isin(seen).to_numpy(), ~df["model_b"].isin(seen).to_numpy()
    pair_new = np.array([frozenset(pair) not in seen_pairs for pair in zip(df["model_a"], df["model_b"])])
    group = np.select([a_new & b_new, a_new | b_new, pair_new],
                      ["both models new", "one model new", "known models, new pairing"], "known pairing")
    new_name = np.where(a_new & ~b_new, df["model_a"], np.where(b_new & ~a_new, df["model_b"], ""))
    return group, new_name


@cache
def nearest_training_prompt(split):
    """Cosine similarity between each prompt of `split` and the closest prompt the predicting model was fitted on.

    Fitted on train for val and on train + val for test. Near-duplicates (>= 0.95) are kept in one
    part by preprocessing.py, so the values stay below that.
    """
    def unit(frame):
        vectors = load_embeddings(frame)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    fitted_on = [load_split("train", mirrored=False)] + ([truth("val")] if split == "test" else [])
    known = unit(pd.concat(fitted_on, ignore_index=True))
    return np.concatenate([(part @ known.T).max(axis=1) for part in np.array_split(unit(truth(split)), 14)])


def subgroup_masks(split):
    """(dimension, group, boolean mask) for every breakdown we report.

    new_model, prompt_in_train and matchup only split the votes when the evaluated part has
    models or prompt groups that the training part does not. In our split no vote has a new
    model or a prompt repeated from training, so those two have one group. matchup has one test
    vote outside "known pairing": two known models that never met in the training data.
    """
    df = truth(split)
    yield "all", "all", np.ones(len(df), dtype=bool)
    for col, dim in [("feat_same_provider", "same_provider"), ("new_model", "new_model"),
                     ("prompt_in_train", "prompt_in_train"), ("is_code", "is_code")]:
        values = df[col].astype(bool).to_numpy()
        yield dim, "yes", values
        yield dim, "no", ~values
    group, new_name = matchup_novelty(split)
    for label in ["known pairing", "known models, new pairing", "one model new", "both models new"]:
        yield "matchup", label, group == label
    for name in pd.Series(new_name[new_name != ""]).value_counts().index:
        yield "new_model_name", name, new_name == name
    # task tags overlap, so these groups don't add up to the split size
    for col in CATEGORY_COLUMNS:
        yield "category", col.removeprefix("cat_"), df[col].to_numpy()
    yield "category", "none", ~df[CATEGORY_COLUMNS].any(axis=1).to_numpy()
    for lang in df["language_group"].value_counts().index:
        yield "language", lang, (df["language_group"] == lang).to_numpy()
    bins = pd.cut(df["prompt_chars"], [0, 100, 300, 1000, 3000, np.inf],  # upper edges are included
                  labels=["1-100", "101-300", "301-1,000", "1,001-3,000", "over 3,000"])
    for label in bins.cat.categories:
        yield "prompt_chars", label, (bins == label).to_numpy()
    near = nearest_training_prompt(split)
    for low, high in [(0.0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.0)]:
        yield "nearest_prompt", f"{low:.1f} to {high:.1f}", (near >= low) & (near < high)
    month = df["timestamp"].dt.tz_convert(None).dt.strftime("%B")
    for name in ["April", "May", "June", "July"]:
        yield "month", name, (month == name).to_numpy()


def subgroup_table(split, all_probs, weights):
    y = truth(split)["label"].to_numpy()
    rows = []
    for dim, group, mask in subgroup_masks(split):
        if mask.sum() == 0:
            continue
        for name, p in all_probs.items():
            rows.append({"dimension": dim, "group": group, "model": name, "n": int(mask.sum()),
                         "tie_share": (y[mask] == 2).mean(), **full_score(y[mask], p[mask], weights[name])})
    return pd.DataFrame(rows)


def paired_differences(split, all_probs, weights, draws, reference):
    y = truth(split)["label"].to_numpy()
    ref_point = full_score(y, all_probs[reference], weights[reference])
    rows = []
    for name, p in all_probs.items():
        if name == reference:
            continue
        point = full_score(y, p, weights[name])
        d = draws[name] - draws[reference]
        row = {"model": name, "reference": reference}
        for k, metric in enumerate(METRICS):
            low, high = np.percentile(d[:, k], [2.5, 97.5])
            row.update({f"{metric}_diff": point[metric] - ref_point[metric],
                        f"{metric}_diff_low": low, f"{metric}_diff_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def contrast(split, runs, reference=None, rows=None, n_boot=1000, groups=None):
    """Compare several sets of probabilities on the same votes, with paired bootstrap intervals.

    `runs` maps a label to probabilities for every vote of `split`. Each run is compared with
    `reference`, or with the run before it when reference is None. `rows` (boolean mask) restricts
    the comparison to a subgroup and `groups` is passed on to bootstrap().
    """
    y = truth(split)["label"].to_numpy()
    rows = np.ones(len(y), dtype=bool) if rows is None else rows
    y = y[rows]
    runs = {label: p[rows] for label, p in runs.items()}
    draws = bootstrap(y, runs, dict.fromkeys(runs, 1.0), n_boot, None if groups is None else np.asarray(groups)[rows])
    kept = ["log_loss", "tie_loss", "winner_loss", "ab_accuracy"]
    table, previous = [], None
    for label, p in runs.items():
        point = full_score(y, p)
        row = {"run": label, "n": len(y), **{k: point[k] for k in kept}}
        against = previous if reference is None else reference
        if against is not None and against != label:
            base = full_score(y, runs[against])
            change = draws[label] - draws[against]
            row["compared_with"] = against
            for k in kept:
                low, high = np.percentile(change[:, METRICS.index(k)], [2.5, 97.5])
                row.update({f"{k}_change": point[k] - base[k], f"{k}_change_low": low, f"{k}_change_high": high})
        table.append(row)
        previous = label
    return pd.DataFrame(table)


def seed_table(models=None, split="test"):
    """Spread of the scores over the seed runs of each model (the saved model counts as one run).

    ensemble_log_loss is the log loss of the averaged probabilities.
    """
    y = truth(split)["label"].to_numpy()
    models = available_models(split) if models is None else models
    weights = tie_weights(models)
    rows = []
    for name in models:
        runs = [read_predictions(name, split), *read_runs(name, split, prefix="seed").values()]
        if len(runs) < 2:
            continue
        scores = pd.DataFrame([full_score(y, p, weights[name]) for p in runs])
        row = {"model": name, "runs": len(runs), "saved_model_log_loss": scores["log_loss"].iloc[0]}
        for metric in ["log_loss", "tie_loss", "winner_loss", "macro_f1", "ab_accuracy"]:
            row[f"{metric}_mean"], row[f"{metric}_sd"] = scores[metric].mean(), scores[metric].std(ddof=1)
        row["log_loss_min"], row["log_loss_max"] = scores["log_loss"].min(), scores["log_loss"].max()
        row["ensemble_log_loss"] = score(y, np.mean(runs, axis=0))["log_loss"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("log_loss_mean", ignore_index=True) if rows else pd.DataFrame()


def runs_summary(model, prefix, split="test"):
    """Log loss of the extra runs of `model` whose tag starts with `prefix`.

    mean / sd / min / max are over the single runs, `averaged` is the log loss of their mean
    probabilities, which is lower than the mean of the single losses.
    """
    y = truth(split)["label"].to_numpy()
    runs = list(read_runs(model, split, prefix).values())
    losses = [score(y, p)["log_loss"] for p in runs]
    return {"runs": len(runs), "mean": np.mean(losses), "sd": np.std(losses, ddof=1), "min": min(losses), "max": max(losses),
            "averaged": score(y, np.mean(runs, axis=0))["log_loss"]}


ROUTING_SHARES = np.linspace(0, 1, 101)


def routing_votes(split):
    """Votes of `split` between a flagship-tier model and a standard- or budget-tier one.

    Returns (mask over the split, label of the flagship, flagship won, cheaper model won).
    """
    df = truth(split)
    y = df["label"].to_numpy()
    cheaper = ["standard", "budget"]
    flagship_a = ((df["tier_a"] == "flagship") & df["tier_b"].isin(cheaper)).to_numpy()
    flagship_b = ((df["tier_b"] == "flagship") & df["tier_a"].isin(cheaper)).to_numpy()
    rows = flagship_a | flagship_b
    flagship_label = np.where(flagship_a, 0, 1)[rows]
    flagship_won = y[rows] == flagship_label
    return rows, flagship_label, flagship_won, (y[rows] < 2) & ~flagship_won


def flagship_edge(probs, flagship_label):
    """p(flagship wins) - p(cheaper model wins) for each vote."""
    return np.where(flagship_label == 0, probs[:, 0] - probs[:, 1], probs[:, 1] - probs[:, 0])


def routing_line(edge, flagship_won, cheaper_won, sample=None):
    """Share of votes where the routed model won or tied, for every flagship share in ROUTING_SHARES."""
    sample = np.arange(len(edge)) if sample is None else sample
    order = sample[np.argsort(-edge[sample], kind="stable")]  # sent to the flagship first
    # with the top k votes sent to the flagship we lose where the cheaper model won among
    # those k, and where the flagship won among the rest
    to_flagship = np.concatenate([[0], np.cumsum(cheaper_won[order])])
    to_cheaper = flagship_won[order].sum() - np.concatenate([[0], np.cumsum(flagship_won[order])])
    k = np.round(ROUTING_SHARES * len(sample)).astype(int)
    return 1 - (to_flagship + to_cheaper)[k] / len(sample)


def first_match(line):
    """Index of the smallest flagship share that is at least as good as always calling the flagship."""
    return int(np.argmax(line >= line[-1] - 1e-12))


def routing_transfer(models, n_boot=1000, n_shuffle=200):
    """Fix the routing rule on validation and apply it to the test votes.

    On validation we take the smallest flagship share that matches always calling the flagship
    (val_share) and the edge at that point (val_cut). test_at_val_share keeps the share and
    test_at_val_cut keeps the cut. The other columns describe the point read off the test curve
    itself, with bootstrap ranges, and the area after shuffling a model's edges among the votes of
    the same two models (area_within_pair_shuffled).
    """
    rng = np.random.default_rng(SEED)
    val_rows, val_flagship, val_won, val_cheaper = routing_votes("val")
    rows, flagship, won, cheaper = routing_votes("test")
    df = truth("test")[rows]
    pair = np.array(["|".join(sorted(names)) for names in zip(df["model_a"], df["model_b"])])
    members = [np.flatnonzero(pair == p) for p in np.unique(pair)]
    samples = [rng.integers(0, len(won), len(won)) for _ in range(n_boot)]
    # the within-pair shuffles are drawn once, so a model's result does not depend on its place in `models`
    shuffles = []
    for _ in range(n_shuffle):
        order = np.arange(len(won))
        for idx in members:
            order[idx] = rng.permutation(idx)
        shuffles.append(order)
    table = []
    for name in models:
        val_edge = flagship_edge(val_predictions(name)[val_rows], val_flagship)
        edge = flagship_edge(read_predictions(name, "test")[rows] if name not in BASELINES else baselines("test")[name][rows],
                             flagship)
        val_line, line = routing_line(val_edge, val_won, val_cheaper), routing_line(edge, won, cheaper)
        k_val, k_test = first_match(val_line), first_match(line)
        cut = np.sort(val_edge)[::-1][max(int(round(ROUTING_SHARES[k_val] * len(val_edge))) - 1, 0)]
        sent = edge >= cut
        at_cut = np.where(sent, ~cheaper, ~won).mean()
        resampled = [routing_line(edge, won, cheaper, s) for s in samples]
        gap = [r[k_test] - r[-1] for r in resampled]
        matches = [ROUTING_SHARES[first_match(r)] for r in resampled]
        shuffled = [routing_line(edge[order], won, cheaper).mean() for order in shuffles]
        table.append({"model": name, "val_votes": int(val_rows.sum()), "val_always_flagship": val_line[-1],
                      "val_share": ROUTING_SHARES[k_val], "val_cut": cut, "test_votes": int(rows.sum()),
                      "test_always_flagship": line[-1], "test_at_val_share": line[k_val],
                      "test_share_at_val_cut": sent.mean(), "test_at_val_cut": at_cut,
                      "test_share": ROUTING_SHARES[k_test], "test_at_test_share": line[k_test],
                      "gap_at_test_share_low": np.percentile(gap, 2.5), "gap_at_test_share_high": np.percentile(gap, 97.5),
                      "test_share_low": np.percentile(matches, 2.5), "test_share_high": np.percentile(matches, 97.5),
                      "area": line.mean(), "area_within_pair_shuffled": np.mean(shuffled)})
    return pd.DataFrame(table)


def routing_curves(split, all_probs, n_boot=500):
    """Routing between a flagship and a cheaper model with each model's probabilities.

    A rule sends the share `flagship_share` of prompts to the flagship, largest edge first.
    not_worse is the share of prompts where the routed model won or the vote was a tie.
    Returns (curves, summary). In the summary `area` is the mean of not_worse over all shares.
    share_to_match_flagship is read off this split's own outcomes; routing_transfer() tests a rule
    that is fixed in advance. The intervals of the areas use 500 resamples (each one sorts the
    votes for every model), the other bootstraps 1,000.
    """
    rows, flagship_label, flagship_won, cheaper_won = routing_votes(split)
    n = int(rows.sum())
    shares = ROUTING_SHARES
    random_rule = (1 - shares) * (1 - flagship_won.mean()) + shares * (1 - cheaper_won.mean())

    def curve(advantage, sample):
        return routing_line(advantage, flagship_won, cheaper_won, sample)

    # the constant baseline gives every vote the same probabilities and cannot rank prompts
    advantages = {name: flagship_edge(p[rows], flagship_label) for name, p in all_probs.items() if name != "Baseline_prior"}
    everything = np.arange(n)
    curves = [pd.DataFrame({"model": "random share", "flagship_share": shares, "not_worse": random_rule})]
    curves += [pd.DataFrame({"model": name, "flagship_share": shares, "not_worse": curve(a, everything)})
               for name, a in advantages.items()]
    curves = pd.concat(curves, ignore_index=True)

    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, n, n) for _ in range(n_boot)]
    areas = {name: np.array([curve(a, s).mean() for s in samples]) for name, a in advantages.items()}
    summary = []
    for name, a in advantages.items():
        line = curve(a, everything)
        reference = areas.get("Baseline_names")
        row = {"model": name, "votes": n, "always_cheaper": line[0], "always_flagship": line[-1],
               "area": line.mean(), "gain_over_random": line.mean() - random_rule.mean(),
               "area_low": np.percentile(areas[name], 2.5), "area_high": np.percentile(areas[name], 97.5),
               "best_not_worse": line.max(), "share_at_best": shares[line.argmax()],
               "share_to_match_flagship": shares[first_match(line)]}
        if reference is not None and name != "Baseline_names":
            row["area_minus_names"] = line.mean() - curve(advantages["Baseline_names"], everything).mean()
            row["area_minus_names_low"], row["area_minus_names_high"] = np.percentile(areas[name] - reference, [2.5, 97.5])
        summary.append(row)
    return curves, pd.DataFrame(summary).sort_values("area", ascending=False, ignore_index=True)


def _show(table, title):
    display(Markdown(f"**{title}**"))
    display(table.round(4))


def plot_confusions(y, all_probs, weights, title="Confusion matrices (each row sums to 1)"):
    n = len(all_probs)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    for ax, (name, p) in zip(axes.flat, all_probs.items()):
        cm = confusion_matrix(y, predict_labels(p, weights[name]), labels=LABELS, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
        ax.set(title=name, xlabel="predicted", ylabel="actual")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_reliability(y, all_probs, bins=10):
    """Left: the most likely class. Right: the tie probability on its own."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for ax in axes:
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for name, p in all_probs.items():
        if name == "Baseline_prior":
            continue  # a single constant confidence, not a curve
        for ax, confidence, correct in [(axes[0], p.max(1), p.argmax(1) == y), (axes[1], p[:, 2], y == 2)]:
            which = np.minimum((confidence * bins).astype(int), bins - 1)
            frame = pd.DataFrame({"bin": which, "confidence": confidence, "correct": correct})
            curve = frame.groupby("bin").agg(confidence=("confidence", "mean"), accuracy=("correct", "mean"),
                                             n=("correct", "size"))
            curve = curve[curve["n"] >= 30]
            ax.plot(curve["confidence"], curve["accuracy"], "o-", label=name)
    axes[0].set(xlabel="probability of the most likely class", ylabel="share correct",
                xlim=(0.3, 1), ylim=(0.2, 1), title="Most likely class (bins with n >= 30)")
    axes[1].set(xlabel="predicted probability of a tie", ylabel="share of ties",
                xlim=(0, 0.7), ylim=(0, 0.7), title="Tie probability (bins with n >= 30)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_comparison(summary):
    summary = summary.sort_values("log_loss", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(summary) + 2))
    for ax, metric, title in [(axes[0], "log_loss", "Log loss (lower is better)"),
                              (axes[1], "macro_f1", "Macro-F1 (higher is better)")]:
        err = [summary[metric] - summary[f"{metric}_low"], summary[f"{metric}_high"] - summary[metric]]
        ax.barh(summary["model"], summary[metric], xerr=err, color="steelblue", capsize=3)
        ax.set(title=title)
    if "log_loss_calibrated" in summary:
        axes[0].scatter(summary["log_loss_calibrated"], summary["model"], color="darkorange", zorder=3,
                        label="after temperature scaling (diagnostic)")
        axes[0].legend(loc="lower right")
    axes[0].set_xlim(left=min(1.0, summary["log_loss"].min() - 0.02))
    axes[1].set_xlim(left=max(0.0, summary["macro_f1"].drop(summary.index[summary["model"] == "Baseline_prior"])
                              .min() - 0.03))
    axes[1].set_yticklabels([])
    fig.suptitle("95% bootstrap intervals")
    fig.tight_layout()
    plt.show()


def plot_subgroups(subgroups, dimension, metric="log_loss"):
    part = subgroups[subgroups["dimension"] == dimension]
    if part.empty:
        return
    table = part.pivot(index="group", columns="model", values=metric)
    sizes = part.drop_duplicates("group").set_index("group")["n"]
    table.index = [f"{g} (n={sizes[g]:,})" for g in table.index]
    # colour range without the constant baseline, otherwise the other models all look the same
    others = table.drop(columns="Baseline_prior", errors="ignore")
    limits = {} if others.empty else {"vmin": others.min().min(), "vmax": others.max().max()}
    cmap = "viridis_r" if metric == "log_loss" else "viridis"  # brighter = better in both cases
    fig, ax = plt.subplots(figsize=(1.1 * len(table.columns) + 3, 0.45 * len(table) + 1.5))
    sns.heatmap(table, annot=True, fmt=".3f", cmap=cmap, cbar=False, ax=ax, **limits)
    ax.set(title=f"{metric} by {dimension}", xlabel="", ylabel="")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    plt.show()


def plot_routing(curves, models=None):
    """Routing curves: share of prompts where the routed model won or tied against flagship use."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, line in curves.groupby("model", sort=False):
        if models is not None and name not in models and name != "random share":
            continue
        style = {"color": "0.5", "ls": "--"} if name == "random share" else {}
        ax.plot(line["flagship_share"], line["not_worse"], label=name, **style)
    ax.set(xlabel="share of prompts sent to the flagship model",
           ylabel="share of prompts where the routed model won or tied",
           title="Routing between a flagship and a cheaper model")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def report(model, split="test", n_boot=1000):
    """Everything about one model on one split, next to the two baselines."""
    y = truth(split)["label"].to_numpy()
    all_probs = {**baselines(split), model: read_predictions(model, split)}
    weights = tie_weights(all_probs)

    draws = bootstrap(y, all_probs, weights, n_boot)
    summary = summary_table(split, all_probs, weights, draws)
    _show(summary, f"{model} on {split}: overall scores with 95% bootstrap intervals")
    per_class = per_class_table(y, all_probs, weights)
    _show(per_class[per_class["model"] == model].drop(columns="model"), f"{model} on {split}: per class")
    tie_rule = tie_rule_table(split, all_probs, weights)
    _show(tie_rule[tie_rule["model"] == model].drop(columns="model"),
          f"{model}: decisions with the plain argmax and with the tie threshold")
    plot_confusions(y, all_probs, weights, title=f"{split}: confusion matrices (rows sum to 1)")
    plot_reliability(y, all_probs)
    subgroups = subgroup_table(split, all_probs, weights)
    mine = subgroups[subgroups["model"] == model].drop(columns="model")
    _show(mine, f"{model} on {split}: subgroups (tags overlap; check n before reading small groups)")
    for dim in ["language", "category"]:
        plot_subgroups(subgroups, dim)
    return {"summary": summary, "per_class": per_class, "subgroups": subgroups}


def compare(split="test", models=None, reference="mDeBERTaV3", n_boot=1000):
    """All models side by side (default: every file in predictions/), plus the two baselines."""
    y = truth(split)["label"].to_numpy()
    all_probs = collect(split, models)
    weights = tie_weights(all_probs)

    draws = bootstrap(y, all_probs, weights, n_boot)
    summary = summary_table(split, all_probs, weights, draws)
    _show(summary, f"All models on {split} (tie_loss + winner_loss = log_loss)")
    plot_comparison(summary)

    diffs = None
    if reference in all_probs:
        diffs = paired_differences(split, all_probs, weights, draws, reference)
        _show(diffs, f"Difference from {reference} (paired bootstrap over votes; training randomness not included)")
    per_class = per_class_table(y, all_probs, weights)
    _show(per_class.pivot(index="model", columns="class", values="f1").loc[summary["model"]],
          "F1 per class")
    tie_rule = tie_rule_table(split, all_probs, weights)
    _show(tie_rule, "Decisions with the plain argmax and with each model's tie threshold")
    plot_confusions(y, all_probs, weights)
    plot_reliability(y, all_probs)
    subgroups = subgroup_table(split, all_probs, weights)
    for dim in ["matchup", "same_provider", "nearest_prompt", "is_code", "prompt_chars", "month",
                "language", "category"]:
        plot_subgroups(subgroups, dim)
    return {"summary": summary, "differences": diffs, "per_class": per_class, "subgroups": subgroups,
            "weights": weights, "tie_rule": tie_rule, "probs": all_probs, "draws": draws}
