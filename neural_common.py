"""Training code shared by the neural models (BiGRU, Transformer, mDeBERTa-v3, Qwen3 + QLoRA).

A model notebook provides encode(texts), build_model(sizes, config) and its search space, and
calls encode_splits() and train_or_load(). Batching, the output head, early stopping, the refit
on train + val and the saved files are the same for all of them.

All reported runs used an NVIDIA GPU (bf16 autocast). pick_device() also returns MPS or the CPU,
but those paths were not run for the report.
"""
import json
import random
import time
from dataclasses import asdict, dataclass
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from common import (LABELS, PRED_DIR, SEED, feature_columns, feature_groups,
                    fit_tie_weight, is_better, output_dir, sample_settings, save_predictions, score)


@dataclass
class TrainConfig:
    lr: float                        # learning rate of the whole model (encoder and head)
    epochs: int = 3
    evals_per_epoch: int = 1         # validation checks per epoch
    patience: int = 1                # checks without a lower val log loss before stopping
    head_epochs: int = 0             # pretrained encoders: head-only epochs on the frozen encoder first
    head_lr: float = 1e-3            # learning rate of the head during those epochs
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    dropout: float = 0.1
    layers: int | None = None        # architecture of models trained from scratch;
    width: int | None = None         # pretrained models ignore these two


class PretrainedEncoder(nn.Module):
    """Wraps a Hugging Face AutoModel so it returns the last hidden states."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.hidden_size = model.config.hidden_size

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class PairHead(nn.Module):
    """Output head: prompt vector + features of the two models -> logits for A, B and tie.

    Both sides go through the same strength network. The tie logit is the mean of the two
    strengths plus a term that only sees symmetric combinations of the two sides, i.e. Davidson's
    tie model with strengths that depend on the prompt. Swapping A and B swaps p_a and p_b and
    leaves p_tie unchanged.
    """

    def __init__(self, n_text, n_side, n_shared, hidden=256, dropout=0.1):
        super().__init__()
        self.text_norm = nn.LayerNorm(n_text)  # encoders differ a lot in the scale of their output
        self.prompt = nn.Sequential(nn.Linear(n_text + n_shared, hidden), nn.GELU(), nn.Dropout(dropout))
        self.side = nn.Linear(n_side, hidden)  # one-hot identity + attributes -> one vector per model
        self.strength = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, 1))
        self.tie = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, text, side_a, side_b, shared):
        prompt = self.prompt(torch.cat([self.text_norm(text), shared], dim=1))
        a, b = self.side(side_a), self.side(side_b)
        strength_a = self.strength(torch.cat([prompt, a], dim=1))
        strength_b = self.strength(torch.cat([prompt, b], dim=1))
        tie = (strength_a + strength_b) / 2 + self.tie(torch.cat([prompt, a + b, (a - b).abs()], dim=1))
        return torch.cat([strength_a, strength_b, tie], dim=1)


class FusionClassifier(nn.Module):
    """Text encoder followed by the PairHead.

    pooling="mean" averages the token vectors, pooling="last" takes the last token (for causal
    language models, where only the last token has seen the whole prompt).
    """

    def __init__(self, encoder, sizes, dropout=0.1, pooling="mean"):
        super().__init__()
        n_side, n_shared = sizes
        self.encoder = encoder
        self.pooling = pooling
        self.head = PairHead(encoder.hidden_size, n_side, n_shared, dropout=dropout)

    def pool(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids, attention_mask)
        if self.pooling == "last":
            last = attention_mask.sum(dim=1) - 1
            return hidden[torch.arange(len(hidden), device=hidden.device), last].float()
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).float()

    def forward(self, input_ids, attention_mask, side_a, side_b, shared):
        return self.head(self.pool(input_ids, attention_mask), side_a, side_b, shared)


class EncodedSplit:
    """Token ids, tabular features and labels of one split, kept on the CPU until batching."""

    def __init__(self, ids, side_a, side_b, shared, labels, names):
        self.ids = ids
        self.lengths = np.array([len(x) for x in ids])
        self.side_a = np.asarray(side_a, dtype=np.float32)
        self.side_b = np.asarray(side_b, dtype=np.float32)
        self.shared = np.asarray(shared, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.names = names  # (per-side column names without the _a / _b ending, shared column names)

    def __len__(self):
        return len(self.ids)

    def __add__(self, other):
        return EncodedSplit(self.ids + other.ids, np.vstack([self.side_a, other.side_a]),
                            np.vstack([self.side_b, other.side_b]), np.vstack([self.shared, other.shared]),
                            np.concatenate([self.labels, other.labels]), self.names)

    def subset(self, idx):
        return EncodedSplit([self.ids[i] for i in idx], self.side_a[idx], self.side_b[idx], self.shared[idx],
                            self.labels[idx], self.names)

    def keeping(self, wanted):
        """Copy in which every tabular column whose name fails `wanted(name)` is set to zero (for ablations)."""
        side_names, shared_names = self.names
        side = np.array([wanted(name) for name in side_names], dtype=np.float32)
        shared = np.array([wanted(name) for name in shared_names], dtype=np.float32)
        return EncodedSplit(self.ids, self.side_a * side, self.side_b * side, self.shared * shared,
                            self.labels, self.names)

    @property
    def sizes(self):
        """(number of per-side features, number of shared features)"""
        return self.side_a.shape[1], self.shared.shape[1]

    def tabular(self, idx, device):
        return tuple(torch.from_numpy(x[idx]).to(device) for x in (self.side_a, self.side_b, self.shared))

    def batch(self, idx, pad_id, device):
        width = self.lengths[idx].max()
        input_ids = np.full((len(idx), width), pad_id, dtype=np.int64)
        mask = np.zeros((len(idx), width), dtype=np.int64)
        for row, i in enumerate(idx):
            input_ids[row, :self.lengths[i]] = self.ids[i]
            mask[row, :self.lengths[i]] = 1
        text = tuple(torch.from_numpy(x).to(device) for x in (input_ids, mask))
        return (*text, *self.tabular(idx, device)), torch.from_numpy(self.labels[idx]).to(device)


def encode_splits(splits, encode):
    """Tokenize each split once and attach the tabular features and labels.

    Also adds 'trainval' (train followed by val) for the final refit. splits["train"] should have
    each vote once: the head is symmetric, so mirrored copies add nothing.
    """
    side_a, side_b, shared = feature_groups(feature_columns(splits["train"]))
    names = ([column[:-2] for column in side_a], shared)
    data = {}
    for name, df in splits.items():
        ids = encode(df["prompt"].tolist())
        data[name] = EncodedSplit(ids, df[side_a].to_numpy(), df[side_b].to_numpy(), df[shared].to_numpy(),
                                  df["label"].to_numpy(), names)
    data["trainval"] = data["train"] + data["val"]
    return data


def train_batches(lengths, batch_size, rng):
    """Shuffled batches of similar length (like group_by_length in Hugging Face), to cut padding."""
    order = rng.permutation(len(lengths))
    window = batch_size * 50
    batches = []
    for start in range(0, len(order), window):
        chunk = order[start:start + window]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def autocast(device):
    # bf16 where the GPU supports it, fp32 elsewhere
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def release(device):
    """Free cached GPU memory before a pass with different batch sizes.

    Without this DeBERTa's first evaluation after training took ~95 s instead of ~4 s on our GPU.
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()


def by_length(data, batch_size):
    """Batches of similar length, longest first, for passes where the order does not matter.

    Longest first so the first batch allocates the most memory and all later ones fit into it.
    """
    order = np.argsort(-data.lengths, kind="stable")
    return [order[start:start + batch_size] for start in range(0, len(order), batch_size)]


@torch.no_grad()
def predict(model, data, pad_id, device, batch_size=64):
    model.eval()
    release(device)
    probs = np.zeros((len(data), len(LABELS)))
    for idx in by_length(data, batch_size):
        inputs, _ = data.batch(idx, pad_id, device)
        with autocast(device):
            logits = model(*inputs)
        probs[idx] = torch.softmax(logits.float(), dim=1).cpu().numpy()
    return probs


@torch.no_grad()
def pooled_prompts(model, data, pad_id, device, batch_size=64):
    """The encoder's pooled output for every row of `data`, as one tensor on `device`."""
    model.eval()
    release(device)
    pooled = torch.zeros((len(data), model.encoder.hidden_size), device=device)
    for idx in by_length(data, batch_size):
        (input_ids, mask, *_), _ = data.batch(idx, pad_id, device)
        with autocast(device):
            pooled[torch.from_numpy(idx).to(device)] = model.pool(input_ids, mask)
    return pooled


def warm_up_head(model, train, config, pad_id, device, seed=SEED, batch_size=256):
    """Train only the head for config.head_epochs epochs on the frozen encoder.

    Linear probing before fine-tuning (Kumar et al., 2022). The encoder output does not change, so
    it is computed once and the head trains on the stored vectors.
    """
    text = pooled_prompts(model, train, pad_id, device, 2 * config.batch_size)
    train_head(model.head, text, train, config, device, seed=seed, batch_size=batch_size)


def train_head(head, text, train, config, device, seed=SEED, batch_size=256):
    """config.head_epochs epochs of `head` on stored prompt vectors `text` (one row per vote of `train`)."""
    side_a, side_b, shared = train.tabular(np.arange(len(train)), device)
    labels = torch.from_numpy(train.labels).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.head_lr, weight_decay=config.weight_decay)
    rng = np.random.default_rng(seed)
    head.train()
    for _ in range(config.head_epochs):
        order = rng.permutation(len(train))
        for start in range(0, len(order), batch_size):
            idx = torch.from_numpy(order[start:start + batch_size]).to(device)
            loss = nn.functional.cross_entropy(head(text[idx], side_a[idx], side_b[idx], shared[idx]), labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def shift_tie(probs, shift):
    """Probabilities after adding `shift` to the tie logit."""
    shifted = probs * np.array([1.0, 1.0, np.exp(shift)])
    return shifted / shifted.sum(axis=1, keepdims=True)


def level_shift(probs, tie_share):
    """The constant to add to the tie logit so that the mean tie probability of `probs` equals `tie_share`."""
    low, high = -3.0, 3.0
    for _ in range(40):  # bisection: the mean tie probability rises with the shift
        middle = (low + high) / 2
        if shift_tie(probs, middle)[:, 2].mean() < tie_share:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def tie_shift(model, sample, tie_share, pad_id, device, batch_size):
    """Shift for the tie logit so that the mean tie probability on `sample` equals `tie_share`.

    A network that is stopped early does not have to match the class shares on average, and two
    runs can end at different levels of p_tie. This puts them at the same level, using training
    votes only.
    """
    return level_shift(predict(model, sample, pad_id, device, batch_size), tie_share)


def frozen_head_runs(text_fit, text_score, fit_on, score_on, config, device, n_seeds=3):
    """Train new heads on fixed prompt vectors and predict `score_on`, one array per seed.

    Used for the input ablations: the encoder is frozen and only the inputs of the head change.
    text_fit=None gives the head no text. Tabular inputs are switched off with EncodedSplit.keeping.
    """
    if text_fit is None:  # a constant in place of the prompt vector
        text_fit, text_score = torch.zeros((len(fit_on), 1), device=device), torch.zeros((len(score_on), 1), device=device)
    rng = np.random.default_rng(SEED)
    sample = torch.from_numpy(rng.choice(len(fit_on), min(10_000, len(fit_on)), replace=False)).to(device)
    tie_share = (fit_on.labels == 2).mean()
    fit_tabular = fit_on.tabular(np.arange(len(fit_on)), device)
    score_tabular = score_on.tabular(np.arange(len(score_on)), device)
    runs = []
    for seed in range(SEED, SEED + n_seeds):
        set_seed(seed)
        head = PairHead(text_fit.shape[1], *fit_on.sizes, dropout=config.dropout).to(device)
        train_head(head, text_fit, fit_on, config, device, seed=seed)
        head.eval()
        with torch.no_grad():
            seen = torch.softmax(head(text_fit[sample], *(t[sample] for t in fit_tabular)), dim=1).cpu().numpy()
            probs = torch.softmax(head(text_score, *score_tabular), dim=1).cpu().numpy()
        runs.append(shift_tie(probs.astype(float), level_shift(seen.astype(float), tie_share)))
    return runs


def frozen_head_probs(text_fit, text_score, fit_on, score_on, config, device, n_seeds=3):
    """Average of the heads from frozen_head_runs (an average scores better than any one of its heads)."""
    return np.mean(frozen_head_runs(text_fit, text_score, fit_on, score_on, config, device, n_seeds), axis=0)


def fit(model, train, val, config, pad_id, device, stop_epoch=None, seed=SEED):
    """Train `model` on `train`. Returns (best check, its validation probabilities, all checks).

    With a validation split, the val log loss is checked config.evals_per_epoch times per epoch and
    training stops after config.patience checks without improvement. With val=None the model
    trains to exactly `stop_epoch` and never sees validation data (this is the refit). In both
    cases the tie logit is shifted where training stops, see tie_shift().
    """
    start = time.time()
    if config.head_epochs:
        warm_up_head(model, train, config, pad_id, device, seed)
        release(device)
    trainable = [p for p in model.parameters() if p.requires_grad]  # a LoRA model keeps its base frozen
    optimizer = torch.optim.AdamW(trainable, lr=config.lr, weight_decay=config.weight_decay)
    steps_per_epoch = ceil(len(train) / config.batch_size)
    total_steps = steps_per_epoch * config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config.warmup_ratio * total_steps), total_steps)
    # step within an epoch -> fraction of the epoch done, for the validation checks
    check_steps = {round(steps_per_epoch * k / config.evals_per_epoch): k / config.evals_per_epoch
                   for k in range(1, config.evals_per_epoch + 1)}
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)  # order of the batches and the sample for the tie level
    sample = train.subset(rng.choice(len(train), min(10_000, len(train)), replace=False))
    tie_share = (train.labels == 2).mean()
    eval_batch = 2 * config.batch_size  # no gradients to store

    best, best_probs, history, bad_checks = None, None, [], 0

    def level():
        return tie_shift(model, sample, tie_share, pad_id, device, eval_batch)

    def finish_refit():
        with torch.no_grad():
            model.head.tie[-1].bias += level()
        return None, None, history

    def check(epoch, train_loss):
        """Score the validation votes now; True when training should stop."""
        nonlocal best, best_probs, bad_checks, start
        probs = shift_tie(predict(model, val, pad_id, device, eval_batch), level())
        release(device)
        scores = score(val.labels, probs, fit_tie_weight(val.labels, probs))
        history.append({"epoch": round(epoch, 4), "train_loss": train_loss,
                        **{f"val_{k}": v for k, v in scores.items()}, "minutes": (time.time() - start) / 60})
        trained = "frozen encoder, warmed-up head" if epoch == 0 else f"train loss {train_loss:.4f}"
        print(f"  epoch {epoch:.2f}: {trained}  val log loss {scores['log_loss']:.4f}  "
              f"val macro-F1 {scores['macro_f1']:.4f}  ({history[-1]['minutes']:.1f} min)", flush=True)
        start = time.time()
        if is_better(scores, best):
            best, best_probs, bad_checks = {**scores, "epoch": round(epoch, 4)}, probs, 0
        else:
            bad_checks += 1
        return bad_checks >= config.patience

    if val is None and not stop_epoch:
        return finish_refit()  # the best check was the frozen encoder with its warmed-up head
    if val is not None and config.head_epochs:
        check(0.0, float("nan"))  # what the pretrained encoder gives before any fine-tuning

    for epoch in range(config.epochs):
        running, counted = torch.zeros((), device=device), 0
        model.train()
        for step, idx in enumerate(train_batches(train.lengths, config.batch_size, rng), 1):
            inputs, labels = train.batch(idx, pad_id, device)
            with autocast(device):
                logits = model(*inputs)
            loss = loss_fn(logits.float(), labels)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.detach()
            counted += 1
            if val is None:
                if epoch + step / steps_per_epoch >= stop_epoch - 1e-9:
                    return finish_refit()
            elif step in check_steps:
                if check(epoch + check_steps[step], running.item() / counted):
                    return best, best_probs, history
                running, counted = torch.zeros((), device=device), 0
                model.train()
    if val is None:
        return finish_refit()
    return best, best_probs, history


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name="auto"):
    """NVIDIA GPU if there is one, then Apple Silicon (MPS), then the CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def tune(grid, build_model, data, pad_id, device):
    """Train every setting in `grid` with early stopping and keep the one with the lowest val log loss.

    Returns (history, best_config, best_check, val_probs). No weights are kept, refit() trains the
    selected setting again.
    """
    history, best, best_config, best_probs = [], None, None, None
    for i, config in enumerate(grid):
        print(f"setting {i}: {config}", flush=True)
        set_seed(SEED)
        model = build_model(data["train"].sizes, config).to(device)
        result, probs, curve = fit(model, data["train"], data["val"], config, pad_id, device)
        history += [{"setting": i, **asdict(config), **row} for row in curve]
        if is_better(result, best):
            best, best_config, best_probs = result, config, probs
        del model
        release(device)
    return pd.DataFrame(history), best_config, best, best_probs


def search(space, n_trials, settings, build_model, data, pad_id, device):
    """One search over `space`: every combination if n_trials is None, otherwise n_trials random ones.

    `settings` are the TrainConfig fields that stay fixed.
    """
    grid = [TrainConfig(**settings, **params) for params in sample_settings(space, n_trials)]
    print(f"{len(grid)} settings to try", flush=True)
    return tune(grid, build_model, data, pad_id, device)


def refit(build_model, config, stop_epoch, data, pad_id, device, seed=SEED):
    """Final model: the selected setting trained on train + val up to `stop_epoch`."""
    print(f"refit on train + validation to epoch {stop_epoch:g} (seed {seed}): {config}", flush=True)
    set_seed(seed)
    model = build_model(data["trainval"].sizes, config).to(device)
    fit(model, data["trainval"], None, config, pad_id, device, stop_epoch=stop_epoch, seed=seed)
    return model


def trainable_state(model):
    """The trained weights (for a LoRA model only the adapters and the head)."""
    trained = {name for name, p in model.named_parameters() if p.requires_grad}
    return {name: value.detach().cpu() for name, value in model.state_dict().items() if name in trained}


def train_or_load(name, space, n_trials, settings, build_model, data, splits, pad_id, device, retrain=False):
    """Search, refit and save a model, or load it when outputs/<name>/ already has a finished run.

    Returns (history, config, best_check, model), where model is the final model fitted on
    train + val.
    """
    out_dir = output_dir(name)
    searched = json.loads(json.dumps({"space": space, "n_trials": n_trials, "settings": settings}))
    files = [out_dir / "tuning.csv", out_dir / "best.json", out_dir / "model.pt", PRED_DIR / f"{name}_val.csv"]
    if not retrain and all(f.exists() for f in files):
        saved = json.loads((out_dir / "best.json").read_text(encoding="utf-8"))
        if saved["search"] != searched:
            raise RuntimeError(f"outputs/{name}/ was trained with a different search space or settings. "
                               "Set RETRAIN = True to train again.")
        config = TrainConfig(**saved["config"])
        model = build_model(data["trainval"].sizes, config).to(device)
        state = torch.load(out_dir / "model.pt", map_location=device)
        expected = {n for n, p in model.named_parameters() if p.requires_grad}
        if set(state) != expected:
            raise RuntimeError(f"outputs/{name}/model.pt does not match this model. Set RETRAIN = True.")
        model.load_state_dict(state, strict=False)
        print(f"loaded the saved run from {out_dir} (set RETRAIN = True to train again)")
        return pd.read_csv(out_dir / "tuning.csv"), config, saved["val_scores"], model

    history, config, best, val_probs = search(space, n_trials, settings, build_model, data, pad_id, device)
    model = refit(build_model, config, best["epoch"], data, pad_id, device)
    history.to_csv(out_dir / "tuning.csv", index=False)
    torch.save(trainable_state(model), out_dir / "model.pt")
    save_predictions(name, "val", splits["val"], val_probs)
    with open(out_dir / "best.json", "w", encoding="utf-8") as f:
        json.dump({"model": name, "config": asdict(config), "val_scores": best, "search": searched,
                   "n_parameters": sum(p.numel() for p in model.parameters()),
                   "n_trained_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "n_train_votes": len(data["train"]), "n_refit_votes": len(data["trainval"]),
                   "device": str(device)}, f, indent=2)
    return history, config, best, model


def extra_run(name, tag, build_model, data, splits, pad_id, device, seed=SEED):
    """Refit the saved setting of `name` once more and save its test predictions.

    Used for other seeds and for ablations (`data` made with EncodedSplit.keeping). The file goes
    to outputs/<name>/runs/<tag>_test.csv and the fit is skipped when it already exists, also
    when the main model has just been retrained: delete outputs/<name>/runs/ to refit these too.
    """
    folder = output_dir(name) / "runs"
    if (folder / f"{tag}_test.csv").exists():
        return
    saved = json.loads((output_dir(name) / "best.json").read_text(encoding="utf-8"))
    model = refit(build_model, TrainConfig(**saved["config"]), saved["val_scores"]["epoch"], data, pad_id, device,
                  seed=seed)
    save_predictions(tag, "test", splits["test"], predict(model, data["test"], pad_id, device), folder=folder)
    del model
    release(device)


def seed_runs(name, build_model, data, splits, pad_id, device, n_runs=4):
    """n_runs more fits of the final setting, with seeds SEED + 1, SEED + 2, ..."""
    for seed in range(SEED + 1, SEED + 1 + n_runs):
        extra_run(name, f"seed{seed}", build_model, data, splits, pad_id, device, seed=seed)


def plot_tuning(history):
    """Training loss, validation log loss and validation macro-F1 at every check, one line per setting."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    varied = [k for k in ["batch_size", "layers", "width", "dropout"] if history[k].nunique() > 1]
    for _, run in history.groupby("setting"):
        label = f"lr={run['lr'].iloc[0]:g}"
        label += "".join(f", {k}={run[k].iloc[0]:g}" for k in varied)  # only the knobs that were searched
        axes[0].plot(run["epoch"], run["train_loss"], "o-", label=label)
        axes[1].plot(run["epoch"], run["val_log_loss"], "o-", label=label)
        axes[2].plot(run["epoch"], run["val_macro_f1"], "o-", label=label)
    axes[0].set(xlabel="epoch", ylabel="training loss since the previous check")
    axes[1].set(xlabel="epoch", ylabel="val log loss (selection metric)")
    axes[2].set(xlabel="epoch", ylabel="val macro-F1 (tie threshold tuned on val)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def length_summary(data, splits, token_counts, max_len):
    """Token counts per split as the model gets them, and the share of prompts that are cut.

    token_counts(texts) returns the length of each prompt before the cut at max_len. A prompt of
    exactly max_len tokens is not cut.
    """
    rows = []
    for name in ["train", "val", "test"]:
        lengths = data[name].lengths
        full = np.asarray(token_counts(splits[name]["prompt"].tolist()))
        rows.append({"split": name, "median_tokens": np.median(lengths), "p95_tokens": np.percentile(lengths, 95),
                     "mean_tokens": lengths.mean(), "truncated_share": (full > max_len).mean()})
    return pd.DataFrame(rows)


def tokens_by_language(train, token_counts, max_len, per_language=300):
    """Tokens per 100 characters and share of truncated prompts by language (the first 300 training prompts of each).

    Both columns use the full length of a prompt (token_counts), not the length after the cut.
    """
    sample = train.groupby("language_group").head(per_language)
    tokens = np.asarray(token_counts(sample["prompt"].tolist()))
    table = pd.DataFrame({"language": sample["language_group"].to_numpy(), "tokens": tokens,
                          "chars": sample["prompt_chars"].to_numpy(), "truncated": tokens > max_len})
    table = table.groupby("language").agg(prompts=("tokens", "size"), tokens=("tokens", "sum"),
                                          chars=("chars", "sum"), truncated_share=("truncated", "mean"))
    table["tokens_per_100_chars"] = 100 * table["tokens"] / table["chars"]
    return table[["prompts", "tokens_per_100_chars", "truncated_share"]].sort_values("tokens_per_100_chars")
