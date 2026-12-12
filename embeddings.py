"""Sentence embeddings of every prompt (paraphrase-multilingual-MiniLM-L12-v2, 384-d, frozen).

    python embeddings.py

preprocessing.py already calls prompt_vectors(), so this only needs to be run on its own to
rebuild data/processed/embeddings.npz from the processed votes. The embeddings are used to
group near-duplicate prompts before the split and as text features for logistic regression
and LightGBM.
"""
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from common import DATA_DIR, load_split, pretrained_path
from neural_common import pick_device

CHECKPOINT = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "sentencepiece.bpe.model"]
MAX_LEN = 256  # median prompt is 23 tokens, about 6% are longer and get truncated


@torch.no_grad()
def embed(texts, tokenizer, model, device, batch_size=256):
    # sort by length to keep padding small, results go back in the original order
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                          max_length=MAX_LEN, return_tensors="pt").to(device)
        hidden = model(**batch).last_hidden_state
        # mean pooling over the real tokens
        mask = batch["attention_mask"].unsqueeze(-1).float()
        out[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
    return out


def prompt_vectors(votes):
    """Embed votes["prompt"], save the vectors with their row_id and return them."""
    device = pick_device("auto")
    path = pretrained_path(CHECKPOINT, REVISION, FILES)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).to(device).eval()
    vectors = embed(votes["prompt"].tolist(), tokenizer, model, device)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(DATA_DIR / "embeddings.npz", embedding=vectors, row_id=votes["row_id"].to_numpy(dtype=str))
    return vectors


def main():
    # mirrored copies have the same prompt, so each vote is embedded once
    votes = pd.concat([load_split(split, mirrored=False) for split in ["train", "val", "test"]], ignore_index=True)
    print(f"{len(votes):,} votes -> {prompt_vectors(votes).shape}")


if __name__ == "__main__":
    main()
