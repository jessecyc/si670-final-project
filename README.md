# Predicting Which Chatbot a User Will Prefer, Before Either One Answers

Final project for SI 670 (Applied Machine Learning) at the University of Michigan, Fall 2026.
Team members: Jesse (jessecyc), Bonnie (tribolin).

The full write-up is [`report/final_report.pdf`](report/final_report.pdf) and the poster is
[`report/poster.pdf`](report/poster.pdf).

## Topic

On Chatbot Arena a user writes a prompt, two anonymous models answer side by side, and the user
votes for A, for B, or for a tie. We predict that vote from what is known before either model
answers: the prompt and the identities of the two models. The data are Arena votes from
[lmarena-ai/arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k)
(92,568 votes after cleaning).

We ask four questions:

1. How well can the vote be predicted?
2. How much comes from the model identities, and how much from the prompt?
3. Does a stronger text encoder help?
4. Can the predictor reduce calls to the most expensive (flagship) model?

## Outline

1. **Data** (`preprocessing.py`, `embeddings.py`, `eda.ipynb`). One vote per session, split at
   random into training (75%), validation (10.5%) and test (14.4%). Near-duplicate prompts
   always stay in the same part.
2. **Models** (`model_*.ipynb`, shared code in `common.py` and `neural_common.py`). Six
   classifiers from four families: logistic regression and LightGBM on sentence embeddings, a
   BiGRU and a Transformer trained from scratch, a fine-tuned mDeBERTa-v3, and Qwen3-1.7B with
   QLoRA. Two baselines: the class shares, and Davidson's model, which only knows the two
   model names.
3. **Evaluation** (`evaluation.py`, `model_comparison.ipynb`). Log loss on the test set with
   bootstrap intervals and repeated seeds, breakdowns by subgroup, and a routing simulation
   between a flagship model and a cheaper one.
4. **Report** (`report/`). The written report and the poster. The saved predictions and search
   results behind their numbers are in `predictions/` and `outputs/`.

## Main results

| Model | Test log loss |
|---|---|
| Qwen3-1.7B + QLoRA | 1.024 |
| mDeBERTa-v3 (fine-tuned) | 1.034 |
| LightGBM | 1.037 |
| Logistic regression | 1.039 |
| BiGRU (from scratch) | 1.042 |
| Transformer (from scratch) | 1.042 |
| Davidson (names only) | 1.046 |
| Class shares (constant guess) | 1.087 |

1. The vote is partly predictable: log loss 1.024 against 1.087 for a constant guess, and the
   preferred side is named in 64.7% of the votes that had a winner.
2. Model identities lower the log loss by 0.041, the prompt by 0.022 more.
3. A pretrained encoder helps: Qwen3 leads mDeBERTa-v3 by 0.010, mostly without fine-tuning.
   Encoders trained from scratch gain nothing from the text.
4. Sending half of the prompts to the flagship costs only 1.2 points of win-or-tie rate (an
   offline estimate).

## How to run

Python 3.10 or newer. A GPU is strongly recommended for the four neural notebooks.

```bash
pip install -r requirements.txt
python preprocessing.py        # downloads the data (1.6 GB), builds the split and the features
```

Then run the notebooks from the project folder: `eda`, the six `model_*` notebooks
(`model_mDeBERTaV3` before `model_QwenQLoRA`), and `model_comparison` last. The trained weights
are not in the repository, so a model notebook trains its model on the first run (minutes for
logistic regression and LightGBM, a few hours for the pretrained models on an RTX 5090).
`model_comparison.ipynb` only reads the saved predictions.

The split uses sentence embeddings computed in `preprocessing.py`. On other hardware a few
groups of near-duplicate prompts can come out differently; the saved predictions then no longer
match the test set and the models have to be trained again.

No code is taken from another project or an open-source repository; the libraries we use are
listed in `requirements.txt`.
