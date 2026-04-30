# Linguistic Drift in Amazon Fashion Reviews

**Zayaan Rahman and Syed Ali, NLP Final Project, Spring 2025**

This project investigates linguistic drift in Amazon Fashion reviews along two axes:

- **Temporal drift**: do reviews from 2014–2016 read differently than reviews from 2020–2022?
- **Lifespan drift**: do reviewers write differently early in their reviewing career versus late?

We use four complementary methods: Distinctive Language Analysis (DLA), TF-IDF logistic regression, bigram language model perplexity, and Word2Vec centroid distance. A residual analysis separates lifespan drift from era-level temporal confounding. We also run a zero-shot Claude classification experiment.

---

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

---

## Run

```bash
uv run python main.py
```

The full pipeline runs end-to-end and saves all figures as `.png` files in the working directory.

**Claude classification** requires an Anthropic API key:

```bash
ANTHROPIC_API_KEY=your_key_here uv run python main.py
```

If the key is not set, the Claude step is skipped and all other analyses still run.

**Word2Vec reuse:** if `word2vec.model` exists in the working directory, it is loaded instead of retrained.

---

## Files

| File | Contents |
|---|---|
| `main.py` | Pipeline entry point; calls everything in order |
| `data.py` | Data loading, tokenization, lifespan/era splits |
| `analysis.py` | DLA, TF-IDF classifier, bigram LM, Word2Vec, centroid drift, plots |
| `claude_classify.py` | Claude API calls, prompts, zero-shot classification |
| `pyproject.toml` | uv project and dependency spec |

---

## Outputs

| File | Description |
|---|---|
| `rating_by_lifestage.png` | Mean rating across career life-stage bins |
| `dla_temporal.png` | DLA bar chart: early era vs late era |
| `dla_lifespan.png` | DLA bar chart: early career vs late career |
| `clf_temporal_features.png` | Top TF-IDF features for temporal classifier |
| `clf_lifespan_features.png` | Top TF-IDF features for lifespan classifier |
| `ppl_temporal.png` | Perplexity histogram: temporal |
| `ppl_lifespan.png` | Perplexity histogram: lifespan |
| `pca_centroid_drift.png` | PCA: temporal, raw lifespan, residual lifespan |
| `monthly_drift_line.png` | Month-over-month cosine drift time series |
| `monthly_trajectory_umap.png` | UMAP trajectory of monthly centroids + word landmarks |
| `claude_confusion_matrices.png` | Claude zero-shot confusion matrices (if API key set) |
| `claude_temporal_results.csv` | Per-review Claude predictions: temporal task |
| `claude_lifespan_results.csv` | Per-review Claude predictions: lifespan task |
| `word2vec.model` | Trained Word2Vec model (cached after first run) |

---

## Data

Reviews are streamed from [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) via HuggingFace Datasets. No local download is required.
