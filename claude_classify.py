"""
Zero-shot classification of reviews using the Claude API.
Zayaan Rahman and Syed Ali, NLP Final Project
"""

import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests

from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)


MODEL = "claude-sonnet-4-6"
SLEEP_SEC = 10
N_PER_CLASS = 25


def call_claude(prompt, api_key, max_tokens=150, retries=3):
    # calls Claude API with exponential backoff on rate limits and errors

    for attempt in range(retries):
        try:
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": api_key, "content-type": "application/json",
                         "anthropic-version": "2023-06-01"},
                json={"model": MODEL, "max_tokens": max_tokens,
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=30,
            )

            if resp.status_code == 429:
                wait = max(int(resp.headers.get("retry-after", 30)), 5 * (2 ** attempt))
                print(f"  rate limited, waiting {wait}s (attempt {attempt+1}/{retries})")
                time.sleep(wait)
                continue

            if resp.status_code != 200:
                wait = 5 * (2 ** attempt)
                print(f"  HTTP {resp.status_code}, retrying in {wait}s")
                time.sleep(wait)
                continue

            return "".join(b["text"] for b in resp.json()["content"]
                           if b.get("type") == "text").strip()

        except requests.exceptions.Timeout:
            time.sleep(5 * (2 ** attempt))
        except Exception as e:
            print(f"  error: {e}")
            time.sleep(5 * (2 ** attempt))

    print("  all retries exhausted")
    return None


def parse_response(raw, valid_labels):
    # extracts label and justification from Claude's JSON response
    # falls back to scanning raw text if JSON parsing fails

    if not raw:
        return None, None

    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            obj = json.loads(raw[start:end])
            label = str(obj.get("label", "")).strip().lower()
            if label in valid_labels:
                return label, str(obj.get("justification", "")).strip()
    except json.JSONDecodeError:
        pass

    for lbl in valid_labels:
        if lbl in raw.lower():
            return lbl, raw

    return None, None


# note: AI assistance used to shorten and simplify prompts

def temporal_prompt(text):
    return f"""You are classifying Amazon Fashion reviews by the time period in which they were written.

Given the review below, determine whether it was written in the EARLY era (2014-2016) or the LATE era (2020-2022).

REVIEW:
\"\"\"{text[:500]}\"\"\"

Respond ONLY with a JSON object in this exact format:
{{"label": "early" or "late", "justification": "Two sentences explaining your reasoning."}}"""


def lifespan_prompt(text):
    return f"""You are classifying Amazon Fashion reviews by where they fall in a reviewer's career.

Given the review below, determine whether it was written EARLY in the reviewer's career (among their first reviews) or LATE in their career (among their last reviews before they stopped).

REVIEW:
\"\"\"{text[:500]}\"\"\"

Respond ONLY with a JSON object in this exact format:
{{"label": "early_career" or "late_career", "justification": "Two sentences explaining your reasoning."}}"""


def run_claude_task(df_pos, df_neg, label_pos, label_neg,
                    prompt_fn, task_name, out_csv, api_key, n_per_class=N_PER_CLASS):
    # samples balanced reviews, classifies with Claude, writes results to csv
    # returns results dataframe and metrics dict

    valid_labels = {label_pos, label_neg}

    pool_pos = df_pos[df_pos["text"].str.len() > 80]["text"].dropna()
    pool_neg = df_neg[df_neg["text"].str.len() > 80]["text"].dropna()
    n = min(len(pool_pos), len(pool_neg), n_per_class)

    texts = (pool_pos.sample(n, random_state=42).tolist() +
             pool_neg.sample(n, random_state=42).tolist())
    truths = [label_pos] * n + [label_neg] * n

    order = np.random.default_rng(42).permutation(len(texts))
    texts = [texts[i] for i in order]
    truths = [truths[i] for i in order]

    print(f"{task_name}  ({n} per class, {len(texts)} total)")

    preds, justifs = [], []
    for i, text in enumerate(texts):
        raw = call_claude(prompt_fn(text), api_key)
        time.sleep(SLEEP_SEC)
        pred, justif = parse_response(raw, valid_labels)
        preds.append(pred)
        justifs.append(justif)

        pd.DataFrame([{"text": text, "true": truths[i],
                       "pred": pred, "justification": justif}]).to_csv(
            out_csv, mode="a", header=(i == 0), index=False)

        if (i + 1) % 10 == 0:
            done = [p for p in preds if p]
            acc = sum(p == t for p, t in zip(preds, truths) if p) / max(len(done), 1)
            print(f"  [{i+1:3d}/{len(texts)}]  successful: {len(done)}  running acc: {acc:.1%}")
            if pred:
                print(f"    true: {truths[i]!r}  pred: {pred!r}")
                print(f"    justification: {justif[:120]}")

    results = pd.DataFrame({"text": texts, "true": truths,
                            "pred": preds, "justification": justifs})
    valid = results.dropna(subset=["pred"])

    acc = accuracy_score(valid["true"], valid["pred"])
    f1 = f1_score(valid["true"], valid["pred"], average="macro", zero_division=0)
    print(f"\naccuracy: {acc:.3f}   macro f1: {f1:.3f}   "
          f"(n={len(valid)}, failed={len(results)-len(valid)}, chance=0.500)")
    print(classification_report(valid["true"], valid["pred"],
                                labels=[label_pos, label_neg], digits=3))
    return results, {"acc": acc, "f1": f1}


def plot_confusion_matrices(results_temporal, metrics_temporal,
                            results_lifespan, metrics_lifespan, filename=None):
    # side-by-side confusion matrices for both classification tasks

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, results, metrics, title, labels in [
        (axes[0], results_temporal, metrics_temporal,
         "temporal\n(early era vs late era)", ["early", "late"]),
        (axes[1], results_lifespan, metrics_lifespan,
         "lifespan\n(early career vs late career)", ["early_career", "late_career"]),
    ]:
        valid = results.dropna(subset=["pred"])
        cm = confusion_matrix(valid["true"], valid["pred"], labels=labels)
        ConfusionMatrixDisplay(
            cm, display_labels=[l.replace("_", "\n") for l in labels]
        ).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{title}\nacc={metrics['acc']:.3f}  f1={metrics['f1']:.3f}  (chance=0.500)",
                     fontsize=11, fontweight="bold")

    plt.suptitle("Claude zero-shot classification results",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()
