"""
DLA, TF-IDF classification, bigram LM, Word2Vec, and centroid drift analysis.
Zayaan Rahman and Syed Ali, NLP Final Project
"""

import math
import time
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter
from scipy import stats

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

import umap
from gensim.models import Word2Vec

from data import tokenize


# ── DLA ─────────────────────────────────────────────────────────────────────

def compute_dla(df_a, df_b, min_count=3):
    # computes log-odds z-score for every word in the joint vocabulary
    # returns dataframe sorted by z-score descending
    # positive z = distinctive to df_a, negative z = distinctive to df_b

    tokens_a = [tok for tokens in df_a["tokens"].dropna() for tok in tokens]
    tokens_b = [tok for tokens in df_b["tokens"].dropna() for tok in tokens]

    count_a, count_b = Counter(tokens_a), Counter(tokens_b)
    n_a, n_b = len(tokens_a), len(tokens_b)
    alpha_0 = n_a + n_b

    rows = []
    for w in set(count_a) | set(count_b):
        f_a, f_b = count_a.get(w, 0), count_b.get(w, 0)
        alpha_w = f_a + f_b
        if alpha_w < min_count:
            continue

        log_a = np.log((f_a + alpha_w) / (n_a + alpha_0 - f_a - alpha_w))
        log_b = np.log((f_b + alpha_w) / (n_b + alpha_0 - f_b - alpha_w))
        delta = log_a - log_b
        sigma = np.sqrt(1 / (f_a + alpha_w) + 1 / (f_b + alpha_w))

        rows.append({"word": w, "z_score": delta / sigma,
                     "count_a": f_a, "count_b": f_b})

    return pd.DataFrame(rows).sort_values("z_score", ascending=False).reset_index(drop=True)


def print_top_words(dla_df, label_a, label_b, n=50):
    # prints top n words for each side with z-scores and counts

    print(f"top {n} words distinctive to {label_a}:")
    print(dla_df.head(n)[["word", "z_score", "count_a", "count_b"]].to_string(index=False))
    print(f"\ntop {n} words distinctive to {label_b}:")
    print(dla_df.tail(n).sort_values("z_score")[["word", "z_score", "count_a", "count_b"]].to_string(index=False))


def plot_dla(dla_df, label_a, label_b, n=20, filename=None):
    # side-by-side bar charts of top n words for each side

    top_a = dla_df.head(n)
    top_b = dla_df.tail(n).sort_values("z_score")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].barh(top_a["word"], top_a["z_score"], color="#3498DB", alpha=0.85)
    axes[0].set_title(f"distinctive to: {label_a}", fontweight="bold")
    axes[0].set_xlabel("z-score (log-odds)")

    axes[1].barh(top_b["word"], top_b["z_score"], color="#E74C3C", alpha=0.85)
    axes[1].set_title(f"distinctive to: {label_b}", fontweight="bold")
    axes[1].set_xlabel("z-score (log-odds)")
    axes[1].invert_xaxis()

    plt.suptitle(f"DLA: {label_a} vs {label_b}\n(Monroe et al. 2008 log-odds)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()


# ── TF-IDF classification ────────────────────────────────────────────────────

def build_classification_dataset(df_a, df_b, max_per_class=50000, seed=42):
    # balances classes by sampling up to max_per_class from each
    # joins pre-tokenized token lists to strings for TF-IDF
    # returns stratified 75/25 train/test split

    df_a = df_a[df_a["tokens"].apply(len) > 0]
    df_b = df_b[df_b["tokens"].apply(len) > 0]

    n = min(len(df_a), len(df_b), max_per_class)

    texts_a = df_a.sample(n, random_state=seed)["tokens"].apply(" ".join).tolist()
    texts_b = df_b.sample(n, random_state=seed)["tokens"].apply(" ".join).tolist()

    X = np.array(texts_a + texts_b)
    y = np.array([0] * n + [1] * n)

    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)


def run_tfidf_classifier(X_train, X_test, y_train, y_test):
    # vectorizes with TF-IDF, trains logistic regression, returns model and metrics

    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 1), sublinear_tf=True)
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec = vec.transform(X_test)

    clf = LogisticRegression(solver="saga", max_iter=1000, C=1.0,
                             n_jobs=-1, random_state=42)
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    return clf, vec, y_pred, {"acc": acc, "f1": f1}


def print_classification_results(y_test, y_pred, label_a, label_b):
    # prints per-class and overall classification metrics

    print(classification_report(y_test, y_pred,
                                target_names=[label_a, label_b], digits=3))


def plot_top_features(clf, vec, label_a, label_b, n=15, filename=None):
    # bar charts of top n TF-IDF features for each class
    # positive coefficients predict label_b, negative predict label_a

    coefs = clf.coef_[0]
    names = vec.get_feature_names_out()

    top_a = [(names[i], coefs[i]) for i in np.argsort(coefs)[:n]]
    top_b = [(names[i], coefs[i]) for i in np.argsort(coefs)[-n:][::-1]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    words_a, scores_a = zip(*top_a)
    axes[0].barh(words_a[::-1], scores_a[::-1], color="#3498DB", alpha=0.85)
    axes[0].set_title(f"top features: {label_a}", fontweight="bold")
    axes[0].set_xlabel("logistic regression coefficient")

    words_b, scores_b = zip(*top_b)
    axes[1].barh(words_b[::-1], scores_b[::-1], color="#E74C3C", alpha=0.85)
    axes[1].set_title(f"top features: {label_b}", fontweight="bold")
    axes[1].set_xlabel("logistic regression coefficient")

    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()


# ── Bigram language model ────────────────────────────────────────────────────

class BigramLM:

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.bigram_counts = Counter()
        self.unigram_counts = Counter()
        self.vocab = set()

    def train(self, token_lists):
        # builds bigram and unigram counts from a list of token lists

        for tokens in token_lists:
            if len(tokens) < 2:
                continue
            for tok in tokens:
                self.unigram_counts[tok] += 1
                self.vocab.add(tok)
            for i in range(len(tokens) - 1):
                self.bigram_counts[(tokens[i], tokens[i + 1])] += 1

    def log_prob(self, w1, w2):
        # smoothed log probability of bigram (w1, w2)

        V = len(self.vocab)
        num = self.bigram_counts.get((w1, w2), 0) + self.alpha
        den = self.unigram_counts.get(w1, 0) + self.alpha * V
        return math.log(num / den) if V > 0 else -math.log(1e-10)

    def perplexity(self, token_lists):
        # corpus level perplexity over a list of token lists

        total_lp, n_bigrams = 0.0, 0
        for tokens in token_lists:
            if len(tokens) < 2:
                continue
            for i in range(len(tokens) - 1):
                total_lp  += self.log_prob(tokens[i], tokens[i + 1])
                n_bigrams += 1

        if n_bigrams == 0:
            return float("inf")
        return math.exp(-total_lp / n_bigrams)

    def perplexity_per_doc(self, token_lists):
        # per-document perplexity list for statistical testing

        return [self.perplexity([t]) for t in token_lists if len(t) >= 2]


def compute_perplexity_analysis(df_early, df_late, train_frac=0.75, seed=42):
    # trains bigram LM on early reviews, evaluates on held-out early (self) and late
    # returns self_ppls, late_ppls, and ppl ratio (late/self)
    # higher ratio = late reviews are more surprising to the early model = more drift

    early_toks = [t for t in df_early["tokens"] if len(t) >= 2]
    late_toks = [t for t in df_late["tokens"]  if len(t) >= 2]

    rng = random.Random(seed)
    rng.shuffle(early_toks)
    n_train = int(len(early_toks) * train_frac)
    train_toks = early_toks[:n_train]
    self_toks = early_toks[n_train:]

    print(f"training: {len(train_toks):,}  self test: {len(self_toks):,}  late test: {len(late_toks):,}")

    lm = BigramLM()
    lm.train(train_toks)

    self_ppls = pd.Series(lm.perplexity_per_doc(self_toks))
    late_ppls = pd.Series(lm.perplexity_per_doc(late_toks))

    ratio = late_ppls.median() / self_ppls.median()
    stat, p = stats.mannwhitneyu(late_ppls, self_ppls, alternative="greater")

    print(f"median self PPL : {self_ppls.median():.1f}")
    print(f"median late PPL : {late_ppls.median():.1f}")
    print(f"ratio           : {ratio:.3f}")
    print(f"mann-whitney    : p={p:.4f}  ({'significant' if p < 0.05 else 'not significant'} at alpha=0.05)")

    return self_ppls, late_ppls, ratio


def plot_perplexity(self_ppls, late_ppls, label_early, label_late, filename=None):
    # overlapping histograms of self vs late perplexity, clipped at 95th percentile

    clip = max(self_ppls.quantile(0.95), late_ppls.quantile(0.95))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(self_ppls.clip(upper=clip), bins=40, alpha=0.6, color="#2ECC71",
            label=f"{label_early}  median={self_ppls.median():.1f}")
    ax.hist(late_ppls.clip(upper=clip), bins=40, alpha=0.6, color="#E74C3C",
            label=f"{label_late}  median={late_ppls.median():.1f}")

    ax.set_xlabel("perplexity (lower = more predictable to early model)")
    ax.set_ylabel("reviews")
    ax.legend()
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()


# ── Word2Vec ─────────────────────────────────────────────────────────────────

def tokenize_corpus(df):
    # tokenizes all reviews into token lists for Word2Vec training
    # skips reviews with fewer than 2 tokens

    corpus = []
    skipped = 0
    t0 = time.time()

    for i, text in enumerate(df["text"].dropna()):
        toks = tokenize(text)
        if len(toks) >= 2:
            corpus.append(toks)
        else:
            skipped += 1
        if (i + 1) % 500_000 == 0:
            print(f"  {i+1:,} reviews processed ({time.time() - t0:.0f}s)")

    print(f"done: {len(corpus):,} kept, {skipped:,} skipped ({time.time() - t0:.0f}s)")
    return corpus


def train_word2vec(corpus, vector_size=100, window=5, min_count=5, workers=4, seed=42):
    # trains CBOW Word2Vec; faster than skip-gram, sufficient at this data scale
    # epochs=3 is enough for a corpus this size

    t0 = time.time()
    model = Word2Vec(
        sentences=corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=0,
        epochs=3,
        workers=workers,
        seed=seed,
    )

    print(f"training complete ({time.time() - t0:.0f}s)  vocab: {len(model.wv):,} words")
    return model


def save_word2vec(model, path="word2vec.model"):
    model.save(path)
    print(f"model saved to {path}")


def load_word2vec(path="word2vec.model"):
    model = Word2Vec.load(path)
    print(f"model loaded from {path}  vocab: {len(model.wv):,} words")
    return model


# ── Centroid drift ───────────────────────────────────────────────────────────

def get_doc_vector(tokens, wv):
    # average Word2Vec vectors for a token list, None if no tokens in vocab

    vecs = [wv[t] for t in tokens if t in wv]
    return np.mean(vecs, axis=0) if vecs else None


def compute_centroid(df, wv):
    # mean document vector across all reviews in df, using tokens column

    vecs = []
    for tokens in df["tokens"].dropna():
        vec = get_doc_vector(tokens, wv)
        if vec is not None:
            vecs.append(vec)
    return np.mean(vecs, axis=0) if vecs else None


def cosine_distance(v1, v2):
    return 1.0 - np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)


def compute_centroid_drift(df_a, df_b, wv):
    # cosine distance between centroids of two review groups
    # returns distance, centroid_a, centroid_b

    c_a = compute_centroid(df_a, wv)
    c_b = compute_centroid(df_b, wv)
    return cosine_distance(c_a, c_b), c_a, c_b


def compute_monthly_centroids(df, wv, start_year=2014, end_year=2022,
                              sample_per_month=3000, seed=42):
    # one centroid per calendar month, keyed by (year, month)
    # tokenizes on the fly since amazon_df has no tokens column
    # months with fewer than 50 reviews are skipped

    df = df.copy()
    df["year"] = pd.to_datetime(df["timestamp_sec"], unit="s").dt.year
    df["month"] = pd.to_datetime(df["timestamp_sec"], unit="s").dt.month
    df = df[df["year"].between(start_year, end_year)]

    rng = random.Random(seed)
    centroids = {}

    for (year, month), group in df.groupby(["year", "month"]):
        texts = group["text"].dropna().tolist()
        if len(texts) < 50:
            continue
        sample = rng.sample(texts, min(sample_per_month, len(texts)))
        vecs = [v for text in sample
                  for v in [get_doc_vector(tokenize(text), wv)] if v is not None]
        if vecs:
            centroids[(year, month)] = np.mean(vecs, axis=0)

    print(f"computed {len(centroids)} monthly centroids ({start_year}-{end_year})")
    return centroids


def compute_residual_drift(df_early, df_late, wv, monthly_centroids):
    # computes lifespan centroid distance before and after subtracting monthly centroid
    # subtracting the monthly centroid removes era-level vocabulary from each review,
    # isolating genuine career-stage drift from temporal confounding

    def get_residual_vecs(df):
        vecs = []
        for _, row in df.iterrows():
            vec = get_doc_vector(row["tokens"], wv)
            if vec is None:
                continue
            key = (pd.Timestamp(row["timestamp_sec"], unit="s").year,
                   pd.Timestamp(row["timestamp_sec"], unit="s").month)
            if key not in monthly_centroids:
                continue
            vecs.append(vec - monthly_centroids[key])
        return vecs

    raw_dist, _, _ = compute_centroid_drift(df_early, df_late, wv)

    res_early = get_residual_vecs(df_early)
    res_late = get_residual_vecs(df_late)
    c_e = np.mean(res_early, axis=0)
    c_l = np.mean(res_late,  axis=0)
    res_dist = cosine_distance(c_e, c_l)

    return raw_dist, res_dist


def sample_vectors(df, wv, sample_n=3000, seed=42):
    # samples reviews from df and returns document vectors using tokens column

    df = df.dropna(subset=["tokens"]).sample(min(sample_n, len(df)), random_state=seed)
    vecs = [v for tokens in df["tokens"] for v in [get_doc_vector(tokens, wv)] if v is not None]
    return np.array(vecs)


def sample_residual_vectors(df, wv, monthly_centroids, sample_n=3000, seed=42):
    # samples reviews and subtracts each review's monthly centroid vector

    df = df.dropna(subset=["tokens", "timestamp_sec"]).sample(
        min(sample_n, len(df)), random_state=seed)

    vecs = []
    for _, row in df.iterrows():
        vec = get_doc_vector(row["tokens"], wv)
        if vec is None:
            continue
        dt = pd.Timestamp(row["timestamp_sec"], unit="s")
        key = (dt.year, dt.month)
        if key not in monthly_centroids:
            continue
        vecs.append(vec - monthly_centroids[key])

    return np.array(vecs)


# ── PCA visualization ────────────────────────────────────────────────────────

def plot_pca_two_groups(vecs_a, vecs_b, label_a, label_b, centroid_dist, ax,
                        color_a="#3498DB", color_b="#E74C3C"):
    # fits PCA on combined vectors and plots first 2 components
    # centroid markers are exact since PCA is a linear transform

    all_vecs = np.vstack([vecs_a, vecs_b])
    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(all_vecs)
    proj_a = proj[:len(vecs_a)]
    proj_b = proj[len(vecs_a):]

    ax.scatter(proj_a[:, 0], proj_a[:, 1], c=color_a, label=label_a, s=4, alpha=0.3)
    ax.scatter(proj_b[:, 0], proj_b[:, 1], c=color_b, label=label_b, s=4, alpha=0.3)

    for proj_g, color in [(proj_a, color_a), (proj_b, color_b)]:
        cx, cy = proj_g[:, 0].mean(), proj_g[:, 1].mean()
        ax.scatter(cx, cy, c=color, s=250, edgecolors="black", linewidths=1.5, zorder=5)

    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.1%} variance)")
    ax.set_title(f"{label_a} vs {label_b}\ncentroid dist = {centroid_dist:.4f}",
                 fontweight="bold")
    ax.legend(markerscale=3, fontsize=9)


# ── Monthly drift plots ──────────────────────────────────────────────────────

def plot_monthly_drift_line(monthly_centroids, filename=None):
    # plots cosine distance between consecutive monthly centroids over time
    # highlights top drift months and shades the pandemic year

    keys = sorted(monthly_centroids.keys())
    dates = [pd.Timestamp(year=y, month=m, day=1) for y, m in keys]
    vecs = [monthly_centroids[k] for k in keys]
    distances = [cosine_distance(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]

    dist_series = pd.Series(distances, index=dates[1:])

    print("top 5 month-over-month drift:")
    for date, val in dist_series.nlargest(5).items():
        print(f"  {date.strftime('%Y-%m')} : {val:.5f}")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates[1:], distances, color="#3498DB", lw=1.5, alpha=0.7)
    ax.fill_between(dates[1:], distances, alpha=0.15, color="#3498DB")

    for date, val in dist_series.nlargest(3).items():
        ax.axvline(date, color="#E74C3C", lw=1.2, ls="--", alpha=0.6)
        ax.text(date, val, f" {date.strftime('%Y-%m')}",
                fontsize=8, color="#E74C3C", va="bottom")

    ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31"),
               alpha=0.08, color="#E74C3C", label="2020 (pandemic)")
    ax.set_xlabel("month")
    ax.set_ylabel("cosine distance from previous month")
    ax.set_title("month-over-month semantic drift in Amazon Fashion reviews",
                 fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()

    return dist_series


def plot_monthly_trajectory_umap(monthly_centroids, wv, landmark_words,
                                  exclude_before="2015-01", seed=42, filename=None):
    # note: AI assistance used to generate UMAP visualizations
    # projects monthly centroids + word landmarks into 2D UMAP
    # path colored blue (early) to red (late), word landmarks shown in grey

    cutoff = pd.Timestamp(exclude_before)
    keys = sorted(k for k in monthly_centroids
                         if pd.Timestamp(year=k[0], month=k[1], day=1) >= cutoff)
    dates = [pd.Timestamp(year=y, month=m, day=1) for y, m in keys]
    cent_vecs = [monthly_centroids[k] for k in keys]

    valid_words = [w for w in landmark_words if w in wv]
    word_vecs = [wv[w] for w in valid_words]

    all_vecs = np.vstack(cent_vecs + word_vecs)
    n_cents = len(cent_vecs)

    reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1)
    embedded = reducer.fit_transform(all_vecs)

    cent_coords = embedded[:n_cents]
    word_coords = embedded[n_cents:]

    n = len(dates)
    cmap = plt.cm.coolwarm
    colors = [cmap(i / (n - 1)) for i in range(n)]

    fig, ax = plt.subplots(figsize=(14, 10))

    ax.scatter(word_coords[:, 0], word_coords[:, 1],
               c="#BDC3C7", s=80, zorder=2, alpha=0.9)
    for i, word in enumerate(valid_words):
        ax.annotate(word, (word_coords[i, 0], word_coords[i, 1]),
                    fontsize=10, color="#555555",
                    xytext=(5, 5), textcoords="offset points")

    for i in range(n - 1):
        ax.plot([cent_coords[i, 0], cent_coords[i + 1, 0]],
                [cent_coords[i, 1], cent_coords[i + 1, 1]],
                color="#888888", lw=0.8, alpha=0.5, zorder=3)

    sc = ax.scatter(cent_coords[:, 0], cent_coords[:, 1],
                    c=range(n), cmap="coolwarm", s=40, zorder=4,
                    alpha=0.9, edgecolors="none")

    for i, (date, coord) in enumerate(zip(dates, cent_coords)):
        if date.month == 1:
            ax.annotate(str(date.year), coord, fontsize=10, fontweight="bold",
                        color=colors[i], xytext=(6, 6), textcoords="offset points")

    pandemic_idx = [i for i, d in enumerate(dates)
                    if d.year == 2020 and d.month in [3, 4]]
    if pandemic_idx:
        for idx in pandemic_idx:
            ax.scatter(*cent_coords[idx], s=120, zorder=6,
                       edgecolors="black", facecolors="none", linewidths=1.5)
        ax.annotate("COVID-19\n(Mar-Apr 2020)", cent_coords[pandemic_idx[0]],
                    fontsize=9, color="black", xytext=(10, -20),
                    textcoords="offset points",
                    arrowprops=dict(arrowstyle="->", color="black", lw=1))

    cbar = plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("time  (blue=2015, red=2022)", fontsize=10)
    cbar.set_ticks([])

    ax.set_title("monthly semantic drift trajectory  (2015-2022)\n"
                 "blue → red = early to late  |  grey = word landmarks",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("UMAP dimension 1")
    ax.set_ylabel("UMAP dimension 2")
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()


# ── Rating trajectory ────────────────────────────────────────────────────────

def plot_rating_by_lifestage(df_dep, filename=None):
    # mean rating across life stage bins with 95% CI
    # shows whether reviewers become more or less positive over their career

    stage_stats = (df_dep.groupby("life_stage_bin")["rating_int"]
                         .agg(["mean", "sem"])
                         .reset_index())

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.errorbar(stage_stats["life_stage_bin"], stage_stats["mean"],
                yerr=1.96 * stage_stats["sem"],
                fmt="o-", color="#3498DB", lw=2, capsize=4, markersize=6)

    ax.set_xlabel("life stage  (1 = earliest reviews, 10 = latest)")
    ax.set_ylabel("mean rating")
    ax.set_title("rating across reviewer lifespan", fontweight="bold")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(1, 5)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()
