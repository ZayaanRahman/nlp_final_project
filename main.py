"""
Linguistic drift in Amazon Fashion reviews: temporal and lifespan analysis.
Zayaan Rahman and Syed Ali, NLP Final Project, 4/21/2025

Run: uv run python main.py
Set ANTHROPIC_API_KEY env var before running the Claude classification step.
"""

import os
import warnings
import logging
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
logging.disable(logging.INFO)

from data import (
    load_amazon_reviews, count_tokens, tokenize,
    print_dataset_stats, compute_user_lifespans, attach_life_stage,
    get_early_late_career, print_lifespan_stats, split_by_era,
    print_temporal_stats, print_departed_stats,
)
from analysis import (
    compute_dla, print_top_words, plot_dla,
    build_classification_dataset, run_tfidf_classifier,
    print_classification_results, plot_top_features,
    compute_perplexity_analysis, plot_perplexity,
    tokenize_corpus, train_word2vec, save_word2vec, load_word2vec,
    compute_centroid_drift, compute_monthly_centroids, compute_residual_drift,
    sample_vectors, sample_residual_vectors, cosine_distance,
    plot_pca_two_groups, plot_monthly_drift_line, plot_monthly_trajectory_umap,
    plot_rating_by_lifestage,
)
from claude_classify import (
    run_claude_task, temporal_prompt, lifespan_prompt,
    plot_confusion_matrices,
)

LANDMARK_WORDS = [
    "office", "review", "occasion", "gift",
    "seller", "photo", "mask", "breathable",
    "workout", "stretch", "arrived", "packaging",
    "material", "recommend", "sustainable", "sized",
    "plus", "comfortable", "honest", "unfiltered", "promotion",
    "soft",
]


def main():
    # ── Load data ──────────────────────────────────────────────────────────
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    amazon_df = load_amazon_reviews()
    total_tokens = count_tokens(amazon_df)
    print_dataset_stats(amazon_df, total_tokens)

    # ── Build lifespan and era splits ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("LIFESPAN SPLITS")
    print("=" * 60)
    user_df, df_filtered = compute_user_lifespans(amazon_df)
    df_dep = attach_life_stage(df_filtered, user_df)
    early_career, late_career, eligible_users = get_early_late_career(df_dep)
    print_lifespan_stats(user_df, early_career, late_career, eligible_users)

    print("\n" + "=" * 60)
    print("TEMPORAL SPLITS")
    print("=" * 60)
    early_era, late_era = split_by_era(amazon_df)
    print_temporal_stats(early_era, late_era)

    # pre-tokenize once
    for df in [df_dep, early_career, late_career, early_era, late_era]:
        df["tokens"] = df["text"].apply(tokenize)

    # ── Descriptive stats ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DEPARTED USER STATS")
    print("=" * 60)
    print_departed_stats(user_df, df_dep)
    plot_rating_by_lifestage(df_dep, filename="rating_by_lifestage.png")

    # ── DLA ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DLA: TEMPORAL")
    print("=" * 60)
    dla_temporal = compute_dla(early_era, late_era)
    print_top_words(dla_temporal, "early era (2014-2016)", "late era (2020-2022)")
    plot_dla(dla_temporal, "early era (2014-2016)", "late era (2020-2022)",
             filename="dla_temporal.png")

    print("\n" + "=" * 60)
    print("DLA: LIFESPAN")
    print("=" * 60)
    dla_lifespan = compute_dla(early_career, late_career)
    print_top_words(dla_lifespan, "early career", "late career")
    plot_dla(dla_lifespan, "early career", "late career",
             filename="dla_lifespan.png")

    # ── TF-IDF classification ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TF-IDF CLASSIFICATION: TEMPORAL")
    print("=" * 60)
    X_train, X_test, y_train, y_test = build_classification_dataset(early_era, late_era)
    clf_temp, vec_temp, y_pred_temp, metrics_temp = run_tfidf_classifier(
        X_train, X_test, y_train, y_test)
    print_classification_results(y_test, y_pred_temp, "early era", "late era")
    plot_top_features(clf_temp, vec_temp, "early era", "late era",
                      filename="clf_temporal_features.png")

    print("\n" + "=" * 60)
    print("TF-IDF CLASSIFICATION: LIFESPAN")
    print("=" * 60)
    X_train, X_test, y_train, y_test = build_classification_dataset(early_career, late_career)
    clf_life, vec_life, y_pred_life, metrics_life = run_tfidf_classifier(
        X_train, X_test, y_train, y_test)
    print_classification_results(y_test, y_pred_life, "early career", "late career")
    plot_top_features(clf_life, vec_life, "early career", "late career",
                      filename="clf_lifespan_features.png")

    print(f"\n{'task':<35} {'accuracy':>9} {'macro f1':>9}")
    print("-" * 55)
    print(f"{'temporal':35} {metrics_temp['acc']:9.3f} {metrics_temp['f1']:9.3f}")
    print(f"{'lifespan':35} {metrics_life['acc']:9.3f} {metrics_life['f1']:9.3f}")
    print(f"{'chance baseline':35} {'0.500':>9} {'0.500':>9}")

    # ── Perplexity ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PERPLEXITY: TEMPORAL")
    print("=" * 60)
    self_ppls_temp, late_ppls_temp, ratio_temp = compute_perplexity_analysis(
        early_era, late_era)
    plot_perplexity(self_ppls_temp, late_ppls_temp,
                    "early era (2014-2016)", "late era (2020-2022)",
                    filename="ppl_temporal.png")

    print("\n" + "=" * 60)
    print("PERPLEXITY: LIFESPAN")
    print("=" * 60)
    self_ppls_life, late_ppls_life, ratio_life = compute_perplexity_analysis(
        early_career, late_career)
    plot_perplexity(self_ppls_life, late_ppls_life,
                    "early career", "late career",
                    filename="ppl_lifespan.png")

    print(f"\n{'task':<20} {'ratio':>8}")
    print("-" * 30)
    print(f"{'temporal':<20} {ratio_temp:8.3f}")
    print(f"{'lifespan':<20} {ratio_life:8.3f}")

    # ── Word2Vec ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("WORD2VEC")
    print("=" * 60)
    w2v_path = "word2vec.model"
    if os.path.exists(w2v_path):
        w2v = load_word2vec(w2v_path)
    else:
        corpus = tokenize_corpus(amazon_df)
        w2v = train_word2vec(corpus)
        save_word2vec(w2v, w2v_path)

    # ── Centroid drift ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CENTROID DRIFT")
    print("=" * 60)
    print("computing temporal centroid drift...")
    temporal_dist, c_temp_early, c_temp_late = compute_centroid_drift(
        early_era, late_era, w2v.wv)

    print("computing lifespan centroid drift...")
    lifespan_dist, c_life_early, c_life_late = compute_centroid_drift(
        early_career, late_career, w2v.wv)

    print(f"\ntemporal centroid distance : {temporal_dist:.4f}")
    print(f"lifespan centroid distance : {lifespan_dist:.4f}")

    print("\ncomputing monthly centroids...")
    monthly_centroids = compute_monthly_centroids(amazon_df, w2v.wv)

    print("\ncomputing residual lifespan drift...")
    raw_dist, res_dist = compute_residual_drift(
        early_career, late_career, w2v.wv, monthly_centroids)

    print(f"\nraw lifespan distance      : {raw_dist:.4f}")
    print(f"residual lifespan distance : {res_dist:.4f}")
    print(f"temporal distance          : {temporal_dist:.4f}")

    # ── PCA plots ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PCA PLOTS")
    print("=" * 60)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    print("sampling temporal vectors...")
    plot_pca_two_groups(
        sample_vectors(early_era,    w2v.wv),
        sample_vectors(late_era,     w2v.wv),
        "early era (2014-2016)", "late era (2020-2022)",
        temporal_dist, axes[0]
    )

    print("sampling lifespan vectors...")
    plot_pca_two_groups(
        sample_vectors(early_career, w2v.wv),
        sample_vectors(late_career,  w2v.wv),
        "early career", "late career",
        lifespan_dist, axes[1]
    )

    print("sampling residual vectors...")
    vecs_res_early = sample_residual_vectors(early_career, w2v.wv, monthly_centroids)
    vecs_res_late  = sample_residual_vectors(late_career,  w2v.wv, monthly_centroids)
    res_centroid_dist = cosine_distance(vecs_res_early.mean(axis=0),
                                        vecs_res_late.mean(axis=0))
    plot_pca_two_groups(
        vecs_res_early, vecs_res_late,
        "early career (residual)", "late career (residual)",
        res_centroid_dist, axes[2]
    )

    plt.suptitle("PCA: Word2Vec Document Embeddings  (large markers = group centroids)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("pca_centroid_drift.png", dpi=150, bbox_inches="tight")
    plt.show()

    print(f"\ntemporal          : {temporal_dist:.4f}")
    print(f"lifespan raw      : {lifespan_dist:.4f}")
    print(f"lifespan residual : {res_centroid_dist:.4f}")

    # ── Monthly drift ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("MONTHLY DRIFT")
    print("=" * 60)
    plot_monthly_drift_line(monthly_centroids, filename="monthly_drift_line.png")
    plot_monthly_trajectory_umap(
        monthly_centroids, w2v.wv, LANDMARK_WORDS,
        filename="monthly_trajectory_umap.png")

    # ── Claude zero-shot classification ────────────────────────────────────
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("\nSkipping Claude classification: set ANTHROPIC_API_KEY to run.")
        return

    print("\n" + "=" * 60)
    print("CLAUDE ZERO-SHOT CLASSIFICATION")
    print("=" * 60)
    results_temporal, metrics_temporal = run_claude_task(
        early_era, late_era, "early", "late",
        temporal_prompt, "temporal", "claude_temporal_results.csv", api_key)

    results_lifespan, metrics_lifespan = run_claude_task(
        early_career, late_career, "early_career", "late_career",
        lifespan_prompt, "lifespan", "claude_lifespan_results.csv", api_key)

    plot_confusion_matrices(results_temporal, metrics_temporal,
                            results_lifespan, metrics_lifespan,
                            filename="claude_confusion_matrices.png")

    print(f"\n{'task':<35} {'accuracy':>9} {'macro f1':>9}")
    print("-" * 55)
    print(f"{'claude temporal (zero-shot)':<35} {metrics_temporal['acc']:9.3f} {metrics_temporal['f1']:9.3f}")
    print(f"{'claude lifespan (zero-shot)':<35} {metrics_lifespan['acc']:9.3f} {metrics_lifespan['f1']:9.3f}")
    print(f"{'tfidf temporal':<35} {metrics_temp['acc']:9.3f} {metrics_temp['f1']:9.3f}")
    print(f"{'tfidf lifespan':<35} {metrics_life['acc']:9.3f} {metrics_life['f1']:9.3f}")
    print(f"\nchance baseline: 0.500")


if __name__ == "__main__":
    main()
