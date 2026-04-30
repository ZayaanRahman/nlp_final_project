"""
Data loading, tokenization, and dataset construction.
Zayaan Rahman and Syed Ali, NLP Final Project
"""

import re
import pandas as pd
import numpy as np
from collections import Counter
from tqdm.auto import tqdm
from datasets import load_dataset


FIELDS = ["rating", "title", "text", "asin", "parent_asin",
          "user_id", "timestamp", "helpful_vote", "verified_purchase"]

TOKEN_PATTERN = re.compile(r"""
    <[^>]+>
    | \$\d+(?:\.\d+)?
    | \d+(?:\.\d+)?
    | [a-z]+(?:['‘’][a-z]+)*
    | [a-z]+-[a-z]+
""", re.VERBOSE | re.IGNORECASE)


def load_amazon_reviews(cat="Amazon_Fashion", max_rev=None, min_length=3):
    # streams reviews from HuggingFace, returns cleaned dataframe

    ds = load_dataset(
        "json",
        data_files=f"hf://datasets/McAuley-Lab/Amazon-Reviews-2023/raw/review_categories/{cat}.jsonl",
        split="train",
        streaming=True,
    )

    records = []

    with tqdm(total=max_rev, desc=cat) as pbar:
        for record in ds:
            if len((record.get("text") or "").strip()) < min_length:
                continue
            row = {f: record.get(f) for f in FIELDS}
            records.append(row)
            pbar.update(1)
            if max_rev and len(records) >= max_rev:
                break

    df = pd.DataFrame(records)
    df["timestamp_sec"] = df["timestamp"] / 1000
    df["rating_int"] = df["rating"].astype(int)
    df["helpful_vote"] = df["helpful_vote"].fillna(0).astype(int)

    return df


def tokenize(text):
    # returns lowercase token list, empty list for bad input

    if not isinstance(text, str) or not text.strip():
        return []
    return [t.lower() for t in TOKEN_PATTERN.findall(text) if not t.startswith('<')]


def count_tokens(df):
    # total token count across all reviews in a dataframe
    return sum(len(tokenize(t)) for t in tqdm(df["text"].dropna(), desc="counting tokens"))


def print_dataset_stats(df, total_tokens):
    # prints corpus overview; size, users, dates, tokens, ratings, user thresholds

    dates = pd.to_datetime(df["timestamp_sec"], unit="s")
    counts = df.groupby("user_id").size()

    print(f"reviews : {len(df):,}")
    print(f"users   : {df['user_id'].nunique():,}")
    print(f"dates   : {dates.min().date()} to {dates.max().date()}")
    print(f"tokens  : {total_tokens:,}")
    print(f"ratings: {df['rating_int'].value_counts().sort_index().to_dict()}")

    print("\nusers by min review count:")
    for t in [1, 2, 5, 10, 20, 50]:
        n_users = (counts >= t).sum()
        n_revs = counts[counts >= t].sum()
        print(f"  >= {t:2d} : {n_users:6,} users  {n_revs:8,} reviews")


def compute_user_lifespans(df, min_reviews=5, inactivity_gap_days=365, active_window_days=365):
    # labels each user as departed/active/ambiguous based on inactivity before cutoff
    # returns user_df and df with date column added

    df = df.copy()
    df["date"] = pd.to_datetime(df["timestamp_sec"], unit="s", utc=True)

    counts = df.groupby("user_id").size()
    df = df[df["user_id"].isin(counts[counts >= min_reviews].index)]

    grp = df.groupby("user_id")
    user_df = pd.DataFrame({
        "n_reviews":  grp.size(),
        "first_date": grp["date"].min(),
        "last_date":  grp["date"].max(),
        "avg_rating": grp["rating_int"].mean(),
    }).reset_index()

    user_df["lifespan_days"] = (
        (user_df["last_date"] - user_df["first_date"]).dt.total_seconds() / 86400
    )

    cutoff = df["date"].max()
    active_cutoff = cutoff - pd.Timedelta(days=active_window_days)

    user_df["departed"] = (
        (cutoff - user_df["last_date"]).dt.total_seconds() / 86400
    ) >= inactivity_gap_days
    user_df.loc[user_df["last_date"] >= active_cutoff, "departed"] = None

    return user_df, df


def attach_life_stage(df, user_df, bins=10):
    # assigns each departed user's review a career stage bin (1=earliest, bins=latest)
    # returns df_dep with life_stage_bin column added

    departed_ids = set(user_df[user_df["departed"] == True]["user_id"])
    df_dep = df[df["user_id"].isin(departed_ids)].copy()
    df_dep = df_dep.sort_values(["user_id", "date"])

    df_dep["review_rank"] = df_dep.groupby("user_id").cumcount() + 1
    n_map = user_df.set_index("user_id")["n_reviews"]
    df_dep["n_total"] = df_dep["user_id"].map(n_map)
    df_dep["life_stage_pct"] = df_dep["review_rank"] / df_dep["n_total"]

    df_dep["life_stage_bin"] = pd.cut(
        df_dep["life_stage_pct"],
        bins=np.linspace(0, 1, bins + 1),
        labels=range(1, bins + 1),
        include_lowest=True
    ).astype(float)

    return df_dep


def get_early_late_career(df_dep, min_reviews=10):
    # splits into early career (bins 1-4) and late career (bins 7-10)
    # returns early_career, late_career, list of eligible user ids

    counts = df_dep.groupby("user_id").size()
    eligible = counts[counts >= min_reviews].index

    df = df_dep[df_dep["user_id"].isin(eligible)]

    early_career = df[df["life_stage_bin"] <= 4].copy()
    late_career = df[df["life_stage_bin"] >= 7].copy()

    return early_career, late_career, list(eligible)


def print_lifespan_stats(user_df, early_career, late_career, eligible_users):
    # summary of the departed user population and early/late career split

    dep = user_df[user_df["departed"] == True]

    print(f"departed users   : {len(dep):,}")
    print(f"eligible users   : {len(eligible_users):,}  (>= 10 reviews)")
    print(f"early career     : {len(early_career):,} reviews  (bins 1-4)")
    print(f"late career      : {len(late_career):,} reviews  (bins 7-10)")
    print(f"avg early/user   : {len(early_career) / len(eligible_users):.1f}")
    print(f"avg late/user    : {len(late_career)  / len(eligible_users):.1f}")

    ls = dep["lifespan_days"]
    print(f"\nlifespan (days)  : mean={ls.mean():.0f}  median={ls.median():.0f}  std={ls.std():.0f}")


def split_by_era(df, early_range=(2014, 2016), late_range=(2020, 2022)):
    # returns early_era and late_era excluding buffer years

    year = pd.to_datetime(df["timestamp_sec"], unit="s").dt.year
    early_era = df[year.between(*early_range)].copy()
    late_era = df[year.between(*late_range)].copy()

    return early_era, late_era


def print_temporal_stats(early_era, late_era):
    # review counts, user counts, and date ranges for each window

    for label, df in [("early era (2014-2016)", early_era), ("late era (2020-2022)", late_era)]:
        dates = pd.to_datetime(df["timestamp_sec"], unit="s")
        print(f"{label}")
        print(f"  reviews : {len(df):,}  |  users : {df['user_id'].nunique():,}")
        print(f"  dates   : {dates.min().date()} to {dates.max().date()}")
        print(f"  ratings : {df['rating_int'].value_counts().sort_index().to_dict()}")


def print_departed_stats(user_df, df_dep):
    # prints token count, review count, lifespan, and rating distribution
    # for the departed user population

    dep = user_df[user_df["departed"] == True]
    total_tokens = count_tokens(df_dep)

    rc = df_dep.groupby("user_id").size()
    ls = dep["lifespan_days"]

    print(f"departed users     : {dep['user_id'].nunique():,}")
    print(f"total reviews      : {len(df_dep):,}")
    print(f"total tokens       : {total_tokens:,}")
    print(f"avg tokens/review  : {total_tokens / len(df_dep):.1f}")
    print(f"\nreviews per user   : mean={rc.mean():.1f}  median={rc.median():.1f}  std={rc.std():.1f}")
    print(f"lifespan (days)    : mean={ls.mean():.0f}  median={ls.median():.0f}  std={ls.std():.0f}")
    print(f"\nrating distribution:")
    for star, count in df_dep["rating_int"].value_counts().sort_index().items():
        print(f"  {star} star : {count:,}  ({100 * count / len(df_dep):.1f}%)")
