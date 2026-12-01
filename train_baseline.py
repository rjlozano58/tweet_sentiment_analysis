"""Step 1 of the ladder: TF-IDF + Logistic Regression.

Compares two settings with k-fold cross-validation:
  * separate  - one model per candidate (trained only on that candidate's tweets)
  * combined  - one model trained on both candidates' tweets
Then trains final models on all the data and saves them to models/.

Usage:
    python train_baseline.py --data training-Obama-Romney-tweets.xlsx
"""
import argparse
import os

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

from common import (CANDIDATES, compute_metrics, format_metrics, load_training,
                    save_results, summarize_folds)


def make_model(C=1.0):
    features = FeatureUnion([
        # word unigrams + bigrams ("not good", "great job")
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 lowercase=True, token_pattern=r"(?u)[#@]?\w+|[^\w\s]")),
        # character 2-5 grams inside words: robust to typos, hashtags, elongations
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 sublinear_tf=True, lowercase=True)),
    ])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    return Pipeline([("features", features), ("clf", clf)])


def cv_separate(df, folds, C, seed):
    rows = []
    for cand in CANDIDATES:
        d = df[df["candidate"] == cand].reset_index(drop=True)
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        fold_metrics = []
        for tr, te in skf.split(d["clean"], d["label"]):
            m = make_model(C).fit(d["clean"].iloc[tr], d["label"].iloc[tr])
            fold_metrics.append(compute_metrics(d["label"].iloc[te], m.predict(d["clean"].iloc[te])))
        mean = summarize_folds(fold_metrics)
        print(f"  [separate] {cand:7s} {format_metrics(mean)}")
        rows.append({"method": "tfidf_logreg", "setting": "separate", "candidate": cand, **mean})
    return rows


def cv_combined(df, folds, C, seed):
    # stratify on candidate + label so each fold has the same mix
    strata = df["candidate"] + "_" + df["label"].astype(str)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    per_cand = {c: [] for c in CANDIDATES}
    for tr, te in skf.split(df["clean"], strata):
        m = make_model(C).fit(df["clean"].iloc[tr], df["label"].iloc[tr])
        test = df.iloc[te].copy()
        test["pred"] = m.predict(test["clean"])
        for cand in CANDIDATES:
            g = test[test["candidate"] == cand]
            per_cand[cand].append(compute_metrics(g["label"], g["pred"]))
    rows = []
    for cand in CANDIDATES:
        mean = summarize_folds(per_cand[cand])
        print(f"  [combined] {cand:7s} {format_metrics(mean)}")
        rows.append({"method": "tfidf_logreg", "setting": "combined", "candidate": cand, **mean})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training-Obama-Romney-tweets.xlsx")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--C", type=float, default=1.0, help="inverse regularisation strength")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results", default="results.csv")
    ap.add_argument("--skip-cv", action="store_true", help="only train and save final models")
    args = ap.parse_args()

    df = load_training(args.data)
    print(f"Loaded {len(df)} labeled tweets:")
    print(df.groupby(["candidate", "label"]).size().unstack().to_string(), "\n")

    if not args.skip_cv:
        print(f"{args.folds}-fold cross-validation (C={args.C})")
        rows = cv_separate(df, args.folds, args.C, args.seed) + cv_combined(df, args.folds, args.C, args.seed)
        for r in rows:
            r["C"] = args.C
        save_results(rows, args.results)
        print(f"\nResults appended to {args.results}")

    # Final models trained on all the data
    os.makedirs("models", exist_ok=True)
    separate = {c: make_model(args.C).fit(df.loc[df.candidate == c, "clean"], df.loc[df.candidate == c, "label"])
                for c in CANDIDATES}
    joblib.dump(separate, "models/baseline_separate.joblib")
    combined = make_model(args.C).fit(df["clean"], df["label"])
    joblib.dump(combined, "models/baseline_combined.joblib")
    print("Saved models/baseline_separate.joblib and models/baseline_combined.joblib")


if __name__ == "__main__":
    main()
