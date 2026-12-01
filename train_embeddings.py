"""Step 3 of the ladder: frozen RoBERTa embeddings + Logistic Regression.

RoBERTa is NOT trained here. It only turns each tweet into a 768-number vector
(cached to models/embeddings.npz so this runs once), and a Logistic Regression
is trained on those vectors. Compares separate vs combined with k-fold CV,
then saves final models.

Usage:
    python train_embeddings.py --data training-Obama-Romney-tweets.xlsx
"""
import argparse
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (CANDIDATES, compute_metrics, format_metrics, load_training,
                    save_results, summarize_folds)

CACHE = "models/embeddings.npz"


def make_model(C=0.1):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def get_embeddings(df):
    if os.path.exists(CACHE):
        cached = np.load(CACHE, allow_pickle=True)
        if list(cached["texts"]) == list(df["clean"]):
            print(f"Using cached embeddings from {CACHE}")
            return cached["X"]
    from roberta_common import embed, load_encoder
    tok, model, device = load_encoder()
    print(f"Embedding {len(df)} tweets on {device} (one-time, a few minutes) ...")
    X = embed(tok, model, device, df["clean"])
    os.makedirs("models", exist_ok=True)
    np.savez(CACHE, X=X, texts=np.array(df["clean"], dtype=object))
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training-Obama-Romney-tweets.xlsx")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results", default="results.csv")
    args = ap.parse_args()

    df = load_training(args.data)
    X = get_embeddings(df)
    y = df["label"].to_numpy()
    cand = df["candidate"].to_numpy()
    rows = []

    print(f"\n{args.folds}-fold cross-validation (C={args.C})")
    # separate: one model per candidate
    for c in CANDIDATES:
        idx = np.where(cand == c)[0]
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        fm = []
        for tr, te in skf.split(idx, y[idx]):
            m = make_model(args.C).fit(X[idx[tr]], y[idx[tr]])
            fm.append(compute_metrics(y[idx[te]], m.predict(X[idx[te]])))
        mean = summarize_folds(fm)
        print(f"  [separate] {c:7s} {format_metrics(mean)}")
        rows.append({"method": "roberta_embed_logreg", "setting": "separate", "candidate": c, "C": args.C, **mean})

    # combined: one model for both
    strata = np.char.add(cand.astype(str), y.astype(str))
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    per = {c: [] for c in CANDIDATES}
    for tr, te in skf.split(X, strata):
        m = make_model(args.C).fit(X[tr], y[tr])
        pred = m.predict(X[te])
        for c in CANDIDATES:
            mask = cand[te] == c
            per[c].append(compute_metrics(y[te][mask], pred[mask]))
    for c in CANDIDATES:
        mean = summarize_folds(per[c])
        print(f"  [combined] {c:7s} {format_metrics(mean)}")
        rows.append({"method": "roberta_embed_logreg", "setting": "combined", "candidate": c, "C": args.C, **mean})
    save_results(rows, args.results)

    separate = {c: make_model(args.C).fit(X[cand == c], y[cand == c]) for c in CANDIDATES}
    joblib.dump(separate, "models/embed_separate.joblib")
    joblib.dump(make_model(args.C).fit(X, y), "models/embed_combined.joblib")
    print("Saved models/embed_separate.joblib and models/embed_combined.joblib")


if __name__ == "__main__":
    main()
