"""Step 2 of the ladder: the pretrained Twitter-RoBERTa sentiment model with NO
training on our data. Every labeled training tweet is used as test data,
which is fair because the model never saw these tweets.

Usage:
    python eval_zeroshot.py --data training-Obama-Romney-tweets.xlsx
"""
import argparse
import time

import numpy as np

from common import (CANDIDATES, ID_TO_LABEL, compute_metrics, format_metrics,
                    load_training, save_results)
from roberta_common import load_classifier, predict_proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training-Obama-Romney-tweets.xlsx")
    ap.add_argument("--results", default="results.csv")
    args = ap.parse_args()

    df = load_training(args.data)
    tok, model, device = load_classifier()
    print(f"Running zero-shot on {len(df)} tweets using {device} ...")
    t0 = time.time()
    proba = predict_proba(tok, model, device, df["clean"])
    df["pred"] = [ID_TO_LABEL[i] for i in np.argmax(proba, axis=1)]
    print(f"Done in {time.time() - t0:.0f}s")

    rows = []
    for cand in CANDIDATES:
        g = df[df["candidate"] == cand]
        m = compute_metrics(g["label"], g["pred"])
        print(f"  [zero-shot] {cand:7s} {format_metrics(m)}")
        rows.append({"method": "roberta_zeroshot", "setting": "none", "candidate": cand, **m})
    save_results(rows, args.results)

    # Useful for the report: how the predictions are distributed vs the true labels
    print("\nPredicted vs true label counts (rows = true, cols = predicted):")
    for cand in CANDIDATES:
        g = df[df["candidate"] == cand]
        print(f"\n{cand}")
        print(g.groupby(["label", "pred"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
