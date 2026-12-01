"""Demo script: label every tweet in the professor's test file.

Writes the predicted class (-1, 0, 1) into the "Your class" column of each
sheet (column F if that header isn't found), saves a copy of the workbook, and
also writes a CSV of all predictions.

Usage (at the demo):
    python predict.py test.xlsx predictions.xlsx
    python predict.py test.xlsx predictions.xlsx --method baseline-separate   # fallback

Methods:
    finetuned          models/roberta_finetuned/ (default; the best model)
    finetuned-separate models/roberta_finetuned_obama/ + _romney/
    embed-combined     frozen RoBERTa embeddings + models/embed_combined.joblib
    embed-separate     frozen RoBERTa embeddings + models/embed_separate.joblib
    zeroshot           pretrained model, no training
    baseline-combined  models/baseline_combined.joblib  (no PyTorch needed)
    baseline-separate  models/baseline_separate.joblib  (no PyTorch needed)

Rehearsal: add --answers rehearsal_answers.csv to score the predictions.
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from common import (CANDIDATES, ID_TO_LABEL, _find_layout, candidate_sheets,
                    compute_metrics, format_metrics, load_sheet)

METHODS = ["finetuned", "finetuned-separate", "embed-combined", "embed-separate",
           "zeroshot", "baseline-combined", "baseline-separate"]


def which_candidate(sheet_name):
    s = sheet_name.lower()
    for c in CANDIDATES:
        if c in s:
            return c
    return None


class Predictor:
    """Loads a model once and labels lists of cleaned tweets for a given candidate."""

    def __init__(self, method):
        self.method = method
        self._cache = {}
        if method.startswith("baseline"):
            self.sk = joblib.load(f"models/{method.replace('-', '_')}.joblib")
        elif method.startswith("embed"):
            from roberta_common import load_encoder
            self.enc = load_encoder()
            self.sk = joblib.load(f"models/{method.replace('-', '_')}.joblib")
        elif method == "finetuned":
            from roberta_common import load_classifier
            self.clf = load_classifier("models/roberta_finetuned")
        elif method == "zeroshot":
            from roberta_common import load_classifier
            self.clf = load_classifier()

    def _sk_model(self, cand):
        if isinstance(self.sk, dict):            # separate models
            if cand not in self.sk:
                raise ValueError(f"No separate model for sheet/candidate '{cand}'")
            return self.sk[cand]
        return self.sk

    def predict(self, texts, cand):
        texts = list(texts)
        if not texts:
            return np.array([], dtype=int)
        if self.method.startswith("baseline"):
            return self._sk_model(cand).predict(texts).astype(int)
        if self.method.startswith("embed"):
            from roberta_common import embed
            X = embed(*self.enc, texts)
            return self._sk_model(cand).predict(X).astype(int)
        from roberta_common import load_classifier, predict_proba
        if self.method == "finetuned-separate":
            if cand not in self._cache:
                self._cache[cand] = load_classifier(f"models/roberta_finetuned_{cand}")
            tok, model, device = self._cache[cand]
        else:
            tok, model, device = self.clf
        proba = predict_proba(tok, model, device, texts)
        return np.array([ID_TO_LABEL[i] for i in proba.argmax(1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="test Excel file")
    ap.add_argument("output", help="where to save the labeled Excel file")
    ap.add_argument("--method", choices=METHODS, default="finetuned")
    ap.add_argument("--answers", help="optional CSV (sheet,row,label) to score predictions")
    args = ap.parse_args()

    t0 = time.time()
    predictor = Predictor(args.method)
    wb = load_workbook(args.input)           # full (editable) workbook
    all_preds = []

    for sheet in candidate_sheets(wb):
        cand = which_candidate(sheet)
        df = load_sheet(args.input, sheet, labeled=False)
        if df.empty:
            continue
        if cand is None and args.method.endswith("separate"):
            raise SystemExit(f"Sheet '{sheet}' isn't Obama or Romney; use a combined method.")
        df["pred"] = predictor.predict(df["clean"], cand)
        # empty tweets can't express an opinion -> neutral
        df.loc[df["clean"].str.len() == 0, "pred"] = 0

        ws = wb[sheet]
        _, _, out_col, first_row = _find_layout(ws)
        if first_row > 1 and ws.cell(row=first_row - 1, column=out_col).value in (None, ""):
            ws.cell(row=first_row - 1, column=out_col, value="Your class")
        for r, p in zip(df["row"], df["pred"]):
            ws.cell(row=int(r), column=out_col, value=int(p))

        counts = df["pred"].value_counts().reindex([-1, 0, 1], fill_value=0)
        print(f"{sheet}: {len(df)} tweets -> negative {counts[-1]}, neutral {counts[0]}, positive {counts[1]}")
        all_preds.append(df.assign(sheet=sheet)[["sheet", "row", "text", "pred"]])

    wb.save(args.output)
    preds = pd.concat(all_preds, ignore_index=True)
    csv_path = args.output.rsplit(".", 1)[0] + ".csv"
    preds.to_csv(csv_path, index=False)
    print(f"\nSaved {args.output} and {csv_path} ({time.time() - t0:.0f}s, method={args.method})")

    if args.answers:
        ans = pd.read_csv(args.answers)
        merged = preds.merge(ans, on=["sheet", "row"])
        for sheet, g in merged.groupby("sheet"):
            print(f"  score {sheet:7s} {format_metrics(compute_metrics(g['label'], g['pred']))}")


if __name__ == "__main__":
    main()
