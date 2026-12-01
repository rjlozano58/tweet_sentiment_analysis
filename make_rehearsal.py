"""Build a fake "demo day" from the training file so you can rehearse.

Splits each sheet into
  rehearsal_train.xlsx   80% of tweets, labels kept (train on this)
  rehearsal_test.xlsx    20% of tweets, labels REMOVED, only classes -1/0/1
                         (same layout as the professor's test file)
  rehearsal_answers.csv  the hidden labels for rehearsal_test.xlsx

Usage:
    python make_rehearsal.py --data training-Obama-Romney-tweets.xlsx
    python train_baseline.py --data rehearsal_train.xlsx --skip-cv
    python predict.py rehearsal_test.xlsx rehearsal_pred.xlsx --method baseline-separate --answers rehearsal_answers.csv
"""
import argparse

import pandas as pd
from openpyxl import Workbook, load_workbook
from sklearn.model_selection import train_test_split

from common import CLASSES, _find_layout, candidate_sheets, load_sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training-Obama-Romney-tweets.xlsx")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    src = load_workbook(args.data, read_only=True)
    sheets = candidate_sheets(src)
    train_wb, test_wb = Workbook(), Workbook()
    train_wb.remove(train_wb.active)
    test_wb.remove(test_wb.active)
    answers = []

    for sheet in sheets:
        ws = src[sheet]
        tweet_col, label_col, _, first_row = _find_layout(ws)
        all_rows = [list(r) for r in ws.iter_rows(values_only=True)]
        header = all_rows[:first_row - 1]
        df = load_sheet(args.data, sheet, labeled=True)
        df = df[df["label"].notna()]
        test_pool = df[df["label"].isin(CLASSES)]
        _, test_part = train_test_split(test_pool, test_size=args.test_size,
                                        stratify=test_pool["label"], random_state=args.seed)
        test_rows = set(test_part["row"])

        tr_ws, te_ws = train_wb.create_sheet(sheet), test_wb.create_sheet(sheet)
        for h in header:
            tr_ws.append(h)
            te_ws.append(h)
        for r in df["row"]:
            values = all_rows[r - 1]
            if r in test_rows:
                values = list(values)
                values[label_col - 1] = None          # hide the label
                te_ws.append(values)
                answers.append({"sheet": sheet, "row": te_ws.max_row,
                                "label": int(test_part.loc[test_part.row == r, "label"].iloc[0])})
            else:
                tr_ws.append(values)
        print(f"{sheet}: {tr_ws.max_row - len(header)} train rows, {te_ws.max_row - len(header)} test rows")

    train_wb.save("rehearsal_train.xlsx")
    test_wb.save("rehearsal_test.xlsx")
    pd.DataFrame(answers).to_csv("rehearsal_answers.csv", index=False)
    print("Wrote rehearsal_train.xlsx, rehearsal_test.xlsx, rehearsal_answers.csv")


if __name__ == "__main__":
    main()
