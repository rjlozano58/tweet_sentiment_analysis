"""Shared code: loading the Excel files, cleaning tweets, label mapping and metrics.

Every other script imports from here, so training and prediction always clean
tweets in exactly the same way.
"""
import html
import re

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Classes used for training and testing (class 2 = "mixed" is dropped).
CLASSES = [-1, 0, 1]
# Index order used by the RoBERTa models: 0=negative, 1=neutral, 2=positive.
# This matches cardiffnlp/twitter-roberta-base-sentiment-latest exactly.
LABEL_TO_ID = {-1: 0, 0: 1, 1: 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

CANDIDATES = ["obama", "romney"]

# Default column positions (1-based, like Excel) if headers can't be found.
DEFAULT_TWEET_COL = 4   # column D
DEFAULT_LABEL_COL = 5   # column E
DEFAULT_OUTPUT_COL = 6  # column F ("Your class")


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
_TAG_RE = re.compile(r"</?\s*[ea]\s*>", re.IGNORECASE)   # <e>, </e>, <a>, </a>
_OTHER_TAG_RE = re.compile(r"<[^>]{1,20}>")              # any leftover small tags
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_RT_RE = re.compile(r"^\s*RT\b[:\s]*", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_GLUE_RE = re.compile(r"([#@])\s+(?=\w)")
_POSS_RE = re.compile(r"\s+'(s|t|re|ll|ve|d)\b")


def clean_tweet(text):
    """Remove annotation tags (keeping the words inside), normalise URLs and
    @mentions the same way the Twitter-RoBERTa model was trained ("http" and
    "@user"), and tidy whitespace. Hashtags, emoji and punctuation are kept
    because they carry sentiment."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    t = html.unescape(str(text))
    t = _TAG_RE.sub(" ", t)
    t = _OTHER_TAG_RE.sub(" ", t)
    t = _GLUE_RE.sub(r"\1", t)          # "# obama" -> "#obama"
    t = _POSS_RE.sub(r"'\1", t)         # "Romney 's" -> "Romney's"
    t = _URL_RE.sub("http", t)
    t = _MENTION_RE.sub("@user", t)
    t = _RT_RE.sub("", t)
    return _SPACE_RE.sub(" ", t).strip()


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _parse_label(value):
    """Turn a cell into -1/0/1/2, or None for blanks and junk ("!!!!", "IR")."""
    if value is None:
        return None
    try:
        v = int(float(str(value).strip()))
    except ValueError:
        return None
    return v if v in (-1, 0, 1, 2) else None


def _find_layout(ws):
    """Look at the first few rows to find which columns hold the tweet, the
    label and the 'Your class' output, and where the data starts."""
    tweet_col, label_col, out_col = DEFAULT_TWEET_COL, DEFAULT_LABEL_COL, DEFAULT_OUTPUT_COL
    last_header_row = 0
    for r, row in enumerate(ws.iter_rows(min_row=1, max_row=5, values_only=True), start=1):
        for c, val in enumerate(row, start=1):
            if not isinstance(val, str):
                continue
            s = val.strip().lower()
            if "tweet" in s:
                tweet_col, last_header_row = c, max(last_header_row, r)
            elif s == "class":
                label_col, last_header_row = c, max(last_header_row, r)
            elif s.startswith("your class"):
                out_col, last_header_row = c, max(last_header_row, r)
            elif "positive" in s and "negative" in s:   # the "1: positive, -1: ..." legend row
                last_header_row = max(last_header_row, r)
    return tweet_col, label_col, out_col, last_header_row + 1


def candidate_sheets(wb):
    """Sheets that contain tweets (Obama / Romney); skips empty sheets like Sheet3."""
    names = []
    for name in wb.sheetnames:
        ws = wb[name]
        if ws.max_row and ws.max_row > 2:
            names.append(name)
    return names


def load_sheet(path, sheet, labeled=True):
    """Return a DataFrame with one row per tweet:
    row (Excel row number), text (original), clean, label (if labeled), candidate.
    For test files (labeled=False) every non-header row is kept so that every
    tweet gets a prediction."""
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    tweet_col, label_col, _, first_row = _find_layout(ws)
    records = []
    for r, row in enumerate(ws.iter_rows(min_row=first_row, values_only=True), start=first_row):
        text = row[tweet_col - 1] if len(row) >= tweet_col else None
        label = _parse_label(row[label_col - 1]) if (labeled and len(row) >= label_col) else None
        if text is None and label is None:
            continue
        records.append({"row": r, "text": "" if text is None else str(text), "label": label})
    wb.close()
    df = pd.DataFrame(records, columns=["row", "text", "label"])
    df["clean"] = df["text"].map(clean_tweet)
    df["candidate"] = sheet.strip().lower()
    return df


def load_training(path, candidates=None):
    """Load labeled training tweets from every candidate sheet, keeping only
    classes -1, 0, 1 and non-empty tweets."""
    wb = load_workbook(path, read_only=True)
    sheets = candidate_sheets(wb)
    wb.close()
    frames = []
    for sheet in sheets:
        if candidates and sheet.strip().lower() not in candidates:
            continue
        df = load_sheet(path, sheet, labeled=True)
        df = df[df["label"].isin(CLASSES) & (df["clean"].str.len() > 0)].copy()
        df["label"] = df["label"].astype(int)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Metrics (exactly what the professor computes)
# --------------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for name, cls in (("pos", 1), ("neg", -1)):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=[cls], average=None, zero_division=0)
        out[f"{name}_precision"], out[f"{name}_recall"], out[f"{name}_f1"] = p[0], r[0], f[0]
    return out


METRIC_COLS = ["accuracy", "pos_precision", "pos_recall", "pos_f1",
               "neg_precision", "neg_recall", "neg_f1"]


def format_metrics(m):
    return (f"acc={m['accuracy']:.3f} | "
            f"POS P={m['pos_precision']:.3f} R={m['pos_recall']:.3f} F1={m['pos_f1']:.3f} | "
            f"NEG P={m['neg_precision']:.3f} R={m['neg_recall']:.3f} F1={m['neg_f1']:.3f}")


def summarize_folds(fold_metrics):
    """Mean of each metric across CV folds."""
    df = pd.DataFrame(fold_metrics)
    return df[METRIC_COLS].mean().to_dict()


def report_by_candidate(df, pred_col="pred"):
    """Metrics per candidate on a DataFrame holding 'label', 'candidate' and predictions."""
    results = {}
    for cand, g in df.groupby("candidate"):
        results[cand] = compute_metrics(g["label"], g[pred_col])
    return results


def save_results(rows, path):
    """Append result rows (dicts) to a CSV so all experiments end up in one table."""
    import os
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.4f")
