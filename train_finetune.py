"""Step 4 of the ladder: fine-tune Twitter-RoBERTa on our labeled tweets.

Two modes:
  * Cross-validation (for the report):
        python train_finetune.py --cv 5
    Trains a fresh model on each fold and reports test metrics per candidate.
    Use --max-folds 1 first to see how long one fold takes on your Mac.
  * Final model (for the demo):
        python train_finetune.py --final
    Trains on ALL training tweets and saves to models/roberta_finetuned/
    (or models/roberta_finetuned_obama/, ..._romney/ with --setting separate).

Defaults are sized for a 16 GB M3 MacBook Pro: batch 16, max length 64, 3 epochs.
"""
import argparse
import json
import math
import os
import time

import numpy as np

from roberta_common import MAX_LEN, MODEL_NAME, get_device, predict_proba  # sets MPS env vars first

import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import (CANDIDATES, ID_TO_LABEL, LABEL_TO_ID, compute_metrics, format_metrics,
                    load_training, save_results, summarize_folds)


def train_model(texts, labels, args, device, eval_df=None):
    """Fine-tune a fresh copy of the pretrained model. Returns (tokenizer, model)."""
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)

    texts = list(texts)
    y = torch.tensor([LABEL_TO_ID[int(l)] for l in labels])
    n = len(texts)

    # class weights: rarer classes count more in the loss (helps positive F1 on Romney)
    counts = torch.bincount(y, minlength=3).float()
    class_w = (n / (3 * counts.clamp(min=1))).to(device) if args.class_weights else None

    no_decay = ["bias", "LayerNorm.weight"]
    params = [
        {"params": [p for nm, p in model.named_parameters() if not any(k in nm for k in no_decay)],
         "weight_decay": 0.01},
        {"params": [p for nm, p in model.named_parameters() if any(k in nm for k in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr)
    steps_per_epoch = math.ceil(n / args.batch_size)
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    gen = torch.Generator().manual_seed(args.seed)

    step, t0 = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        running = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * args.batch_size:(b + 1) * args.batch_size]
            enc = tok([texts[i] for i in idx.tolist()], padding=True, truncation=True,
                      max_length=args.max_len, return_tensors="pt").to(device)
            logits = model(**enc).logits
            loss = F.cross_entropy(logits, y[idx].to(device), weight=class_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            running += loss.item()
            step += 1
            if step % 50 == 0 or step == total:
                el = time.time() - t0
                eta = el / step * (total - step)
                print(f"    epoch {epoch} step {step}/{total} loss={running / (b + 1):.4f} "
                      f"elapsed={el / 60:.1f}m eta={eta / 60:.1f}m", flush=True)
        if eval_df is not None:
            evaluate(tok, model, device, eval_df, args, prefix=f"    after epoch {epoch}:")
    return tok, model


def evaluate(tok, model, device, df, args, prefix=""):
    proba = predict_proba(tok, model, device, df["clean"], max_len=args.max_len)
    pred = np.array([ID_TO_LABEL[i] for i in proba.argmax(1)])
    res = {}
    for c in sorted(df["candidate"].unique()):
        mask = (df["candidate"] == c).to_numpy()
        res[c] = compute_metrics(df["label"].to_numpy()[mask], pred[mask])
        print(f"{prefix} {c:7s} {format_metrics(res[c])}", flush=True)
    return res


def run_cv(df, args, device):
    groups = [("combined", df)] if args.setting == "combined" else \
             [(c, df[df["candidate"] == c].reset_index(drop=True)) for c in CANDIDATES]
    rows = []
    for name, d in groups:
        strata = d["candidate"] + "_" + d["label"].astype(str)
        skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
        per = {}
        for k, (tr, te) in enumerate(skf.split(d["clean"], strata), start=1):
            if args.max_folds and k > args.max_folds:
                break
            print(f"\n=== {name}: fold {k}/{args.cv} (train {len(tr)}, test {len(te)}) ===", flush=True)
            tok, model = train_model(d["clean"].iloc[tr], d["label"].iloc[tr], args, device,
                                     eval_df=d.iloc[te])
            res = evaluate(tok, model, device, d.iloc[te], args, prefix="  FOLD RESULT")
            for c, m in res.items():
                per.setdefault(c, []).append(m)
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
        for c, ms in per.items():
            mean = summarize_folds(ms)
            print(f"\n[finetune {args.setting}] {c:7s} {format_metrics(mean)}  ({len(ms)} folds)")
            rows.append({"method": "roberta_finetune", "setting": args.setting, "candidate": c,
                         "folds": len(ms), "epochs": args.epochs, "lr": args.lr, **mean})
    save_results(rows, args.results)
    print(f"Results appended to {args.results}")


def run_final(df, args, device):
    groups = [("combined", df, "models/roberta_finetuned")] if args.setting == "combined" else \
             [(c, df[df["candidate"] == c], f"models/roberta_finetuned_{c}") for c in CANDIDATES]
    for name, d, out in groups:
        print(f"\n=== Training final {name} model on {len(d)} tweets ===", flush=True)
        tok, model = train_model(d["clean"], d["label"], args, device)
        os.makedirs(out, exist_ok=True)
        model.save_pretrained(out)
        tok.save_pretrained(out)
        with open(os.path.join(out, "training_args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        print(f"Saved to {out}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training-Obama-Romney-tweets.xlsx")
    ap.add_argument("--setting", choices=["combined", "separate"], default="combined")
    ap.add_argument("--cv", type=int, default=0, help="number of folds; 0 = no cross-validation")
    ap.add_argument("--max-folds", type=int, default=0, help="stop after this many folds (timing test)")
    ap.add_argument("--final", action="store_true", help="train on all data and save the model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--no-class-weights", dest="class_weights", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results", default="results.csv")
    args = ap.parse_args()

    if not args.cv and not args.final:
        ap.error("choose --cv K (evaluate) and/or --final (train and save)")

    device = get_device()
    print(f"Device: {device}")
    df = load_training(args.data)
    print(f"Loaded {len(df)} labeled tweets")
    if args.cv:
        run_cv(df, args, device)
    if args.final:
        run_final(df, args, device)


if __name__ == "__main__":
    main()
