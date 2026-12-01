# Tweet sentiment: Obama / Romney (Project 2)

Classifies tweets as positive (1), negative (-1) or neutral (0) using a ladder of four approaches:

| Step | Script | What it is | Needs PyTorch? |
|---|---|---|---|
| 1 | `train_baseline.py` | TF-IDF (word + character n-grams) + Logistic Regression | No |
| 2 | `eval_zeroshot.py` | Pretrained Twitter-RoBERTa sentiment model, no training | Yes |
| 3 | `train_embeddings.py` | Frozen RoBERTa vectors + Logistic Regression | Yes |
| 4 | `train_finetune.py` | Fine-tuned Twitter-RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`) | Yes |

Shared code: `common.py` (loading, cleaning, metrics) and `roberta_common.py` (model loading, Mac GPU support).
Every experiment appends its scores to `results.csv`, which becomes the results table in your report.

## Setup (once, on the Mac)

```bash
cd tweet-sentiment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put `training-Obama-Romney-tweets.xlsx` in this folder (a copy is already included).
The first RoBERTa script downloads the model (~500 MB) from Hugging Face, so the first run needs internet.

## Run order

```bash
# 1. Baseline (about 1 minute). Also saves the fallback demo models.
python train_baseline.py

# 2. Zero-shot (a few minutes)
python eval_zeroshot.py

# 3. Frozen embeddings (a few minutes to embed once, then seconds)
python train_embeddings.py

# 4a. Fine-tuning: time ONE fold first
python train_finetune.py --cv 5 --max-folds 1
#     It prints an ETA as it goes. If one fold is ~20-40 min, run all 5 overnight:
python train_finetune.py --cv 5

# 4b. Train the final model on all data for the demo (saves models/roberta_finetuned/)
python train_finetune.py --final
```

Optional extra experiments for the report:
- `python train_finetune.py --cv 5 --setting separate` trains one fine-tuned model per candidate.
- `--epochs 2` or `--epochs 4`, or `--lr 3e-5`, to compare settings.
- `--no-class-weights` shows the effect of class weighting.

During CV, scores are printed after every epoch. That shows whether more epochs help or start to overfit.

If memory runs out, use `--batch-size 8`. Keep the Mac plugged in, and run `caffeinate -i python train_finetune.py --cv 5` so it doesn't sleep overnight.

## Rehearse the demo (do this before Thursday)

```bash
python make_rehearsal.py                     # 80/20 split, test labels hidden
python train_baseline.py --data rehearsal_train.xlsx --skip-cv
python predict.py rehearsal_test.xlsx rehearsal_pred.xlsx --method baseline-separate --answers rehearsal_answers.csv
python train_baseline.py --skip-cv           # IMPORTANT: retrain baseline on the full data afterwards
```

`rehearsal_test.xlsx` has the same layout as the professor's test file will have. Open `rehearsal_pred.xlsx` and check the "Your class" column.

## Demo day

```bash
source .venv/bin/activate
python predict.py <professor_test_file>.xlsx predictions.xlsx              # fine-tuned model
python predict.py <professor_test_file>.xlsx predictions.xlsx --method baseline-separate   # fallback, no PyTorch
```

The script fills the **"Your class"** column (column F) of both sheets, saves `predictions.xlsx`, and also writes `predictions.csv`. It works offline once the model has been downloaded and trained. Empty tweets get 0 (neutral).

## Cleaning applied to every tweet (training and test)

- Remove `<e>…</e>` / `<a>…</a>` annotation tags, keeping the words inside (`#<e>obama</e>` → `#obama`)
- Replace URLs with `http` and @mentions with `@user` (the format Twitter-RoBERTa was trained on)
- Strip a leading `RT`; unescape HTML (`&amp;` → `&`); collapse whitespace
- Keep hashtags, emoji and punctuation, since they carry sentiment

Training rows labeled 2 (mixed), blank, or junk (`!!!!`, `IR`, `irrelevant`) are dropped, which leaves 11,272 tweets.
