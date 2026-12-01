"""Shared helpers for the three RoBERTa approaches (zero-shot, frozen embeddings,
fine-tuning). Works on Apple Silicon (MPS), NVIDIA (CUDA) or plain CPU."""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # fall back to CPU for any op MPS lacks
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MAX_LEN = 64


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_classifier(path=MODEL_NAME, device=None):
    device = device or get_device()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
    model.eval()
    return tok, model, device


def load_encoder(path=MODEL_NAME, device=None):
    device = device or get_device()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).to(device)
    model.eval()
    return tok, model, device


@torch.no_grad()
def predict_proba(tok, model, device, texts, batch_size=64, max_len=MAX_LEN):
    """Class probabilities, columns in order [negative, neutral, positive]."""
    model.eval()
    out = []
    texts = list(texts)
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 3))


@torch.no_grad()
def embed(tok, model, device, texts, batch_size=64, max_len=MAX_LEN):
    """One 768-number vector per tweet: the average of the last layer's token
    vectors (padding excluded)."""
    model.eval()
    out = []
    texts = list(texts)
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        hidden = model(**enc).last_hidden_state                 # (batch, tokens, 768)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        vecs = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        out.append(vecs.float().cpu().numpy())
        if (i // batch_size) % 20 == 0:
            print(f"    embedded {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.concatenate(out) if out else np.zeros((0, 768))
