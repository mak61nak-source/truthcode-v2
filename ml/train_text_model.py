"""
Train TruthCode v2 Text Credibility Classifier on 500 Real News + 500 Fake News (1,000 articles)
sourced from the public Hugging Face `GonzaloA/fake_news` dataset (ISOT corpus).

Uses a leakage-resistant preprocessor (strips wire agency datelines like `CITY (Reuters) -`),
TF-IDF (unigram + bigram) + stylistic cues, and L2-regularized Logistic Regression in pure NumPy.
Exports portable JSON artifacts:
  - v2/ml/artifacts/text_fake_news_model.json
  - v2/ml/artifacts/text_metrics.json
  - v2/frontend/public/models/text_metrics.json (for static frontend model card)
"""

from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Dict, List, Tuple

import httpx
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"
DATA_DIR = ROOT_DIR / "ml" / "data"
FRONTEND_MODELS_DIR = ROOT_DIR / "frontend" / "public" / "models"

DATASET_URL = "https://datasets-server.huggingface.co/rows"
TARGET_PER_CLASS = 500
MAX_VOCAB = 6000
RANDOM_SEED = 42


def clean_article_text(title: str, body: str) -> str:
    """Strip wire-agency dateline prefixes (e.g. `WASHINGTON (Reuters) - `) to avoid source-token leakage."""
    body_clean = re.sub(
        r"^\s*[A-Z][A-Za-z\s.,/]{1,40}\((?:Reuters|AP|AFP|UPI|Bloomberg)\)\s*[-–—:]\s*",
        "",
        body or "",
    )
    body_clean = re.sub(r"\b(?:Reuters|reuters\.com)\b", "wire_agency", body_clean, flags=re.IGNORECASE)
    combined = f"{(title or '').strip()}\n{body_clean.strip()}".strip()
    return combined[:3500]


def tokenize(text: str) -> List[str]:
    low = text.lower()
    words = re.findall(r"[a-z]{2,}|[0-9]+(?:\.[0-9]+)?", low)
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def extract_style_features(text: str) -> List[float]:
    if not text:
        return [0.0, 0.0, 0.0, 0.0]
    letters = [c for c in text if c.isalpha()]
    upper_ratio = sum(1 for c in letters if c.isupper()) / max(1, len(letters))
    excl_density = min(1.0, text.count("!") / 5.0)
    quest_density = min(1.0, text.count("?") / 5.0)
    quote_density = min(1.0, (text.count('"') + text.count("“") + text.count("”")) / 8.0)
    return [upper_ratio, excl_density, quest_density, quote_density]


def fetch_balanced_dataset(per_class: int = TARGET_PER_CLASS) -> List[Dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / f"fake_news_{per_class * 2}.jsonl"
    if cache_path.exists():
        rows = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        c0 = sum(1 for r in rows if r["label"] == 0)
        c1 = sum(1 for r in rows if r["label"] == 1)
        if c0 >= per_class and c1 >= per_class:
            print(f"Loaded cached balanced dataset: {c1} Real + {c0} Fake ({len(rows)} total).")
            return rows

    fake_rows: List[Dict] = []
    real_rows: List[Dict] = []
    offset = 0
    batch_size = 100

    print(f"Fetching {per_class} Real + {per_class} Fake articles from Hugging Face (`GonzaloA/fake_news`)...")
    with httpx.Client(timeout=20.0) as client:
        while (len(fake_rows) < per_class or len(real_rows) < per_class) and offset < 12000:
            r = client.get(
                DATASET_URL,
                params={
                    "dataset": "GonzaloA/fake_news",
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": batch_size,
                },
            )
            r.raise_for_status()
            batch = r.json().get("rows", [])
            if not batch:
                break
            for item in batch:
                row = item.get("row", {})
                lbl = int(row.get("label", -1))
                cleaned = clean_article_text(str(row.get("title", "")), str(row.get("text", "")))
                if len(cleaned) < 80:
                    continue
                rec = {"label": lbl, "text": cleaned}
                if lbl == 0 and len(fake_rows) < per_class:
                    fake_rows.append(rec)
                elif lbl == 1 and len(real_rows) < per_class:
                    real_rows.append(rec)
            offset += batch_size

    if len(fake_rows) < per_class or len(real_rows) < per_class:
        raise RuntimeError(f"Insufficient rows fetched: real={len(real_rows)}, fake={len(fake_rows)}")

    combined = real_rows[:per_class] + fake_rows[:per_class]
    with cache_path.open("w", encoding="utf-8") as f:
        for rec in combined:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Saved {len(combined)} balanced articles ({per_class} Real, {per_class} Fake) to {cache_path}.")
    return combined


def build_tfidf_matrix(
    docs_tokens: List[List[str]],
    docs_style: List[List[float]],
    vocab: Dict[str, int],
    idf: np.ndarray,
) -> np.ndarray:
    n_docs = len(docs_tokens)
    n_vocab = len(vocab)
    mat = np.zeros((n_docs, n_vocab + 4), dtype=np.float32)

    for i, toks in enumerate(docs_tokens):
        counts: Dict[int, int] = {}
        for t in toks:
            idx = vocab.get(t)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        for idx, cnt in counts.items():
            mat[i, idx] = (1.0 + math.log(cnt)) * idf[idx]
        norm = np.linalg.norm(mat[i, :n_vocab])
        if norm > 1e-9:
            mat[i, :n_vocab] /= norm
        mat[i, n_vocab:] = np.array(docs_style[i], dtype=np.float32)

    return mat


def compute_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def train() -> None:
    t0 = time.perf_counter()
    rows = fetch_balanced_dataset(TARGET_PER_CLASS)

    rng = random.Random(RANDOM_SEED)
    real_items = [r for r in rows if r["label"] == 1]
    fake_items = [r for r in rows if r["label"] == 0]
    rng.shuffle(real_items)
    rng.shuffle(fake_items)

    # Stratified 80/20 split -> 800 Train (400 Real + 400 Fake), 200 Test (100 Real + 100 Fake)
    n_test_per_class = int(TARGET_PER_CLASS * 0.2)
    test_set = real_items[:n_test_per_class] + fake_items[:n_test_per_class]
    train_set = real_items[n_test_per_class:] + fake_items[n_test_per_class:]
    rng.shuffle(train_set)
    rng.shuffle(test_set)

    train_tokens = [tokenize(r["text"]) for r in train_set]
    train_style = [extract_style_features(r["text"]) for r in train_set]
    y_train = np.array([r["label"] for r in train_set], dtype=np.float32)

    test_tokens = [tokenize(r["text"]) for r in test_set]
    test_style = [extract_style_features(r["text"]) for r in test_set]
    y_test = np.array([r["label"] for r in test_set], dtype=np.float32)

    # Build document frequency vocabulary strictly on training split
    df_counts: Counter = Counter()
    for toks in train_tokens:
        df_counts.update(set(toks))

    eligible = [
        (tok, df)
        for tok, df in df_counts.items()
        if 3 <= df <= int(0.85 * len(train_tokens))
    ]
    eligible.sort(key=lambda x: x[1], reverse=True)
    selected = eligible[:MAX_VOCAB]
    vocab = {tok: idx for idx, (tok, _) in enumerate(selected)}

    n_train = len(train_tokens)
    idf = np.array(
        [math.log((1.0 + n_train) / (1.0 + df)) + 1.0 for _, df in selected],
        dtype=np.float32,
    )

    X_train = build_tfidf_matrix(train_tokens, train_style, vocab, idf)
    X_test = build_tfidf_matrix(test_tokens, test_style, vocab, idf)

    # Train L2-regularized Logistic Regression using Adam optimizer
    n_features = X_train.shape[1]
    w = np.zeros(n_features, dtype=np.float32)
    b = np.float32(0.0)
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_b = np.float32(0.0)
    v_b = np.float32(0.0)

    lr = 0.03
    l2_reg = 2e-4
    epochs = 260
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, epochs + 1):
        logits = X_train @ w + b
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        err = (probs - y_train) / n_train
        grad_w = X_train.T @ err + l2_reg * w
        grad_b = float(np.sum(err))

        m_w = beta1 * m_w + (1.0 - beta1) * grad_w
        v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
        m_b = beta1 * m_b + (1.0 - beta1) * grad_b
        v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)

        m_w_hat = m_w / (1.0 - beta1 ** step)
        v_w_hat = v_w / (1.0 - beta2 ** step)
        m_b_hat = m_b / (1.0 - beta1 ** step)
        v_b_hat = v_b / (1.0 - beta2 ** step)

        w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
        b -= lr * m_b_hat / (math.sqrt(v_b_hat) + eps)

    # Evaluate on held-out test set (100 Real + 100 Fake)
    test_logits = X_test @ w + b
    test_probs = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -30.0, 30.0)))
    preds = (test_probs >= 0.5).astype(np.int32)
    y_true = y_test.astype(np.int32)

    tn = int(np.sum((y_true == 0) & (preds == 0)))
    fp = int(np.sum((y_true == 0) & (preds == 1)))
    fn = int(np.sum((y_true == 1) & (preds == 0)))
    tp = int(np.sum((y_true == 1) & (preds == 1)))

    acc = (tp + tn) / max(1, len(y_true))
    prec_real = tp / max(1, tp + fp)
    rec_real = tp / max(1, tp + fn)
    f1_real = (2 * prec_real * rec_real) / max(1e-9, prec_real + rec_real)

    prec_fake = tn / max(1, tn + fn)
    rec_fake = tn / max(1, tn + fp)
    f1_fake = (2 * prec_fake * rec_fake) / max(1e-9, prec_fake + rec_fake)
    macro_f1 = 0.5 * (f1_real + f1_fake)
    auc = compute_auc(y_true, test_probs)

    inv_vocab = {idx: tok for tok, idx in vocab.items()}
    vocab_weights = w[: len(vocab)]
    top_real_idx = np.argsort(vocab_weights)[-15:][::-1]
    top_fake_idx = np.argsort(vocab_weights)[:15]
    top_real_tokens = [{"token": inv_vocab[int(i)], "weight": round(float(vocab_weights[i]), 3)} for i in top_real_idx]
    top_fake_tokens = [{"token": inv_vocab[int(i)], "weight": round(float(vocab_weights[i]), 3)} for i in top_fake_idx]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FRONTEND_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "model_name": "TruthCode Text Credibility Classifier v1",
        "architecture": "TF-IDF (Unigram + Bigram) + Style Features + L2 Logistic Regression",
        "dataset": "GonzaloA/fake_news (ISOT Real vs Fake News, dateline-sanitized)",
        "total_samples": len(rows),
        "real_samples": TARGET_PER_CLASS,
        "fake_samples": TARGET_PER_CLASS,
        "train_samples": len(train_set),
        "test_samples": len(test_set),
        "vocab_size": len(vocab),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(auc, 4),
        "precision_real": round(prec_real, 4),
        "recall_real": round(rec_real, 4),
        "precision_fake": round(prec_fake, 4),
        "recall_fake": round(rec_fake, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],  # rows=True [Fake, Real], cols=Pred [Fake, Real]
        "labels": ["Fake / Sensationalist", "Real News Style"],
        "top_real_indicators": top_real_tokens,
        "top_fake_indicators": top_fake_tokens,
        "training_seconds": round(time.perf_counter() - t0, 2),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    model_bundle = {
        "metrics": metrics,
        "vocab": vocab,
        "idf": [round(float(x), 5) for x in idf.tolist()],
        "weights": [round(float(x), 5) for x in w.tolist()],
        "bias": round(float(b), 5),
    }

    (ARTIFACTS_DIR / "text_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "text_fake_news_model.json").write_text(json.dumps(model_bundle), encoding="utf-8")
    (FRONTEND_MODELS_DIR / "text_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== Training Complete ===")
    print(f"Dataset: {TARGET_PER_CLASS} Real + {TARGET_PER_CLASS} Fake = {len(rows)} articles ({len(train_set)} train / {len(test_set)} test)")
    print(f"Test Accuracy: {acc * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}% | ROC-AUC: {auc:.4f}")
    print(f"Confusion Matrix [Fake, Real]: {metrics['confusion_matrix']}")


if __name__ == "__main__":
    train()
