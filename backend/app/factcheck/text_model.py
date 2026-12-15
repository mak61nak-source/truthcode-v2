import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[3]
DEFAULT_TEXT_MODEL_PATH = Path(
    os.getenv("TEXT_MODEL_PATH", str(BASE_DIR / "ml" / "artifacts" / "text_fake_news_model.json"))
)
DEFAULT_TEXT_METRICS_PATH = Path(
    os.getenv("TEXT_METRICS_PATH", str(BASE_DIR / "ml" / "artifacts" / "text_metrics.json"))
)

_LOADED_BUNDLE: Optional[Dict[str, Any]] = None


def _clean_for_inference(text: str) -> str:
    cleaned = re.sub(
        r"^\s*[A-Z][A-Za-z\s.,/]{1,40}\((?:Reuters|AP|AFP|UPI|Bloomberg)\)\s*[-–—:]\s*",
        "",
        text or "",
    )
    return re.sub(r"\b(?:Reuters|reuters\.com)\b", "wire_agency", cleaned, flags=re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-z]{2,}|[0-9]+(?:\.[0-9]+)?", text.lower())
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def _style_features(text: str) -> List[float]:
    if not text:
        return [0.0, 0.0, 0.0, 0.0]
    letters = [c for c in text if c.isalpha()]
    upper_ratio = sum(1 for c in letters if c.isupper()) / max(1, len(letters))
    excl_density = min(1.0, text.count("!") / 5.0)
    quest_density = min(1.0, text.count("?") / 5.0)
    quote_density = min(1.0, (text.count('"') + text.count("“") + text.count("”")) / 8.0)
    return [upper_ratio, excl_density, quest_density, quote_density]


def _load_bundle() -> Optional[Dict[str, Any]]:
    global _LOADED_BUNDLE
    if _LOADED_BUNDLE is None and DEFAULT_TEXT_MODEL_PATH.exists():
        try:
            _LOADED_BUNDLE = json.loads(DEFAULT_TEXT_MODEL_PATH.read_text(encoding="utf-8"))
        except Exception:
            _LOADED_BUNDLE = None
    return _LOADED_BUNDLE


def get_text_model_status() -> Dict[str, Any]:
    bundle = _load_bundle()
    metrics = bundle.get("metrics") if bundle else None
    if not metrics and DEFAULT_TEXT_METRICS_PATH.exists():
        try:
            metrics = json.loads(DEFAULT_TEXT_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            metrics = None
    return {
        "weights_loaded": bundle is not None,
        "model_path": DEFAULT_TEXT_MODEL_PATH.name,
        "metrics": metrics,
    }


def predict_text_credibility(text: str) -> Optional[Dict[str, Any]]:
    """
    Score linguistic/stylistic credibility using the trained 500-Real / 500-Fake TF-IDF +
    Logistic Regression model. Complements live fact-checking without replacing factual evidence.
    """
    bundle = _load_bundle()
    if not bundle:
        return None

    vocab: Dict[str, int] = bundle["vocab"]
    idf: List[float] = bundle["idf"]
    weights: List[float] = bundle["weights"]
    bias: float = float(bundle["bias"])
    n_vocab = len(vocab)

    cleaned = _clean_for_inference(text)
    tokens = _tokenize(cleaned)
    counts: Dict[int, int] = {}
    for tok in tokens:
        idx = vocab.get(tok)
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1

    tf_idf_vals: Dict[int, float] = {
        idx: (1.0 + math.log(cnt)) * idf[idx] for idx, cnt in counts.items()
    }
    norm = math.sqrt(sum(v * v for v in tf_idf_vals.values()))

    logit = bias
    contributions: List[tuple] = []
    inv_vocab = {idx: tok for tok, idx in vocab.items()}

    if norm > 1e-9:
        for idx, raw_val in tf_idf_vals.items():
            normed = raw_val / norm
            contrib = normed * weights[idx]
            logit += contrib
            contributions.append((abs(contrib), contrib, inv_vocab.get(idx, "")))

    style = _style_features(cleaned)
    for j, sv in enumerate(style):
        if n_vocab + j < len(weights):
            logit += sv * weights[n_vocab + j]

    prob_real = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
    prob_fake = 1.0 - prob_real

    if prob_real >= 0.60:
        label = "Real News Style"
    elif prob_real <= 0.40:
        label = "Fake / Sensationalist Style"
    else:
        label = "Neutral / Borderline Style"

    contributions.sort(reverse=True)
    top_signals = [
        f"{tok.replace('_', ' ')} ({'+' if c > 0 else '-'}{abs(c):.2f})"
        for _, c, tok in contributions[:5]
        if tok
    ]

    metrics = bundle.get("metrics", {})
    return {
        "label": label,
        "real_probability": round(prob_real * 100.0, 1),
        "fake_probability": round(prob_fake * 100.0, 1),
        "trained_dataset": f"{metrics.get('real_samples', 500)} Real + {metrics.get('fake_samples', 500)} Fake News",
        "test_accuracy": round(float(metrics.get("accuracy", 0.0)) * 100.0, 2),
        "top_signals": top_signals,
        "note": (
            "Linguistic style score from the TF-IDF + Logistic Regression model trained on 1,000 real/fake news articles "
            "(complements live external fact verification)."
        ),
    }
