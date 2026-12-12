from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageChops, ImageEnhance

from .signals import ForensicSignals

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None


CLASSES = ["Authentic", "Morphed / Tampered", "AI-Generated"]

BASE_DIR = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(BASE_DIR / "ml" / "artifacts" / "truthcode_forensic_v2.onnx"))
)
DEFAULT_METRICS_PATH = Path(
    os.getenv("METRICS_PATH", str(BASE_DIR / "ml" / "artifacts" / "metrics.json"))
)

_ORT_SESSION = None


@dataclass
class ClassificationOutput:
    verdict: str
    confidence: float
    probabilities: Dict[str, float]
    model_mode: str  # onnx_trained_model | signal_ensemble_baseline
    reasoning: List[str]


def _get_onnx_session():
    global _ORT_SESSION
    if _ORT_SESSION is None and ort is not None and DEFAULT_MODEL_PATH.exists():
        try:
            _ORT_SESSION = ort.InferenceSession(
                str(DEFAULT_MODEL_PATH), providers=["CPUExecutionProvider"]
            )
        except Exception:
            _ORT_SESSION = None
    return _ORT_SESSION


def _softmax(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _prepare_onnx_tensors(image_bytes: bytes):
    assert np is not None
    with Image.open(io.BytesIO(image_bytes)) as opened:
        rgb = opened.convert("RGB").resize((224, 224))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    with Image.open(buf) as recomp:
        diff = ImageChops.difference(rgb, recomp.convert("RGB"))
        extrema = diff.getextrema()
        max_diff = max([ex[1] for ex in extrema] + [1])
        ela = ImageEnhance.Brightness(diff).enhance(min(255.0 / max_diff, 15.0))

    rgb_arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb_tensor = np.transpose((rgb_arr - mean) / std, (2, 0, 1))[None, ...]

    ela_arr = np.asarray(ela, dtype=np.float32) / 255.0
    ela_tensor = np.transpose((ela_arr - 0.5) / 0.5, (2, 0, 1))[None, ...]
    return rgb_tensor.astype(np.float32), ela_tensor.astype(np.float32)


def classify_image(image_bytes: bytes, signals: ForensicSignals) -> ClassificationOutput:
    session = _get_onnx_session()
    reasoning: List[str] = []

    if session is not None and np is not None:
        rgb_t, ela_t = _prepare_onnx_tensors(image_bytes)
        logits = session.run(["logits"], {"rgb": rgb_t, "ela": ela_t})[0][0].tolist()
        probs = _softmax([float(x) for x in logits])
        prob_map = {cls: round(p * 100, 1) for cls, p in zip(CLASSES, probs)}
        best_idx = max(range(len(CLASSES)), key=lambda i: probs[i])
        reasoning.append(
            f"Dual-Branch EfficientNet-B0 ONNX inference classified image as {CLASSES[best_idx]} ({prob_map[CLASSES[best_idx]]}%)."
        )
        if signals.bounding_boxes:
            reasoning.append(
                f"Spatial ELA localization detected {len(signals.bounding_boxes)} localized compression anomaly block(s)."
            )
        for flag in signals.metadata_flags[:2]:
            reasoning.append(flag)
        return ClassificationOutput(
            verdict=CLASSES[best_idx],
            confidence=prob_map[CLASSES[best_idx]],
            probabilities=prob_map,
            model_mode="onnx_trained_model",
            reasoning=reasoning,
        )

    # Calibrated Signal Forensic Ensemble when ONNX weights have not yet been exported
    score_auth = 1.6
    score_morph = 0.4
    score_ai = 0.4

    # Localized ELA disparity & bounding boxes strongly indicate splicing/morphing
    if signals.ela_spatial_disparity >= 0.72 or len(signals.bounding_boxes) >= 3:
        score_morph += 2.6 + min(1.5, len(signals.bounding_boxes) * 0.25)
        reasoning.append(
            f"High spatial ELA disparity ({signals.ela_spatial_disparity}) across {len(signals.bounding_boxes)} localized block(s) indicates non-uniform recompression (splicing/morphing)."
        )
    elif signals.ela_spatial_disparity <= 0.42 and signals.ela_mean <= 4.5:
        score_auth += 1.0
        reasoning.append(
            f"Uniform compression residual (ELA mean {signals.ela_mean}, disparity {signals.ela_spatial_disparity}) consistent with single-capture image."
        )

    # Editing software metadata
    meta_joined = " ".join(signals.metadata_flags).lower()
    if "editing software" in meta_joined or "editor tag" in meta_joined:
        score_morph += 2.2
        reasoning.append("Image editor signature found in EXIF/header metadata.")
    if "generative ai" in meta_joined or "ai tool" in meta_joined:
        score_ai += 3.2
        reasoning.append("Generative AI software/prompt chunk detected in image metadata.")

    # Camera EXIF presence
    if "Make" in signals.exif_summary or "Model" in signals.exif_summary:
        score_auth += 1.7
        reasoning.append(
            f"Camera hardware EXIF present ({signals.exif_summary.get('Make', '')} {signals.exif_summary.get('Model', '')}).".strip()
        )
    else:
        score_ai += 0.9

    # Spectral & noise smoothness cues (diffusion/GAN vs natural sensor noise)
    if signals.ela_spatial_disparity < 0.15 and signals.noise_disparity < 0.85 and signals.high_freq_ratio > 0.62:
        score_ai += 1.6
        reasoning.append(
            f"Ultra-uniform compression residual ({signals.ela_spatial_disparity}) with synthetic spectral profile ({signals.high_freq_ratio}) aligns with AI generation."
        )
    elif signals.noise_disparity > 0.85 and len(signals.bounding_boxes) >= 2:
        score_morph += 1.0
        reasoning.append(
            f"Local sensor-noise variance mismatch ({signals.noise_disparity}) detected across image regions."
        )

    probs = _softmax([score_auth, score_morph, score_ai])
    prob_map = {cls: round(p * 100, 1) for cls, p in zip(CLASSES, probs)}
    best_idx = max(range(len(CLASSES)), key=lambda i: probs[i])

    if not reasoning:
        reasoning.append("Evaluated compression residuals, noise floor, spectral distribution, and EXIF metadata.")

    return ClassificationOutput(
        verdict=CLASSES[best_idx],
        confidence=prob_map[CLASSES[best_idx]],
        probabilities=prob_map,
        model_mode="signal_ensemble_baseline",
        reasoning=reasoning,
    )


def get_model_status() -> Dict[str, Any]:
    onnx_present = DEFAULT_MODEL_PATH.exists()
    metrics_data = None
    if DEFAULT_METRICS_PATH.exists():
        try:
            metrics_data = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            metrics_data = None

    return {
        "model_architecture": "Dual-Branch EfficientNet-B0 (RGB + JPEG ELA)",
        "classes": CLASSES,
        "onnx_weights_loaded": bool(onnx_present and ort is not None),
        "onnx_path": str(DEFAULT_MODEL_PATH),
        "active_inference_mode": "onnx_trained_model"
        if (onnx_present and ort is not None)
        else "signal_ensemble_baseline",
        "training_datasets": [
            {"name": "CASIA v2.0", "role": "Authentic vs. Morphed / Spliced Tampering"},
            {"name": "CIFAKE", "role": "Real Camera vs. AI-Generated Diffusion/GAN"},
        ],
        "metrics": metrics_data,
    }
