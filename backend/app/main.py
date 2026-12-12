import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Any, Dict, List

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .forensics.classifier import classify_image, get_model_status
from .forensics.samples import SAMPLE_REGISTRY, get_sample_bytes
from .forensics.signals import extract_forensic_signals
from .pdf_dossier import build_single_image_pdf

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "truthcode_v2.db"
FRONTEND_DIST = Path(os.getenv("FRONTEND_DIST_DIR", str(BASE_DIR.parent / "frontend" / "dist")))

ALLOWED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def _init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                verdict TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_mode TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def _save_analysis(record: Dict[str, Any]) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO analyses (analysis_id, filename, verdict, confidence, model_mode, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                record["analysis_id"],
                record["filename"],
                record["verdict"],
                record["confidence"],
                record["model_mode"],
                json.dumps(record),
                record["created_at"],
            ),
        )


def _get_analysis(analysis_id: str) -> Dict[str, Any] | None:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT payload_json FROM analyses WHERE analysis_id = ?", (analysis_id,)
        ).fetchone()
    if not row:
        return None
    return json.loads(row[0])


def _list_analyses(limit: int = 30) -> List[Dict[str, Any]]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT analysis_id, filename, verdict, confidence, model_mode, created_at FROM analyses ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "analysis_id": r[0],
            "filename": r[1],
            "verdict": r[2],
            "confidence": r[3],
            "model_mode": r[4],
            "created_at": r[5],
        }
        for r in rows
    ]


_init_db()

app = FastAPI(title="TruthCode v2 — Single-Image AI & Tamper Forensics", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _analyze_bytes(raw_bytes: bytes, filename: str, mime: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    signals = extract_forensic_signals(raw_bytes)
    clf = classify_image(raw_bytes, signals)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    analysis_id = f"TC2-{secrets.token_hex(4).upper()}"
    original_b64 = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"

    record: Dict[str, Any] = {
        "analysis_id": analysis_id,
        "filename": filename,
        "verdict": clf.verdict,
        "confidence": clf.confidence,
        "probabilities": clf.probabilities,
        "model_mode": clf.model_mode,
        "reasoning": clf.reasoning,
        "processing_ms": elapsed_ms,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "original_image_b64": original_b64,
        "ela_image_b64": signals.ela_image_b64,
        "localization_image_b64": signals.localization_image_b64,
        "bounding_boxes": signals.bounding_boxes,
        "signals": {
            "width": signals.width,
            "height": signals.height,
            "img_format": signals.img_format,
            "sha256": signals.sha256,
            "ela_mean": signals.ela_mean,
            "ela_max": signals.ela_max,
            "ela_spatial_disparity": signals.ela_spatial_disparity,
            "noise_disparity": signals.noise_disparity,
            "high_freq_ratio": signals.high_freq_ratio,
            "color_correlation": signals.color_correlation,
            "metadata_flags": signals.metadata_flags,
            "exif_summary": signals.exif_summary,
        },
    }
    _save_analysis(record)
    return record


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/api/v1/model-info")
def model_info():
    return get_model_status()


@app.get("/api/v1/samples")
def list_samples():
    return {"samples": list(SAMPLE_REGISTRY.values())}


@app.get("/api/v1/samples/{sample_id}/image")
def get_sample_image(sample_id: str):
    if sample_id not in SAMPLE_REGISTRY:
        raise HTTPException(status_code=404, detail="Sample not found.")
    data = get_sample_bytes(sample_id)
    return Response(content=data, media_type=SAMPLE_REGISTRY[sample_id]["mime"])


@app.post("/api/v1/samples/{sample_id}/analyze")
def analyze_sample(sample_id: str):
    if sample_id not in SAMPLE_REGISTRY:
        raise HTTPException(status_code=404, detail="Sample not found.")
    meta = SAMPLE_REGISTRY[sample_id]
    data = get_sample_bytes(sample_id)
    return {"analysis": _analyze_bytes(data, meta["filename"], meta["mime"])}


@app.post("/api/v1/analyze")
async def analyze_upload(file: UploadFile = File(...)):
    fname = file.filename or "upload.png"
    if not fname.lower().endswith(ALLOWED_IMAGE_EXTS):
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Please upload PNG, JPG, JPEG, WEBP, or BMP.",
        )
    raw = await file.read()
    if not raw or len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image must be non-empty and under 25MB.")
    try:
        record = _analyze_bytes(raw, fname, file.content_type or "image/png")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode uploaded image: {exc}")
    return {"analysis": record}


@app.get("/api/v1/analyses")
def list_analyses():
    return {"items": _list_analyses()}


@app.get("/api/v1/analyses/{analysis_id}")
def get_analysis(analysis_id: str):
    rec = _get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return {"analysis": rec}


@app.get("/api/v1/analyses/{analysis_id}/pdf")
def download_pdf(analysis_id: str):
    rec = _get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    pdf_bytes = build_single_image_pdf(rec)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="TruthCode-v2-{analysis_id}.pdf"'},
    )


# Serve built React SPA in unified Docker / Hugging Face Spaces deployment
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
