import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .factcheck.engine import UniversalFactCheckEngine
from .factcheck.gemini_service import GeminiServiceError
from .factcheck.schemas import FactCheckRequest
from .factcheck.text_model import get_text_model_status
from .forensics.classifier import classify_image, get_model_status
from .forensics.samples import SAMPLE_REGISTRY, get_sample_bytes
from .forensics.signals import extract_forensic_signals
from .pdf_dossier import build_single_image_pdf

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env", override=False)
load_dotenv(BASE_DIR.parent / ".env", override=False)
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
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fact_checks (
                report_id TEXT PRIMARY KEY,
                overall_credibility_score REAL NOT NULL,
                total_claims INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                checked_at TEXT NOT NULL
            )
            """
        )


def _save_fact_check(payload: Dict[str, Any]) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO fact_checks (report_id, overall_credibility_score, total_claims, payload_json, checked_at) VALUES (?, ?, ?, ?, ?)",
            (
                payload["report_id"],
                payload["overall_credibility_score"],
                payload["total_claims"],
                json.dumps(payload),
                payload["checked_at"],
            ),
        )


def _get_fact_check(report_id: str) -> Dict[str, Any] | None:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT payload_json FROM fact_checks WHERE report_id = ?", (report_id,)
        ).fetchone()
    return json.loads(row[0]) if row else None


def _list_fact_checks(limit: int = 25) -> List[Dict[str, Any]]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT report_id, overall_credibility_score, total_claims, checked_at FROM fact_checks ORDER BY checked_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "report_id": r[0],
            "overall_credibility_score": r[1],
            "total_claims": r[2],
            "checked_at": r[3],
        }
        for r in rows
    ]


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
fact_engine = UniversalFactCheckEngine()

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
    info = get_model_status()
    info["text_model"] = get_text_model_status()
    return info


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


@app.get("/api/v1/factcheck/providers")
def factcheck_providers():
    gemini_ready = fact_engine.gemini.is_configured()
    return {
        "llm_provider": f"gemini ({fact_engine.gemini.model})" if gemini_ready else fact_engine.llm.provider_name,
        "gemini_configured": gemini_ready,
        "gemini_model": fact_engine.gemini.model,
        "google_search_grounding": gemini_ready,
        "search_providers": (
            ["Google Search Grounding"] if gemini_ready else fact_engine.search.active_providers()
        ),
    }


@app.post("/api/v1/factcheck")
async def run_fact_check(payload: FactCheckRequest):
    try:
        report = await fact_engine.verify_text(payload.text)
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    data = report.model_dump()
    _save_fact_check(data)
    return {"report": data}


@app.get("/api/v1/factchecks")
def list_fact_checks():
    return {"items": _list_fact_checks()}


@app.get("/api/v1/factchecks/{report_id}")
def get_fact_check(report_id: str):
    rec = _get_fact_check(report_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Fact-check report not found.")
    return {"report": rec}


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
