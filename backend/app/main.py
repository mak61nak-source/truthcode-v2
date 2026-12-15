import base64
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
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

ACCESS_COOKIE_NAME = "truthcode_access"

LOCKED_PORTAL_HTML = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <meta name="robots" content="noindex, nofollow, noarchive" />
    <title>TruthCode — Private Access Required</title>
    <style>
      body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
             background:#F2EDE4; color:#0B0B0C; font-family:system-ui,-apple-system,sans-serif; padding:24px; }
      .card { max-width:460px; width:100%; background:#FAF7F2; border:1px solid #1C1B19; padding:32px; }
      .kicker { font-family:ui-monospace,monospace; font-size:11px; letter-spacing:0.14em; text-transform:uppercase; color:#C8102E; margin-bottom:10px; }
      h1 { font-family:Georgia,serif; font-size:30px; font-weight:400; margin:0 0 12px; }
      p { font-size:14px; line-height:1.55; color:#4A4740; margin:0 0 20px; }
      form { display:flex; flex-direction:column; gap:10px; }
      input { padding:10px 12px; border:1px solid #1C1B19; background:#F2EDE4; font-family:ui-monospace,monospace; font-size:13px; }
      button { padding:11px 16px; border:1px solid #0B0B0C; background:#0B0B0C; color:#FAF7F2;
               font-family:ui-monospace,monospace; font-size:12px; text-transform:uppercase; letter-spacing:0.08em; cursor:pointer; }
      button:hover { background:#C8102E; border-color:#C8102E; }
      .err { font-family:ui-monospace,monospace; font-size:11px; color:#C8102E; margin-bottom:12px; }
    </style>
  </head>
  <body>
    <main class="card">
      <div class="kicker">TRUTHCODE V2 · PRIVATE PORTAL</div>
      <h1>Invite link required</h1>
      <p>This verification portal is private and restricted to authorized invite links.</p>
      __ERR_BLOCK__
      <form method="get" action="/">
        <input type="password" name="access" placeholder="Paste invite access key" required autocomplete="off" />
        <button type="submit">Unlock Portal →</button>
      </form>
    </main>
  </body>
</html>"""


def _derive_session_token(raw_token: str) -> str:
    return hmac.new(raw_token.encode("utf-8"), b"truthcode-private-session-v1", hashlib.sha256).hexdigest()


@app.middleware("http")
async def private_link_gate(request: Request, call_next):
    required = os.getenv("PRIVATE_ACCESS_TOKEN", "").strip()
    if not required:
        return await call_next(request)

    path = request.url.path
    if path == "/api/v1/health":
        return await call_next(request)

    if path == "/robots.txt":
        return PlainTextResponse(
            "User-agent: *\nDisallow: /\n",
            headers={"X-Robots-Tag": "noindex, nofollow, noarchive"},
        )

    expected_cookie = _derive_session_token(required)
    is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"
    query_token = (request.query_params.get("access") or "").strip()
    header_token = (request.headers.get("x-access-token") or "").strip()
    cookie_val = (request.cookies.get(ACCESS_COOKIE_NAME) or "").strip()

    query_ok = bool(query_token) and (
        secrets.compare_digest(query_token, required)
        or (" " in query_token and "+" in required and secrets.compare_digest(query_token.replace(" ", "+"), required))
    )
    header_ok = bool(header_token) and secrets.compare_digest(header_token, required)
    cookie_ok = bool(cookie_val) and secrets.compare_digest(cookie_val, expected_cookie)

    if query_ok and request.method == "GET" and not path.startswith("/api/"):
        resp = RedirectResponse(url=path or "/", status_code=302)
        resp.set_cookie(
            key=ACCESS_COOKIE_NAME,
            value=expected_cookie,
            max_age=30 * 24 * 3600,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )
        resp.headers["X-Robots-Tag"] = "noindex, nofollow, noarchive"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    if query_ok or header_ok or cookie_ok:
        response = await call_next(request)
        if query_ok or header_ok:
            response.set_cookie(
                key=ACCESS_COOKIE_NAME,
                value=expected_cookie,
                max_age=30 * 24 * 3600,
                httponly=True,
                samesite="lax",
                secure=is_https,
                path="/",
            )
        response.headers["X-Robots-Tag"] = "noindex, nofollow, noarchive"
        return response

    if path.startswith("/api/"):
        return JSONResponse(
            status_code=403,
            content={"detail": "Private portal: valid invite link or access token required."},
            headers={"X-Robots-Tag": "noindex, nofollow, noarchive"},
        )

    err_html = (
        '<div class="err">Invalid access key. Open the full invite link shared by the owner.</div>'
        if query_token
        else ""
    )
    return HTMLResponse(
        content=LOCKED_PORTAL_HTML.replace("__ERR_BLOCK__", err_html),
        status_code=403,
        headers={
            "X-Robots-Tag": "noindex, nofollow, noarchive",
            "Cache-Control": "no-store",
        },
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


_RATE_BUCKETS: Dict[str, List[float]] = {}
_DAILY_FACTCHECK_COUNTS: Dict[str, int] = {}


def _enforce_factcheck_rate_limit(request: Request) -> None:
    per_min = int(os.getenv("MAX_FACTCHECKS_PER_MINUTE", "10"))
    daily_max = int(os.getenv("MAX_DAILY_FACTCHECKS", "200"))
    now = time.monotonic()

    forwarded_for = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    client_ip = forwarded_for or (request.client.host if request.client else "unknown")

    recent = [ts for ts in _RATE_BUCKETS.get(client_ip, []) if now - ts < 60.0]
    if len(recent) >= per_min:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded (max {per_min} fact checks per minute). Wait briefly before retrying.",
        )
    recent.append(now)
    _RATE_BUCKETS[client_ip] = recent

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    count = _DAILY_FACTCHECK_COUNTS.get(today, 0)
    if count >= daily_max:
        raise HTTPException(
            status_code=429,
            detail=f"Daily server verification quota ({daily_max}) reached to protect API usage.",
        )
    _DAILY_FACTCHECK_COUNTS.clear()
    _DAILY_FACTCHECK_COUNTS[today] = count + 1


@app.post("/api/v1/factcheck")
async def run_fact_check(payload: FactCheckRequest, request: Request):
    _enforce_factcheck_rate_limit(request)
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
