"""
backend/main.py
===============
FastAPI backend for BurnScan.
Uses core/pipeline.py aligned with the Colab notebook.

Endpoints
---------
POST /api/analyse
    Accepts the image upload, queues a background job, and returns a job_id
    immediately (HTTP 202). The heavy pipeline runs in a thread-pool worker so
    the event loop is never blocked.

GET  /api/job/{job_id}
    Poll for results.
    • {"status": "pending"}                     — still running
    • {"status": "done",  "result": {...}}       — complete; entry deleted after fetch
    • {"status": "error", "error": "..."}        — pipeline raised an exception

GET  /api/health  — liveness probe
GET  /            — serves frontend/index.html
GET  /{path}      — static file fallback (MUST stay last)
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

# ── Make core/ importable ─────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT_DIR / "core"
sys.path.insert(0, str(CORE_DIR))

from pipeline import (                              # noqa: E402
    classify_burn,
    decode_image,
    fig_to_bytes,
    make_grid_figure,
    run_pipeline,
)

# ── App ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="BurnScan API",
    description="AIIMS Paediatric Burns Analysis API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten to your AIIMS domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Frontend static files ─────────────────────────────────────────────────
FRONTEND_DIR = ROOT_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse({"status": "BurnScan API running — no frontend found."})


# ── Health ────────────────────────────────────────────────────────────────
@app.api_route("/api/health", methods=["GET", "HEAD"])
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


# ── In-memory job store ───────────────────────────────────────────────────
# { job_id: {"status": "pending"|"done"|"error", "result": ..., "error": ...} }
# A single shared dict is safe because asyncio is single-threaded on the main
# loop; worker threads only write by posting back via the event loop.
_jobs: dict[str, dict] = {}

# Thread-pool for CPU-bound pipeline work (default size = min(32, cpu_count+4))
_executor = ThreadPoolExecutor()


# ── View config ───────────────────────────────────────────────────────────
# Cmaps match Colab exactly: Reds / inferno_r / viridis
# vmin/vmax for burn is fixed at 0,1 because burn_r is binary (0 or 1)
_VIEW_CONFIG = {
    "burn":    ("Burn Mask Grid", "Reds",      "burn_mask", 0,    1   ),
    "depth":   ("Depth Values",   "inferno_r", "depth",     None, None),
    "texture": ("Texture Values", "viridis",   "texture",   None, None),
}


# ── Pipeline worker (runs in thread pool) ────────────────────────────────
# NOTE: This function calls the *exact same* pipeline functions as before.
# No core logic is changed — only where/when they execute.
def _run_pipeline_job(
    job_id: str,
    img_bgr,
    k: int,
    patient_id: Optional[str],
    patient_age: Optional[int],
    burn_cause: Optional[str],
) -> None:
    """
    Executes the full BurnScan pipeline synchronously inside a thread-pool
    worker. Writes the outcome back into _jobs[job_id].
    """
    try:
        # ── Pipeline (unchanged from original Colab-aligned implementation) ──
        rgb, burn_r, depth_r, texture_r = run_pipeline(img_bgr, k=k)
        result = classify_burn(burn_r, depth_r, texture_r)

        grids_data = {
            "burn":    burn_r,
            "depth":   depth_r,
            "texture": texture_r,
        }

        def render(view_key: str) -> str:
            title_suffix, cmap, _, vmin, vmax = _VIEW_CONFIG[view_key]
            fig = make_grid_figure(
                rgb,
                grids_data[view_key],
                f"{patient_id or 'case'} – {title_suffix}",
                k,
                cmap,
                vmin,
                vmax,
            )
            return base64.b64encode(fig_to_bytes(fig)).decode()

        payload = {
            "status":       "ok",
            "timestamp":    datetime.utcnow().isoformat(),
            "patient_id":   patient_id,
            "patient_age":  patient_age,
            "burn_cause":   burn_cause,
            "block_size_k": k,
            "classification": {
                "degree":      result["degree"],
                "confidence":  result["confidence"],
                "tbsa_pct":    result["tbsa_pct"],
                "colour":      result["colour"],
                "explanation": result["explanation"],
            },
            "grids": {
                "burn_mask": render("burn"),
                "depth":     render("depth"),
                "texture":   render("texture"),
            },
        }

        _jobs[job_id] = {"status": "done", "result": payload}

    except Exception as exc:  # noqa: BLE001
        _jobs[job_id] = {"status": "error", "error": str(exc)}


# ── Analyse — submit job, return job_id immediately ───────────────────────
@app.post("/api/analyse", status_code=202)
async def analyse(
    file: UploadFile = File(...),
    k: int = Form(10),
    patient_id: Optional[str] = Form(None),
    patient_age: Optional[int] = Form(None),
    burn_cause: Optional[str] = Form(None),
):
    # ── Validate ─────────────────────────────────────────────────────────
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(400, "Only JPG and PNG images are accepted.")
    if not (5 <= k <= 30):
        raise HTTPException(400, "Block size k must be between 5 and 30.")

    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "Image too large. Maximum size is 20 MB.")

    # ── Decode (fast, < 5 ms) ─────────────────────────────────────────────
    try:
        img_bgr = decode_image(raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    # ── Create job and dispatch to thread pool ────────────────────────────
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "pending"}

    loop = asyncio.get_running_loop()
    loop.run_in_executor(
        _executor,
        _run_pipeline_job,
        job_id, img_bgr, k, patient_id, patient_age, burn_cause,
    )

    return JSONResponse(
        status_code=202,
        content={"job_id": job_id, "status": "pending"},
    )


# ── Job status / result — poll endpoint ───────────────────────────────────
@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job '{job_id}' not found.")

    if job["status"] == "pending":
        return JSONResponse({"status": "pending"})

    if job["status"] == "error":
        # Keep error in store so client can retrieve it; remove after read
        _jobs.pop(job_id, None)
        return JSONResponse({"status": "error", "error": job["error"]})

    # "done" — return result and remove from store to free RAM
    result = job["result"]
    _jobs.pop(job_id, None)
    return JSONResponse({"status": "done", "result": result})


# ── Catch-all frontend route — MUST stay at the very bottom ───────────────
@app.get("/{full_path:path}", include_in_schema=False)
def serve_frontend(full_path: str):
    requested = FRONTEND_DIR / full_path
    if requested.exists() and requested.is_file():
        return FileResponse(str(requested))
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    raise HTTPException(404, "Not found")


# ── Entry point (local dev) ───────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
