from __future__ import annotations

import hmac
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from backend.analysis_service import analyze_bytes, find_demo_sample, load_manifest
from backend.audio_processor import SUPPORTED_UPLOAD_EXTENSIONS
from backend.config import (
    DB_PATH,
    MAX_BATCH_TOTAL_BYTES,
    MAX_UPLOAD_BYTES,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_REVISION,
    MODEL_SHA256,
    ROOT,
)
from backend.database import connect, event_counts, init_db, list_events, sha256_text, utc_now
from backend.detector import AASISTLDetector, DetectorUnavailable, get_detector

@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db()
    try:
        get_detector().load()
        application.state.model_error = None
    except DetectorUnavailable as exc:
        # Keep API/dashboard available in a clear degraded state; analysis
        # endpoints return 503 until the pinned model is available.
        application.state.model_error = str(exc)
    yield


app = FastAPI(
    title="Voice Clone Defense API",
    version="1.0.0",
    description="Local research prototype for audio anti-spoofing and simulated sensitive-action protection.",
    lifespan=lifespan,
)


class DemoAnalyzeRequest(BaseModel):
    sample_id: str = Field(min_length=1, max_length=80)


class ActionCreateRequest(BaseModel):
    sample_id: str | None = Field(default=None, max_length=80)
    amount_label: str = Field(default="Demo action", min_length=1, max_length=120)
    risk_state: str = Field(default="inconclusive", pattern="^(suspicious|inconclusive|low_risk)$")


class VerificationRequest(BaseModel):
    action_id: str = Field(min_length=1, max_length=80)


class VerificationConfirmRequest(BaseModel):
    action_id: str = Field(min_length=1, max_length=80)
    challenge_id: str = Field(min_length=1, max_length=80)
    code: str = Field(pattern="^[0-9]{6}$")


def _detector_status() -> tuple[AASISTLDetector | None, str | None]:
    try:
        detector = get_detector()
        return detector, None
    except DetectorUnavailable as exc:
        return None, str(exc)


async def _read_upload(file: UploadFile) -> bytes:
    suffix = Path(file.filename or "audio").suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file format. Supported audio/video: WAV, FLAC, MP3, M4A/AAC, OGG/Opus, WebM, WMA, MP4, MOV, MKV, AVI.",
        )
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit.")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return data


@app.get("/health")
def health() -> dict:
    detector, error = _detector_status()
    return {
        "status": "ok" if detector and detector.loaded else "degraded",
        "model_loaded": bool(detector and detector.loaded),
        "model_error": error,
        "database": str(DB_PATH),
        "timestamp_utc": utc_now(),
    }


@app.get("/model-info")
def model_info() -> dict:
    detector, error = _detector_status()
    cuda_available = False
    gpu_name = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "name": detector.name if detector else MODEL_NAME,
        "revision": MODEL_REVISION,
        "checkpoint": str(MODEL_PATH),
        "checkpoint_exists": MODEL_PATH.is_file(),
        "pinned_sha256": MODEL_SHA256,
        "loaded": bool(detector and detector.loaded),
        "device": detector.device if detector else None,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "ensemble_models": getattr(detector, "model_statuses", []),
        "score": "raw bona-fide minus spoof logit margin; higher means more bona-fide; not a probability",
        "input_sample_rate_hz": 16000,
        "window_samples": 64600,
        "window_seconds": 64600 / 16000,
        "provisional_band_half_width": 0.15,
        "calibration_status": "uncalibrated demonstration heuristic",
        "license": "MIT license notices retained at models/LICENSE and HF model cards",
        "error": error,
    }


@app.get("/demo-samples")
def demo_samples() -> dict:
    try:
        manifest = load_manifest()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "warning": manifest.get("warning"),
        "samples": [{
            key: sample.get(key)
            for key in ("id", "ground_truth", "category", "tags", "speaker_id", "attack_id", "partition", "sha256")
        } | {"available": (ROOT / sample["relative_path"]).is_file()}
             for sample in manifest.get("samples", [])],
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    data = await _read_upload(file)
    detector, error = _detector_status()
    if detector is None:
        raise HTTPException(status_code=503, detail=f"AASIST-L is unavailable: {error}")
    try:
        return await run_in_threadpool(
            analyze_bytes, data, filename=file.filename or "upload.wav", source="upload", detector=detector
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DetectorUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/analyze-demo")
async def analyze_demo(request: DemoAnalyzeRequest) -> dict:
    try:
        sample, data = find_demo_sample(request.sample_id)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    detector, error = _detector_status()
    if detector is None:
        raise HTTPException(status_code=503, detail=f"AASIST-L is unavailable: {error}")
    try:
        result = await run_in_threadpool(
            analyze_bytes,
            data,
            filename=Path(sample["relative_path"]).name,
            source="demo_dataset",
            sample_id=sample["id"],
            ground_truth=sample["ground_truth"],
            detector=detector,
        )
        result["sample_metadata"] = {
            key: sample.get(key)
            for key in ("category", "tags", "speaker_id", "attack_id", "partition", "source", "license_notice", "transformation")
        }
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DetectorUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/analyze-batch")
async def analyze_batch(files: Annotated[list[UploadFile], File(...)]) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one audio file.")
    if len(files) > 16:
        raise HTTPException(status_code=413, detail="Batch limit is 16 files per request.")
    detector, error = _detector_status()
    if detector is None:
        raise HTTPException(status_code=503, detail=f"AASIST-L is unavailable: {error}")
    preloaded: list[tuple[UploadFile, bytes | None, str | None]] = []
    total_bytes = 0
    for file in files:
        try:
            data = await _read_upload(file)
        except HTTPException as exc:
            preloaded.append((file, None, str(exc.detail)))
            continue
        total_bytes += len(data)
        if total_bytes > MAX_BATCH_TOTAL_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Combined batch exceeds the {MAX_BATCH_TOTAL_BYTES // (1024 * 1024)} MiB total limit.",
            )
        preloaded.append((file, data, None))
    results = []
    for file, data, input_error in preloaded:
        if input_error is not None:
            results.append({"ok": False, "filename": file.filename, "error": input_error})
            continue
        try:
            result = await run_in_threadpool(
                analyze_bytes, data, filename=file.filename or "upload.wav", source="batch_upload", detector=detector
            )
            results.append({"ok": True, **result})
        except HTTPException as exc:
            results.append({"ok": False, "filename": file.filename, "error": exc.detail})
        except (ValueError, DetectorUnavailable) as exc:
            results.append({"ok": False, "filename": file.filename, "error": str(exc)})
    return {"count": len(results), "success_count": sum(r["ok"] for r in results), "results": results}


@app.get("/events")
def events(limit: int = Query(100, ge=1, le=500)) -> dict:
    return {"counts": event_counts(), "events": list_events(limit)}


@app.delete("/events")
def clear_events(confirm: bool = Query(False)) -> dict:
    if not confirm:
        raise HTTPException(status_code=400, detail="Set confirm=true to delete local event history.")
    with connect() as con:
        deleted = con.execute("DELETE FROM events").rowcount
    return {"deleted": deleted, "message": "Local event metadata deleted. Audio files were not stored by the API."}


@app.get("/actions")
def actions(limit: int = Query(100, ge=1, le=500)) -> dict:
    init_db()
    with connect() as con:
        rows = con.execute("SELECT * FROM actions ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return {"actions": [dict(row) for row in rows]}


@app.post("/actions")
def create_action(request: ActionCreateRequest) -> dict:
    action_id = secrets.token_urlsafe(16)
    with connect() as con:
        con.execute(
            "INSERT INTO actions(action_id,created_at,sample_id,amount_label,risk_state,status) VALUES(?,?,?,?,?,?)",
            (action_id, utc_now(), request.sample_id, request.amount_label, request.risk_state, "held"),
        )
    return {
        "action_id": action_id,
        "status": "held",
        "amount_label": request.amount_label,
        "risk_state": request.risk_state,
        "message": "Simulated action is held pending independent demo verification; no real transaction was performed.",
    }


@app.post("/verification/request")
def request_verification(request: VerificationRequest) -> dict:
    init_db()
    code = f"{secrets.randbelow(1_000_000):06d}"
    challenge_id = secrets.token_urlsafe(16)
    expires_at = time.time() + 300
    with connect() as con:
        action = con.execute("SELECT status FROM actions WHERE action_id=?", (request.action_id,)).fetchone()
        if action is None:
            raise HTTPException(status_code=404, detail="Action not found.")
        if action["status"] != "held":
            raise HTTPException(status_code=409, detail="Only a held action can request verification.")
        con.execute(
            "INSERT INTO verification_challenges(challenge_id,action_id,code_sha256,expires_at,used) VALUES(?,?,?,?,0)",
            (challenge_id, request.action_id, sha256_text(code), expires_at),
        )
    return {
        "action_id": request.action_id,
        "challenge_id": challenge_id,
        "channel": "in-app trusted-contact simulator (demo only)",
        "demo_code": code,
        "expires_in_seconds": 300,
        "message": "In production use a separately authenticated, pre-established verification channel. This code is shown here only for demonstration.",
    }


@app.post("/verification/confirm")
def confirm_verification(request: VerificationConfirmRequest) -> dict:
    init_db()
    verified_at = utc_now()
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        challenge = con.execute(
            "SELECT * FROM verification_challenges WHERE challenge_id=? AND action_id=?",
            (request.challenge_id, request.action_id),
        ).fetchone()
        action = con.execute("SELECT status FROM actions WHERE action_id=?", (request.action_id,)).fetchone()
        if challenge is None or action is None:
            raise HTTPException(status_code=404, detail="Verification challenge or action not found.")
        if challenge["used"] or challenge["expires_at"] < time.time():
            raise HTTPException(status_code=409, detail="Challenge is expired or already used.")
        if action["status"] != "held":
            raise HTTPException(status_code=409, detail="Action is no longer held.")
        if not hmac.compare_digest(challenge["code_sha256"], sha256_text(request.code)):
            con.execute("UPDATE verification_challenges SET used=1 WHERE challenge_id=?", (request.challenge_id,))
            con.commit()
            raise HTTPException(status_code=403, detail="Incorrect demo verification code; request a new challenge.")
        con.execute("UPDATE verification_challenges SET used=1 WHERE challenge_id=?", (request.challenge_id,))
        con.execute(
            "UPDATE actions SET status='released_after_demo_verification',verified_at=? WHERE action_id=?",
            (verified_at, request.action_id),
        )
    return {
        "action_id": request.action_id,
        "status": "released_after_demo_verification",
        "verified_at": verified_at,
        "message": "Demo hold released after one-time confirmation. This is not a real-world identity check or transaction.",
    }
