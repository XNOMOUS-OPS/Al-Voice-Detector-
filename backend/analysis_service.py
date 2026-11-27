from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.audio_processor import AudioInputError, decode_audio
from backend.config import MAX_UPLOAD_BYTES, ROOT, UNCERTAINTY_BAND
from backend.database import log_event
from backend.detector import AASISTLDetector, DetectorUnavailable, get_detector
from backend.risk_engine import assess_risk
from backend.video_detector import VIDEO_EXTENSIONS, extract_video_frames, get_video_detector


def load_manifest(path: Path | str | None = None) -> dict[str, Any]:
    manifest_path = Path(path or ROOT / "datasets/metadata/demo_manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError("Demo manifest is missing. Run: python scripts/acquire_demo.py")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def find_demo_sample(sample_id: str, manifest: dict[str, Any] | None = None) -> tuple[dict, bytes]:
    manifest = manifest or load_manifest()
    sample = next((item for item in manifest.get("samples", []) if item.get("id") == sample_id), None)
    if sample is None:
        raise KeyError(f"Demo sample not found: {sample_id}")
    path = (ROOT / sample["relative_path"]).resolve()
    if ROOT.resolve() not in path.parents:
        raise ValueError("Demo sample path escapes the project directory.")
    if not path.is_file():
        raise FileNotFoundError(f"Demo audio is missing: {path.name}")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError("Demo audio exceeds the configured file-size limit.")
    return sample, path.read_bytes()


def analyze_bytes(
    data: bytes,
    *,
    filename: str,
    source: str = "upload",
    sample_id: str | None = None,
    ground_truth: str | None = None,
    detector: AASISTLDetector | None = None,
    log_result: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    model = detector or get_detector()
    audit_filename = sample_id or ("live_audio" if source == "live_microphone" else f"{source}_audio")
    try:
        video_analysis = None
        if Path(filename).suffix.lower() in VIDEO_EXTENSIONS:
            frames = extract_video_frames(data, filename=filename)
            if frames:
                try:
                    video_analysis = get_video_detector().predict_frames(frames)
                except Exception:
                    video_analysis = None

        processed = decode_audio(data, filename=filename)
        inference_start = time.perf_counter()
        raw = model.predict(processed.samples)
        inference_ms = (time.perf_counter() - inference_start) * 1000.0
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        quality_flags = list(processed.quality_flags)
        # The intended AASIST-L window is 4.04 s; shorter files are repeated by
        # the upstream-compatible adapter and explicitly marked inconclusive.
        if processed.original_duration_seconds < 1.0 and "short_audio" not in quality_flags:
            quality_flags.append("short_audio")
        risk = assess_risk(raw["score"], quality_flags)
        result = {
            "sample_id": sample_id,
            "filename": filename,
            "source": source,
            "ground_truth": ground_truth,
            "prediction": raw["prediction"],
            "score": raw["score"],
            "score_direction": raw["score_direction"],
            "window_scores": raw["window_scores"],
            "window_score_std": float(np.std(raw["window_scores"])) if raw["window_scores"] else None,
            "windows_scored": raw["windows_scored"],
            "risk_state": risk["risk_state"],
            "display_label": risk["display_label"],
            "risk_reason": risk["reason"],
            "uncertainty_band": {
                "kind": "provisional raw-score band; not calibrated confidence",
                "half_width": float(UNCERTAINTY_BAND),
                "window_score_std": float(np.std(raw["window_scores"])) if raw["window_scores"] else None,
            },
            "quality_flags": quality_flags,
            "detected_format": processed.detected_format,
            "duration_seconds": processed.original_duration_seconds,
            "original_sample_rate": processed.original_sample_rate,
            "original_channels": processed.original_channels,
            "inference_latency_ms": inference_ms,
            "server_total_latency_ms": elapsed_ms,
            "model_name": model.name,
            "model_revision": model.revision,
            "device": model.device,
            "model_breakdown": raw.get("model_breakdown", []),
            "video_analysis": video_analysis,
            "disclaimer": "Anti-spoofing signal only; not identity verification or a guarantee of authenticity.",
        }
        if log_result:
            log_event({
                "sample_id": sample_id,
                "filename": audit_filename[:255],
                "source": source,
                "ground_truth": ground_truth,
                "prediction": raw["prediction"],
                "score": raw["score"],
                "risk_state": risk["risk_state"],
                "model_name": model.name,
                "model_revision": model.revision,
                "latency_ms": elapsed_ms,
                "metadata": {
                    "inference_latency_ms": inference_ms,
                    "windows_scored": raw["windows_scored"],
                    "quality_flags": quality_flags,
                    "duration_seconds": processed.original_duration_seconds,
                },
            })
        return result
    except (AudioInputError, DetectorUnavailable) as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if log_result:
            log_event({
                "sample_id": sample_id,
                "filename": audit_filename[:255],
                "source": source,
                "ground_truth": ground_truth,
                "prediction": None,
                "score": None,
                "risk_state": "inconclusive",
                "model_name": getattr(model, "name", "AASIST-L"),
                "model_revision": getattr(model, "revision", "unknown"),
                "latency_ms": elapsed_ms,
                "error": str(exc),
                "metadata": {"analysis_failed": True},
            })
        raise


def demo_sample_cards() -> list[dict[str, Any]]:
    manifest = load_manifest()
    samples = []
    for sample in manifest.get("samples", []):
        path = (ROOT / sample["relative_path"]).resolve()
        samples.append({
            key: sample.get(key)
            for key in ("id", "ground_truth", "category", "tags", "speaker_id", "attack_id", "partition", "sha256")
        } | {"available": path.is_file()})
    return samples
