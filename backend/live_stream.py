from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from backend.config import SAMPLE_RATE, WINDOW_SAMPLES
from backend.database import log_event
from backend.detector import AASISTLDetector, get_detector
from backend.risk_engine import assess_risk


class LiveAudioProcessor:
    """Consume WebRTC chunks and score rolling AASIST-L windows in memory.

    Timestamps are server-arrival monotonic times. Streamlit-WebRTC does not
    expose a synchronized browser microphone-capture wall clock, so these
    metrics are server-side window age and chunk-arrival-to-score latency, not
    an end-to-end browser microphone-to-render measurement.
    """

    def __init__(self, detector: AASISTLDetector | None = None, score_interval_seconds: float = 1.0):
        self.detector = detector or get_detector()
        self.score_interval_seconds = max(0.5, score_interval_seconds)
        self._lock = threading.Lock()
        self._audio = np.empty(0, dtype=np.float32)
        self._arrival_times = np.empty(0, dtype=np.float64)
        self._last_score_mono = 0.0
        self._latest: dict[str, Any] = {"status": "waiting_for_audio"}
        self._error: str | None = None
        self._chunks = 0
        self._started_mono: float | None = None

    @staticmethod
    def _to_mono_float(frame: Any) -> np.ndarray:
        audio = np.asarray(frame.to_ndarray())
        if audio.ndim == 2:
            # PyAV planar frames are (channels, samples); packed frames can be
            # (samples, channels). Select the likely channel axis.
            audio = audio.mean(axis=0 if audio.shape[0] <= 8 else 1)
        audio = np.asarray(audio).reshape(-1)
        if np.issubdtype(audio.dtype, np.integer):
            scale = float(max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max))
            audio = audio.astype(np.float32) / scale
        else:
            audio = audio.astype(np.float32, copy=False)
        return np.ascontiguousarray(np.clip(audio, -1.0, 1.0))

    def audio_frame_callback(self, frame: Any) -> Any:
        received_at = time.perf_counter()
        try:
            sample_rate = int(getattr(frame, "sample_rate", 0) or 0)
            if sample_rate < 4_000 or sample_rate > 192_000:
                raise ValueError(f"Unsupported microphone sample rate: {sample_rate}")
            mono = self._to_mono_float(frame)
            if not mono.size:
                return frame
            if sample_rate != SAMPLE_RATE:
                # Rational polyphase resampling keeps real-time chunks aligned
                # with the pinned AASIST-L 16 kHz input.
                from math import gcd
                divisor = gcd(sample_rate, SAMPLE_RATE)
                mono = resample_poly(mono, SAMPLE_RATE // divisor, sample_rate // divisor).astype(np.float32)
            with self._lock:
                if self._started_mono is None:
                    self._started_mono = received_at
                self._chunks += 1
                self._audio = np.concatenate((self._audio, mono))[-WINDOW_SAMPLES:]
                self._arrival_times = np.concatenate((
                    self._arrival_times,
                    np.full(mono.size, received_at, dtype=np.float64),
                ))[-WINDOW_SAMPLES:]
                if self._audio.size < WINDOW_SAMPLES:
                    self._latest = {
                        "status": "buffering",
                        "buffered_seconds": self._audio.size / SAMPLE_RATE,
                        "required_seconds": WINDOW_SAMPLES / SAMPLE_RATE,
                        "chunks_received": self._chunks,
                    }
                    return frame
                if received_at - self._last_score_mono < self.score_interval_seconds:
                    return frame
                window = self._audio.copy()
                oldest_sample_arrival = float(self._arrival_times[0])
                self._last_score_mono = received_at

            inference_started = time.perf_counter()
            raw = self.detector.predict(window)
            inference_completed = time.perf_counter()
            risk = assess_risk(raw["score"], [])
            result = {
                "status": "scored",
                "prediction": raw["prediction"],
                "score": raw["score"],
                "score_direction": raw["score_direction"],
                "risk_state": risk["risk_state"],
                "display_label": risk["display_label"],
                "window_seconds": WINDOW_SAMPLES / SAMPLE_RATE,
                "window_age_at_score_ms": max(0.0, (inference_completed - oldest_sample_arrival) * 1000.0),
                "newest_chunk_to_score_ms": max(0.0, (inference_completed - received_at) * 1000.0),
                "inference_latency_ms": (inference_completed - inference_started) * 1000.0,
                "chunks_received": self._chunks,
                "updated_at_epoch": time.time(),
                "capture_clock_note": "Server arrival timing only; browser mic capture-to-display latency is not synchronized or measured by this WebRTC bridge.",
            }
            with self._lock:
                self._latest = result
                self._error = None
            log_event({
                "source": "live_microphone",
                "filename": "live_webrtc_chunk",
                "prediction": raw["prediction"],
                "score": raw["score"],
                "risk_state": risk["risk_state"],
                "model_name": self.detector.name,
                "model_revision": self.detector.revision,
                "latency_ms": result["newest_chunk_to_score_ms"],
                "metadata": {
                    "window_age_at_score_ms": result["window_age_at_score_ms"],
                    "inference_latency_ms": result["inference_latency_ms"],
                    "window_seconds": result["window_seconds"],
                    "chunks_received": self._chunks,
                },
            })
        except Exception as exc:
            with self._lock:
                self._error = f"Live audio processing failed: {exc}"
                self._latest = {"status": "error", "message": self._error}
        return frame

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            result = dict(self._latest)
            if self._error:
                result["message"] = self._error
            result["chunks_received"] = self._chunks
            return result
