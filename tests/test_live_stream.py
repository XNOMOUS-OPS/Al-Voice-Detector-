import json
from pathlib import Path

import numpy as np
import pytest

from backend.audio_processor import decode_audio
from backend.config import ROOT, SAMPLE_RATE, WINDOW_SAMPLES
from backend.detector import get_detector
from backend.live_stream import LiveAudioProcessor


class ArrayAudioFrame:
    """Minimal frame adapter carrying real audio samples into the callback."""
    sample_rate = SAMPLE_RATE

    def __init__(self, samples: np.ndarray):
        self.samples = np.asarray(samples, dtype=np.float32)

    def to_ndarray(self) -> np.ndarray:
        return self.samples


@pytest.mark.integration
def test_live_callback_scores_a_real_rolling_window():
    manifest_path = ROOT / "datasets/metadata/demo_manifest.json"
    if not manifest_path.exists():
        pytest.skip("Acquire the demo set before live-stream integration coverage.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample = next(item for item in manifest["samples"] if item.get("transformation") is None)
    audio_path = ROOT / sample["relative_path"]
    if not audio_path.is_file():
        pytest.skip("Run scripts/acquire_demo.py to download local demo audio.")
    decoded = decode_audio(audio_path.read_bytes())
    waveform = decoded.samples
    if waveform.size < WINDOW_SAMPLES:
        waveform = np.tile(waveform, WINDOW_SAMPLES // max(1, waveform.size) + 1)
    processor = LiveAudioProcessor(detector=get_detector(), score_interval_seconds=0.5)
    chunk_size = 4_000
    for start in range(0, min(waveform.size, WINDOW_SAMPLES + chunk_size), chunk_size):
        processor.audio_frame_callback(ArrayAudioFrame(waveform[start:start + chunk_size]))
        if processor.snapshot().get("status") == "scored":
            break
    result = processor.snapshot()
    assert result["status"] == "scored"
    assert result["prediction"] in {"bonafide", "spoof"}
    assert np.isfinite(result["score"])
    assert result["window_seconds"] == pytest.approx(4.0375)
    assert result["newest_chunk_to_score_ms"] >= 0
    assert result["window_age_at_score_ms"] >= 0
    assert "not synchronized" in result["capture_clock_note"]
