from io import BytesIO

import numpy as np
import soundfile as sf

from backend import analysis_service
from backend.config import SAMPLE_RATE


class _FixedDetector:
    name = "test-only detector"
    revision = "unit-test"
    device = "cpu"

    def predict(self, samples):
        return {
            "prediction": "bonafide",
            "score": 1.0,
            "score_direction": "higher means more bona-fide",
            "window_scores": [1.0],
            "windows_scored": 1,
        }


def test_subwindow_clip_is_inconclusive_and_audit_filename_is_generic(monkeypatch):
    audio = BytesIO()
    sf.write(audio, np.full(SAMPLE_RATE // 2, 0.05, dtype=np.float32), SAMPLE_RATE, format="WAV")
    logged = []
    monkeypatch.setattr(analysis_service, "log_event", lambda payload: logged.append(payload))

    result = analysis_service.analyze_bytes(
        audio.getvalue(),
        filename="customer-123-private-call.wav",
        source="upload",
        detector=_FixedDetector(),
    )

    assert result["prediction"] == "bonafide"
    assert result["risk_state"] == "inconclusive"
    assert "shorter_than_model_window_padded" in result["quality_flags"]
    assert logged[0]["filename"] == "upload_audio"
    assert "customer-123-private-call.wav" not in str(logged[0])
