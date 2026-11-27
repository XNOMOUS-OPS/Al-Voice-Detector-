from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "frontend" / "app.py"


def _fake_response(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.ok = status_code < 400
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = str(payload)
    return resp


def test_no_dataframe_or_pandas_usage_in_app():
    source = APP_PATH.read_text(encoding="utf-8")
    assert not re.search(r"\b(st\.dataframe|st\.data_editor|pandas|pyarrow)\b", source)


@pytest.mark.parametrize(
    "page_name",
    [
        "Analyze Audio",
        "Live Microphone",
        "History",
    ],
)
def test_all_streamlit_pages_render_and_escape_html(monkeypatch, page_name: str):
    import requests

    xss_name = '<script>alert("xss")</script>.wav'

    def fake_get(url: str, **kwargs):
        if url.endswith("/health"):
            return _fake_response({"status": "ok", "model_loaded": True, "model_error": None})
        if url.endswith("/model-info"):
            return _fake_response({
                "name": "AASIST-L",
                "device": "cpu",
                "window_seconds": 4.0375,
                "calibration_status": "uncalibrated",
            })
        if "/events" in url:
            return _fake_response({
                "counts": {
                    "total_analyzed": 1,
                    "potential_spoof_alerts": 1,
                    "uncertain": 0,
                    "bonafide_predictions": 0,
                },
                "events": [
                    {
                        "id": 1,
                        "created_at": "2026-11-26T00:00:00Z",
                        "sample_id": xss_name,
                        "source": "upload",
                        "ground_truth": None,
                        "prediction": "spoof",
                        "score": -1.2345,
                        "risk_state": "suspicious",
                        "latency_ms": 120.5,
                        "error": None,
                    }
                ],
            })
        return _fake_response({})

    monkeypatch.setattr(requests, "get", fake_get)

    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception

    if page_name == "Analyze Audio":
        assert [opt for opt in at.sidebar.radio[0].options] == [
            "Analyze Audio",
            "Live Microphone",
            "History",
        ]
        assert at.sidebar.radio[0].value == "Analyze Audio"
        assert [t.label for t in at.tabs] == ["Single File Upload", "Batch Analysis"]
        uploaders = at.get("file_uploader")
        assert len(uploaders) == 2
        uploader_labels = [el.proto.label for el in uploaders]
        assert "Choose an audio or video file (WAV, FLAC, MP3, M4A, OGG, MP4, MOV, MKV)" in uploader_labels
        assert "Choose up to 16 audio or video files" in uploader_labels
        return

    at.sidebar.radio[0].set_value(page_name).run()
    assert not at.exception

    if page_name == "History":
        rendered_html = "\n".join(m.value for m in at.markdown)
        assert "<table class='app-table'>" in rendered_html
        assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;.wav" in rendered_html
        assert "<script>alert" not in rendered_html


def test_batch_table_escapes_html_filenames(monkeypatch):
    import requests

    def fake_get(url: str, **kwargs):
        if url.endswith("/health"):
            return _fake_response({"status": "ok", "model_loaded": True})
        if url.endswith("/model-info"):
            return _fake_response({"name": "AASIST-L", "device": "cpu"})
        return _fake_response({})

    monkeypatch.setattr(requests, "get", fake_get)

    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.session_state["batch_results"] = [
        {
            "filename": '<img src=x onerror=alert(1)>.wav',
            "ok": True,
            "ground_truth": None,
            "prediction": "bonafide",
            "score": 0.42,
            "risk_state": "low_risk",
            "server_total_latency_ms": 95.0,
            "error": None,
        }
    ]
    at.run()
    assert not at.exception

    rendered_html = "\n".join(m.value for m in at.markdown)
    assert "<table class='app-table'>" in rendered_html
    assert "&lt;img src=x onerror=alert(1)&gt;.wav" in rendered_html
    assert "<img src=x" not in rendered_html
