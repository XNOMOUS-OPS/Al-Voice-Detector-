from backend.database import event_counts, list_events, log_event
from backend.risk_engine import assess_risk


def test_provisional_risk_bands_and_quality_uncertainty():
    assert assess_risk(-1.0)["risk_state"] == "suspicious"
    assert assess_risk(1.0)["risk_state"] == "low_risk"
    assert assess_risk(0.0)["risk_state"] == "inconclusive"
    assert assess_risk(1.0, ["near_silence"])["risk_state"] == "inconclusive"


def test_event_metadata_round_trips_without_audio(tmp_path):
    db = tmp_path / "events.sqlite3"
    event_id = log_event({
        "source": "unit_test",
        "filename": "clip.wav",
        "ground_truth": "spoof",
        "prediction": "spoof",
        "score": -2.0,
        "risk_state": "suspicious",
        "model_name": "AASIST-L",
        "model_revision": "test",
        "latency_ms": 123.0,
        "metadata": {"quality_flags": [], "windows_scored": 1},
    }, path=db)
    rows = list_events(path=db)
    assert rows[0]["id"] == event_id
    assert rows[0]["ground_truth"] == "spoof"
    assert rows[0]["metadata"]["windows_scored"] == 1
    assert "audio" not in rows[0]
    assert event_counts(path=db)["potential_spoof_alerts"] == 1
