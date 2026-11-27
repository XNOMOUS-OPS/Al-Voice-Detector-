import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import database
from backend import main
from backend import analysis_service
from backend.config import ROOT


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_path = tmp_path / "api.sqlite3"
    monkeypatch.setattr(main, "DB_PATH", db_path)
    monkeypatch.setattr(main, "connect", lambda: database.connect(db_path))
    monkeypatch.setattr(main, "init_db", lambda: database.init_db(db_path))
    monkeypatch.setattr(main, "event_counts", lambda: database.event_counts(path=db_path))
    monkeypatch.setattr(main, "list_events", lambda limit: database.list_events(limit, path=db_path))
    monkeypatch.setattr(analysis_service, "log_event", lambda *args, **kwargs: 1)
    with TestClient(main.app) as test_client:
        yield test_client


def test_real_demo_analysis_keeps_ground_truth_separate(client):
    manifest_path = ROOT / "datasets/metadata/demo_manifest.json"
    if not manifest_path.exists():
        pytest.skip("Run scripts/acquire_demo.py before integration tests.")
    manifest = json.loads(manifest_path.read_text())
    sample = next(item for item in manifest["samples"] if item.get("transformation") is None)
    if not (ROOT / sample["relative_path"]).is_file():
        pytest.skip("Run scripts/acquire_demo.py to download local demo audio.")
    response = client.post("/analyze-demo", json={"sample_id": sample["id"]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["ground_truth"] == sample["ground_truth"]
    assert result["prediction"] in {"bonafide", "spoof"}
    assert isinstance(result["score"], (int, float))
    assert result["score_direction"].startswith("higher")
    assert result["server_total_latency_ms"] >= 0


def test_batch_rejects_combined_payload_over_limit(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_BATCH_TOTAL_BYTES", 6)
    monkeypatch.setattr(main, "_detector_status", lambda: (object(), None))
    response = client.post(
        "/analyze-batch",
        files=[
            ("files", ("one.wav", b"1234", "audio/wav")),
            ("files", ("two.wav", b"5678", "audio/wav")),
        ],
    )
    assert response.status_code == 413
    assert "Combined batch" in response.json()["detail"]


def test_held_action_requires_one_time_verification(client):
    action_response = client.post("/actions", json={
        "amount_label": "Transfer $250 (simulated)",
        "risk_state": "suspicious",
    })
    assert action_response.status_code == 200
    action = action_response.json()
    assert action["status"] == "held"

    challenge_response = client.post("/verification/request", json={"action_id": action["action_id"]})
    assert challenge_response.status_code == 200
    challenge = challenge_response.json()
    assert challenge["channel"].startswith("in-app")

    held = client.get("/actions").json()["actions"]
    assert next(item for item in held if item["action_id"] == action["action_id"])["status"] == "held"

    wrong = "000000" if challenge["demo_code"] != "000000" else "000001"
    bad_response = client.post("/verification/confirm", json={
        "action_id": action["action_id"],
        "challenge_id": challenge["challenge_id"],
        "code": wrong,
    })
    assert bad_response.status_code == 403
    consumed = client.post("/verification/confirm", json={
        "action_id": action["action_id"],
        "challenge_id": challenge["challenge_id"],
        "code": challenge["demo_code"],
    })
    assert consumed.status_code == 409

    new_challenge = client.post("/verification/request", json={"action_id": action["action_id"]}).json()
    released = client.post("/verification/confirm", json={
        "action_id": action["action_id"],
        "challenge_id": new_challenge["challenge_id"],
        "code": new_challenge["demo_code"],
    })
    assert released.status_code == 200, released.text
    assert released.json()["status"] == "released_after_demo_verification"

    replay = client.post("/verification/confirm", json={
        "action_id": action["action_id"],
        "challenge_id": new_challenge["challenge_id"],
        "code": new_challenge["demo_code"],
    })
    assert replay.status_code == 409
