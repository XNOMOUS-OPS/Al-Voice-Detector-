import json
from pathlib import Path

import numpy as np
import pytest

from backend.analysis_service import analyze_bytes
from backend.config import ROOT
from backend.detector import get_detector


@pytest.mark.integration
def test_pinned_aasist_checkpoint_loads_and_scores_real_audio():
    manifest_path = ROOT / "datasets/metadata/demo_manifest.json"
    checkpoint = ROOT / "models/weights/AASIST-L.pth"
    if not manifest_path.exists() or not checkpoint.exists():
        pytest.skip("Acquire the demo set and pretrained checkpoint before integration tests.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sample = next(item for item in manifest["samples"] if item.get("transformation") is None)
    audio_path = ROOT / sample["relative_path"]
    if not audio_path.is_file():
        pytest.skip("Run scripts/acquire_demo.py to download local demo audio.")
    detector = get_detector()
    assert detector.loaded is True
    result = analyze_bytes(
        audio_path.read_bytes(),
        filename=audio_path.name,
        sample_id=sample["id"],
        ground_truth=sample["ground_truth"],
        source="real_model_smoke_test",
        detector=detector,
        log_result=False,
    )
    assert "WavLM" in result["model_name"] or "AASIST-L" in result["model_name"]
    assert result["prediction"] in {"bonafide", "spoof"}
    assert np.isfinite(result["score"])
    assert result["ground_truth"] == sample["ground_truth"]
    assert result["windows_scored"] >= 1
    assert result["server_total_latency_ms"] > 0
    breakdown = result.get("model_breakdown", [])
    names = {item["name"] for item in breakdown}
    assert "WavLM-Deepfake" in names


def test_resolve_device_supports_cpu_and_gpu():
    import torch
    from backend.ensemble_models import resolve_torch_device

    assert resolve_torch_device("cpu") == "cpu"
    if torch.cuda.is_available():
        assert resolve_torch_device("auto") == "cuda"
        assert resolve_torch_device("cuda") == "cuda"
    else:
        assert resolve_torch_device("auto") == "cpu"
