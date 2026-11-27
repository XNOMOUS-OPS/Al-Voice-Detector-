from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

from backend.config import (
    ENABLE_ENSEMBLE,
    MAX_WINDOWS,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_REVISION,
    MODEL_SHA256,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    WINDOW_STRIDE_SECONDS,
)
from backend.ensemble_models import (
    LCNNLFCCDetector,
    W2V2AASISTDetector,
    WavLMDetector,
    resolve_torch_device,
)


class DetectorUnavailable(RuntimeError):
    pass


class AASISTLDetector:
    """A real AASIST-L inference adapter; higher score margin means more bona-fide."""

    name = MODEL_NAME
    revision = MODEL_REVISION
    expected_sample_rate = SAMPLE_RATE

    def __init__(self, checkpoint_path: Path | str = MODEL_PATH) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._torch = None
        self._net = None
        self.device = "cpu"

    @property
    def loaded(self) -> bool:
        return self._net is not None

    def load(self) -> None:
        if self.loaded:
            return
        if not self.checkpoint_path.is_file():
            raise DetectorUnavailable(f"AASIST-L checkpoint not found: {self.checkpoint_path}")
        digest = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            raise DetectorUnavailable("Checkpoint SHA-256 does not match the pinned AASIST-L release.")
        try:
            import torch
            from models._net import Model
        except Exception as exc:
            raise DetectorUnavailable(f"PyTorch or model source is unavailable: {exc}") from exc

        try:
            self.device = resolve_torch_device()
        except Exception as exc:
            raise DetectorUnavailable(str(exc)) from exc
        if self.device == "cpu":
            torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        model_config = {
            "architecture": "AASIST",
            "nb_samp": WINDOW_SAMPLES,
            "first_conv": 128,
            "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
            "gat_dims": [24, 32],
            "pool_ratios": [0.4, 0.5, 0.7, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0],
        }
        try:
            net = Model(model_config)
            state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            net.load_state_dict(state, strict=True)
            self._net = net.eval().to(self.device)
            self._torch = torch
        except Exception as exc:
            self._net = None
            self._torch = None
            raise DetectorUnavailable(f"AASIST-L checkpoint failed to load: {exc}") from exc

    @staticmethod
    def _fixed_window(samples: np.ndarray) -> np.ndarray:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            raise ValueError("Cannot score empty audio.")
        if x.size >= WINDOW_SAMPLES:
            return x[:WINDOW_SAMPLES]
        repeats = WINDOW_SAMPLES // x.size + 1
        return np.tile(x, repeats)[:WINDOW_SAMPLES].astype(np.float32, copy=False)

    def _make_windows(self, samples: np.ndarray) -> list[np.ndarray]:
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size <= WINDOW_SAMPLES:
            return [self._fixed_window(x)]
        stride = int(WINDOW_STRIDE_SECONDS * SAMPLE_RATE)
        starts = list(range(0, max(1, x.size - WINDOW_SAMPLES + 1), stride))
        tail_start = x.size - WINDOW_SAMPLES
        if starts[-1] != tail_start:
            starts.append(tail_start)
        if len(starts) > MAX_WINDOWS:
            chosen = np.linspace(0, len(starts) - 1, MAX_WINDOWS, dtype=int).tolist()
            starts = [starts[i] for i in chosen]
        return [x[start:start + WINDOW_SAMPLES] for start in starts]

    def score_windows(self, windows: Sequence[np.ndarray], batch_size: int = 8) -> list[float]:
        if not self.loaded:
            self.load()
        assert self._torch is not None and self._net is not None
        scores: list[float] = []
        for start in range(0, len(windows), batch_size):
            batch = np.stack([self._fixed_window(w) for w in windows[start:start + batch_size]])
            tensor = self._torch.from_numpy(batch).to(self.device)
            with self._torch.inference_mode():
                _hidden, logits = self._net(tensor)
                margin = logits[:, 1] - logits[:, 0]
            scores.extend(float(value) for value in margin.detach().cpu().tolist())
        return scores

    def predict(self, samples: np.ndarray) -> dict:
        windows = self._make_windows(samples)
        scores = self.score_windows(windows)
        return {
            "score": float(np.mean(scores)),
            "window_scores": scores,
            "windows_scored": len(scores),
            "prediction": "bonafide" if float(np.mean(scores)) >= 0 else "spoof",
            "score_direction": "higher = more bona-fide; raw logit margin, not a probability",
        }


class PrimaryWavLMDetector:
    """Single best pretrained WavLM-Deepfake detector running on CUDA GPU or CPU."""

    name = "WavLM-Deepfake"
    revision = "DavidCombei/wavLM-base-Deepfake_V2"
    expected_sample_rate = SAMPLE_RATE

    def __init__(self) -> None:
        self._impl = WavLMDetector()
        self.model_statuses: list[dict] = []

    @property
    def loaded(self) -> bool:
        return self._impl.loaded

    @property
    def device(self) -> str:
        return self._impl.device

    def load(self) -> None:
        try:
            self._impl.load()
            self.model_statuses = [
                {
                    "name": self.name,
                    "loaded": True,
                    "device": self._impl.device,
                    "error": None,
                }
            ]
        except Exception as exc:
            self.model_statuses = [
                {
                    "name": self.name,
                    "loaded": False,
                    "device": "unavailable",
                    "error": str(exc),
                }
            ]
            raise DetectorUnavailable(str(exc)) from exc

    def predict(self, samples: np.ndarray) -> dict:
        if not self.loaded:
            self.load()
        out = self._impl.predict(samples)
        return {
            "score": out["score"],
            "window_scores": out["window_scores"],
            "windows_scored": out["windows_scored"],
            "prediction": out["prediction"],
            "score_direction": "higher = more bona-fide; raw logit margin, not a probability",
            "model_breakdown": [
                {
                    "name": self.name,
                    "device": out["device"],
                    "score": out["score"],
                    "prediction": out["prediction"],
                    "windows_scored": out["windows_scored"],
                    "inference_latency_ms": out["inference_latency_ms"],
                }
            ],
        }


_detector: AASISTLDetector | PrimaryWavLMDetector | None = None


def get_detector() -> AASISTLDetector | PrimaryWavLMDetector:
    global _detector
    if _detector is None:
        _detector = PrimaryWavLMDetector() if ENABLE_ENSEMBLE else AASISTLDetector()
    if not _detector.loaded:
        _detector.load()
    return _detector
