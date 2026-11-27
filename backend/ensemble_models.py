from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Sequence

import numpy as np
from scipy.fftpack import dct

from backend.config import (
    LCNN_LFCC_REPO,
    MAX_WINDOWS,
    SAMPLE_RATE,
    VOICE_DEVICE,
    W2V2_AASIST_REPO,
    WAVLM_REPO,
    WINDOW_SAMPLES,
    WINDOW_STRIDE_SECONDS,
)


def resolve_torch_device(preferred: str = VOICE_DEVICE) -> str:
    import torch

    pref = (preferred or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("VOICE_DEVICE=cuda requested, but CUDA is not available.")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def pad_or_trim(samples: np.ndarray, target_len: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("Cannot score empty audio.")
    if x.size >= target_len:
        return x[:target_len]
    repeats = target_len // x.size + 1
    return np.tile(x, repeats)[:target_len].astype(np.float32, copy=False)


def slice_windows(samples: np.ndarray, window_samples: int = WINDOW_SAMPLES) -> list[np.ndarray]:
    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size <= window_samples:
        return [pad_or_trim(x, window_samples)]
    stride = int(WINDOW_STRIDE_SECONDS * SAMPLE_RATE)
    starts = list(range(0, max(1, x.size - window_samples + 1), stride))
    tail_start = x.size - window_samples
    if starts[-1] != tail_start:
        starts.append(tail_start)
    if len(starts) > MAX_WINDOWS:
        chosen = np.linspace(0, len(starts) - 1, MAX_WINDOWS, dtype=int).tolist()
        starts = [starts[i] for i in chosen]
    return [x[start:start + window_samples] for start in starts]


class W2V2AASISTDetector:
    """Pretrained Wav2Vec2 XLS-R + AASIST ONNX detector (higher margin = more bona-fide)."""

    name = "W2V2-AASIST"
    repo_id = W2V2_AASIST_REPO

    def __init__(self) -> None:
        self._session = None
        self._input_name = "wav"
        self.device = "cpu"
        self.error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        if self.loaded:
            return
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(self.repo_id, "w2v2-aasist.onnx")
            want_cuda = resolve_torch_device() == "cuda"
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if want_cuda else ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(onnx_path, providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            active = self._session.get_providers()
            self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
            self.error = None
        except Exception as exc:
            self._session = None
            self.error = str(exc)
            raise RuntimeError(f"W2V2-AASIST failed to load: {exc}") from exc

    def predict(self, samples: np.ndarray) -> dict:
        if not self.loaded:
            self.load()
        assert self._session is not None
        started = time.perf_counter()
        windows = slice_windows(samples, WINDOW_SAMPLES)
        scores: list[float] = []
        for batch_start in range(0, len(windows), 4):
            batch = np.stack([pad_or_trim(w, WINDOW_SAMPLES) for w in windows[batch_start:batch_start + 4]]).astype(
                np.float32
            )
            logits = self._session.run(None, {self._input_name: batch})[0]
            margin = logits[:, 1] - logits[:, 0]
            scores.extend(float(v) for v in margin.tolist())
        mean_score = float(np.mean(scores))
        return {
            "name": self.name,
            "device": self.device,
            "score": mean_score,
            "window_scores": scores,
            "windows_scored": len(scores),
            "prediction": "bonafide" if mean_score >= 0 else "spoof",
            "inference_latency_ms": (time.perf_counter() - started) * 1000.0,
        }


class WavLMDetector:
    """Pretrained WavLM speech representation + sequence classifier (higher margin = more bona-fide)."""

    name = "WavLM-Deepfake"
    repo_id = WAVLM_REPO

    def __init__(self) -> None:
        self._extractor = None
        self._model = None
        self._torch = None
        self.device = "cpu"
        self.error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            return
        try:
            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            device = resolve_torch_device()
            extractor = AutoFeatureExtractor.from_pretrained(self.repo_id)
            model = AutoModelForAudioClassification.from_pretrained(self.repo_id).eval().to(device)
            self._extractor = extractor
            self._model = model
            self._torch = torch
            self.device = device
            self.error = None
        except Exception as exc:
            self._model = None
            self.error = str(exc)
            raise RuntimeError(f"WavLM failed to load: {exc}") from exc

    def predict(self, samples: np.ndarray) -> dict:
        if not self.loaded:
            self.load()
        assert self._extractor is not None and self._model is not None and self._torch is not None
        started = time.perf_counter()
        windows = slice_windows(samples, WINDOW_SAMPLES)
        scores: list[float] = []
        for batch_start in range(0, len(windows), 4):
            batch_list = [pad_or_trim(w, WINDOW_SAMPLES) for w in windows[batch_start:batch_start + 4]]
            inputs = self._extractor(batch_list, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True).to(
                self.device
            )
            with self._torch.inference_mode():
                logits = self._model(**inputs).logits
                margin = logits[:, 1] - logits[:, 0]
            scores.extend(float(v) for v in margin.detach().cpu().tolist())
        mean_score = float(np.mean(scores))
        return {
            "name": self.name,
            "device": self.device,
            "score": mean_score,
            "window_scores": scores,
            "windows_scored": len(scores),
            "prediction": "bonafide" if mean_score >= 0 else "spoof",
            "inference_latency_ms": (time.perf_counter() - started) * 1000.0,
        }


def _build_lcnn_model():
    import torch
    import torch.nn as nn

    class MFM(nn.Module):
        def forward(self, x):
            a, b = x.chunk(2, dim=1)
            return torch.maximum(a, b)

    class LCNNBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, k: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(in_ch, out_ch * 2, kernel_size=k, padding=k // 2, bias=False)
            self.bn = nn.BatchNorm2d(out_ch * 2)
            self.mfm = MFM()
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            return self.pool(self.mfm(self.bn(self.conv(x))))

    class LCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    LCNNBlock(1, 32, 5),
                    LCNNBlock(32, 48, 5),
                    LCNNBlock(48, 64, 3),
                    LCNNBlock(64, 128, 3),
                ]
            )
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.max_pool = nn.AdaptiveMaxPool2d(1)
            self.fc1 = nn.Linear(256, 64)
            self.fc2 = nn.Linear(64, 2)

        def forward(self, x):
            for block in self.blocks:
                x = block(x)
            avg = self.avg_pool(x).flatten(1)
            mx = self.max_pool(x).flatten(1)
            return self.fc2(torch.relu(self.fc1(torch.cat([avg, mx], dim=1))))

    return LCNN()


class LCNNLFCCDetector:
    """Lightweight LCNN over 60-coefficient LFCC spectral features (higher margin = more bona-fide)."""

    name = "LCNN-LFCC"
    repo_id = LCNN_LFCC_REPO
    window_samples = int(SAMPLE_RATE * 4.0)

    def __init__(self) -> None:
        self._model = None
        self._torch = None
        self._fb = None
        self._hann = None
        self.device = "cpu"
        self.error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            return
        try:
            import torch
            from huggingface_hub import hf_hub_download

            device = resolve_torch_device()
            ckpt_path = hf_hub_download(self.repo_id, "best.pt")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            model = _build_lcnn_model()
            model.load_state_dict(state, strict=True)
            self._model = model.eval().to(device)
            self._torch = torch
            self.device = device
            self._hann = torch.hann_window(512)
            n_bins = 257
            n_filter = 128
            edges = np.linspace(0, n_bins - 1, n_filter + 2)
            fb = np.zeros((n_filter, n_bins), dtype=np.float32)
            for m in range(1, n_filter + 1):
                left, center, right = edges[m - 1], edges[m], edges[m + 1]
                for k in range(n_bins):
                    if left <= k <= center and center > left:
                        fb[m - 1, k] = (k - left) / (center - left)
                    elif center < k <= right and right > center:
                        fb[m - 1, k] = (right - k) / (right - center)
            self._fb = fb
            self.error = None
        except Exception as exc:
            self._model = None
            self.error = str(exc)
            raise RuntimeError(f"LCNN-LFCC failed to load: {exc}") from exc

    def _extract_lfcc(self, wav: np.ndarray) -> np.ndarray:
        assert self._torch is not None and self._hann is not None and self._fb is not None
        clipped = pad_or_trim(wav, self.window_samples)
        stft = self._torch.stft(
            self._torch.from_numpy(clipped).float(),
            n_fft=512,
            hop_length=160,
            window=self._hann,
            return_complex=True,
        )
        power = stft.abs().pow(2).numpy()
        log_spec = 10.0 * np.log10(np.maximum(self._fb @ power, 1e-10))
        lfcc = dct(log_spec, type=2, axis=0, norm="ortho")[:60]
        return lfcc.astype(np.float32, copy=False)

    def predict(self, samples: np.ndarray) -> dict:
        if not self.loaded:
            self.load()
        assert self._model is not None and self._torch is not None
        started = time.perf_counter()
        windows = slice_windows(samples, self.window_samples)
        feats = np.stack([self._extract_lfcc(w) for w in windows])[:, None, :, :]
        tensor = self._torch.from_numpy(feats).to(self.device)
        with self._torch.inference_mode():
            logits = self._model(tensor)
            # In caa-speech-detection-asvspoof2019/lcnn, index 0 = bonafide, index 1 = spoof.
            margin = logits[:, 0] - logits[:, 1]
        scores = [float(v) for v in margin.detach().cpu().tolist()]
        mean_score = float(np.mean(scores))
        return {
            "name": self.name,
            "device": self.device,
            "score": mean_score,
            "window_scores": scores,
            "windows_scored": len(scores),
            "prediction": "bonafide" if mean_score >= 0 else "spoof",
            "inference_latency_ms": (time.perf_counter() - started) * 1000.0,
        }
