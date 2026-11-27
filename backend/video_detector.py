from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from backend.audio_processor import _find_binary
from backend.ensemble_models import resolve_torch_device
from backend.risk_engine import assess_risk

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
VIDEO_MODEL_REPO = "umm-maybe/AI-image-detector"


def extract_video_frames(data: bytes, filename: str, max_frames: int = 8) -> list[Image.Image]:
    """Extract up to `max_frames` RGB frames from a video file using FFmpeg."""
    ffmpeg_bin = _find_binary("ffmpeg")
    if not ffmpeg_bin or not data:
        return []
    suffix = Path(filename or "video.mp4").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        return []

    tmp_video: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(data)
            tmp_video = Path(tf.name)

        with tempfile.TemporaryDirectory() as frame_dir:
            out_pattern = str(Path(frame_dir) / "frame_%03d.jpg")
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(tmp_video),
                    "-an",
                    "-vf",
                    "fps=1",
                    "-frames:v",
                    str(max_frames),
                    "-q:v",
                    "3",
                    out_pattern,
                ],
                shell=False,
                capture_output=True,
                timeout=30,
            )
            if proc.returncode != 0:
                return []
            frames: list[Image.Image] = []
            for img_path in sorted(Path(frame_dir).glob("frame_*.jpg"))[:max_frames]:
                with Image.open(img_path) as img:
                    frames.append(img.convert("RGB"))
            return frames
    except Exception:
        return []
    finally:
        if tmp_video is not None:
            try:
                tmp_video.unlink(missing_ok=True)
            except OSError:
                pass


class VideoDeepfakeDetector:
    """Visual frame-level AI-generated / deepfake detector (higher margin = more human/real)."""

    name = "AI-Video-Frame-Detector"
    repo_id = VIDEO_MODEL_REPO

    def __init__(self) -> None:
        self._processor = None
        self._model = None
        self._torch = None
        self.device = "cpu"

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        device = resolve_torch_device()
        self._processor = AutoImageProcessor.from_pretrained(self.repo_id, use_fast=True)
        self._model = AutoModelForImageClassification.from_pretrained(self.repo_id).eval().to(device)
        self._torch = torch
        self.device = device

    def predict_frames(self, frames: list[Image.Image]) -> dict:
        if not frames:
            raise ValueError("No video frames available for visual analysis.")
        if not self.loaded:
            self.load()
        assert self._processor is not None and self._model is not None and self._torch is not None

        started = time.perf_counter()
        inputs = self._processor(images=frames, return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            logits = self._model(**inputs).logits
            # Label 1 = human/real, Label 0 = artificial/synthetic.
            margins = logits[:, 1] - logits[:, 0]
        frame_scores = [float(v) for v in margins.detach().cpu().tolist()]
        mean_score = float(np.mean(frame_scores))
        risk = assess_risk(mean_score, [])
        return {
            "model_name": self.name,
            "repo_id": self.repo_id,
            "device": self.device,
            "frames_scored": len(frame_scores),
            "frame_scores": frame_scores,
            "score": mean_score,
            "prediction": "human" if mean_score >= 0 else "artificial",
            "risk_state": risk["risk_state"],
            "inference_latency_ms": (time.perf_counter() - started) * 1000.0,
        }


_video_detector: VideoDeepfakeDetector | None = None


def get_video_detector() -> VideoDeepfakeDetector:
    global _video_detector
    if _video_detector is None:
        _video_detector = VideoDeepfakeDetector()
    if not _video_detector.loaded:
        _video_detector.load()
    return _video_detector
