from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest
import soundfile as sf

from backend.audio_processor import _find_binary
from backend.video_detector import extract_video_frames, get_video_detector


def test_video_frame_extraction_and_deepfake_scoring():
    ffmpeg_bin = _find_binary("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("FFmpeg is not installed on this machine.")

    t = np.arange(16_000, dtype=np.float32) / 16_000
    tone = 0.2 * np.sin(2 * np.pi * 440 * t)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_tmp:
        sf.write(wav_tmp.name, tone, 16_000, format="WAV", subtype="PCM_16")
        wav_path = Path(wav_tmp.name)
    mp4_path = wav_path.with_suffix(".mp4")
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin, "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=size=224x224:rate=2:duration=2",
                "-i", str(wav_path),
                "-c:v", "mpeg4", "-c:a", "aac", "-shortest",
                str(mp4_path),
            ],
            shell=False,
            capture_output=True,
            timeout=20,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        frames = extract_video_frames(mp4_path.read_bytes(), filename="sample.mp4", max_frames=4)
        assert len(frames) >= 1
        result = get_video_detector().predict_frames(frames)
        assert result["frames_scored"] == len(frames)
        assert result["prediction"] in {"human", "artificial"}
        assert np.isfinite(result["score"])
    finally:
        wav_path.unlink(missing_ok=True)
        mp4_path.unlink(missing_ok=True)
