from io import BytesIO
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest
import soundfile as sf

from backend.audio_processor import AudioInputError, _find_binary, decode_audio
from backend.config import SAMPLE_RATE


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buffer = BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def flac_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buffer = BytesIO()
    sf.write(buffer, samples, sample_rate, format="FLAC")
    return buffer.getvalue()


def encode_with_ffmpeg(samples: np.ndarray, sample_rate: int, ext: str, codec_args: list[str]) -> bytes:
    ffmpeg_bin = _find_binary("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("FFmpeg is not installed on this machine.")
    src_wav = wav_bytes(samples, sample_rate)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as src_tmp:
        src_tmp.write(src_wav)
        src_path = Path(src_tmp.name)
    dst_path = src_path.with_suffix(ext)
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-y", "-v", "error", "-i", str(src_path), *codec_args, str(dst_path)],
            shell=False,
            capture_output=True,
            timeout=20,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        return dst_path.read_bytes()
    finally:
        src_path.unlink(missing_ok=True)
        dst_path.unlink(missing_ok=True)


def test_stereo_audio_is_downmixed_and_resampled():
    rate = 48_000
    t = np.arange(rate, dtype=np.float32) / rate
    stereo = np.column_stack((0.2 * np.sin(2 * np.pi * 300 * t), 0.2 * np.sin(2 * np.pi * 600 * t)))
    result = decode_audio(wav_bytes(stereo, rate), filename="stereo.wav")
    assert result.samples.dtype == np.float32
    assert result.original_sample_rate == rate
    assert result.original_channels == 2
    assert result.original_duration_seconds == pytest.approx(1.0, abs=1e-3)
    assert result.samples.size == SAMPLE_RATE
    assert result.detected_format == "WAV"
    assert np.isfinite(result.samples).all()


def test_flac_decode_sets_format_and_mono_16k():
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    tone = 0.25 * np.sin(2 * np.pi * 440 * t)
    result = decode_audio(flac_bytes(tone, SAMPLE_RATE), filename="clip.flac")
    assert result.detected_format == "FLAC"
    assert result.samples.dtype == np.float32
    assert result.samples.size == SAMPLE_RATE


@pytest.mark.parametrize(
    ("ext", "codec_args", "expected_token"),
    [
        (".mp3", ["-c:a", "libmp3lame", "-b:a", "64k"], "MP3"),
        (".ogg", ["-c:a", "libopus", "-b:a", "48k"], "OGG"),
        (".m4a", ["-c:a", "aac", "-b:a", "64k"], "M4A"),
    ],
)
def test_ffmpeg_decodes_compressed_formats(ext: str, codec_args: list[str], expected_token: str):
    t = np.arange(24_000, dtype=np.float32) / 24_000
    tone = 0.25 * np.sin(2 * np.pi * 330 * t)
    encoded = encode_with_ffmpeg(tone, 24_000, ext, codec_args)
    result = decode_audio(encoded, filename=f"sample{ext}")
    assert expected_token in result.detected_format
    assert result.samples.dtype == np.float32
    assert result.samples.size > 0
    assert np.isfinite(result.samples).all()


def test_ffmpeg_extracts_audio_from_mp4_video():
    ffmpeg_bin = _find_binary("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("FFmpeg is not installed on this machine.")
    t = np.arange(24_000, dtype=np.float32) / 24_000
    tone = 0.25 * np.sin(2 * np.pi * 440 * t)
    src_wav = wav_bytes(tone, 24_000)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as src_tmp:
        src_tmp.write(src_wav)
        src_path = Path(src_tmp.name)
    mp4_path = src_path.with_suffix(".mp4")
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin, "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
                "-i", str(src_path),
                "-c:v", "mpeg4", "-c:a", "aac", "-shortest",
                str(mp4_path),
            ],
            shell=False,
            capture_output=True,
            timeout=20,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        result = decode_audio(mp4_path.read_bytes(), filename="clip.mp4")
        assert "MP4" in result.detected_format
        assert result.samples.dtype == np.float32
        assert result.samples.size > 0
    finally:
        src_path.unlink(missing_ok=True)
        mp4_path.unlink(missing_ok=True)


def test_short_audio_is_flagged():
    data = wav_bytes(np.zeros(4000, dtype=np.float32), SAMPLE_RATE)
    result = decode_audio(data)
    assert "short_audio" in result.quality_flags
    assert "near_silence" in result.quality_flags


def test_invalid_container_is_clear_error():
    with pytest.raises(AudioInputError, match="Unsupported or corrupted audio"):
        decode_audio(b"not an audio container", filename="bad.mp3")


def test_missing_ffmpeg_gives_helpful_error(monkeypatch):
    monkeypatch.setattr("backend.audio_processor._find_binary", lambda _name: None)
    with pytest.raises(AudioInputError, match="FFmpeg is required"):
        decode_audio(b"not wav or flac", filename="clip.mp3")


def test_empty_audio_is_clear_error():
    with pytest.raises(AudioInputError, match="empty"):
        decode_audio(b"")


def test_overlong_audio_rejected_before_decode():
    data = wav_bytes(np.ones(20_000, dtype=np.float32) * 0.1, SAMPLE_RATE)
    with pytest.raises(AudioInputError, match="longer than"):
        decode_audio(data, max_duration_seconds=0.5)
