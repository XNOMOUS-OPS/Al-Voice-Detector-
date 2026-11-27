from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from backend.config import MAX_DURATION_SECONDS, SAMPLE_RATE, WINDOW_SECONDS

SUPPORTED_UPLOAD_EXTENSIONS = {
    ".wav",
    ".flac",
    ".mp3",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".webm",
    ".wma",
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
}

_FORMAT_LABELS = {
    "WAV": "WAV",
    "FLAC": "FLAC",
    "MP3": "MP3",
    "AAC": "AAC",
    "MOV,MP4,M4A,3GP,3G2,MJ2": "MP4 / M4A",
    "OGG": "OGG",
    "OPUS": "OPUS",
    "MATROSKA,WEBM": "MKV / WebM",
    "AVI": "AVI",
    "ASF": "WMA",
}


class AudioInputError(ValueError):
    """Audio could not be safely decoded or normalized."""


@dataclass(frozen=True)
class ProcessedAudio:
    samples: np.ndarray
    original_sample_rate: int
    original_channels: int
    original_duration_seconds: float
    quality_flags: list[str]
    detected_format: str = "unknown"


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    # Check common Windows WinGet locations if PATH has not refreshed yet.
    local_app = os.getenv("LOCALAPPDATA")
    if local_app:
        winget_root = Path(local_app) / "Microsoft" / "WinGet"
        links_candidate = winget_root / "Links" / f"{name}.exe"
        if links_candidate.is_file():
            return str(links_candidate)
        packages_dir = winget_root / "Packages"
        if packages_dir.is_dir():
            for match in packages_dir.glob(f"Gyan.FFmpeg*/**/bin/{name}.exe"):
                if match.is_file():
                    return str(match)
    return None


def _friendly_format(raw_format: str | None, filename: str | None = None) -> str:
    if raw_format:
        upper = raw_format.strip().upper()
        if upper in _FORMAT_LABELS:
            return _FORMAT_LABELS[upper]
        if "MP3" in upper:
            return "MP3"
        if "AAC" in upper or "M4A" in upper:
            return "M4A / AAC"
        if "OPUS" in upper:
            return "OPUS"
        if "OGG" in upper:
            return "OGG"
        if "FLAC" in upper:
            return "FLAC"
        if "WAV" in upper:
            return "WAV"
        return upper
    if filename:
        ext = Path(filename).suffix.lstrip(".").upper()
        if ext:
            return ext
    return "unknown"


def _build_quality_flags(mono: np.ndarray, original_duration: float) -> list[str]:
    flags: list[str] = []
    if original_duration < 1.0:
        flags.append("short_audio")
    if original_duration < WINDOW_SECONDS:
        flags.append("shorter_than_model_window_padded")
    if float(np.sqrt(np.mean(np.square(mono, dtype=np.float64)))) < 1e-4:
        flags.append("near_silence")
    if float(np.mean(np.abs(mono) >= 0.999)) > 0.01:
        flags.append("possible_clipping")
    return flags


def _decode_with_soundfile(data: bytes, max_duration_seconds: float) -> ProcessedAudio:
    info = sf.info(BytesIO(data))
    sample_rate = int(info.samplerate)
    frames = int(info.frames)
    channels = int(info.channels)
    if sample_rate < 4_000 or sample_rate > 192_000:
        raise AudioInputError("Audio sample rate is outside the supported 4–192 kHz range.")
    if frames <= 0 or channels <= 0:
        raise AudioInputError("Audio file contains no samples.")
    original_duration = float(frames / sample_rate)
    if original_duration > max_duration_seconds:
        raise AudioInputError(f"Audio is longer than the {max_duration_seconds:.0f}-second limit.")
    audio, decoded_sample_rate = sf.read(BytesIO(data), dtype="float32", always_2d=True)
    if audio.size == 0 or audio.shape[0] == 0:
        raise AudioInputError("Audio file contains no samples.")
    if int(decoded_sample_rate) != sample_rate:
        raise AudioInputError("Audio sample-rate metadata is inconsistent.")
    if not np.isfinite(audio).all():
        raise AudioInputError("Audio contains non-finite sample values.")

    mono = audio.mean(axis=1, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, sample_rate // divisor).astype(np.float32)
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    return ProcessedAudio(
        samples=mono,
        original_sample_rate=sample_rate,
        original_channels=channels,
        original_duration_seconds=original_duration,
        quality_flags=_build_quality_flags(mono, original_duration),
        detected_format=_friendly_format(getattr(info, "format", None)),
    )


def _decode_with_ffmpeg(
    data: bytes,
    *,
    filename: str | None,
    max_duration_seconds: float,
) -> ProcessedAudio:
    ffmpeg_bin = _find_binary("ffmpeg")
    ffprobe_bin = _find_binary("ffprobe")
    if not ffmpeg_bin:
        raise AudioInputError(
            "FFmpeg is required to decode compressed audio formats (MP3, M4A/AAC, OGG/Opus). "
            "Install FFmpeg and ensure it is available on PATH."
        )

    suffix = Path(filename or "upload").suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
        suffix = ".bin"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)

        probed_format: str | None = None
        probed_rate = SAMPLE_RATE
        probed_channels = 1
        probed_duration: float | None = None

        if ffprobe_bin:
            probe = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "format=format_name,duration:stream=sample_rate,channels",
                    "-of",
                    "json",
                    str(tmp_path),
                ],
                shell=False,
                capture_output=True,
                timeout=15,
            )
            if probe.returncode == 0:
                try:
                    meta = json.loads(probe.stdout.decode("utf-8", errors="replace"))
                    fmt = meta.get("format") or {}
                    streams = meta.get("streams") or []
                    if not streams:
                        raise AudioInputError("Uploaded file contains no audio stream.")
                    stream = streams[0]
                    probed_format = fmt.get("format_name")
                    if stream.get("sample_rate"):
                        probed_rate = int(stream["sample_rate"])
                    if stream.get("channels"):
                        probed_channels = int(stream["channels"])
                    if fmt.get("duration") is not None:
                        probed_duration = float(fmt["duration"])
                except (ValueError, KeyError, TypeError) as exc:
                    if isinstance(exc, AudioInputError):
                        raise

        if probed_duration is not None and probed_duration > max_duration_seconds:
            raise AudioInputError(f"Audio is longer than the {max_duration_seconds:.0f}-second limit.")
        if probed_rate < 4_000 or probed_rate > 192_000:
            raise AudioInputError("Audio sample rate is outside the supported 4–192 kHz range.")

        decode = subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(tmp_path),
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-t",
                f"{max_duration_seconds + 1.0:.3f}",
                "-f",
                "f32le",
                "pipe:1",
            ],
            shell=False,
            capture_output=True,
            timeout=30,
        )
        if decode.returncode != 0 or not decode.stdout:
            raise AudioInputError(
                "Unsupported or corrupted audio. Please upload a valid WAV, FLAC, MP3, M4A/AAC, or OGG/Opus file."
            )

        sample_bytes = len(decode.stdout) - (len(decode.stdout) % 4)
        mono = np.frombuffer(decode.stdout[:sample_bytes], dtype="<f4").copy()
        if mono.size == 0 or not np.isfinite(mono).all():
            raise AudioInputError("Audio file contains no valid audio samples.")

        actual_duration = float(mono.size / SAMPLE_RATE)
        if actual_duration > max_duration_seconds:
            raise AudioInputError(f"Audio is longer than the {max_duration_seconds:.0f}-second limit.")

        return ProcessedAudio(
            samples=np.ascontiguousarray(mono, dtype=np.float32),
            original_sample_rate=probed_rate,
            original_channels=probed_channels,
            original_duration_seconds=probed_duration if probed_duration is not None else actual_duration,
            quality_flags=_build_quality_flags(mono, actual_duration),
            detected_format=_friendly_format(probed_format, filename),
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioInputError("Audio decoding timed out.") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def decode_audio(
    data: bytes,
    *,
    filename: str | None = None,
    max_duration_seconds: float = MAX_DURATION_SECONDS,
) -> ProcessedAudio:
    if not data:
        raise AudioInputError("Audio file is empty.")
    try:
        return _decode_with_soundfile(data, max_duration_seconds)
    except AudioInputError:
        raise
    except Exception:
        return _decode_with_ffmpeg(data, filename=filename, max_duration_seconds=max_duration_seconds)
