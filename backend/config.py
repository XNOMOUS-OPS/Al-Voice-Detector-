from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
MODEL_PATH = Path(os.getenv("AASIST_CHECKPOINT", ROOT / "models/weights/AASIST-L.pth"))
DB_PATH = Path(os.getenv("VOICE_DB_PATH", ROOT / "data/events.sqlite3"))
MODEL_NAME = "AASIST-L"
MODEL_REVISION = "357e022c44a1aa926097e18c1457bde3873ed8bf"
MODEL_SHA256 = "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a"
VOICE_DEVICE = os.getenv("VOICE_DEVICE", "auto").strip().lower()
ENABLE_ENSEMBLE = os.getenv("VOICE_ENABLE_ENSEMBLE", "1").strip().lower() not in {"0", "false", "no"}
W2V2_AASIST_REPO = "SpeechAntiSpoofingBenchmarks/W2V2-AASIST"
WAVLM_REPO = "DavidCombei/wavLM-base-Deepfake_V2"
LCNN_LFCC_REPO = "caa-speech-detection-asvspoof2019/lcnn"
SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 64_600
WINDOW_SECONDS = WINDOW_SAMPLES / SAMPLE_RATE
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_BATCH_TOTAL_BYTES = 50 * 1024 * 1024
MAX_DURATION_SECONDS = 180.0
MIN_SPEECH_SECONDS = 1.0
MAX_WINDOWS = 32
WINDOW_STRIDE_SECONDS = 2.0
# These are transparent demonstration heuristics until a separately held-out
# development set is used to calibrate operating thresholds.
UNCERTAINTY_BAND = float(os.getenv("UNCERTAINTY_BAND", "0.15"))
