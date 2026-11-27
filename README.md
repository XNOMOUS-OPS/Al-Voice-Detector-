# Voice Clone Defense

Local speech anti-spoofing and synthetic voice detection system powered by **WavLM-Deepfake** (`DavidCombei/wavLM-base-Deepfake_V2`) with automatic **NVIDIA CUDA GPU** and **CPU** execution.

> **Scope & Limitations:** This system detects audio-spoofing patterns; it does **not** verify speaker identity or guarantee authenticity. Model outputs are **raw logit margins** (`bona-fide − spoof`, not calibrated probabilities), and risk categories (`low_risk`, `inconclusive`, `suspicious`) are provisional heuristics.

---

## Core Capabilities

- **Multi-Format Audio Decoding (`backend/audio_processor.py`):**
  - Accepts **WAV, FLAC, MP3, M4A/AAC, OGG/Opus, WebM, and WMA** uploads (up to `25 MiB` per file, `50 MiB` combined per 16-file batch, `1.0 s – 180 s` duration).
  - Uses `soundfile` for lossless WAV/FLAC and safe `ffprobe`/`ffmpeg` subprocess execution (`shell=False`, timeouts, immediate temp-file cleanup) to normalize audio to **16 kHz mono `float32`**.
- **CUDA GPU + CPU Inference (`backend/detector.py`, `backend/ensemble_models.py`):**
  - Runs **WavLM-Deepfake** (`microsoft/wavlm-base` sequence classifier) on **CUDA GPU** when available (`VOICE_DEVICE=auto`) with automatic **CPU** fallback (`VOICE_DEVICE=cpu`).
  - Slices audio into `4.04 s` (`64,600`-sample) windows and returns the raw logit margin and provisional risk band.
- **Web Dashboard (`frontend/app.py`):**
  - **Analyze Audio:** Single-file upload with live animated HTML5 `<canvas>` waveform playback, direct detection result and conclusion cards, plus 16-file batch analysis.
  - **Live Microphone:** Browser microphone recording via Streamlit's native `st.audio_input` routed directly to `/analyze`.
  - **History:** SQLite metadata audit log rendered with HTML-escaped, horizontally scrollable tables (no `st.dataframe`, `pandas`, or `pyarrow` dependencies).
- **Privacy by Design (`backend/database.py`):**
  - Uploaded and recorded audio is processed in memory or deleted temporary files and is never stored on disk or in SQLite. Only analysis metadata (prediction, score margin, latency, timestamp) is logged.

---

## Processing Architecture

```mermaid
flowchart LR
    U["Audio Input\n(Upload / Mic / Batch)"] --> V["Validation\n(<= 25 MiB, <= 180 s)"]
    V --> D["Decode & Normalize\n(soundfile / FFmpeg -> 16 kHz mono float32)"]
    D --> W["Window Slicing\n(64,600 samples / 4.04 s)"]
    W --> M["WavLM-Deepfake\n(CUDA GPU / CPU)"]
    M --> R["Raw Logit Margin\n+ Provisional Risk Band"]
    R --> DB["SQLite Audit Log\n(Metadata only)"]
    R --> UI["Streamlit Dashboard\n(Result & Conclusion)"]
```

---

## Repository Structure

```text
voice-clone-defense/
├── .streamlit/config.toml         # Dark theme, 25 MiB upload cap, minimal toolbar
├── backend/
│   ├── analysis_service.py        # Decoding, inference orchestration, audit logging
│   ├── audio_processor.py         # soundfile + safe FFmpeg decoding -> 16 kHz mono
│   ├── config.py                  # Paths, upload/duration limits, device config
│   ├── database.py                # SQLite metadata & action-hold persistence
│   ├── detector.py                # PrimaryWavLMDetector + AASISTLDetector adapters
│   ├── ensemble_models.py         # WavLM, W2V2-AASIST, LCNN-LFCC model adapters
│   ├── live_stream.py             # Rolling-window processor
│   ├── main.py                    # FastAPI REST API (/health, /model-info, /analyze, /analyze-batch, /events)
│   └── risk_engine.py             # Provisional raw-score risk banding
├── datasets/
│   ├── metadata/                  # Demo manifest (excluded from Git)
│   └── source-notices/            # ASVspoof 2019 LA database license notice
├── docs/                          # Architecture diagrams, DATASET.md, DEMO_GUIDE.md, SOURCES.md
├── frontend/app.py                # Streamlit UI (Analyze Audio, Live Microphone, History)
├── models/                        # AASIST-L network definition & license
├── results/                       # Pilot evaluation output directory
├── scripts/                       # fetch_model.py, acquire_demo.py, evaluate.py
├── tests/                         # Pytest suite (API, audio formats, UI escaping, model smoke)
├── setup_windows.ps1              # Creates .venv and installs pinned dependencies
├── build_windows.bat              # Pre-compiles Python bytecode and runs pytest
└── start_windows.bat              # Launches FastAPI (8000), Streamlit (8501), and opens browser
```

---

## Windows Setup & Usage

### 1. Install Dependencies
```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
```
For NVIDIA CUDA GPU acceleration (`cu126`):
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade --force-reinstall torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
```
For compressed audio formats (`MP3`, `M4A/AAC`, `OGG/Opus`, `WebM`, `WMA`), install FFmpeg:
```powershell
winget install -e --id Gyan.FFmpeg
```

### 2. Compile & Verify
```powershell
.\build_windows.bat
```

### 3. Run & Stop
One-click launch (starts FastAPI, waits for `/health`, opens `http://127.0.0.1:8501`, and starts Streamlit):
```powershell
.\start_windows.bat
```
Or start manually in two terminals:
```powershell
# Terminal 1 (Backend API)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 (Frontend Dashboard)
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```
- **Dashboard:** `http://127.0.0.1:8501`
- **API Health / Docs:** `http://127.0.0.1:8000/health` · `http://127.0.0.1:8000/docs`
- **Device Override:** Set `$env:VOICE_DEVICE="cpu"` or `$env:VOICE_DEVICE="cuda"` (default: `auto`).
- **Stop:** Press `Ctrl+C` in each terminal window.
