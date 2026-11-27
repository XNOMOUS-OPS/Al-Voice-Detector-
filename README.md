# Voice Clone Defense

A local final-year cybersecurity prototype for **detecting AI-generated / voice-cloned speech** using a **4-model speech anti-spoofing ensemble** running on **both NVIDIA CUDA GPU and CPU**.

> **Important Scope & Limitations:** This system detects **audio-spoofing artifacts**; it does **not** verify speaker identity, intercept phone calls, or guarantee that a recording is genuine. Model scores are **raw logit margins** (`bona-fide − spoof`), **not calibrated probabilities**, and risk bands (`suspicious`, `inconclusive`, `low_risk`) are **provisional heuristics** requiring independent verification.

---

## 1. What We Built

- **Multi-Format Audio Ingestion (`backend/audio_processor.py`):**
  - Accepts **WAV, FLAC, MP3, M4A/AAC, OGG/Opus, WebM, and WMA** uploads (up to `25 MiB` per file, `50 MiB` combined per batch of 16 files, `1.0 s – 180 s` duration).
  - Uses `soundfile` for lossless WAV/FLAC and safe `ffprobe`/`ffmpeg` subprocesses (`shell=False`, timeouts, temporary files deleted immediately after decoding) to normalize all audio to **mono 16 kHz `float32`** waveforms.
- **4-Model CPU/GPU Anti-Spoofing Ensemble (`backend/detector.py`, `backend/ensemble_models.py`):**
  - Automatically runs on **CUDA GPU** when available (`VOICE_DEVICE=auto` by default) and falls back seamlessly to **CPU** (`VOICE_DEVICE=cpu`), with per-model fallback if a secondary runtime is unavailable.
- **Clean Student-Friendly Dashboard (`frontend/app.py`):**
  - Light, responsive UI with **Analyze Audio** (Single File Upload + Batch Analysis), **History** (SQLite audit metadata), and **About/Model** (live CPU/GPU device status and ensemble breakdown).
  - Horizontally scrollable, HTML-escaped tables (`render_table`) without `st.dataframe`, `pandas`, or `pyarrow`.
- **Privacy by Design (`backend/database.py`):**
  - Uploaded audio is processed in memory or deleted temporary files and is **never** saved to disk or SQLite history. Only metadata (scores, predictions, latency, quality flags) is logged.

---

## 2. How the Models Were Trained & Ensemble Learning

Rather than training small models from scratch on a laptop, this project combines **four complementary pretrained speech anti-spoofing detectors** trained on benchmark datasets (primarily **ASVspoof 2019 Logical Access (LA)**) and runs **late score-level ensemble fusion**:

| Model | Input / Feature Representation | Architecture & Training | Execution Device |
|---|---|---|---|
| **AASIST-L** | Raw 16 kHz waveform (64,600 samples / 4.04 s) | Spectro-temporal graph attention network (`models/_net.py`), pinned pretrained checkpoint | CUDA GPU / CPU |
| **W2V2-AASIST** | Raw 16 kHz waveform (64,600 samples / 4.04 s) | Wav2Vec 2.0 XLS-R (300M) self-supervised front-end + AASIST back-end (`SpeechAntiSpoofingBenchmarks/W2V2-AASIST`), trained on ASVspoof 2019 LA with RawBoost | ONNX Runtime (CPU / CUDA) |
| **WavLM-Deepfake** | 16 kHz speech features via `AutoFeatureExtractor` | `microsoft/wavlm-base` self-supervised speech representation + sequence classification head (`DavidCombei/wavLM-base-Deepfake_V2`) | CUDA GPU / CPU |
| **LCNN-LFCC** | 60-coefficient LFCC spectral features (`n_fft=512`, `hop=160`, 4.0 s) | Lightweight 2D Light CNN with Max-Feature-Map activations (`caa-speech-detection-asvspoof2019/lcnn`), trained on ASVspoof 2019 LA | CUDA GPU / CPU |

### Why Ensemble Learning?
Different spoofing attacks (neural vocoders, TTS, voice conversion, lossy MP3/AAC re-encoding) leave different artifacts:
- **Raw-waveform GNNs (`AASIST-L`)** capture fine phase and sub-band temporal artifacts.
- **Self-supervised speech transformers (`W2V2-AASIST`, `WavLM`)** capture higher-level prosodic and acoustic-representation anomalies.
- **Spectral CNNs (`LCNN-LFCC`)** capture linear-frequency cepstral distortions.

In `EnsembleDetector.predict()`, each loaded model scores the normalized 16 kHz mono windows and outputs a raw logit margin (`bona-fide − spoof`, where higher means more bona-fide). The ensemble computes the **mean raw margin** across all active models and returns both the combined risk state and the **per-model breakdown table** so a reviewer can see whether the models agree or disagree.

---

## 3. System & Ensemble Workflow Diagrams

### End-to-End Request & Detection Workflow

```mermaid
flowchart LR
    U["User Upload\n(WAV, FLAC, MP3, M4A, OGG)"] --> V["Validation\n(<= 25 MiB, <= 180 s)"]
    V --> D["Decode & Normalize\n(soundfile / FFmpeg -> 16 kHz mono float32)"]
    D --> W["Window Slicing\n(4.04 s / 4.0 s windows)"]
    W --> E["4-Model Ensemble\n(CUDA GPU / CPU)"]
    E --> F["Late Fusion\n(Mean Raw Logit Margin)"]
    F --> R["Provisional Risk Band\n(suspicious / inconclusive / low_risk)"]
    R --> DB["SQLite Audit Log\n(Metadata only, no audio saved)"]
    R --> UI["Streamlit Result Card\n+ Per-Model Breakdown Table"]
```

### Multi-Model Ensemble & Device Routing

```mermaid
flowchart TD
    A["16 kHz Mono Float32 Audio"] --> B["AASIST-L\n(PyTorch: CUDA / CPU)"]
    A --> C["W2V2-AASIST\n(ONNX Runtime: CPU / CUDA)"]
    A --> D["WavLM-Deepfake\n(Transformers: CUDA / CPU)"]
    A --> E["LCNN-LFCC\n(PyTorch Spectral CNN: CUDA / CPU)"]
    B --> M["Mean Raw Margin\n(bona-fide - spoof)"]
    C --> M
    D --> M
    E --> M
    M --> O["Combined Prediction + Per-Model Table"]
```

---

## 4. Errors & Challenges Faced During Development

During Windows setup, model integration, and testing, we encountered and resolved the following real engineering issues:

1. **PyArrow / NumPy 2.x Crash in Streamlit (`pyarrow requires NumPy 2.0 or newer, found 1.26.4`):**
   - *Cause:* `st.dataframe(pd.DataFrame(...))` triggers PyArrow, which conflicted with `numpy==1.26.4` pinned by PyTorch.
   - *Fix:* Removed `st.dataframe`, `st.data_editor`, and `pandas` usage from `frontend/app.py` and built a custom horizontally scrollable, `html.escape()`-protected HTML table (`render_table`), verified with XSS payload tests.
2. **FFmpeg Missing from `PATH` After `winget` Installation:**
   - *Cause:* Newly installed `Gyan.FFmpeg` binaries were not visible to already-running background shells until a reboot/relogin.
   - *Fix:* Added `_find_binary()` in `backend/audio_processor.py` to check `shutil.which` first and fall back to `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*` / `Links`.
3. **LCNN-LFCC `Conv2d` Bias Key Mismatch & Logit Polarity:**
   - *Cause:* `caa-speech-detection-asvspoof2019/lcnn` uses `bias=False` before `BatchNorm2d`, `10 * log10` LFCC scaling, and class index `0 = bonafide, 1 = spoof` (opposite of AASIST-L's `1 = bonafide, 0 = spoof`).
   - *Fix:* Matched `bias=False`, verified `strict=True` checkpoint loading, and normalized the margin to `logits[:, 0] - logits[:, 1]` so all 4 models share the same polarity (`higher = more bona-fide`).
4. **`onnxruntime-gpu` CUDA 13 DLL Mismatch (`cublasLt64_13.dll` Missing):**
   - *Cause:* `onnxruntime-gpu==1.32.0` targets CUDA 13 / cuDNN 9 while PyTorch `2.7.1+cu126` bundles CUDA 12.6.
   - *Fix:* Configured `W2V2AASISTDetector` to try `CUDAExecutionProvider` and automatically fall back to `CPUExecutionProvider`, while `AASIST-L`, `WavLM-Deepfake`, and `LCNN-LFCC` execute on the RTX 3050 CUDA GPU.
5. **Streamlit Toolbar "Deploy" Button Clutter:**
   - *Fix:* Set `[client] toolbarMode = "minimal"` in `.streamlit/config.toml` alongside a scoped `[data-testid="stAppDeployButton"]` CSS rule.

---

## 5. Project Structure

```text
voice-clone-defense/
├── .streamlit/config.toml         # Light theme, upload limit (25 MiB), minimal toolbar
├── backend/
│   ├── analysis_service.py        # Orchestrates decoding, ensemble scoring, and audit logging
│   ├── audio_processor.py         # soundfile + safe FFmpeg decoding -> 16 kHz mono float32
│   ├── config.py                  # Paths, limits, device & ensemble settings
│   ├── database.py                # SQLite metadata & simulated action-hold persistence
│   ├── detector.py                # AASISTLDetector + EnsembleDetector (CPU/GPU)
│   ├── ensemble_models.py         # W2V2-AASIST, WavLM-Deepfake, LCNN-LFCC adapters
│   ├── live_stream.py             # Rolling-window processor (backend/test support)
│   ├── main.py                    # FastAPI routes (/health, /model-info, /analyze, /analyze-batch, /events)
│   └── risk_engine.py             # Provisional raw-score risk banding
├── datasets/
│   ├── metadata/demo_manifest.json
│   └── source-notices/ASVspoof2019_LA_DATABASE_LICENSE.txt
├── docs/                          # Architecture diagrams, DEMO_GUIDE.md, DATASET.md, SOURCES.md
├── frontend/app.py                # Streamlit UI (Analyze Audio, History, About/Model)
├── models/                        # AASIST-L architecture (_net.py), LICENSE, weights/AASIST-L.pth
├── results/pilot_evaluation.json  # Small speaker-group holdout pilot output
├── scripts/                       # fetch_model.py, acquire_demo.py, create_derived_examples.py, evaluate.py
├── tests/                         # Full pytest suite (API, audio formats, UI escaping, ensemble)
├── setup_windows.ps1              # Creates .venv and installs pinned dependencies
└── start_windows.bat              # Starts FastAPI (8000) + Streamlit (8501)
```

---

## 6. Setup, Run, Stop & Test (Windows PowerShell)

### Install & Setup
```powershell
cd voice-clone-defense
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
.\.venv\Scripts\python.exe scripts\fetch_model.py
```
For GPU acceleration on NVIDIA GPUs, install CUDA PyTorch (`cu126`) into `.venv`:
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade --force-reinstall torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
```
For compressed formats (`MP3`, `M4A/AAC`, `OGG/Opus`, `WebM`, `WMA`), install FFmpeg:
```powershell
winget install -e --id Gyan.FFmpeg
```

### Run & Stop
One-command launcher:
```powershell
.\start_windows.bat
```
Or manually in two terminals:
```powershell
# Terminal 1 (API)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 (Dashboard)
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```
- **Dashboard:** `http://127.0.0.1:8501`
- **API Health / Docs:** `http://127.0.0.1:8000/health` · `http://127.0.0.1:8000/docs`
- **Device override:** Set `$env:VOICE_DEVICE="cpu"` or `$env:VOICE_DEVICE="cuda"` (defaults to `auto`).
- **Stop:** Press `Ctrl+C` in each terminal window.

### Run Verification Tests
```powershell
.\.venv\Scripts\python.exe -m compileall -q backend frontend scripts tests
.\.venv\Scripts\python.exe -m pytest -v
```
