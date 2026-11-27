# Demo and setup guide

## 1. Install

Use Python 3.11 or 3.12, FFmpeg for compression derivatives, and enough memory for CPU PyTorch.

### Windows (PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
.\.venv\Scripts\python.exe scripts\fetch_model.py
.\.venv\Scripts\python.exe scripts\acquire_demo.py --per-class 8
.\.venv\Scripts\python.exe scripts\create_derived_examples.py
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/fetch_model.py
python scripts/acquire_demo.py --per-class 8
python scripts/create_derived_examples.py
```

`requirements.txt` selects the PyTorch CPU wheel and pins `numpy==1.26.4`. The dashboard uses HTML-escaped tables instead of `st.dataframe`/`pandas`/`pyarrow`, avoiding PyArrow/NumPy 2.x conflicts. If installing through `uv` and package resolution chooses the PyTorch index for unrelated packages, use:

```bash
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
```

The checkpoint helper verifies SHA-256 `814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a`. The dataset helper obtains 8 clips per class and saves the notice/manifest. Check `LICENSES.md` before sharing any audio.

## 2. Start and stop services

### Windows

Run the launcher from PowerShell or Command Prompt:

```powershell
.\start_windows.bat
```

Or run the two services in separate PowerShell terminals:

```powershell
# Terminal 1 (API)
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 (dashboard)
.\.venv\Scripts\Activate.ps1
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

To stop on Windows, press `Ctrl+C` in the Streamlit terminal and close or `Ctrl+C` the `"Voice Clone Defense API"` window.

### Linux / macOS

Terminal 1 (API):

```bash
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (dashboard):

```bash
source .venv/bin/activate
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. API health: `http://127.0.0.1:8000/health`; interactive docs: `http://127.0.0.1:8000/docs`. To run elsewhere, set `VOICE_API_URL` for the Streamlit process. Browser microphone access generally requires localhost or HTTPS.

## 3. Demo sequence
1. On **Analyze audio → Upload audio**, choose a WAV/FLAC file, check its preview, and select **Analyze uploaded audio**. The **Demo samples** tab lets you play a labeled genuine or spoof clip before analysis; keep ground truth distinct from model output.
2. Use **Batch analysis** with licensed WAV/FLAC recordings (25 MiB per file; 50 MiB total per batch). Invalid, corrupt, low-quality, too-short, over-duration, or over-size inputs should result in clear errors or an inconclusive warning. Any clip shorter than the full 4.04-second model window is marked inconclusive even though the model can produce a padded-window score.
3. Open **Live microphone**, grant browser access, and start the WebRTC session. The first score needs about 4.04 seconds of audio. The UI reports server-side window age and newest-chunk-to-score processing delay, not client capture-to-render end-to-end delay.
4. On **Prevention center**, create a fictional action. Confirm that its status is `held`; request a demo verification challenge; enter the displayed in-app simulator code. The action releases only after a correct, unexpired, one-time code. No real transaction or phone interception occurs.
5. Review **Detection history**. Delete local event metadata only when desired using the explicit privacy control; this does not delete demo audio.
6. Run the speaker-group holdout pilot and inspect the JSON report:

```bash
python scripts/evaluate.py --manifest datasets/metadata/demo_manifest.json --output results/pilot_evaluation.json --exclude-id LA_E_5849185
```

## 4. Test

```bash
source .venv/bin/activate
python -m compileall -q backend frontend scripts tests
uv pip check --python .venv/bin/python
pytest -q
```

The tests include actual loading of the pinned checkpoint and scoring real downloaded ASVspoof audio. They do not substitute a fake prediction in the application.

## 5. Troubleshooting

- **Model missing/hash mismatch:** rerun `python scripts/fetch_model.py`; do not replace the checkpoint with an unpinned file.
- **Demo library missing:** run `python scripts/acquire_demo.py --per-class 8` and, if needed, `python scripts/create_derived_examples.py`.
- **API degraded:** inspect the `/health` response and ensure the checkpoint exists and matches the pinned hash.
- **Dashboard cannot reach API:** start FastAPI first or set `VOICE_API_URL` to the correct host.
- **Microphone permission denied/no connection:** use localhost or HTTPS; confirm browser permission. WebRTC transport depends on browser/network policy. The application clearly labels this limitation and does not claim real-time behavior from a file upload.
- **High CPU latency:** CPU inference is expected to be slower than a GPU, and the first streaming result includes the 4.04-second window fill time. The live UI measures server timings locally; do not generalize one machine's metrics to another.
- **PowerShell script blocked:** run `powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1` if your local PowerShell execution policy blocks unsigned `.ps1` scripts.
- **Port 8000 or 8501 already in use on Windows:** check for an older API/Streamlit process with `Get-NetTCPConnection -LocalPort 8000,8501 -ErrorAction SilentlyContinue` and stop it before re-running `.\start_windows.bat`.
