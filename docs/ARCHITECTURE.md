# Architecture and boundaries

## Components

The prototype runs as two local processes: FastAPI (`backend/main.py`) serves file analysis, demo-library lookup, audit history and the simulated verification state machine; Streamlit (`frontend/app.py`) provides the dashboard. The standard analysis path decodes WAV/FLAC in memory, validates the container and duration before allocation, downmixes to mono, resamples to 16 kHz, and invokes the pinned AASIST-L model on 64,600-sample windows. A score is the bona-fide-minus-spoof logit margin: higher is more bona-fide, and the score is not a probability. Audio is not stored in SQLite.

The live page uses Streamlit-WebRTC in send-only mode and a bounded rolling 4.04-second ring buffer. It uses the same real AASIST-L checkpoint inside the Streamlit process, not a mock and not post-recording upload. The first prediction therefore cannot occur until a complete model window is buffered. It measures server-arrival-to-score and approximate server-side window age. The bridge does not expose a synchronized browser microphone-capture wall clock, so microphone-capture-to-visible-dashboard end-to-end latency is not measured. For an application requiring that value, add a browser component that stamps audio chunks with a synchronized capture timestamp and measure the full path explicitly.

The risk engine applies a transparent provisional raw-score band plus quality flags. It is uncalibrated. A low-risk score is not identity authentication. The simulated action always begins held and only changes state after a separate one-time code is confirmed through the demo-only in-app simulator. No telephone interception or real transaction occurs.

## Component diagram

See [the rendered architecture diagram](architecture.png) and its machine-readable [Mermaid source](architecture.mmd).

## Verification sequence

See [the action-verification sequence](action_sequence.png) and its [Mermaid source](action_sequence.mmd). The detector may trigger a warning or help prioritize review, but it never releases the fictional action. Release requires a separate, unexpired, single-use confirmation code. A production design should replace the in-app simulator with an independently authenticated channel such as a passkey or an outbound callback to a pre-enrolled number.

## API

| Route | Purpose |
|---|---|
| `GET /health` | API status, model readiness, database path |
| `GET /model-info` | Model revision, verified checkpoint path/hash, score direction and calibration status |
| `GET /demo-samples` | Manifest-backed sample cards, labels kept separate from predictions |
| `POST /analyze` | One WAV/FLAC upload, max 25 MiB and 180 seconds |
| `POST /analyze-demo` | Analyze a manifest sample by ID; returns its dataset label in a separate field |
| `POST /analyze-batch` | Up to 16 upload files, analyzed sequentially |
| `GET /events` | Result/audit history and aggregate counts |
| `DELETE /events?confirm=true` | Delete local event metadata; audio files are not involved |
| `GET /actions` | Simulated action status history |
| `POST /actions` | Create a fictional action in `held` status |
| `POST /verification/request` | Issue an expiring, one-time demo code, shown in-app for demonstration |
| `POST /verification/confirm` | Verify the code and release the fictional hold; replay is rejected |

FastAPI's interactive API docs are available at `/docs` when the service is running.

## Storage and privacy

SQLite stores timestamps, sample/filename metadata, ground truth only for known demo recordings, model version, score, risk state, latency, and simulated action/verification status. The API does not persist raw uploads or microphone frames. The demo dataset remains on disk under `datasets/demo/` and is excluded from the source-control ignore exceptions. The dashboard includes a control to delete local event history. Re-running the demo-audio acquisition script stores audio under the project directory; verify the dataset terms before sharing those files.
