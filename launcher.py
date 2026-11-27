from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
import urllib.request
import webbrowser


def _base_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def _configure_environment(base_dir: Path) -> None:
    bin_dir = base_dir / "bin"
    if bin_dir.is_dir():
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"

    hf_cache = base_dir / "hf_cache"
    if hf_cache.is_dir():
        os.environ.setdefault("HF_HOME", str(hf_cache))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    if getattr(sys, "frozen", False):
        local_app = Path(os.getenv("LOCALAPPDATA", Path.home()))
        data_dir = local_app / "VoiceCloneDefense"
        data_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("VOICE_DB_PATH", str(data_dir / "events.sqlite3"))

    os.environ.setdefault("VOICE_API_URL", "http://127.0.0.1:8000")


def _start_api() -> None:
    try:
        import asyncio
        import uvicorn
        from backend.main import app

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        config = uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="warning")
        server = uvicorn.Server(config)
        server.install_signal_handlers = lambda: None
        loop.run_until_complete(server.serve())
    except Exception as exc:
        import traceback

        print(f"Backend startup error: {exc}")
        traceback.print_exc()


def _wait_for_api(timeout_seconds: int = 60) -> bool:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> None:
    base_dir = _base_dir()
    _configure_environment(base_dir)

    print("Starting Voice Clone Defense backend (127.0.0.1:8000)...")
    api_thread = threading.Thread(target=_start_api, daemon=True)
    api_thread.start()

    if not _wait_for_api(timeout_seconds=60):
        print("Warning: API did not respond within 60 seconds; UI will still start.")
    else:
        print("Backend ready. Opening dashboard at http://127.0.0.1:8501 ...")
        threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8501")).start()

    from streamlit.web import cli as stcli

    app_path = str(base_dir / "frontend" / "app.py")
    sys.argv = [
        "streamlit",
        "run",
        app_path,
        "--server.address=127.0.0.1",
        "--server.port=8501",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--global.developmentMode=false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
