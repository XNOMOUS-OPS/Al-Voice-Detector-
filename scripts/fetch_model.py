from __future__ import annotations

import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REVISION = "357e022c44a1aa926097e18c1457bde3873ed8bf"
REPO = "SpeechAntiSpoofingBenchmarks/AASIST-L"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
FILES = {
    "_net.py": ROOT / "models/_net.py",
    "AASIST-L.pth": ROOT / "models/weights/AASIST-L.pth",
    "LICENSE": ROOT / "models/LICENSE",
}
EXPECTED_SHA256 = "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a"


def fetch(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "voice-clone-defense/0.1"})
    with urllib.request.urlopen(request, timeout=90) as response, destination.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)


def main() -> None:
    for filename, destination in FILES.items():
        if not destination.exists():
            fetch(f"{BASE}/{filename}", destination)
        print(f"{filename}: {destination.stat().st_size} bytes")
    digest = hashlib.sha256(FILES["AASIST-L.pth"].read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"Checkpoint hash mismatch: {digest}")
    print(f"Checkpoint verified: sha256:{digest}")


if __name__ == "__main__":
    main()
