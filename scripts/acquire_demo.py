from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATASET = "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA"
DATASET_REVISION = "5215859c8597f5d7ca746469453c1db8079b738b"
ROW_API = (
    "https://datasets-server.huggingface.co/rows?"
    "dataset=SpeechAntiSpoofingBenchmarks%2FASVspoof2019_LA"
    "&config=default&split=test&offset={offset}&length={length}"
)
PROTOCOL_URL = (
    "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA/"
    f"resolve/{DATASET_REVISION}/protocols/ASVspoof2019.LA.cm.eval.trl.txt"
)
LICENSE_URL = (
    "https://datashare.ed.ac.uk/bitstream/handle/10283/3336/"
    "LICENSE_text.txt?sequence=6&isAllowed=y"
)


def get_bytes(url: str, timeout: int = 90) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "VoiceCloneDefenseDemo/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def protocol_lookup(data: bytes) -> dict[str, dict[str, str | None]]:
    """Parse official rows: speaker utterance - attack_id bonafide|spoof."""
    result = {}
    for line in data.decode("utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        speaker, utt, _unused, attack, label = parts
        result[utt] = {
            "speaker_id": speaker,
            "attack_id": attack if attack != "-" else None,
            "ground_truth": "spoof" if label.lower() == "spoof" else "bonafide",
        }
    return result


def choose_diverse(
    records: list[dict], label: str, count: int, excluded_speakers: set[str] | None = None
) -> list[dict]:
    candidates = [record for record in records if record["ground_truth"] == label]
    chosen: list[dict] = []
    used_speakers: set[str] = set(excluded_speakers or ())
    used_attacks: set[str] = set()
    # Spoofs: prefer a different attack ID and speaker on each selection.
    # Bona-fide items have no attack ID, so the same rule reduces to speaker diversity.
    while len(chosen) < count:
        remaining = [r for r in candidates if r["speaker_id"] not in used_speakers]
        if not remaining:
            break
        fresh_attack = [r for r in remaining if r.get("attack_id") and r["attack_id"] not in used_attacks]
        candidate = (fresh_attack or remaining)[0]
        chosen.append(candidate)
        used_speakers.add(candidate["speaker_id"])
        if candidate.get("attack_id"):
            used_attacks.add(candidate["attack_id"])
    return chosen


def discover_records(per_class: int, max_rows: int) -> list[dict]:
    protocol = protocol_lookup(get_bytes(PROTOCOL_URL))
    candidates: list[dict] = []
    offset = 0
    page_size = 100
    # Scan only until there is a useful pool to choose distinct speakers/attacks.
    target_pool = max(per_class * 6, per_class + 20)
    while offset < max_rows:
        payload = json.loads(get_bytes(ROW_API.format(
            offset=offset, length=min(page_size, max_rows - offset)
        )).decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for local_index, wrapped in enumerate(rows):
            row = wrapped["row"]
            notes = row.get("notes", "{}")
            if isinstance(notes, str):
                try:
                    notes = json.loads(notes)
                except json.JSONDecodeError:
                    notes = {}
            utt = Path(row["path"]).stem
            meta = protocol.get(utt, {})
            label = "spoof" if int(row["label"]) == 1 else "bonafide"
            speaker = meta.get("speaker_id") or notes.get("speaker_id") or "unknown"
            attack = meta.get("attack_id")
            audio_list = row.get("audio") or []
            if not audio_list or not audio_list[0].get("src"):
                continue
            candidates.append({
                "id": utt,
                "path": row["path"],
                "audio_url": audio_list[0]["src"],
                "speaker_id": speaker,
                "attack_id": attack,
                "ground_truth": label,
                "row_offset": offset + local_index,
            })
        offset += len(rows)
        counts = {label: sum(r["ground_truth"] == label for r in candidates)
                  for label in ("bonafide", "spoof")}
        if min(counts.values()) >= target_pool:
            break
        if len(rows) < page_size:
            break
        time.sleep(0.1)

    selected = choose_diverse(candidates, "bonafide", per_class)
    selected_speakers = {record["speaker_id"] for record in selected}
    selected += choose_diverse(candidates, "spoof", per_class, selected_speakers)
    counts = {label: sum(r["ground_truth"] == label for r in selected)
              for label in ("bonafide", "spoof")}
    if min(counts.values()) < per_class:
        raise RuntimeError(
            f"Could not find {per_class} globally speaker-disjoint samples per class within "
            f"{max_rows} rows; found {counts}. Increase --max-rows."
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=8)
    parser.add_argument("--max-rows", type=int, default=5000)
    args = parser.parse_args()
    if not 1 <= args.per_class <= 100 or args.max_rows < 100:
        parser.error("--per-class must be 1..100 and --max-rows at least 100")

    data_root = ROOT / "datasets"
    audio_dir = data_root / "demo" / "original"
    notice_dir = data_root / "source-notices"
    manifest_path = data_root / "metadata" / "demo_manifest.json"
    audio_dir.mkdir(parents=True, exist_ok=True)
    notice_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    (notice_dir / "ASVspoof2019_LA_DATABASE_LICENSE.txt").write_bytes(get_bytes(LICENSE_URL))

    records = discover_records(args.per_class, args.max_rows)
    manifest_samples = []
    for record in records:
        destination = audio_dir / f"{record['id']}.flac"
        if not destination.exists():
            content = get_bytes(record["audio_url"])
            if len(content) > 25 * 1024 * 1024:
                raise RuntimeError(f"Refusing oversized source clip {record['id']}")
            destination.write_bytes(content)
        else:
            content = destination.read_bytes()
        label = record["ground_truth"]
        manifest_samples.append({
            "id": record["id"],
            "relative_path": destination.relative_to(ROOT).as_posix(),
            "source": "ASVspoof 2019 LA evaluation split (Hugging Face mirror)",
            "source_url": f"https://huggingface.co/datasets/{DATASET}",
            "dataset_revision": DATASET_REVISION,
            "partition": "eval",
            "ground_truth": label,
            "category": "spoofed" if label == "spoof" else "bona_fide",
            "tags": ["held_out_evaluation_speaker", "original_source_audio"],
            "speaker_id": record["speaker_id"],
            "attack_id": record["attack_id"],
            "row_offset": record["row_offset"],
            "sha256": hashlib.sha256(content).hexdigest(),
            "license_notice": "See datasets/source-notices/ASVspoof2019_LA_DATABASE_LICENSE.txt; database rights and audio-content rights may differ.",
            "transformation": None,
        })

    manifest = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "partition": "eval",
        "label_mapping": {"0": "bonafide", "1": "spoof"},
        "warning": "Small convenience subset for demonstration and pilot evaluation only; not representative benchmark evidence. Evaluation speakers are held out from the official training partition, but this selection must not be used to tune a final threshold and then reported as independent test evidence.",
        "license_source": LICENSE_URL,
        "samples": manifest_samples,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(manifest_samples)} audio files and manifest: {manifest_path}")
    print("Counts:", {k: sum(s["ground_truth"] == k for s in manifest_samples)
                        for k in ("bonafide", "spoof")})
    print("Audio remains local and should not be redistributed without verifying content rights.")


if __name__ == "__main__":
    main()
