from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    manifest_path = ROOT / "datasets/metadata/demo_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("Demo manifest not found. Run scripts/acquire_demo.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = list(manifest.get("samples", []))
    selected = []
    seen_labels = set()
    for sample in samples:
        if sample.get("ground_truth") in {"bonafide", "spoof"} and sample["ground_truth"] not in seen_labels:
            selected.append(sample)
            seen_labels.add(sample["ground_truth"])
    if len(selected) < 2:
        raise SystemExit("Need at least one bona-fide and one spoof original to derive examples.")

    out_dir = ROOT / "datasets/demo/derived"
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    derivatives = []
    for source in selected:
        source_path = ROOT / source["relative_path"]
        audio, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1).astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
        if rms <= 1e-7:
            print(f"Skipping near-silent source {source['id']}")
            continue
        # Stable per-source seed makes this recipe reproducible without treating
        # the derivative as an independent utterance.
        seed = int(hashlib.sha256(source["id"].encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 1.0, size=mono.shape[0]).astype(np.float32)
        noise_rms = float(np.sqrt(np.mean(np.square(noise, dtype=np.float64))))
        target_noise_rms = rms / (10.0 ** (20.0 / 20.0))
        noisy = np.clip(mono + noise * (target_noise_rms / noise_rms), -1.0, 1.0)
        noisy_id = f"{source['id']}_noise20dB"
        noisy_path = out_dir / f"{noisy_id}.flac"
        sf.write(noisy_path, noisy, sample_rate, format="FLAC")
        derivatives.append((source, noisy_id, noisy_path, "noisy", {
            "operation": "additive white Gaussian noise",
            "target_snr_db": 20,
            "random_seed": seed,
            "sample_rate_hz": sample_rate,
        }))

        if ffmpeg:
            compressed_id = f"{source['id']}_mp3_24k"
            compressed_path = out_dir / f"{compressed_id}.flac"
            with tempfile.TemporaryDirectory(prefix="voice-defense-") as temp_dir:
                mp3_path = Path(temp_dir) / "compressed.mp3"
                subprocess.run([
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(source_path), "-ac", "1", "-ar", str(sample_rate),
                    "-b:a", "24k", str(mp3_path),
                ], check=True, capture_output=True, text=True)
                subprocess.run([
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(mp3_path), "-c:a", "flac", str(compressed_path),
                ], check=True, capture_output=True, text=True)
            derivatives.append((source, compressed_id, compressed_path, "compressed", {
                "operation": "FFmpeg MP3 encode-decode",
                "mp3_bitrate": "24 kbps",
                "sample_rate_hz": sample_rate,
                "ffmpeg_version": subprocess.run([ffmpeg, "-version"], capture_output=True, text=True).stdout.splitlines()[0],
            }))
        else:
            print("ffmpeg not found; created noise variants only.")

    for source, sample_id, path, kind, recipe in derivatives:
        if any(item.get("id") == sample_id for item in samples):
            continue
        samples.append({
            "id": sample_id,
            "relative_path": path.relative_to(ROOT).as_posix(),
            "source": "Derived from ASVspoof 2019 LA evaluation audio; transformation is not a new independent utterance",
            "source_url": source.get("source_url"),
            "dataset_revision": source.get("dataset_revision"),
            "partition": source.get("partition"),
            "ground_truth": source["ground_truth"],
            "category": "noisy_or_compressed",
            "tags": ["derived_variant", kind, "not_independent_benchmark_sample", "held_out_evaluation_speaker"],
            "speaker_id": source.get("speaker_id"),
            "attack_id": source.get("attack_id"),
            "source_sample_id": source["id"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "license_notice": source.get("license_notice"),
            "transformation": recipe,
            "include_in_independent_evaluation": False,
        })

    manifest["samples"] = samples
    manifest["derived_examples_note"] = (
        "Noise/compression files are deterministic transformations of listed source utterances. "
        "They preserve source ground truth, are not independent samples, and must not be included "
        "in independent benchmark metrics."
    )
    manifest["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Added {len(derivatives)} derived demo variants; source labels retained.")


if __name__ == "__main__":
    main()
