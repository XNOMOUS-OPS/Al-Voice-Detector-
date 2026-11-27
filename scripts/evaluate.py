from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.analysis_service import analyze_bytes
from backend.detector import get_detector


def speaker_holdout(samples: list[dict], test_fraction: float, seed: int) -> tuple[list[dict], list[dict], int]:
    groups = np.asarray([sample.get("speaker_id") or sample["id"] for sample in samples])
    labels = np.asarray([sample["ground_truth"] for sample in samples])
    for offset in range(100):
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed + offset)
        dev_index, test_index = next(splitter.split(np.arange(len(samples)), labels, groups))
        dev_labels = {samples[i]["ground_truth"] for i in dev_index}
        test_labels = {samples[i]["ground_truth"] for i in test_index}
        if len(dev_labels) == 2 and len(test_labels) == 2:
            dev_speakers = {groups[i] for i in dev_index}
            test_speakers = {groups[i] for i in test_index}
            if dev_speakers.isdisjoint(test_speakers):
                return ([samples[i] for i in dev_index], [samples[i] for i in test_index], seed + offset)
    raise RuntimeError("Could not form a speaker-disjoint holdout containing both classes; acquire more samples.")


def eer_from_scores(y_true: list[int], scores: list[float]) -> dict | None:
    if len(set(y_true)) < 2:
        return None
    fpr, tpr, thresholds = roc_curve(y_true, scores, pos_label=1)
    fnr = 1.0 - tpr
    index = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"eer": float((fpr[index] + fnr[index]) / 2.0), "threshold": float(thresholds[index])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="datasets/metadata/demo_manifest.json")
    parser.add_argument("--output", default="results/pilot_evaluation.json")
    parser.add_argument("--test-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-id", action="append", default=[], help="Sample ID already used for smoke testing or development; may be repeated.")
    args = parser.parse_args()
    if not 0.2 <= args.test_fraction <= 0.8:
        parser.error("--test-fraction must be between 0.2 and 0.8")

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = [
        sample for sample in manifest.get("samples", [])
        if sample.get("ground_truth") in {"bonafide", "spoof"}
        and sample.get("transformation") is None
        and sample.get("partition") == "eval"
        and sample.get("include_in_independent_evaluation", True)
        and sample.get("id") not in set(args.exclude_id)
    ]
    if len(samples) < 8 or len({sample["ground_truth"] for sample in samples}) < 2:
        raise SystemExit("Need at least 8 original evaluation samples and both classes in the manifest.")
    dev_samples, test_samples, chosen_seed = speaker_holdout(samples, args.test_fraction, args.seed)
    dev_speakers = {sample.get("speaker_id") or sample["id"] for sample in dev_samples}
    test_speakers = {sample.get("speaker_id") or sample["id"] for sample in test_samples}
    if not dev_speakers.isdisjoint(test_speakers):
        raise SystemExit("Internal error: speaker leakage detected.")

    detector = get_detector()
    results = []
    for sample in test_samples:
        path = (ROOT / sample["relative_path"]).resolve()
        if ROOT.resolve() not in path.parents or not path.is_file():
            raise SystemExit(f"Invalid or missing sample path for {sample['id']}")
        data = path.read_bytes()
        started = time.perf_counter()
        result = analyze_bytes(
            data,
            filename=path.name,
            sample_id=sample["id"],
            source="speaker_heldout_pilot_evaluation",
            ground_truth=sample["ground_truth"],
            detector=detector,
            log_result=False,
        )
        results.append({
            "sample_id": sample["id"],
            "speaker_id": sample.get("speaker_id"),
            "attack_id": sample.get("attack_id"),
            "ground_truth": sample["ground_truth"],
            "prediction": result["prediction"],
            "raw_margin": result["score"],
            "risk_state": result["risk_state"],
            "server_total_latency_ms": result["server_total_latency_ms"],
            "inference_latency_ms": result["inference_latency_ms"],
            "measured_wall_ms": (time.perf_counter() - started) * 1000.0,
        })

    labels = ["bonafide", "spoof"]
    y_true = [1 if item["ground_truth"] == "bonafide" else 0 for item in results]
    y_pred = [1 if item["prediction"] == "bonafide" else 0 for item in results]
    scores = [item["raw_margin"] for item in results]
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0]).tolist()
    bonafide_count = sum(y == 1 for y in y_true)
    spoof_count = sum(y == 0 for y in y_true)
    false_accepts = sum(y == 0 and p == 1 for y, p in zip(y_true, y_pred))
    false_rejects = sum(y == 1 and p == 0 for y, p in zip(y_true, y_pred))
    eer = eer_from_scores(y_true, scores)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "small convenience pilot on official evaluation-partition audio; not a representative benchmark result",
        "dataset": manifest.get("dataset"),
        "dataset_revision": manifest.get("dataset_revision"),
        "model": {"name": detector.name, "revision": detector.revision, "device": detector.device},
        "split": {
            "method": "GroupShuffleSplit by speaker_id; no speaker overlap between development and held-out test groups",
            "seed": chosen_seed,
            "excluded_sample_ids": args.exclude_id,
            "test_fraction_requested": args.test_fraction,
            "development_samples_not_scored": len(dev_samples),
            "development_speakers": sorted(dev_speakers),
            "test_speakers": sorted(test_speakers),
            "speaker_overlap": sorted(dev_speakers & test_speakers),
            "development_role": "reserved partition only; no threshold calibration or tuning was performed",
        },
        "heldout_test": {
            "n": len(results),
            "bonafide_n": bonafide_count,
            "spoof_n": spoof_count,
            "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
            "precision_bonafide": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "recall_bonafide": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "f1_bonafide": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
            "spoof_false_accept_rate": false_accepts / spoof_count if spoof_count else None,
            "bonafide_false_reject_rate": false_rejects / bonafide_count if bonafide_count else None,
            "confusion_matrix_rows_true_columns_predicted_order_bonafide_spoof": cm,
            "eer": eer,
            "latency_ms": {
                "server_total_median": float(np.median([r["server_total_latency_ms"] for r in results])),
                "server_total_p95": float(np.percentile([r["server_total_latency_ms"] for r in results], 95)),
                "inference_median": float(np.median([r["inference_latency_ms"] for r in results])),
                "inference_p95": float(np.percentile([r["inference_latency_ms"] for r in results], 95)),
            },
        },
        "samples": results,
        "limitations": [
            "The sample is small and selected for a demo; confidence intervals and broad generalization are not established.",
            "Samples explicitly excluded on the command line were reserved for prior model smoke testing and are not included in the metrics.",
            "The split is speaker-group disjoint within this manifest; all source samples are from the official evaluation partition.",
            "No transformed noisy/compressed variants were included in the independent metrics.",
            "Raw logit sign is the uncalibrated model decision; risk bands are not calibrated confidence.",
            "Do not tune a threshold on this held-out group and then continue reporting it as untouched test data.",
        ],
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "heldout_test": report["heldout_test"],
        "speaker_overlap": report["split"]["speaker_overlap"],
        "warning": report["evaluation_type"],
    }, indent=2))


if __name__ == "__main__":
    main()
