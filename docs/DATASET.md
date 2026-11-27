# Demo audio and pilot evaluation data

## Acquisition

Run `python scripts/acquire_demo.py --per-class 8`. The helper retrieves only individual evaluation-set rows from the pinned Hugging Face dataset-server mirror; it does not download the multi-gigabyte dataset shards. It also saves the ASVspoof database license text under `datasets/source-notices/` and writes a reproducible manifest at `datasets/metadata/demo_manifest.json`.

The current acquired local manifest contains 16 original FLAC utterances: eight bona-fide and eight spoof. The selector requires unique speaker IDs across both classes, prefers distinct spoof attack IDs, and uses the official evaluation protocol for speaker/attack metadata. In the current subset, all 16 originals have distinct speaker IDs; the spoof examples cover eight attack IDs. All are marked as members of the official evaluation partition. The demo selection is a small convenience sample, not a representative benchmark.

The manifest stores `ground_truth`, source/partition, sample ID, `speaker_id`, `attack_id`, SHA-256, license reminder, tags and optional transformation metadata. The UI displays ground truth separately from the model prediction. Never replace ground truth with a model prediction.

## Derived channel examples

Run `python scripts/create_derived_examples.py` to make deterministic white-noise variants at a nominal 20 dB SNR and MP3 encode/decode variants at 24 kbps for one original from each class. Each derivative retains the original ground-truth label and source ID, is tagged as a derivative, and has `include_in_independent_evaluation: false`. These are demonstrations of channel degradation, not new independent utterances and not part of held-out metrics.

## Pilot split and metrics

Run `python scripts/evaluate.py --manifest datasets/metadata/demo_manifest.json --output results/pilot_evaluation.json --exclude-id LA_E_5849185`. The excluded bona-fide utterance was used for an earlier model smoke test. The evaluator ignores transformed entries, selects only original samples in the `eval` partition, then uses `GroupShuffleSplit` on speaker ID to reserve a development group and a held-out test group. It checks that the groups are disjoint and both labels are present before scoring. No threshold tuning is performed on the held-out group. Scores, confusion matrix, false-accept/false-reject rates, EER and measured CPU latency are emitted from real model inference. In the recorded pilot run, the holdout contained 8 clips (3 bona-fide, 5 spoof), with 100% accuracy and zero observed false accepts/rejects; median measured server processing was about 462 ms and p95 about 828 ms. These results are descriptive pilot values only; 8 clips are far too few for broad performance claims or calibrated risk thresholds. Do not reuse its held-out group for threshold tuning and then continue calling it untouched test data.

## Rights and attribution

The ASVspoof DataShare license describes Open Data Commons Attribution terms for database rights and explicitly states that individual audio contents may be governed by separate rights. The local copy of the database license is preserved at `datasets/source-notices/ASVspoof2019_LA_DATABASE_LICENSE.txt`. The Hugging Face mirror does not grant a new blanket license for the underlying recordings. Before redistributing any audio, independently verify content-level copyright, privacy, personality and consent requirements with the dataset maintainers. Project source control excludes demo audio and its generated manifest by default. See [`docs/SOURCES.md`](SOURCES.md) for pinned repository, revision, URLs and hash details.
