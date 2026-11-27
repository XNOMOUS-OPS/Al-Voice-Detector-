# Verified external assets and sources

## AASIST-L checkpoint

- Hub repository: `SpeechAntiSpoofingBenchmarks/AASIST-L`
- Pinned revision: `357e022c44a1aa926097e18c1457bde3873ed8bf`
- Upstream architecture file: `models/_net.py`, downloaded from that immutable revision.
- Pretrained weights: `models/weights/AASIST-L.pth`.
- Verified SHA-256: `814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a`.
- Model-card wrapper: https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST-L/raw/main/aasist_l.py
- Model card and license: https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST-L
- Upstream implementation/license: https://github.com/clovaai/aasist
- Expected input in release wrapper: mono float32 at 16,000 Hz; deterministic 64,600-sample evaluation window. Higher bona-fide logit denotes more bona fide. This project uses the logit margin (bona-fide minus spoof logit) and explicitly does not call it a probability.

## Demo audio source

- Dataset mirror: https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA
- Mirror revision: `5215859c8597f5d7ca746469453c1db8079b738b`
- Metadata endpoint used by acquisition helper: `https://datasets-server.huggingface.co/rows?dataset=SpeechAntiSpoofingBenchmarks%2FASVspoof2019_LA&config=default&split=test&offset={offset}&length={length}`
- The returned rows expose the evaluation audio's signed `src` URL plus label and notes. The helper selects a fixed count per class, downloads individual clips only, and writes a manifest. It does not download the multi-gigabyte parquet shards.
- Original host record and license: https://datashare.ed.ac.uk/handle/10283/3336 and https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LICENSE_text.txt?sequence=6&isAllowed=y. The linked Open Data Commons Attribution License is about database rights; content-level audio rights may be separate. The Hugging Face mirror's card says `other`, so retain the original notice and do not treat the mirror as a new content license.
- ASVspoof official 2019 overview: https://www.asvspoof.org/index2019.html. It describes speaker-disjoint partitions and unknown attack algorithms/conditions in evaluation.
- Demo clips are drawn from the evaluation partition. They are strictly demonstration/pilot material. Do not claim this small selection is a representative benchmark evaluation. Derived noise/compression variants must retain the source ground-truth label and be marked as transformed; do not count derived variants as independent source utterances.

## Licensing and attribution reminders

AASIST-L code and card identify the release as MIT; preserve its `models/LICENSE` notice. ASVspoof 2019 dataset license text requires attribution when distributing the database or derivative database and clarifies that the individual contents may be under separate rights. Keep dataset audio out of version control. Before any public redistribution of audio, resolve any content-specific rights and provide the dataset source/notice. No license claim is made for the derived audio beyond the source rights and project transformation record.
