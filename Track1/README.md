# Track 1 · AIDN: Audio Impersonation Detection Network

AIDN is the ADD 2026 Track 1 baseline for distinguishing genuine speech from human impersonation. It extracts linear-frequency cepstral coefficients (LFCCs) from WAV files and uses a LightCNN classifier to score each recording.

## Code layout

- `extract_lfcc_wav.py` converts WAVs to LFCC feature files (`.npy`).
- `AM_lcnn_with_bn.py` defines the LightCNN model.
- `train.py` trains the classifier with `train.yaml` and selects the best checkpoint by development-set equal error rate (EER).
- `eval_lfcc.py` loads a checkpoint, writes per-file genuine scores to CSV, and reports EER when labels are available. Evaluation defaults are in `eval_lfcc.yaml`.
- `runs/lfcc_lcnn/models/` contains the released `best.pt` and `last.pt`. The default evaluator uses `best.pt`.

## Setup

Use Python 3.10 or 3.11. Run the following commands from `Track1/`. Download the Track 1 dataset from Zenodo. For training and development, place the extracted WAVs and labels in `data/train/`, `data/dev/`, and `data/labels/`. [Track 1 dataset on Zenodo](https://doi.org/10.5281/zenodo.25707494)

```bash
python -m pip install -r requirements.txt
```

## Evaluate the included checkpoint

```bash
python extract_lfcc_wav.py --split dev
python eval_lfcc.py
```

The extractor writes to `features/dev/`. Evaluation writes `outputs/prediction.csv` with `file_id,score` columns. A higher score indicates greater support for genuine speech. Lower EER is better.

## Train

To save a new run separately from the included weights, change `name` in `train.yaml` to a fresh value such as `lfcc_lcnn_retrained`.

```bash
python extract_lfcc_wav.py --split train
python extract_lfcc_wav.py --split dev
python train.py
```

Evaluate the resulting best checkpoint with `python eval_lfcc.py --checkpoint runs/lfcc_lcnn_retrained/models/best.pt`.

## Predict on unlabeled audio

Use the released test manifest, with `file_id,filename` columns, and point the extractor at the test WAV directory.

```bash
python extract_lfcc_wav.py --input-dir /path/to/test --output-dir features/test
python eval_lfcc.py --features features/test --manifest /path/to/file_list.csv --output prediction.csv
```

For CodaBench, place `prediction.csv` at the root of the submission ZIP.
