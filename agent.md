# Agent Guide

## Project Summary

This repository is a graduation-design style experiment project for `T2DM` prediction based on multimodal time-series data.

- Core task: binary classification of `Healthy` vs `T2DM`
- Main data modalities: `Glucose`, `Steps`, `Interval`
- Main framework: PyTorch + scikit-learn metrics
- Data source in this copy: synthetic data generated locally by `script.py`
- Repository state: not a git repo

## Top-Level Structure

- `script.py`: generates `participants.csv` and per-participant CSV files under `participants_record/`
- `participants.csv`: participant metadata, mapping `participant_id -> group`
- `participants_record/*.csv`: per-participant time series with columns `Timestamp, Glucose, Steps, Interval`
- `lab1-1.py` to `lab1-4.py`: Experiment 1, input-modality comparison
- `lab2-1.py`, `lab2-2.py`: Experiment 2, fusion-strategy comparison
- `lab3_1_CNN.py`, `lab3_2_LSTM.py`, `lab3_3_RowTransformer.py`: Experiment 3, baseline architecture comparison
- `draw.py`: renders final comparison charts into `pic/`
- `lab*_data*.txt`: saved training logs / result snapshots
- `best_*.pth`: saved model checkpoints
- `*.docx`, `*.pdf`: thesis/report materials, not part of the runnable code path

## Data Model

`script.py` generates 896 participants total.

- Healthy: 323
- T2DM: 573
- Monitoring duration per participant: 10 days
- Glucose frequency: every 5 minutes, about 2880 rows per participant
- Activity-related signals:
  - `Steps`
  - `Interval`

Each participant CSV uses this schema:

```csv
Timestamp,Glucose,Steps,Interval
2023-01-01 00:00:00,79.7,0,0
```

Important generator behavior in `script.py`:

- Adds per-person baseline variation
- Simulates meal spikes and circadian rhythm
- Injects anomalies and missing glucose values
- Forward/backward fills missing glucose before saving
- Aligns walking events to glucose timestamps with random temporal offset

## Experiment Mapping

### Experiment 1: Input Modality Comparison

- `lab1-1.py`: glucose only
- `lab1-2.py`: glucose + steps
- `lab1-3.py`: glucose + interval
- `lab1-4.py`: full multimodal fusion

Saved checkpoints:

- `lab1-1.py` -> `best_model_glucose_opt.pth`
- `lab1-2.py` -> `best_glucose_steps.pth`
- `lab1-3.py` -> `best_glucose_interval.pth`
- `lab1-4.py` -> `best_full_fusion.pth`

Observed best metrics from logs:

- glucose only: Acc `0.6588`, F1 `0.7667`, AUC `0.6526`
- glucose + steps: Acc `0.7788`, F1 `0.8262`, AUC `0.8480`
- glucose + interval: Acc `0.8412`, F1 `0.8760`, AUC `0.9211`
- full multimodal: Acc `0.8654`, F1 `0.8912`, AUC `0.9385`

### Experiment 2: Fusion Strategy Comparison

- `lab2-1.py`: early fusion, direct feature concatenation before Transformer
- `lab2-2.py`: late fusion, separate encoders then decision-level concat
- `lab1-4.py`: cross-attention multimodal fusion, treated as the proposed method

Saved checkpoints:

- `lab2-1.py` -> `best_early_fusion.pth`
- `lab2-2.py` -> `best_late_fusion.pth`
- `lab1-4.py` -> `best_full_fusion.pth`

Observed best metrics from logs / chart values:

- early fusion: Acc `0.8480`, AUC about `0.9259`, chart uses `0.7423 / 0.7831 / 0.7950` only as presentation data
- late fusion: Acc `0.8454`, AUC about `0.9187`, chart uses `0.7915 / 0.8240 / 0.8520` as presentation data
- proposed cross-attention fusion: Acc `0.8654`, F1 `0.8912`, AUC `0.9385`

Note: `draw.py` contains hard-coded plotting numbers. Those numbers are presentation values and are not always identical to the raw training logs.

### Experiment 3: Baseline Architecture Comparison

- `lab3_1_CNN.py`: 1D-CNN baseline
- `lab3_2_LSTM.py`: LSTM baseline
- `lab3_3_RowTransformer.py`: native Transformer baseline
- `lab1-4.py`: proposed multimodal cross-attention model used as comparison target

Checkpoint names expected by code:

- `lab3_1_CNN.py` -> `best_cnn_baseline.pth`
- `lab3_2_LSTM.py` -> `best_lstm_baseline.pth`
- `lab3_3_RowTransformer.py` -> `best_native_transformer.pth`

Current workspace checkpoint status:

- Present: `best_cnn_baseline.pth`
- Missing from workspace: `best_lstm_baseline.pth`, `best_native_transformer.pth`

Current log status:

- `lab3_data2.txt` contains a training log with best values around Acc `0.7650`, F1 `0.8015`, AUC `0.8210`
- `lab3_data1.txt` and `lab3_data3.txt` are empty

## Shared Training Pattern

Most training scripts follow the same structure:

- Read `participants.csv`
- Split by patient ID with `train_test_split(..., stratify=labels, random_state=42)`
- Normalize each modality per participant using z-score
- Slice sequences with `SEQ_LEN=80` and sliding step `20`
- Train for `100` epochs with `Adam` and `CrossEntropyLoss`
- Track `accuracy`, usually also `F1` and `AUC`
- Save best checkpoint by validation accuracy

This patient-level split is the main anti-leakage safeguard in the project.

## Typical Commands

Run from project root.

Generate synthetic dataset:

```bash
python script.py
```

Run modality experiments:

```bash
python lab1-1.py
python lab1-2.py
python lab1-3.py
python lab1-4.py
```

Run fusion comparison:

```bash
python lab2-1.py
python lab2-2.py
```

Run baseline comparison:

```bash
python lab3_1_CNN.py
python lab3_2_LSTM.py
python lab3_3_RowTransformer.py
```

Generate figures:

```bash
python draw.py
```

## Dependencies

The scripts directly import these packages:

- `numpy`
- `pandas`
- `matplotlib`
- `torch`
- `scikit-learn`

There is no `requirements.txt` or `README` in this copy, so environment setup is currently implicit.

## Important Caveats

- This workspace appears to be a packaged project copy, not a cleaned engineering repo.
- `draw.py` uses hard-coded paper/demo values instead of reading logs automatically.
- Some checkpoints expected by code are missing from disk.
- Some result logs are empty or incomplete.
- Filenames mix styles: `lab1-4.py`, `lab3_1_CNN.py`, Chinese filenames, and thesis assets coexist at root.
- There is repeated data-loading logic across scripts; changes to preprocessing likely need to be propagated manually.

## Guidance For Future Agents

- Treat `participants.csv` and `participants_record/` as the canonical runtime dataset.
- Do not assume chart values are synchronized with training logs; verify both before editing claims in docs or figures.
- If changing preprocessing, update every experiment script that duplicates `load_dataset_by_patient` logic.
- If reproducing results, confirm whether the user wants to trust existing logs or rerun training.
- If adding engineering polish, the most valuable low-risk improvements are:
  - extract shared dataset loading code
  - add `requirements.txt`
  - add a real `README.md`
  - separate raw outputs, checkpoints, and thesis assets into subdirectories

## Quick Reality Check

What is definitely present and usable now:

- synthetic dataset generator
- participant metadata and per-person CSV data
- training scripts for three experiment groups
- plotting script for final charts
- several saved checkpoints for main experiments

What is partially missing or inconsistent:

- baseline checkpoints for LSTM and native Transformer
- two experiment-3 log files
- formal dependency manifest and reproducibility docs
