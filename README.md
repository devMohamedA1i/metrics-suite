# ml-metrics-suite

Pure-Python ROC-AUC, PR-AUC (average precision), F1, Brier score, log-loss, and expected calibration error for binary classifiers. Written in Python for classical ML, feature engineering, and model evaluation, it runs locally and its test suite is fully testable offline.

## Problem

Metric implementations differ in tie handling and clipping. This suite uses rank-based AUC with tie-averaged ranks, step-wise average precision, and eps-clipped log-loss — all dependency-free.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Score a JSONL dataset:

```bash
ml-metrics-suite predictions.jsonl --json
```

3. Custom threshold:

```bash
ml-metrics-suite predictions.jsonl --threshold 0.3
```

## Architecture

ROC-AUC is the Mann–Whitney rank statistic with averaged tie ranks. ECE bins scores into equal-width bins and weights |avg_pred − avg_label| by bin share. Report bundles thresholded precision/recall/F1/accuracy too.

## Usage

```python
from ml_metrics_suite import classification_report

print(classification_report(labels, scores))
```

CLI flags: positional `data` (or `-`), `--label`, `--score`, `--threshold`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
