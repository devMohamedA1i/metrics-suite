"""Binary classification metrics in pure Python."""

from __future__ import annotations

import math


def _validate(labels, scores=None):
    if scores is not None and len(labels) != len(scores):
        raise ValueError("labels/scores length mismatch")
    if not labels:
        raise ValueError("empty inputs")


def roc_auc(labels, scores):
    _validate(labels, scores)
    pairs = sorted(zip(scores, labels, strict=True))
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC AUC needs both classes")
    rank_sum = 0.0
    i = 0
    ranks = [0.0] * len(pairs)
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    for rank, (_score, label) in zip(ranks, pairs, strict=True):
        if label == 1:
            rank_sum += rank
    return round((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg), 6)


def precision_recall_at(labels, scores, threshold=0.5):
    tp = fp = fn = 0
    for y, s in zip(labels, scores, strict=True):
        pred = 1 if s >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1:
            fp += 1
        elif y == 1:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def f1_at(labels, scores, threshold=0.5):
    precision, recall = precision_recall_at(labels, scores, threshold)
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 6)


def average_precision(labels, scores):
    order = sorted(zip(scores, labels, strict=True), key=lambda p: -p[0])
    n_pos = sum(labels)
    if n_pos == 0:
        return 0.0
    tp = 0
    total = 0.0
    prev_recall = 0.0
    for rank, (_score, y) in enumerate(order, 1):
        if y == 1:
            tp += 1
            precision = tp / rank
            recall = tp / n_pos
            total += precision * (recall - prev_recall)
            prev_recall = recall
    return round(total, 6)


def brier_score(labels, scores):
    _validate(labels, scores)
    return round(
        sum((float(s) - y) ** 2 for y, s in zip(labels, scores, strict=True)) / len(labels), 6
    )


def log_loss(labels, scores, eps=1e-15):
    _validate(labels, scores)
    total = 0.0
    for y, s in zip(labels, scores, strict=True):
        p = min(max(float(s), eps), 1 - eps)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return round(total / len(labels), 6)


def expected_calibration_error(labels, scores, n_bins=10):
    _validate(labels, scores)
    bins = [[] for _ in range(n_bins)]
    for y, s in zip(labels, scores, strict=True):
        idx = min(n_bins - 1, int(float(s) * n_bins))
        bins[idx].append((y, float(s)))
    error = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_pred = sum(s for _y, s in bucket) / len(bucket)
        avg_label = sum(y for y, _s in bucket) / len(bucket)
        error += len(bucket) / len(labels) * abs(avg_pred - avg_label)
    return round(error, 6)


def classification_report(labels, scores, threshold=0.5):
    _validate(labels, scores)
    precision, recall = precision_recall_at(labels, scores, threshold)
    correct = sum(1 for y, s in zip(labels, scores, strict=True) if (s >= threshold) == bool(y))
    return {
        "roc_auc": roc_auc(labels, scores),
        "pr_auc": average_precision(labels, scores),
        "f1": f1_at(labels, scores, threshold),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "accuracy": round(correct / len(labels), 6),
        "brier": brier_score(labels, scores),
        "log_loss": log_loss(labels, scores),
        "ece": expected_calibration_error(labels, scores),
        "threshold": threshold,
        "n": len(labels),
    }
