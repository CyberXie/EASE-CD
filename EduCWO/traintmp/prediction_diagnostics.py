"""Probability diagnostics and validation-only accuracy threshold selection."""
import numpy as np


def validate(labels, scores):
    y = np.asarray(labels).reshape(-1)
    p = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not len(y) or len(y) != len(p) or not np.all(np.isin(y, [0, 1])):
        raise ValueError('Expected equally sized, nonempty binary labels and probabilities')
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('Predictions must be finite probabilities in [0, 1]')
    return y.astype(np.int64), p


def select_validation_threshold(labels, scores):
    y, p = validate(labels, scores)
    if len(np.unique(y)) != 2:
        raise ValueError('Threshold selection requires both validation classes')
    order = np.argsort(p, kind='stable')
    sorted_p, sorted_y = p[order], y[order]
    candidates = np.unique(np.r_[p, 0.5, np.nextafter(p.max(), np.inf)])
    below = np.searchsorted(sorted_p, candidates, side='left')
    positives_before = np.r_[0, np.cumsum(sorted_y)][below]
    correct = below - positives_before + y.sum() - positives_before
    best = np.flatnonzero(correct == correct.max())
    # Stable tie rule, prefer the standard threshold when equally accurate.
    chosen = best[np.argmin(np.abs(candidates[best] - 0.5))]
    return float(candidates[chosen])


def summarize_predictions(labels, scores, threshold=0.5):
    y, p = validate(labels, scores)
    predicted = p >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    return dict(count=len(y), threshold=float(threshold),
                positive_label_rate=float(y.mean()), predicted_positive_rate=float(predicted.mean()),
                majority_baseline_acc=float(max(y.mean(), 1 - y.mean())),
                probability_min=float(p.min()), probability_max=float(p.max()),
                probability_mean=float(p.mean()), probability_std=float(p.std()),
                mean_probability_for_correct=float(p[y == 1].mean()) if np.any(y == 1) else None,
                mean_probability_for_incorrect=float(p[y == 0].mean()) if np.any(y == 0) else None,
                tn=tn, fp=fp, fn=fn, tp=tp, acc=float((tp + tn) / len(y)))
