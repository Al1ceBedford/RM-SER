from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def expected_calibration_error(
    probabilities: np.ndarray,
    targets: np.ndarray,
    bins: int = 15,
) -> float:
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = (confidences > lower) & (confidences <= upper)
        if not np.any(selected):
            continue
        accuracy = np.mean(predictions[selected] == targets[selected])
        confidence = np.mean(confidences[selected])
        result += float(np.mean(selected) * abs(accuracy - confidence))
    return result


def emotion_metrics(
    probabilities: np.ndarray,
    soft_targets: np.ndarray,
    hard_targets: np.ndarray,
    class_names: Sequence[str],
) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    soft_targets = np.asarray(soft_targets, dtype=np.float64)
    hard_targets = np.asarray(hard_targets, dtype=np.int64)
    predictions = probabilities.argmax(axis=1)
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        hard_targets,
        predictions,
        labels=labels,
        zero_division=0,
    )
    clipped = np.clip(probabilities, 1e-8, 1.0)
    soft_nll = float(np.mean(-np.sum(soft_targets * np.log(clipped), axis=1)))
    soft_brier = float(np.mean(np.sum((probabilities - soft_targets) ** 2, axis=1)))
    matrix = confusion_matrix(hard_targets, predictions, labels=labels)
    return {
        "accuracy": float(accuracy_score(hard_targets, predictions)),
        "macro_f1": float(
            f1_score(hard_targets, predictions, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                hard_targets,
                predictions,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "uar_balanced_accuracy": float(balanced_accuracy_score(hard_targets, predictions)),
        "soft_nll": soft_nll,
        "soft_brier": soft_brier,
        "ece_15_bins": expected_calibration_error(
            probabilities,
            hard_targets,
            bins=15,
        ),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(class_names)
        },
        "confusion_matrix": matrix.tolist(),
    }


def concordance_correlation_coefficient(
    prediction: np.ndarray,
    target: np.ndarray,
) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    covariance = np.mean((prediction - prediction.mean()) * (target - target.mean()))
    denominator = prediction.var() + target.var() + (prediction.mean() - target.mean()) ** 2
    if denominator <= 0:
        return 0.0
    return float(2.0 * covariance / denominator)


def vad_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    names: Sequence[str] = ("arousal", "valence", "dominance"),
) -> dict:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    result = {}
    ccc_values = []
    for index, name in enumerate(names):
        ccc = concordance_correlation_coefficient(
            predictions[:, index],
            targets[:, index],
        )
        ccc_values.append(ccc)
        error = predictions[:, index] - targets[:, index]
        result[name] = {
            "ccc": ccc,
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
        }
    result["mean_ccc"] = float(np.mean(ccc_values))
    result["mean_mae"] = float(np.mean(np.abs(predictions - targets)))
    result["mean_rmse"] = float(np.sqrt(np.mean((predictions - targets) ** 2)))
    return result


def save_metrics(metrics: dict, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
