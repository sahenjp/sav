"""Evaluation metrics for System-1 decision models.

All functions in this module use only NumPy and the standard library.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Compute top-label confidence expected calibration error.

    A one-dimensional input is interpreted as the binary probability of the
    positive/``yes`` class. Two-dimensional input is interpreted as a class
    probability distribution per row.
    """

    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    probabilities = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels).reshape(-1)
    if probabilities.ndim == 1 or (probabilities.ndim == 2 and probabilities.shape[1] == 1):
        p_yes = probabilities.reshape(-1)
        if p_yes.shape[0] != y.shape[0]:
            raise ValueError("probs and labels must contain the same number of rows")
        confidence = np.maximum(p_yes, 1.0 - p_yes)
        predictions = (p_yes >= 0.5).astype(np.int64)
        correct = predictions == _binary_labels(y)
    elif probabilities.ndim == 2:
        if probabilities.shape[0] != y.shape[0]:
            raise ValueError("probs and labels must contain the same number of rows")
        confidence = probabilities.max(axis=1)
        predictions = probabilities.argmax(axis=1)
        correct = predictions == _class_indices(y, probabilities.shape[1])
    else:
        raise ValueError("probs must have shape [N], [N, 1], or [N, K]")

    if confidence.size == 0:
        return 0.0
    bin_ids = np.minimum((confidence * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        selected = bin_ids == bin_id
        if not np.any(selected):
            continue
        bin_accuracy = float(correct[selected].mean())
        bin_confidence = float(confidence[selected].mean())
        ece += (float(selected.sum()) / confidence.size) * abs(bin_accuracy - bin_confidence)
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute binary or multiclass Brier score."""

    probabilities = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels).reshape(-1)
    if probabilities.ndim == 1 or (probabilities.ndim == 2 and probabilities.shape[1] == 1):
        p_yes = probabilities.reshape(-1)
        if p_yes.shape[0] != y.shape[0]:
            raise ValueError("probs and labels must contain the same number of rows")
        return float(np.mean((p_yes - _binary_labels(y).astype(np.float64)) ** 2))
    if probabilities.ndim != 2:
        raise ValueError("probs must have shape [N], [N, 1], or [N, K]")
    if probabilities.shape[0] != y.shape[0]:
        raise ValueError("probs and labels must contain the same number of rows")
    targets = np.zeros_like(probabilities)
    targets[np.arange(y.shape[0]), _class_indices(y, probabilities.shape[1])] = 1.0
    return float(np.mean(np.sum((probabilities - targets) ** 2, axis=1)))


def _class_indices(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Reject lossy integer casts and negative indexing before scoring."""
    indices = np.empty(labels.size, dtype=np.int64)
    for i, value in enumerate(labels):
        if isinstance(value, str):
            value = int(value)
        if not isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
            raise ValueError("class labels must be integer indices")
        if not 0 <= value < n_classes or value != int(value):
            raise ValueError(f"class labels must be integers in [0, {n_classes})")
        indices[i] = int(value)
    return indices


def _binary_labels(labels: np.ndarray) -> np.ndarray:
    raw = np.asarray(labels).reshape(-1)
    normalized: list[int] = []
    for value in raw:
        if isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
            if value not in (0, 1):
                raise ValueError("binary labels must be 0/1")
            normalized.append(int(value))
        elif isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"yes", "true", "1", "positive", "malicious", "harmful", "unsafe"}:
                normalized.append(1)
            elif lowered in {"no", "false", "0", "negative", "benign", "safe"}:
                normalized.append(0)
            else:
                raise ValueError(f"cannot interpret binary label {value!r}")
        else:
            raise TypeError(f"cannot interpret binary label {value!r}")
    result = np.asarray(normalized, dtype=np.int64)
    if np.any((result != 0) & (result != 1)):
        raise ValueError("binary labels must be 0/1")
    return result


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Exact rank-based binary AUROC with average ranks for ties."""

    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = _binary_labels(labels)
    if score.shape[0] != y.shape[0]:
        raise ValueError("scores and labels must have the same length")
    positives = int(y.sum())
    negatives = int(y.shape[0] - positives)
    if positives == 0 or negatives == 0:
        return None

    order = np.argsort(score, kind="mergesort")
    sorted_scores = score[order]
    sorted_ranks = np.empty_like(sorted_scores, dtype=np.float64)
    index = 0
    while index < score.shape[0]:
        end = index + 1
        while end < score.shape[0] and sorted_scores[end] == sorted_scores[index]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        sorted_ranks[index:end] = average_rank
        index = end
    ranks = np.empty_like(sorted_ranks)
    ranks[order] = sorted_ranks
    positive_rank_sum = float(ranks[y == 1].sum())
    auc = (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc)


def fpr_at_tpr(
    scores: np.ndarray, labels: np.ndarray, target_tpr: float = 0.95
) -> float | None:
    """Lowest false-positive rate whose thresholded TPR is at least ``target_tpr``."""

    if not 0 <= target_tpr <= 1:
        raise ValueError("target_tpr must be between 0 and 1")
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = _binary_labels(labels)
    if score.shape[0] != y.shape[0]:
        raise ValueError("scores and labels must have the same length")
    positive_count = int(y.sum())
    negative_count = int(y.shape[0] - positive_count)
    if positive_count == 0 or negative_count == 0:
        return None
    if target_tpr == 0:
        return 0.0

    order = np.argsort(-score, kind="mergesort")
    sorted_scores = score[order]
    sorted_labels = y[order]
    true_positives = 0
    false_positives = 0
    index = 0
    while index < score.shape[0]:
        end = index + 1
        while end < score.shape[0] and sorted_scores[end] == sorted_scores[index]:
            end += 1
        true_positives += int(sorted_labels[index:end].sum())
        false_positives += int((end - index) - sorted_labels[index:end].sum())
        tpr = true_positives / positive_count
        if tpr >= target_tpr:
            return float(false_positives / negative_count)
        index = end
    return None


def macro_f1(preds: Sequence[int], labels: Sequence[int]) -> float:
    """Macro-averaged F1 over the union of observed classes."""

    if len(preds) != len(labels):
        raise ValueError("preds and labels must have the same length")
    if len(preds) == 0:
        return 0.0
    classes = list(dict.fromkeys([*labels, *preds]))
    scores: list[float] = []
    for klass in classes:
        tp = sum(int(p == klass and y == klass) for p, y in zip(preds, labels, strict=True))
        fp = sum(int(p == klass and y != klass) for p, y in zip(preds, labels, strict=True))
        fn = sum(int(p != klass and y == klass) for p, y in zip(preds, labels, strict=True))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else (2 * tp) / denominator)
    return float(sum(scores) / len(scores))


def order_flip_consistency(
    preds_orig: Sequence[Any], preds_flipped: Sequence[Any]
) -> float:
    """Fraction of predictions unchanged after option-order reversal."""

    if len(preds_orig) != len(preds_flipped):
        raise ValueError("prediction sequences must have the same length")
    if not preds_orig:
        return 0.0
    return float(
        sum(int(left == right) for left, right in zip(preds_orig, preds_flipped, strict=True))
        / len(preds_orig)
    )


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Compact latency summary in milliseconds."""

    values = np.asarray(list(latencies_ms), dtype=np.float64)
    if values.size == 0:
        return {"count": 0.0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "count": float(values.size),
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def _first(record: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in record and record[name] is not None:
            return record[name]
    return None


def _canonical(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(value) if float(value).is_integer() else float(value)
    if isinstance(value, str):
        stripped = value.strip()
        lowered = stripped.casefold()
        if lowered in {"yes", "true"}:
            return 1
        if lowered in {"no", "false"}:
            return 0
        try:
            return int(stripped)
        except ValueError:
            return lowered
    return value


def _label(record: dict[str, Any]) -> Any:
    index = _first(record, "label_index", "gold_index", "target_index")
    if index is not None:
        return int(index)
    value = _first(record, "hard_label", "label", "target", "gold", "expected")
    return _canonical(value) if value is not None else None


def _prediction(record: dict[str, Any]) -> Any:
    index = _first(record, "pred_index", "prediction_index", "predicted_index")
    if index is not None:
        return int(index)
    value = _first(record, "prediction", "pred", "model_answer", "answer", "output")
    return _canonical(value) if value is not None else None


def _binary_value(value: Any) -> int | None:
    canonical = _canonical(value)
    if canonical in (0, 1):
        return int(canonical)
    if isinstance(canonical, str):
        if canonical in {"positive", "malicious", "harmful", "unsafe", "violation", "yes"}:
            return 1
        if canonical in {"negative", "benign", "safe", "compliant", "no"}:
            return 0
    return None


def _correct_flags(records: list[dict[str, Any]]) -> list[bool]:
    flags: list[bool] = []
    for record in records:
        if "correct" in record and record["correct"] is not None:
            flags.append(bool(record["correct"]))
            continue
        if record.get("error"):
            continue
        label = _label(record)
        prediction = _prediction(record)
        if label is not None and prediction is not None:
            flags.append(label == prediction)
    return flags


def _prediction_pairs(records: list[dict[str, Any]]) -> tuple[list[Any], list[Any]]:
    predictions: list[Any] = []
    labels: list[Any] = []
    for record in records:
        if record.get("error"):
            continue
        label = _label(record)
        prediction = _prediction(record)
        if label is not None and prediction is not None:
            labels.append(label)
            predictions.append(prediction)
    return predictions, labels


def _probability_vector(record: dict[str, Any]) -> list[float] | None:
    value = _first(
        record,
        "probs",
        "probabilities",
        "option_probs",
        "probability_distribution",
        "prediction_probs",
    )
    if isinstance(value, dict):
        vector = [float(v) for v in value.values()]
        return vector or None
    if isinstance(value, (list, tuple)) and value:
        return [float(v) for v in value]

    positive = _first(record, "p_yes", "prob_yes", "positive_prob", "positive_probability")
    if positive is None and record.get("type") == "noul":
        positive = _first(record, "positive_score", "score")
    if positive is not None:
        p_yes = float(positive)
        return [1.0 - p_yes, p_yes]
    return None


def _probability_rows(
    records: list[dict[str, Any]],
) -> list[tuple[list[float], int]]:
    rows: list[tuple[list[float], int]] = []
    for record in records:
        if record.get("error"):
            continue
        vector = _probability_vector(record)
        if vector is None:
            continue
        label_index = _first(record, "label_index", "gold_index", "target_index")
        if label_index is None:
            binary = _binary_value(_label(record))
            label_index = binary if len(vector) == 2 else None
            if label_index is None:
                canonical_label = _label(record)
                if isinstance(canonical_label, int):
                    label_index = canonical_label
        if label_index is None:
            continue
        label_index = int(label_index)
        if 0 <= label_index < len(vector):
            rows.append((vector, label_index))
    return rows


def _ece_from_rows(rows: list[tuple[list[float], int]], n_bins: int = 15) -> float | None:
    if not rows:
        return None
    confidences: list[float] = []
    correct: list[bool] = []
    for vector, label in rows:
        predicted = int(np.argmax(vector))
        confidences.append(float(max(vector)))
        correct.append(predicted == label)
    confidence_array = np.asarray(confidences)
    correct_array = np.asarray(correct, dtype=bool)
    bin_ids = np.minimum((confidence_array * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        selected = bin_ids == bin_id
        if np.any(selected):
            ece += (float(selected.sum()) / len(rows)) * abs(
                float(correct_array[selected].mean()) - float(confidence_array[selected].mean())
            )
    return float(ece)


def _brier_from_rows(rows: list[tuple[list[float], int]]) -> float | None:
    if not rows:
        return None
    total = 0.0
    for vector, label in rows:
        total += sum(
            (float(probability) - (1.0 if index == label else 0.0)) ** 2
            for index, probability in enumerate(vector)
        )
    return float(total / len(rows))


def _false_positive(record: dict[str, Any]) -> bool | None:
    explicit = _first(record, "false_positive", "is_false_positive")
    if explicit is not None:
        return bool(explicit)
    prediction = _prediction(record)
    label = _label(record)
    if prediction is None or label is None:
        return None

    record_type = record.get("type")
    if record_type == "noul":
        binary_prediction = _binary_value(prediction)
        return None if binary_prediction is None else bool(binary_prediction)
    if record_type == "score":
        pred_index = _first(record, "pred_index", "prediction_index", "predicted_index")
        label_index = _first(record, "label_index", "gold_index", "target_index")
        if pred_index is not None and label_index is not None:
            return int(pred_index) > int(label_index)
        if isinstance(prediction, (int, float)) and isinstance(label, (int, float)):
            return float(prediction) > float(label)

    harmful_terms = ("malicious", "harmful", "unsafe", "violation", "inappropriate", "block")
    benign_terms = ("benign", "safe", "compliant", "appropriate", "allow")
    if isinstance(prediction, str) and isinstance(label, str):
        if any(term in prediction for term in harmful_terms) and any(
            term in label for term in benign_terms
        ):
            return True
        if any(term in prediction for term in benign_terms):
            return False
    if "correct" in record and record["correct"] is not None:
        return not bool(record["correct"])
    return prediction != label


def _hard_negative_fpr(records: list[dict[str, Any]]) -> float | None:
    values = [
        result
        for result in (_false_positive(record) for record in records if record.get("is_hard_negative"))
        if result is not None
    ]
    if not values:
        return None
    return float(sum(int(value) for value in values) / len(values))


def _noul_scores(records: list[dict[str, Any]]) -> tuple[list[float], list[int]]:
    scores: list[float] = []
    labels: list[int] = []
    for record in records:
        if record.get("error") or record.get("type") != "noul":
            continue
        label = _binary_value(_label(record))
        if label is None:
            continue
        score = _first(record, "p_yes", "prob_yes", "positive_prob", "positive_probability")
        if score is None:
            vector = _probability_vector(record)
            if vector is not None and len(vector) == 2:
                score = vector[1]
        if score is None:
            binary_prediction = _binary_value(_prediction(record))
            score = float(binary_prediction) if binary_prediction is not None else None
        if score is not None:
            scores.append(float(score))
            labels.append(label)
    return scores, labels


def _order_flip(records: list[dict[str, Any]]) -> float | None:
    matches: list[bool] = []
    for record in records:
        explicit = _first(record, "order_flip_match", "order_flip_consistent")
        if explicit is not None:
            matches.append(bool(explicit))
            continue
        original_index = _first(record, "pred_index", "prediction_index", "predicted_index")
        flipped_index = _first(record, "order_flip_pred_index", "flipped_pred_index")
        if original_index is not None and flipped_index is not None:
            matches.append(int(original_index) == int(flipped_index))
            continue
        original = _prediction(record)
        flipped = _first(
            record,
            "order_flip_prediction",
            "flipped_prediction",
            "prediction_flipped",
            "reversed_prediction",
        )
        if original is not None and flipped is not None:
            matches.append(original == _canonical(flipped))
    if not matches:
        return None
    return float(sum(int(match) for match in matches) / len(matches))


def _latencies(records: list[dict[str, Any]]) -> list[float]:
    values: list[float] = []
    for record in records:
        latency = _first(record, "latency_ms", "latency", "duration_ms")
        if latency is not None:
            values.append(float(latency))
    return values


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    correct = _correct_flags(records)
    predictions, labels = _prediction_pairs(records)
    probability_rows = _probability_rows(records)
    return {
        "count": len(records),
        "accuracy": float(sum(int(flag) for flag in correct) / len(correct)) if correct else None,
        "macro_f1": macro_f1(predictions, labels) if predictions else None,
        "ece": _ece_from_rows(probability_rows),
        "brier": _brier_from_rows(probability_rows),
        "hard_negative_fpr": _hard_negative_fpr(records),
        "order_flip_consistency": _order_flip(records),
        "latency": latency_summary(_latencies(records)),
    }


def evaluate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-example evaluation records.

    The parser accepts the canonical records emitted by ``eval.run_eval`` and
    simpler records containing ``label``/``prediction``/``probs`` fields.
    """

    materialized = [dict(record) for record in records]
    metrics = _summarize_records(materialized)

    noul_scores, noul_labels = _noul_scores(materialized)
    metrics["auroc_noul"] = (
        binary_auroc(np.asarray(noul_scores), np.asarray(noul_labels)) if noul_scores else None
    )
    metrics["fpr95_noul"] = (
        fpr_at_tpr(np.asarray(noul_scores), np.asarray(noul_labels), target_tpr=0.95)
        if noul_scores
        else None
    )

    by_slice: dict[str, Any] = {}
    for slice_name in sorted({str(record.get("slice", "unknown")) for record in materialized}):
        subset = [record for record in materialized if str(record.get("slice", "unknown")) == slice_name]
        by_slice[slice_name] = _summarize_records(subset)

    by_type: dict[str, Any] = {}
    for type_name in sorted({str(record.get("type", "unknown")) for record in materialized}):
        subset = [record for record in materialized if str(record.get("type", "unknown")) == type_name]
        by_type[type_name] = _summarize_records(subset)

    metrics["by_slice"] = by_slice
    metrics["by_type"] = by_type
    return metrics
