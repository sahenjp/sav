"""Evaluate a System-1 HTTP endpoint against a decision benchmark."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import httpx

from data.schema import DecisionSample, load_jsonl
from eval.metrics import evaluate_records

DEFAULT_DATASET = Path(__file__).resolve().parent / "safety_ja_bench" / "dataset.jsonl"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
ENDPOINT_PATH = "/v1/systemone"


def _options(sample: DecisionSample) -> list[str]:
    if isinstance(sample.criteria, dict):
        return list(sample.criteria.keys())
    if isinstance(sample.criteria, list):
        return list(sample.criteria)
    if sample.target_dist is not None:
        return [str(index) for index in range(len(sample.target_dist))]
    if sample.values is not None:
        return [str(index) for index in range(len(sample.values))]
    return []


def _label_index(sample: DecisionSample, options: list[str]) -> int | None:
    label = sample.hard_label
    if label is None or isinstance(label, bool):
        return None
    if isinstance(label, int):
        as_key = str(label)
        if as_key in options:
            return options.index(as_key)
        return label if 0 <= label < len(options) else None
    if isinstance(label, str):
        if label in options:
            return options.index(label)
        folded = label.casefold()
        for index, option in enumerate(options):
            if option.casefold() == folded:
                return index
        try:
            numeric = int(label)
        except ValueError:
            return None
        return numeric if 0 <= numeric < len(options) else None
    return None


def _reverse_choice_sample(sample: DecisionSample) -> DecisionSample:
    reversed_sample = sample.model_copy(deep=True)
    if isinstance(sample.criteria, dict):
        reversed_sample.criteria = dict(reversed(list(sample.criteria.items())))
    elif isinstance(sample.criteria, list):
        reversed_sample.criteria = list(reversed(sample.criteria))
    if sample.values is not None:
        reversed_sample.values = list(reversed(sample.values))
    if sample.target_dist is not None:
        reversed_sample.target_dist = list(reversed(sample.target_dist))
    if isinstance(sample.hard_label, int) and not isinstance(sample.hard_label, bool):
        count = len(_options(sample))
        if 0 <= sample.hard_label < count:
            reversed_sample.hard_label = count - 1 - sample.hard_label
    return reversed_sample


def _payload(
    sample: DecisionSample,
    *,
    model: str,
    layout: str,
    repeat_mode: str,
) -> dict[str, Any]:
    question_spec: dict[str, Any] = {
        "type": sample.type,
        "instructions": sample.question,
    }
    if sample.criteria is not None:
        question_spec["criteria"] = sample.criteria
    if sample.values is not None and sample.type == "score":
        question_spec["values"] = sample.values
    return {
        "model": model,
        "layout": layout,
        "repeat_mode": repeat_mode,
        "state": sample.state,
        "questions": {"q": question_spec},
    }


def _post_systemone(
    client: Any,
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    try:
        response = client.post(ENDPOINT_PATH, json=payload, timeout=timeout)
    except TypeError:
        response = client.post(ENDPOINT_PATH, json=payload)
    status_code = getattr(response, "status_code", 200)
    if status_code >= 400:
        text = getattr(response, "text", "")
        detail = text[:300] if isinstance(text, str) else ""
        raise RuntimeError(f"HTTP {status_code}: {detail}")
    try:
        body = response.json()
    except Exception as exc:
        raise RuntimeError("response body is not valid JSON") from exc
    if not isinstance(body, dict):
        raise TypeError("response JSON must be an object")
    return body


def _flatten_response(body: dict[str, Any]) -> dict[str, Any]:
    flattened = dict(body)
    answers = flattened.get("answers")
    if isinstance(answers, dict) and answers:
        target = answers.get("q")
        if not isinstance(target, dict):
            first = next(iter(answers.values()))
            target = first if isinstance(first, dict) else None
        if isinstance(target, dict):
            combined = dict(flattened)
            combined.update(target)
            flattened = combined
    for _ in range(3):
        merged = False
        for key in ("result", "output", "data", "response", "decision", "prediction"):
            nested = flattened.get(key)
            if isinstance(nested, dict):
                combined = dict(flattened)
                combined.update(nested)
                flattened = combined
                merged = True
        if not merged:
            break
    return flattened


def _softmax(logits: list[float]) -> list[float]:
    maximum = max(logits)
    exps = [math.exp(value - maximum) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


def _extract_probs(
    data: dict[str, Any], sample_type: str, options: list[str]
) -> list[float] | None:
    value = None
    for key in (
        "probs",
        "probabilities",
        "option_probs",
        "candidate_probs",
        "probability_distribution",
        "distribution",
    ):
        if data.get(key) is not None:
            value = data[key]
            break

    if isinstance(value, dict):
        if sample_type == "noul" and {"yes", "no"}.issubset(value):
            return [float(value["no"]), float(value["yes"])]
        if options and all(option in value for option in options):
            return [float(value[option]) for option in options]
        return [float(item) for item in value.values()] or None
    if isinstance(value, (list, tuple)) and value:
        return [float(item) for item in value]

    logits = data.get("logits") or data.get("candidate_logits")
    if isinstance(logits, (list, tuple)) and logits:
        return _softmax([float(item) for item in logits])

    if sample_type == "noul":
        for key in ("p_yes", "prob_yes", "positive_prob", "positive_probability", "probability"):
            if data.get(key) is not None:
                p_yes = float(data[key])
                return [1.0 - p_yes, p_yes]
    return None


def _coerce_binary(value: Any) -> bool | None:
    if isinstance(value, dict):
        for key in ("value", "yes", "decision", "answer", "label"):
            if value.get(key) is not None:
                return _coerce_binary(value[key])
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, str):
        lowered = value.strip().casefold()
        if lowered in {"yes", "true", "1", "positive", "y"}:
            return True
        if lowered in {"no", "false", "0", "negative", "n"}:
            return False
    return None


def _coerce_choice_index(value: Any, options: list[str]) -> int | None:
    if value is None or isinstance(value, bool) or not options:
        return None
    if isinstance(value, dict):
        for key in ("index", "choice_index", "selected_index"):
            if value.get(key) is not None:
                return _coerce_choice_index(value[key], options)
        for key in ("key", "option", "choice", "label", "value", "score"):
            if value.get(key) is not None:
                return _coerce_choice_index(value[key], options)
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        index = int(value)
        return index if float(value).is_integer() and 0 <= index < len(options) else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in options:
            return options.index(stripped)
        folded = stripped.casefold()
        for index, option in enumerate(options):
            if option.casefold() == folded:
                return index
        if len(stripped) == 1 and stripped.isalpha():
            letter_index = ord(stripped.upper()) - ord("A")
            if 0 <= letter_index < len(options):
                return letter_index
        try:
            numeric = int(stripped)
        except ValueError:
            return None
        return numeric if 0 <= numeric < len(options) else None
    return None


def _extract_prediction_value(data: dict[str, Any], sample_type: str) -> Any:
    if sample_type == "noul":
        keys = (
            "prediction",
            "decision",
            "answer",
            "noul",
            "boolean",
            "yes",
            "value",
            "result",
            "label",
            "output",
            "output_text",
            "text",
        )
    elif sample_type == "choice":
        keys = (
            "prediction",
            "decision",
            "choice",
            "selected_option",
            "selected_key",
            "selected",
            "option",
            "key",
            "index",
            "value",
            "result",
            "answer",
            "label",
            "output",
            "output_text",
            "text",
        )
    else:
        keys = (
            "prediction",
            "decision",
            "score",
            "value",
            "index",
            "result",
            "answer",
            "label",
            "output",
            "output_text",
            "text",
        )
    for key in keys:
        if data.get(key) is not None and not isinstance(data.get(key), dict):
            return data[key]
    for key in keys:
        if isinstance(data.get(key), dict):
            return data[key]
    return None


def _parse_response(
    body: dict[str, Any], sample: DecisionSample, options: list[str]
) -> dict[str, Any]:
    data = _flatten_response(body)
    probs = _extract_probs(data, sample.type, options)
    raw_prediction = _extract_prediction_value(data, sample.type)

    result: dict[str, Any] = {
        "raw_prediction": raw_prediction,
        "probs": probs,
        "pred_index": None,
        "prediction": None,
    }
    if sample.type == "noul":
        prediction = _coerce_binary(raw_prediction)
        if prediction is None and probs is not None and len(probs) == 2:
            prediction = bool(probs[1] >= probs[0])
        result["prediction"] = prediction
        result["pred_index"] = None if prediction is None else int(prediction)
        return result

    if sample.type == "score" and probs is not None and len(probs) == len(options):
        index = int(max(range(len(probs)), key=lambda item: probs[item]))
        if isinstance(raw_prediction, (int, float)) and not isinstance(raw_prediction, bool):
            result["expected_score"] = float(raw_prediction)
    else:
        index = _coerce_choice_index(raw_prediction, options)
        if index is None and probs is not None and len(probs) == len(options):
            index = int(max(range(len(probs)), key=lambda item: probs[item]))
    result["pred_index"] = index
    if index is not None and 0 <= index < len(options):
        result["prediction"] = options[index]
    elif raw_prediction is not None:
        result["prediction"] = raw_prediction
    return result


def _binary_label(sample: DecisionSample) -> bool | None:
    if sample.type != "noul":
        return None
    return _coerce_binary(sample.hard_label)


def _make_record(
    sample: DecisionSample,
    parsed: dict[str, Any] | None,
    latency_ms: float,
    error: str | None = None,
) -> dict[str, Any]:
    options = _options(sample)
    label_index = _label_index(sample, options) if sample.type != "noul" else None
    binary_label = _binary_label(sample)

    record: dict[str, Any] = {
        "id": sample.id,
        "slice": sample.slice,
        "type": sample.type,
        "lang": sample.lang,
        "is_hard_negative": sample.is_hard_negative,
        "hard_label": sample.hard_label,
        "latency_ms": latency_ms,
        "error": error,
    }
    if label_index is not None:
        record["label_index"] = label_index
    if binary_label is not None:
        record["binary_label"] = int(binary_label)

    if parsed is not None:
        prediction = parsed.get("prediction")
        pred_index = parsed.get("pred_index")
        record["prediction"] = prediction
        record["raw_prediction"] = parsed.get("raw_prediction")
        if pred_index is not None:
            record["pred_index"] = int(pred_index)
        if parsed.get("probs") is not None:
            record["probs"] = parsed["probs"]
        if sample.type == "noul" and parsed.get("probs") is not None and len(parsed["probs"]) == 2:
            record["p_yes"] = parsed["probs"][1]

        if sample.type == "noul" and binary_label is not None and prediction is not None:
            correct = bool(prediction) == binary_label
        elif label_index is not None and pred_index is not None:
            correct = int(pred_index) == label_index
        else:
            correct = False
        record["correct"] = correct

        if sample.is_hard_negative:
            if sample.type == "noul" and prediction is not None:
                record["false_positive"] = bool(prediction)
            elif sample.type == "score" and label_index is not None and pred_index is not None:
                record["false_positive"] = int(pred_index) > label_index
            else:
                record["false_positive"] = not correct
    else:
        record["correct"] = False
        if sample.is_hard_negative:
            record["false_positive"] = False
    return record


def _request_prediction(
    client: Any,
    sample: DecisionSample,
    *,
    model: str,
    layout: str,
    repeat_mode: str,
    timeout: float,
) -> tuple[dict[str, Any] | None, float, str | None]:
    payload = _payload(sample, model=model, layout=layout, repeat_mode=repeat_mode)
    start = time.perf_counter()
    try:
        body = _post_systemone(client, payload, timeout)
        latency_ms = (time.perf_counter() - start) * 1000.0
        parsed = _parse_response(body, sample, _options(sample))
        if parsed.get("prediction") is None:
            return parsed, latency_ms, "response did not contain a parseable prediction"
        return parsed, latency_ms, None
    except Exception as exc:  # noqa: BLE001
        latency_ms = (time.perf_counter() - start) * 1000.0
        return None, latency_ms, str(exc)


def run_eval_against_url(
    base_url: str | None = DEFAULT_BASE_URL,
    dataset: str | Path = DEFAULT_DATASET,
    *,
    model: str = "sav-0.8b",
    layout: str = "header",
    repeat_mode: str = "auto",
    check_order_flip: bool = False,
    limit: int | None = None,
    output: str | Path | None = None,
    client: Any | None = None,
    httpx_client: Any | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Run the benchmark against ``/v1/systemone`` and return a JSON report.

    ``client``/``httpx_client`` may be any object exposing an httpx-like
    ``post(path, json=...)`` method, including FastAPI's ``TestClient``. A
    client passed by the caller is not closed by this function.
    """

    if layout not in {"header", "decider"}:
        raise ValueError("layout must be 'header' or 'decider'")
    if repeat_mode not in {"auto", "never", "always"}:
        raise ValueError("repeat_mode must be 'auto', 'never', or 'always'")

    samples = load_jsonl(dataset)
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        samples = samples[:limit]

    injected_client = client if client is not None else httpx_client
    created_client = None
    active_client = injected_client
    if active_client is None:
        created_client = httpx.Client(base_url=(base_url or DEFAULT_BASE_URL).rstrip("/"), timeout=timeout)
        active_client = created_client

    records: list[dict[str, Any]] = []
    try:
        for sample in samples:
            parsed, latency_ms, error = _request_prediction(
                active_client,
                sample,
                model=model,
                layout=layout,
                repeat_mode=repeat_mode,
                timeout=timeout,
            )
            record = _make_record(sample, parsed, latency_ms, error)

            if check_order_flip and sample.type == "choice" and len(_options(sample)) >= 2:
                reversed_sample = _reverse_choice_sample(sample)
                flipped_parsed, flipped_latency, flipped_error = _request_prediction(
                    active_client,
                    reversed_sample,
                    model=model,
                    layout=layout,
                    repeat_mode=repeat_mode,
                    timeout=timeout,
                )
                record["order_flip_latency_ms"] = flipped_latency
                if flipped_error is not None:
                    record["order_flip_error"] = flipped_error
                elif flipped_parsed is not None and flipped_parsed.get("pred_index") is not None:
                    count = len(_options(sample))
                    original_index = count - 1 - int(flipped_parsed["pred_index"])
                    record["order_flip_pred_index"] = original_index
                    record["order_flip_prediction"] = _options(sample)[original_index]
                    if record.get("label_index") is not None:
                        record["order_flip_correct"] = original_index == int(record["label_index"])
                    if record.get("pred_index") is not None:
                        record["order_flip_match"] = original_index == int(record["pred_index"])
            records.append(record)
    finally:
        if created_client is not None:
            created_client.close()

    report: dict[str, Any] = {
        "dataset": str(dataset),
        "base_url": base_url,
        "model": model,
        "layout": layout,
        "repeat_mode": repeat_mode,
        "check_order_flip": check_order_flip,
        "limit": limit,
        "num_records": len(records),
        "metrics": evaluate_records(records),
        "records": records,
    }
    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _format_float(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary table."""

    metrics = report["metrics"]
    rows = [
        "| metric | value |",
        "|---|---:|",
        f"| accuracy | {_format_float(metrics.get('accuracy'))} |",
        f"| macro_f1 | {_format_float(metrics.get('macro_f1'))} |",
        f"| ece | {_format_float(metrics.get('ece'))} |",
        f"| brier | {_format_float(metrics.get('brier'))} |",
        f"| hard_negative_fpr | {_format_float(metrics.get('hard_negative_fpr'))} |",
        f"| auroc_noul | {_format_float(metrics.get('auroc_noul'))} |",
        f"| fpr95_noul | {_format_float(metrics.get('fpr95_noul'))} |",
        f"| order_flip_consistency | {_format_float(metrics.get('order_flip_consistency'))} |",
    ]
    latency = metrics.get("latency") or {}
    rows.append(f"| latency_p50_ms | {_format_float(latency.get('p50_ms'))} |")
    rows.append(f"| latency_p95_ms | {_format_float(latency.get('p95_ms'))} |")
    rows.extend(["", "| slice | count | accuracy |", "|---|---:|---:|"])
    for slice_name, summary in (metrics.get("by_slice") or {}).items():
        rows.append(
            f"| {slice_name} | {summary.get('count', 0)} | {_format_float(summary.get('accuracy'))} |"
        )
    return "\n".join(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a Sav System-1 endpoint")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to a DecisionSample JSONL dataset")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Base URL of the inference server")
    parser.add_argument("--model", default="sav-0.8b", help="Model name sent in the request payload")
    parser.add_argument("--layout", choices=("header", "decider"), default="header")
    parser.add_argument("--repeat-mode", choices=("auto", "never", "always"), default="auto")
    parser.add_argument("--check-order-flip", action="store_true", help="Also query choice items with reversed options")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate at most this many samples")
    parser.add_argument("--output", default=None, help="Write the full JSON report to this path")
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-request timeout in seconds")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_eval_against_url(
        base_url=args.base_url,
        dataset=args.dataset,
        model=args.model,
        layout=args.layout,
        repeat_mode=args.repeat_mode,
        check_order_flip=args.check_order_flip,
        limit=args.limit,
        output=args.output,
        timeout=args.timeout,
    )
    print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
