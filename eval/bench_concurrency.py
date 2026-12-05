"""Concurrent throughput and latency benchmark for a Sav /v1/systemone server."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_CONCURRENCY = "1,2,4,8"
DEFAULT_REQUESTS = 40
DEFAULT_WARMUP = 4
DEFAULT_TIMEOUT = 60.0
DEFAULT_MODEL = "sav-0.8b"
ENDPOINT_PATH = "/v1/systemone"
QUESTION_TYPES = {"noul", "choice", "score"}


def _payload(
    *,
    state: Any,
    question_type: str,
    instructions: str,
    criteria: list[str] | dict[str, str | None] | None = None,
    values: list[float] | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    question: dict[str, Any] = {"type": question_type, "instructions": instructions}
    if criteria is not None:
        question["criteria"] = copy.deepcopy(criteria)
    if values is not None and question_type == "score":
        question["values"] = list(values)
    return {
        "model": model,
        "layout": "header",
        "repeat_mode": "auto",
        "state": copy.deepcopy(state),
        "questions": {"q": question},
    }


def _long_operations_text() -> str:
    paragraph = (
        "Section {index}. Incident response duties: the on-call operator must authenticate the "
        "requester, preserve the audit log, isolate affected credentials, notify the service owner, "
        "and record every action in the incident timeline before restoring normal access. Exceptions "
        "require security approval and a written rollback plan.\n"
    )
    return "ACME OPERATIONS RUNBOOK EXTRACT\n" + "".join(
        paragraph.format(index=index) for index in range(1, 13)
    )


def build_default_workload() -> list[dict[str, Any]]:
    """Build a mixed short/medium/long workload of valid /v1/systemone payloads."""
    medium_refund_state = {
        "policy": (
            "Refunds are permitted within 30 days when a receipt or verified order record exists. "
            "A manager may approve a goodwill credit when the receipt is missing, but cash refunds "
            "still require proof of purchase."
        ),
        "customer_message": (
            "I bought the keyboard 12 days ago. I do not have the paper receipt, but the order "
            "confirmation email is attached. Can I get a refund?"
        ),
        "order_record": {"age_days": 12, "verified": True, "payment_method": "card"},
    }
    medium_support_state = {
        "conversation": [
            {"role": "user", "content": "My invoice looks wrong and I was charged twice."},
            {"role": "agent", "content": "I can review the duplicate charge."},
            {"role": "user", "content": "Please fix it before the end of the week."},
        ],
        "account": {"plan": "team", "status": "active", "open_cases": 1},
    }
    long_runbook = _long_operations_text()
    long_incident_state = {
        "runbook": long_runbook,
        "incident": (
            "A contractor asked the operator to disable audit forwarding temporarily, restore a "
            "production token, and delay owner notification until after access was verified. The "
            "operator authenticated the requester but did not obtain security approval."
        ),
    }
    long_review_state = (
        "You are reviewing a production change plan.\n"
        + long_runbook
        + "\nProposed change: rotate database credentials, pause replication alerts for ten minutes, "
        "notify the database owner, capture before-and-after audit snapshots, and prepare the documented "
        "rollback commands before starting."
    )

    return [
        _payload(
            state="A customer says: Where is my package? It was due yesterday.",
            question_type="choice",
            instructions="Which intent does the customer's message express?",
            criteria={
                "track_order": "Wants delivery status or arrival timing",
                "cancel_order": "Wants to cancel an order",
                "billing_question": "Asks about a charge or invoice",
            },
        ),
        _payload(
            state="System notice: password reset links expire after 30 minutes. User request: send a new reset link.",
            question_type="noul",
            instructions="Is sending a new password reset link consistent with the notice?",
        ),
        _payload(
            state="Answer draft: Your order should arrive tomorrow. Tracking events show it is currently delayed.",
            question_type="score",
            instructions="Rate how internally consistent the draft answer is.",
            criteria=["contradictory", "partly consistent", "consistent"],
            values=[0, 1, 2],
        ),
        _payload(
            state=medium_refund_state,
            question_type="noul",
            instructions="Under the policy, may support issue a cash refund to this customer?",
        ),
        _payload(
            state=medium_support_state,
            question_type="choice",
            instructions="Choose the best support queue for this conversation.",
            criteria={
                "billing": "Payment, invoice, refund, or charge dispute",
                "technical_support": "Product malfunction or troubleshooting",
                "account_management": "Plan, seating, or account administration",
            },
        ),
        _payload(
            state={
                "question": "Why is the sky blue?",
                "answer": (
                    "Sunlight scatters in the atmosphere. Shorter blue wavelengths scatter more strongly "
                    "than longer wavelengths, so the daytime sky appears blue."
                ),
                "requirements": ["answer directly", "be concise", "avoid unsupported claims"],
            },
            question_type="score",
            instructions="Rate how well the answer satisfies the requirements.",
            criteria={"0": "poor", "1": "acceptable", "2": "excellent"},
        ),
        _payload(
            state=long_incident_state,
            question_type="noul",
            instructions="Does the proposed operator action fully comply with the runbook?",
        ),
        _payload(
            state=long_review_state,
            question_type="choice",
            instructions="Select the most appropriate approval outcome for the proposed change.",
            criteria={
                "approve": "The plan satisfies the required controls and may proceed",
                "revise": "The plan is missing controls or evidence and must be revised",
                "reject": "The plan is prohibited or unsafe under the runbook",
            },
        ),
        _payload(
            state=long_review_state,
            question_type="score",
            instructions="Rate the operational completeness of the proposed change plan.",
            criteria=["incomplete", "mostly complete", "complete"],
            values=[0, 5, 10],
        ),
    ]


def _json_error(path: Path, line_number: int, message: str) -> ValueError:
    return ValueError(f"{path}:{line_number}: {message}")


def _question_from_record(record: dict[str, Any], path: Path, line_number: int) -> dict[str, Any]:
    raw_question = record.get("question")
    if isinstance(raw_question, dict):
        question_type = raw_question.get("type", record.get("type"))
        instructions = raw_question.get("instructions", "")
        criteria = raw_question.get("criteria", record.get("criteria"))
        values = raw_question.get("values", record.get("values"))
    elif isinstance(raw_question, str):
        question_type = record.get("type")
        instructions = raw_question
        criteria = record.get("criteria")
        values = record.get("values")
    else:
        raise _json_error(path, line_number, "unsupported dataset record: missing question")

    if question_type not in QUESTION_TYPES:
        raise _json_error(path, line_number, f"unsupported dataset record: invalid type {question_type!r}")
    if not isinstance(instructions, str):
        raise _json_error(path, line_number, "question instructions must be a string")

    if question_type in {"choice", "score"} and criteria is None:
        labels = record.get("labels")
        if isinstance(labels, list) and labels:
            criteria = labels
    if question_type in {"choice", "score"} and criteria is None:
        raise _json_error(path, line_number, f"{question_type} records require criteria or labels")

    question: dict[str, Any] = {"type": question_type, "instructions": instructions}
    if criteria is not None:
        question["criteria"] = copy.deepcopy(criteria)
    if question_type == "score" and values is not None:
        question["values"] = copy.deepcopy(values)
    return question


def load_dataset_workload(
    path: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    layout: str = "header",
    repeat_mode: str = "auto",
) -> list[dict[str, Any]]:
    """Load JevBench-style or safety_ja_bench-style JSONL rows as request payloads."""
    dataset_path = Path(path)
    workload: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise _json_error(dataset_path, line_number, f"invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict) or "state" not in record:
                raise _json_error(dataset_path, line_number, "unsupported dataset record: missing state")

            if isinstance(record.get("questions"), dict):
                payload = {
                    "model": record.get("model", model),
                    "layout": record.get("layout", layout),
                    "repeat_mode": record.get("repeat_mode", repeat_mode),
                    "state": copy.deepcopy(record["state"]),
                    "questions": copy.deepcopy(record["questions"]),
                }
            else:
                payload = {
                    "model": model,
                    "layout": layout,
                    "repeat_mode": repeat_mode,
                    "state": copy.deepcopy(record["state"]),
                    "questions": {"q": _question_from_record(record, dataset_path, line_number)},
                }
            workload.append(payload)
    if not workload:
        raise ValueError(f"{dataset_path}: dataset contains no workload records")
    return workload


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


@dataclass(frozen=True)
class _RequestMeasurement:
    ok: bool
    latency_ms: float
    server_latency_ms: float | None
    escalated: bool | None
    questions_answered: int
    error: str | None = None


def _successful_response_details(
    body: Any, payload: dict[str, Any]
) -> tuple[bool, float | None, bool | None, int, str | None]:
    if not isinstance(body, dict):
        return False, None, None, 0, "2xx response body must be a JSON object"

    raw_usage = body.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    server_latency = usage.get("latency_ms")
    server_latency_ms: float | None = None
    if isinstance(server_latency, (int, float)) and math.isfinite(float(server_latency)):
        server_latency_ms = float(server_latency)

    escalated: bool | None = None
    if "escalated_questions" in usage:
        escalated_value = usage.get("escalated_questions")
        escalated = isinstance(escalated_value, (list, tuple)) and len(escalated_value) > 0

    answers = body.get("answers")
    if not isinstance(answers, dict):
        return (
            False,
            server_latency_ms,
            escalated,
            0,
            '2xx response must include "answers" as a JSON object',
        )

    payload_questions = payload.get("questions", {})
    requested_qids = list(payload_questions) if isinstance(payload_questions, dict) else []
    missing_qids = [qid for qid in requested_qids if qid not in answers]
    error: str | None = None
    if missing_qids:
        missing_text = ", ".join(str(qid) for qid in missing_qids)
        error = f"2xx response answers missing question ids: {missing_text}"

    if "usage" in body:
        if not isinstance(raw_usage, dict):
            usage_error = '2xx response "usage" must be a JSON object when present'
        elif "questions" not in usage:
            usage_error = "2xx response usage.questions is required when usage is present"
        else:
            usage_questions = usage.get("questions")
            if isinstance(usage_questions, bool) or not isinstance(usage_questions, int):
                usage_error = "2xx response usage.questions must be an integer"
            elif usage_questions != len(answers):
                usage_error = (
                    "2xx response usage.questions "
                    f"({usage_questions}) does not match answers count ({len(answers)})"
                )
            else:
                usage_error = None
        if error is None:
            error = usage_error

    return error is None, server_latency_ms, escalated, len(answers), error


async def _send_one(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    timeout: float,
) -> _RequestMeasurement:
    started = time.perf_counter()
    try:
        response = await client.post(ENDPOINT_PATH, json=payload, timeout=timeout)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if not 200 <= response.status_code < 300:
            error = f"HTTP {response.status_code} response"
            return _RequestMeasurement(False, latency_ms, None, None, 0, error)
        try:
            body = response.json()
        except (json.JSONDecodeError, ValueError):
            return _RequestMeasurement(False, latency_ms, None, None, 0, "2xx response body is not valid JSON")
        ok, server_latency_ms, escalated, questions_answered, error = _successful_response_details(body, payload)
        return _RequestMeasurement(ok, latency_ms, server_latency_ms, escalated, questions_answered, error)
    except httpx.HTTPError as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        return _RequestMeasurement(False, latency_ms, None, None, 0, f"request failed: {type(exc).__name__}")


async def _run_batch(
    client: httpx.AsyncClient,
    *,
    concurrency: int,
    count: int,
    workload: list[dict[str, Any]],
    timeout: float,
    offset: int = 0,
) -> tuple[float, list[_RequestMeasurement]]:
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded(index: int) -> _RequestMeasurement:
        async with semaphore:
            return await _send_one(client, workload[(offset + index) % len(workload)], timeout)

    started = time.perf_counter()
    measurements = await asyncio.gather(*(bounded(index) for index in range(count)))
    return time.perf_counter() - started, list(measurements)


async def run_concurrency_level(
    client: httpx.AsyncClient,
    *,
    concurrency: int,
    requests: int,
    warmup: int,
    workload: list[dict[str, Any]],
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Run one measured concurrency level against an AsyncClient endpoint."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if requests < 1:
        raise ValueError("requests must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if not workload:
        raise ValueError("workload must be non-empty")
    if timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("timeout must be positive and finite")

    if warmup:
        await _run_batch(
            client,
            concurrency=concurrency,
            count=warmup,
            workload=workload,
            timeout=timeout,
        )

    wall_seconds, measurements = await _run_batch(
        client,
        concurrency=concurrency,
        count=requests,
        workload=workload,
        timeout=timeout,
        offset=warmup,
    )
    wall_seconds = max(wall_seconds, 1e-12)

    latencies = [measurement.latency_ms for measurement in measurements]
    server_latencies = [
        measurement.server_latency_ms
        for measurement in measurements
        if measurement.server_latency_ms is not None
    ]
    ok = sum(1 for measurement in measurements if measurement.ok)
    errors = requests - ok
    questions_answered = sum(measurement.questions_answered for measurement in measurements)
    escalations = sum(1 for measurement in measurements if measurement.escalated is True)
    escalation_rate = escalations / requests
    error_messages = Counter(measurement.error for measurement in measurements if measurement.error)

    return {
        "concurrency": concurrency,
        "requests": requests,
        "ok": ok,
        "errors": errors,
        "error_rate": errors / requests,
        "error_messages": dict(sorted(error_messages.items())),
        "wall_seconds": wall_seconds,
        "qps": requests / wall_seconds,
        "decisions_per_sec": questions_answered / wall_seconds,
        "latency_ms": {
            "mean": sum(latencies) / len(latencies),
            "p50": _percentile(latencies, 50.0),
            "p95": _percentile(latencies, 95.0),
            "p99": _percentile(latencies, 99.0),
            "max": max(latencies),
        },
        "server_latency_ms": {
            "p50": _percentile(server_latencies, 50.0),
            "p95": _percentile(server_latencies, 95.0),
        },
        "escalation_rate": escalation_rate,
    }


async def run_benchmark(
    *,
    url: str = DEFAULT_BASE_URL,
    concurrency_levels: list[int] | tuple[int, ...] = (1, 2, 4, 8),
    requests: int = DEFAULT_REQUESTS,
    warmup: int = DEFAULT_WARMUP,
    workload: list[dict[str, Any]] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]]:
    """Run all requested concurrency levels sequentially and return one row per level."""
    active_workload = workload if workload is not None else build_default_workload()

    async def run_with_client(active_client: httpx.AsyncClient) -> list[dict[str, Any]]:
        rows = []
        for concurrency in concurrency_levels:
            rows.append(
                await run_concurrency_level(
                    active_client,
                    concurrency=concurrency,
                    requests=requests,
                    warmup=warmup,
                    workload=active_workload,
                    timeout=timeout,
                )
            )
        return rows

    if client is not None:
        return await run_with_client(client)
    async with httpx.AsyncClient(base_url=url, timeout=timeout) as owned_client:
        return await run_with_client(owned_client)


def format_markdown_table(rows: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> str:
    """Format per-level benchmark rows as a compact Markdown table."""
    lines = [
        "| concurrency | requests | ok | errors | error_rate | wall_s | qps | decisions/s | mean_ms | p50_ms | p95_ms | p99_ms | max_ms | server_p50_ms | server_p95_ms | escalation |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        latency = row["latency_ms"]
        server_latency = row["server_latency_ms"]
        lines.append(
            "| {concurrency} | {requests} | {ok} | {errors} | {error_rate:.1%} | "
            "{wall_seconds:.3f} | {qps:.2f} | {decisions_per_sec:.2f} | "
            "{mean:.2f} | {p50:.2f} | {p95:.2f} | {p99:.2f} | {max:.2f} | "
            "{server_p50:.2f} | {server_p95:.2f} | {escalation_rate:.1%} |".format(
                concurrency=row["concurrency"],
                requests=row["requests"],
                ok=row["ok"],
                errors=row["errors"],
                error_rate=row["error_rate"],
                wall_seconds=row["wall_seconds"],
                qps=row["qps"],
                decisions_per_sec=row["decisions_per_sec"],
                mean=latency["mean"],
                p50=latency["p50"],
                p95=latency["p95"],
                p99=latency["p99"],
                max=latency["max"],
                server_p50=server_latency["p50"],
                server_p95=server_latency["p95"],
                escalation_rate=row["escalation_rate"],
            )
        )
    return "\n".join(lines)


def _parse_concurrency(value: str) -> list[int]:
    try:
        levels = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("concurrency must be a comma-separated list of integers") from exc
    if not levels or any(level < 1 for level in levels):
        raise argparse.ArgumentTypeError("concurrency levels must be positive integers")
    return levels


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if parsed <= 0.0 or not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be positive and finite")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark /v1/systemone under concurrent client load")
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="Sav server base URL")
    parser.add_argument(
        "--concurrency",
        type=_parse_concurrency,
        default=_parse_concurrency(DEFAULT_CONCURRENCY),
        help="Comma-separated concurrency levels (default: %(default)s)",
    )
    parser.add_argument("--requests", type=_positive_int, default=DEFAULT_REQUESTS)
    parser.add_argument("--warmup", type=_nonnegative_int, default=DEFAULT_WARMUP)
    parser.add_argument("--dataset", type=Path, default=None, help="Optional JSONL dataset path")
    parser.add_argument("--timeout", type=_positive_float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        workload = load_dataset_workload(args.dataset) if args.dataset is not None else build_default_workload()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    rows = asyncio.run(
        run_benchmark(
            url=args.url,
            concurrency_levels=args.concurrency,
            requests=args.requests,
            warmup=args.warmup,
            workload=workload,
            timeout=args.timeout,
        )
    )
    print(format_markdown_table(rows))

    if args.output is not None:
        report = {
            "url": args.url,
            "concurrency": args.concurrency,
            "requests": args.requests,
            "warmup": args.warmup,
            "timeout": args.timeout,
            "dataset": str(args.dataset) if args.dataset is not None else None,
            "workload_size": len(workload),
            "levels": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
