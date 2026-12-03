"""Evaluate a Sav /v1/systemone engine or endpoint on the official JevBench-231 public suite."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from eval.metrics import brier_score, expected_calibration_error, latency_summary

DEFAULT_JEVBENCH_DIR = Path(__file__).resolve().parents[1] / "var" / "jevbench" / "datasets" / "public"
TIERS = ("easy", "original", "hard")


def load_jevbench_items(public_dir: Path = DEFAULT_JEVBENCH_DIR) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for tier in TIERS:
        path = public_dir / f"{tier}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"JevBench tier not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row["_tier"] = tier
                items.append(row)
    return items


def _expected_index(item: dict[str, Any], option_keys: list[str]) -> int:
    qtype = item["question"]["type"]
    expected = item["expected"]
    if qtype == "noul":
        if isinstance(expected, bool):
            return int(expected)
        if str(expected).strip().lower() in {"yes", "true", "1"}:
            return 1
        return 0
    if qtype == "score":
        if isinstance(expected, int) and not isinstance(expected, bool):
            return expected
        return int(str(expected))
    # choice
    if expected in option_keys:
        return option_keys.index(expected)
    labels = item.get("labels") or []
    if expected in labels:
        return labels.index(expected)
    raise ValueError(f"cannot resolve expected={expected!r} in option_keys={option_keys!r}")


def _item_to_request(
    item: dict[str, Any],
    *,
    model: str,
    layout: str,
    repeat_mode: str,
) -> tuple[dict[str, Any], list[str]]:
    q = dict(item["question"])
    qtype = q["type"]
    q_spec: dict[str, Any] = {"type": qtype, "instructions": q.get("instructions", "")}
    criteria = q.get("criteria")
    if criteria is not None:
        q_spec["criteria"] = criteria
    if qtype == "noul":
        option_keys = ["no", "yes"]
    elif isinstance(criteria, dict):
        option_keys = list(criteria.keys())
    elif isinstance(criteria, list):
        option_keys = [str(i) for i in range(len(criteria))]
    else:
        option_keys = list(item.get("labels") or [])
    payload = {
        "model": model,
        "layout": layout,
        "repeat_mode": repeat_mode,
        "state": item["state"],
        "questions": {"q": q_spec},
    }
    return payload, option_keys


def _extract_probs_from_answer(ans: dict[str, Any], qtype: str, option_keys: list[str]) -> list[float]:
    probs_map = ans.get("probabilities") or {}
    if qtype == "noul":
        p_yes = float(ans.get("noul", probs_map.get("yes", 0.5)))
        p_no = float(probs_map.get("no", 1.0 - p_yes))
        total = p_no + p_yes
        return [p_no / total, p_yes / total] if total > 0 else [0.5, 0.5]
    if isinstance(probs_map, dict):
        if all(k in probs_map for k in option_keys):
            vec = [float(probs_map[k]) for k in option_keys]
        else:
            vec = [float(v) for v in probs_map.values()]
        total = sum(vec)
        return [v / total for v in vec] if total > 0 else [1.0 / len(option_keys)] * len(option_keys)
    raise ValueError(f"unexpected answer format: {ans!r}")


def _tier_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0, "accuracy": None, "intelligence": None, "ece": None, "brier": None}
    correct = [bool(r["correct"]) for r in records]
    acc = sum(correct) / len(correct)
    chance = sum(1.0 / max(2, int(r["num_options"])) for r in records) / len(records)
    intelligence = max(0.0, (acc - chance) / (1.0 - chance)) * 100.0 if chance < 1.0 else 0.0

    # Top-label confidence ECE across mixed K
    confs = np.array([max(r["probs"]) for r in records], dtype=np.float64)
    corr_arr = np.array(correct, dtype=np.float64)
    n_bins = 15
    bin_ids = np.minimum((confs * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(corr_arr[mask].mean()) - float(confs[mask].mean()))

    briers: list[float] = []
    for r in records:
        probs = r["probs"]
        y = int(r["expected_index"])
        briers.append(sum((p - (1.0 if i == y else 0.0)) ** 2 for i, p in enumerate(probs)))

    # Binary ECE/Brier convenience check for noul subset
    noul_recs = [r for r in records if r["type"] == "noul"]
    noul_ece = (
        expected_calibration_error(
            np.array([r["probs"][1] for r in noul_recs], dtype=np.float64),
            np.array([r["expected_index"] for r in noul_recs], dtype=np.int64),
        )
        if noul_recs
        else None
    )
    noul_brier = (
        brier_score(
            np.array([r["probs"][1] for r in noul_recs], dtype=np.float64),
            np.array([r["expected_index"] for r in noul_recs], dtype=np.int64),
        )
        if noul_recs
        else None
    )

    return {
        "count": len(records),
        "accuracy": acc,
        "chance": chance,
        "intelligence": intelligence,
        "ece": ece,
        "brier": sum(briers) / len(briers),
        "noul_ece": noul_ece,
        "noul_brier": noul_brier,
        "latency": latency_summary([r["latency_ms"] for r in records]),
    }


def run_jevbench(
    client: Any,
    *,
    public_dir: Path = DEFAULT_JEVBENCH_DIR,
    model: str = "sav-0.8b",
    layout: str = "header",
    repeat_mode: str = "auto",
    limit: int | None = None,
    output: Path | None = None,
) -> dict[str, Any]:
    items = load_jevbench_items(public_dir)
    if limit is not None:
        items = items[:limit]

    records: list[dict[str, Any]] = []
    errors = 0
    for item in items:
        payload, option_keys = _item_to_request(
            item, model=model, layout=layout, repeat_mode=repeat_mode
        )
        t0 = time.perf_counter()
        try:
            resp = client.post("/v1/systemone", json=payload)
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            body = resp.json()
            ans = body["answers"]["q"]
            probs = _extract_probs_from_answer(ans, item["question"]["type"], option_keys)
            pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
            exp_idx = _expected_index(item, option_keys)
            records.append(
                {
                    "id": item["id"],
                    "tier": item["_tier"],
                    "family": item.get("family"),
                    "type": item["question"]["type"],
                    "num_options": len(option_keys),
                    "expected_index": exp_idx,
                    "pred_index": pred_idx,
                    "correct": pred_idx == exp_idx,
                    "probs": probs,
                    "latency_ms": ms,
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            ms = (time.perf_counter() - t0) * 1000.0
            errors += 1
            records.append(
                {
                    "id": item["id"],
                    "tier": item["_tier"],
                    "family": item.get("family"),
                    "type": item["question"]["type"],
                    "num_options": len(option_keys),
                    "expected_index": _expected_index(item, option_keys),
                    "pred_index": -1,
                    "correct": False,
                    "probs": [1.0 / max(2, len(option_keys))] * max(2, len(option_keys)),
                    "latency_ms": ms,
                    "error": str(exc),
                }
            )

    by_tier = {tier: _tier_metrics([r for r in records if r["tier"] == tier]) for tier in TIERS}
    overall = _tier_metrics(records)
    report = {
        "model": model,
        "layout": layout,
        "repeat_mode": repeat_mode,
        "num_items": len(records),
        "errors": errors,
        "overall": overall,
        "by_tier": by_tier,
        "records": records,
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def format_jevbench_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"### JevBench-231 ({report['model']})",
        "| Tier | Count | Acc | Intelligence | ECE | Brier | P50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in [("overall", report["overall"]), *report["by_tier"].items()]:
        if not m["count"]:
            continue
        p50 = (m.get("latency") or {}).get("p50_ms", math.nan)
        lines.append(
            f"| {name} | {m['count']} | {m['accuracy']*100:.2f}% | {m['intelligence']:.2f} | "
            f"{m['ece']:.4f} | {m['brier']:.4f} | {p50:.1f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate on official JevBench-231 public suite")
    parser.add_argument("--backend", choices=("torch", "http"), default="torch")
    parser.add_argument("--model", required=True, help="HF model path (for torch) or model name (for http)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--attention-mode", choices=("causal", "bidirectional_prompt"), default="causal")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--layout", choices=("header", "decider"), default="header")
    parser.add_argument("--repeat-mode", choices=("auto", "never", "always"), default="auto")
    parser.add_argument("--twice-max-tokens", type=int, default=2048)
    parser.add_argument("--tta-rotations", type=int, default=0)
    parser.add_argument("--tta-gate-confidence", type=float, default=None)
    parser.add_argument("--public-dir", default=str(DEFAULT_JEVBENCH_DIR))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    out_path = Path(args.output) if args.output else None
    if args.backend == "torch":
        from fastapi.testclient import TestClient

        from sav.engine.torch_engine import TorchDecisionEngine
        from sav.server import create_app

        engine = TorchDecisionEngine(
            args.model,
            attention_mode=args.attention_mode,
            device=args.device,
            dtype=args.dtype,
            twice_max_tokens=args.twice_max_tokens,
            tta_rotations=args.tta_rotations,
            tta_gate_confidence=args.tta_gate_confidence,
        )
        try:
            with TestClient(create_app(engine)) as client:
                report = run_jevbench(
                    client,
                    public_dir=Path(args.public_dir),
                    model=Path(args.model).name,
                    layout=args.layout,
                    repeat_mode=args.repeat_mode,
                    limit=args.limit,
                    output=out_path,
                )
        finally:
            engine.close()
    else:
        with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=60.0) as client:
            report = run_jevbench(
                client,
                public_dir=Path(args.public_dir),
                model=args.model,
                layout=args.layout,
                repeat_mode=args.repeat_mode,
                limit=args.limit,
                output=out_path,
            )

    print(format_jevbench_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
