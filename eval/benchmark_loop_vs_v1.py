"""Head-to-head benchmark: SavLoop-v2 (kototok + looped core) vs sav-0.8b-v1 baseline."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi.testclient import TestClient

from eval.jevbench_eval import run_jevbench
from eval.run_eval import run_eval_against_url
from sav.engine.base import option_count_bucket
from sav.engine.loop_engine import SavLoopDecisionEngine
from sav.engine.torch_engine import TorchDecisionEngine
from sav.server import create_app

ROOT = Path(__file__).resolve().parents[1]


def _safety_metrics(client: TestClient, dataset: Path, model: str) -> dict[str, float]:
    report = run_eval_against_url(
        dataset=dataset, client=client, model=model, check_order_flip=True
    )
    errors = [row for row in report["records"] if row.get("error") or row.get("order_flip_error")]
    if errors:
        raise RuntimeError(f"{model}: {len(errors)} safety requests failed; first failure: {errors[0]}")
    metrics = report["metrics"]
    return {
        "accuracy": round(metrics["accuracy"] * 100.0, 2),
        "ece": round(metrics["ece"], 4),
        "hard_neg_fpr": round(metrics["hard_negative_fpr"] * 100.0, 2),
        "order_flip_rate": round(metrics["order_flip_consistency"] * 100.0, 2),
        "p50_ms": round(metrics["latency"]["p50_ms"], 2),
    }


def _check_jevbench_errors(report: dict[str, Any], model: str) -> None:
    if report["errors"]:
        first = next(row for row in report["records"] if row["error"])
        raise RuntimeError(f"{model}: {report['errors']} JevBench requests failed; first failure: {first['error']}")


def _compute_bucket_macro_ece(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_b: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for r in records:
        b = option_count_bucket(str(r["type"]), int(r["num_options"]))
        by_b[b].append((float(max(r["probs"])), bool(r["correct"])))

    per_b: dict[str, float] = {}
    for b, items in sorted(by_b.items()):
        if len(items) < 5:
            continue
        confs = np.array([c for c, _ in items], dtype=np.float64)
        corrs = np.array([1.0 if ok else 0.0 for _, ok in items], dtype=np.float64)
        n_bins = 10
        bins = np.minimum((confs * n_bins).astype(np.int64), n_bins - 1)
        ece = 0.0
        for bi in range(n_bins):
            m = bins == bi
            if np.any(m):
                ece += float(m.mean()) * abs(float(corrs[m].mean()) - float(confs[m].mean()))
        per_b[b] = round(ece, 4)

    return {
        "bucket_macro_ece": round(float(np.mean(list(per_b.values()))), 4) if per_b else None,
        "per_bucket_ece": per_b,
    }


def eval_loop_mode(
    engine: SavLoopDecisionEngine,
    client: TestClient,
    *,
    num_loops: int,
    adaptive_threshold: float | None,
    safety_dataset: Path,
    label: str,
) -> dict[str, Any]:
    engine.num_loops = num_loops
    engine.adaptive_threshold = adaptive_threshold
    # Track avg loop steps executed during JevBench
    steps_log: list[int] = []
    orig_fn = engine._candidate_logits

    def _wrapped(row, _eng=engine):
        res = orig_fn(row)
        steps_log.append(_eng.last_steps_executed)
        return res

    engine._candidate_logits = _wrapped  # type: ignore[method-assign]

    try:
        t0 = time.perf_counter()
        jb = run_jevbench(client, model=label)
        jb_sec = time.perf_counter() - t0
        _check_jevbench_errors(jb, label)
        jb_avg_steps = sum(steps_log) / len(steps_log)
        jb_bucket = _compute_bucket_macro_ece(jb["records"])

        steps_log.clear()
        safety = _safety_metrics(client, safety_dataset, label)
        safety_avg_steps = sum(steps_log) / len(steps_log)
    finally:
        del engine._candidate_logits

    breakdown = engine.model.parameter_breakdown()

    return {
        "label": label,
        "params_M": {k: round(v / 1e6, 2) for k, v in breakdown.items()},
        "num_loops": num_loops,
        "adaptive_threshold": adaptive_threshold,
        "jevbench": {
            "overall_acc": round(jb["overall"]["accuracy"] * 100.0, 2),
            "intelligence": round(jb["overall"]["intelligence"], 2),
            "ece": round(jb["overall"]["ece"], 4),
            "bucket_macro_ece": jb_bucket["bucket_macro_ece"],
            "brier": round(jb["overall"]["brier"], 4),
            "easy_acc": round(jb["by_tier"]["easy"]["accuracy"] * 100.0, 2),
            "original_acc": round(jb["by_tier"]["original"]["accuracy"] * 100.0, 2),
            "hard_acc": round(jb["by_tier"]["hard"]["accuracy"] * 100.0, 2),
            "p50_ms": round(jb["overall"]["latency"]["p50_ms"], 2),
            "mean_ms": round(jb["overall"]["latency"]["mean_ms"], 2),
            "avg_steps": round(jb_avg_steps, 3),
            "wall_sec": round(jb_sec, 1),
        },
        "safety_ja_bench": {
            **safety,
            "avg_steps": round(safety_avg_steps, 3),
        },
    }


def eval_v1_baseline(model_dir: str, *, device: str, safety_dataset: Path) -> dict[str, Any]:
    engine = TorchDecisionEngine(model_dir, device=device, dtype="bfloat16")
    total_params = sum(p.numel() for p in engine.model.parameters())
    try:
        with TestClient(create_app(engine)) as client:
            t0 = time.perf_counter()
            jb = run_jevbench(client, model="sav-0.8b-v1")
            jb_sec = time.perf_counter() - t0
            _check_jevbench_errors(jb, "sav-0.8b-v1")
            jb_bucket = _compute_bucket_macro_ece(jb["records"])
            safety = _safety_metrics(client, safety_dataset, "sav-0.8b-v1")
    finally:
        engine.close()
        engine.model.cpu()

    return {
        "label": "sav-0.8b-v1 (baseline)",
        "params_M": {"total": round(total_params / 1e6, 2)},
        "jevbench": {
            "overall_acc": round(jb["overall"]["accuracy"] * 100.0, 2),
            "intelligence": round(jb["overall"]["intelligence"], 2),
            "ece": round(jb["overall"]["ece"], 4),
            "bucket_macro_ece": jb_bucket["bucket_macro_ece"],
            "brier": round(jb["overall"]["brier"], 4),
            "easy_acc": round(jb["by_tier"]["easy"]["accuracy"] * 100.0, 2),
            "original_acc": round(jb["by_tier"]["original"]["accuracy"] * 100.0, 2),
            "hard_acc": round(jb["by_tier"]["hard"]["accuracy"] * 100.0, 2),
            "p50_ms": round(jb["overall"]["latency"]["p50_ms"], 2),
            "mean_ms": round(jb["overall"]["latency"]["mean_ms"], 2),
            "avg_steps": 1.0,
            "wall_sec": round(jb_sec, 1),
        },
        "safety_ja_bench": {
            **safety,
            "avg_steps": 1.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SavLoop-v2 vs sav-0.8b-v1")
    parser.add_argument("--v1-model", default=str(ROOT / "var/models/sav-0.8b-v1/merged"))
    parser.add_argument("--loop-model", default=str(ROOT / "var/models/sav-v2-loop-556m"))
    parser.add_argument("--safety-dataset", default=str(ROOT / "eval/safety_ja_bench/dataset.jsonl"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=str(ROOT / "var/eval/sav_v2_loop_vs_v1.json"))
    args = parser.parse_args()

    safety_path = Path(args.safety_dataset)
    model_dir = Path(args.loop_model)
    for filename in ("sav_loop_config.json", "model.safetensors", "tokenizer.json"):
        if not (model_dir / filename).is_file():
            parser.error(f"loop checkpoint is incomplete: missing {model_dir / filename}")
    config = json.loads((model_dir / "sav_loop_config.json").read_text(encoding="utf-8"))
    max_loops = int(config["max_loops"])
    calib_p = model_dir / "calibration.json"
    adapt_thr = config.get("adaptive_threshold")
    if calib_p.is_file():
        adapt_thr = json.loads(calib_p.read_text(encoding="utf-8")).get("adaptive_threshold", adapt_thr)

    modes = [(depth, None, f"sav-v2-loop (R={depth})") for depth in range(1, max_loops + 1)]
    if max_loops > 1 and adapt_thr is not None:
        modes.append((max_loops, adapt_thr, f"sav-v2-loop (Adaptive thr={adapt_thr})"))
    elif max_loops > 1:
        print("Adaptive stopping skipped: checkpoint has no validated threshold.", flush=True)
    results = [eval_v1_baseline(args.v1_model, device=args.device, safety_dataset=safety_path)]
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    engine = SavLoopDecisionEngine(args.loop_model, device=args.device, dtype="bfloat16")
    with TestClient(create_app(engine)) as client:
        for depth, threshold, label in modes:
            results.append(eval_loop_mode(
                engine, client, num_loops=depth, adaptive_threshold=threshold,
                safety_dataset=safety_path, label=label,
            ))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== HEAD-TO-HEAD BENCHMARK: SavLoop-v2 vs sav-0.8b-v1 ===")
    for r in results:
        jb = r["jevbench"]
        sf = r["safety_ja_bench"]
        print(
            f"{r['label']:34s} | params={r['params_M']['total']:6.1f}M | "
            f"JB={jb['overall_acc']:5.2f}% (E={jb['easy_acc']:5.1f} O={jb['original_acc']:5.1f} H={jb['hard_acc']:5.1f}) "
            f"ECE={jb['ece']:.4f} bECE={jb['bucket_macro_ece']} p50={jb['p50_ms']:5.1f}ms steps={jb['avg_steps']:.2f} | "
            f"JA={sf['accuracy']:5.1f}% FPR={sf['hard_neg_fpr']:.1f}% Flip={sf['order_flip_rate']:.1f}%"
        )


if __name__ == "__main__":
    main()
