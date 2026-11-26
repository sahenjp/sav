"""Matched Mode A / Mode B attention ablation runner."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from eval.run_eval import DEFAULT_DATASET
from train.train_local import TrainConfig, _json_safe, train_local


@dataclass
class AblationConfig:
    train_dataset: str | Path
    output_dir: str | Path
    val_dataset: str | Path | None = None
    eval_benchmark: str | Path = DEFAULT_DATASET
    model_name_or_path: str = "Qwen/Qwen3.5-0.8B"
    epochs: int = 3
    max_steps: int | None = None
    batch_size: int = 1
    grad_accum: int = 8
    learning_rate: float = 1e-4
    seed: int = 42
    max_row_tokens: int = 4096
    twice_max_tokens: int = 2048
    alpha_kl: float = 0.5
    lambda_brier: float = 0.25
    order_kl_weight: float = 0.0
    device: str | None = None
    dtype: str | None = None
    eval_limit: int | None = None


def _metric(report: dict[str, Any], name: str) -> float | None:
    value = (report.get("metrics") or {}).get(name)
    return None if value is None else float(value)


def _finite(value: float | None) -> float:
    return float(value) if value is not None and math.isfinite(float(value)) else float("nan")


def _evaluate_merged(
    merged_path: str | Path,
    attention_mode: Literal["causal", "bidirectional_prompt"],
    config: AblationConfig,
    output_path: Path,
) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    from eval.run_eval import run_eval_against_url as evaluate
    from jev.engine.torch_engine import TorchDecisionEngine
    from jev.server import create_app

    engine = TorchDecisionEngine(
        str(merged_path),
        attention_mode=attention_mode,
        device=config.device,
        dtype=config.dtype,
    )
    try:
        with TestClient(create_app(engine)) as client:
            report = evaluate(
                base_url="testclient://local",
                dataset=config.eval_benchmark,
                layout="header",
                repeat_mode="auto",
                check_order_flip=True,
                limit=config.eval_limit,
                client=client,
            )
    finally:
        engine.close()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def recommendation_from_metrics(mode_a: dict[str, Any], mode_b: dict[str, Any]) -> tuple[str, str]:
    """Apply the ADR rule: adopt Mode B only for a meaningful, calibrated gain."""

    acc_a = _metric(mode_a, "accuracy")
    acc_b = _metric(mode_b, "accuracy")
    ece_a = _metric(mode_a, "ece")
    ece_b = _metric(mode_b, "ece")
    if acc_a is None or acc_b is None or ece_a is None or ece_b is None:
        return "Mode A", "missing accuracy or ECE; keeping standard GGUF-compatible causal mode"
    accuracy_gain = acc_b - acc_a
    ece_delta = ece_b - ece_a
    if accuracy_gain >= 0.015 and ece_delta <= 0.01:
        return (
            "Mode B",
            f"accuracy gain {accuracy_gain:.4f} >= 0.015 and ECE delta {ece_delta:.4f} <= 0.01",
        )
    return (
        "Mode A",
        f"accuracy gain {accuracy_gain:.4f} or ECE delta {ece_delta:.4f} did not meet the ADR bar",
    )


def markdown_ablation_table(report: dict[str, Any]) -> str:
    rows = [
        "| metric | Mode A causal | Mode B bidirectional_prompt |",
        "|---|---:|---:|",
    ]
    for metric in (
        "accuracy",
        "macro_f1",
        "ece",
        "brier",
        "hard_negative_fpr",
        "order_flip_consistency",
    ):
        left = _finite((report["mode_a_causal"]["metrics"] or {}).get(metric))
        right = _finite((report["mode_b_bidirectional"]["metrics"] or {}).get(metric))
        rows.append(f"| {metric} | {left:.4f} | {right:.4f} |")
    rows.extend(
        [
            "",
            f"**ADR recommendation: {report['recommendation']}**",
            "",
            report["recommendation_reason"],
        ]
    )
    return "\n".join(rows)


def run_ablation(config: AblationConfig) -> dict[str, Any]:
    """Train and evaluate matched causal and bidirectional-prompt runs."""

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    modes = [
        ("mode_a_causal", "causal"),
        ("mode_b_bidirectional", "bidirectional_prompt"),
    ]
    training_summaries: dict[str, Any] = {}
    eval_reports: dict[str, Any] = {}

    for mode_name, attention_mode in modes:
        run_dir = output_dir / mode_name
        train_config = TrainConfig(
            train_dataset=config.train_dataset,
            val_dataset=config.val_dataset,
            output_dir=run_dir,
            model_name_or_path=config.model_name_or_path,
            attention_mode=attention_mode,  # type: ignore[arg-type]
            layout="header",
            repeat_mode="auto",
            max_row_tokens=config.max_row_tokens,
            twice_max_tokens=config.twice_max_tokens,
            epochs=config.epochs,
            max_steps=config.max_steps,
            batch_size=config.batch_size,
            grad_accum=config.grad_accum,
            learning_rate=config.learning_rate,
            alpha_kl=config.alpha_kl,
            lambda_brier=config.lambda_brier,
            order_kl_weight=config.order_kl_weight,
            seed=config.seed,
            device=config.device,
            dtype=config.dtype,
            save_merged=True,
        )
        summary = train_local(train_config)
        training_summaries[mode_name] = summary
        merged_path = summary.get("merged_path") or str(run_dir / "merged")
        eval_reports[mode_name] = _evaluate_merged(
            merged_path,
            attention_mode,  # type: ignore[arg-type]
            config,
            run_dir / "eval_report.json",
        )
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    recommendation, reason = recommendation_from_metrics(
        eval_reports["mode_a_causal"],
        eval_reports["mode_b_bidirectional"],
    )
    report = {
        "config": _json_safe(asdict(config)),
        "matched": {
            "seed": config.seed,
            "train_dataset": str(config.train_dataset),
            "hyperparameters": {
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "grad_accum": config.grad_accum,
                "learning_rate": config.learning_rate,
                "alpha_kl": config.alpha_kl,
                "lambda_brier": config.lambda_brier,
                "order_kl_weight": config.order_kl_weight,
            },
        },
        "mode_a_causal": eval_reports["mode_a_causal"],
        "mode_b_bidirectional": eval_reports["mode_b_bidirectional"],
        "training_summaries": training_summaries,
        "recommendation": recommendation,
        "recommendation_reason": reason,
    }
    report_path = output_dir / "ablation_report.json"
    report_path.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown = markdown_ablation_table(report)
    (output_dir / "ablation_report.md").write_text(markdown + "\n", encoding="utf-8")
    report["markdown"] = markdown
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Mode A / Mode B attention ablation")
    parser.add_argument("--train-dataset", required=True)
    parser.add_argument("--val-dataset", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--eval-benchmark", default=str(DEFAULT_DATASET))
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B", dest="model_name_or_path")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-row-tokens", type=int, default=4096)
    parser.add_argument("--twice-max-tokens", type=int, default=2048)
    parser.add_argument("--alpha-kl", type=float, default=0.5)
    parser.add_argument("--lambda-brier", type=float, default=0.25)
    parser.add_argument("--order-kl-weight", type=float, default=0.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    config = AblationConfig(
        train_dataset=args.train_dataset,
        val_dataset=args.val_dataset,
        output_dir=args.output_dir,
        eval_benchmark=args.eval_benchmark,
        model_name_or_path=args.model_name_or_path,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        seed=args.seed,
        max_row_tokens=args.max_row_tokens,
        twice_max_tokens=args.twice_max_tokens,
        alpha_kl=args.alpha_kl,
        lambda_brier=args.lambda_brier,
        order_kl_weight=args.order_kl_weight,
        device=args.device,
        dtype=args.dtype,
        eval_limit=args.eval_limit,
    )
    report = run_ablation(config)
    print(report["markdown"])
    return report


if __name__ == "__main__":
    main()
