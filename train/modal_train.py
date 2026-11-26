"""Phase 3 Modal GPU training launcher with a dependency-free dry-run mode."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from data.schema import load_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOLUME = "jev-training-volume"
GPU_ASSUMPTIONS = {
    "A100-80GB": {"tokens_per_second": 9000.0, "usd_per_hour": (3.40, 4.50)},
    "H100": {"tokens_per_second": 16000.0, "usd_per_hour": (4.80, 8.00)},
    "L40S": {"tokens_per_second": 6500.0, "usd_per_hour": (1.80, 2.60)},
}


def estimate_training_plan(
    dataset: str | Path,
    *,
    epochs: int,
    batch_size: int,
    grad_accum: int,
) -> dict[str, Any]:
    """Estimate deterministic step count plus heuristic token/time/cost budget."""

    if epochs <= 0 or batch_size <= 0 or grad_accum <= 0:
        raise ValueError("epochs, batch_size, and grad_accum must be positive")
    samples = load_jsonl(dataset)
    per_example_tokens: list[int] = []
    for sample in samples:
        state_text = sample.state if isinstance(sample.state, str) else json.dumps(sample.state)
        criteria_text = json.dumps(sample.criteria or "", ensure_ascii=False)
        chars = len(str(state_text)) + len(sample.question) + len(criteria_text) + 96
        per_example_tokens.append(max(16, math.ceil(chars / 4)))
    tokens_per_epoch = sum(per_example_tokens)
    microbatches_per_epoch = math.ceil(len(samples) / batch_size) if samples else 0
    optimizer_steps_per_epoch = math.ceil(microbatches_per_epoch / grad_accum)
    optimizer_steps = optimizer_steps_per_epoch * epochs
    total_tokens = tokens_per_epoch * epochs

    estimates: dict[str, Any] = {}
    for gpu, assumptions in GPU_ASSUMPTIONS.items():
        seconds = total_tokens / assumptions["tokens_per_second"] if total_tokens else 0.0
        low_rate, high_rate = assumptions["usd_per_hour"]
        estimates[gpu] = {
            "assumed_tokens_per_second": assumptions["tokens_per_second"],
            "estimated_wall_clock_seconds": round(seconds, 2),
            "estimated_wall_clock_hours": round(seconds / 3600.0, 4),
            "estimated_cost_usd": {
                "low": round((seconds / 3600.0) * low_rate, 4),
                "high": round((seconds / 3600.0) * high_rate, 4),
            },
        }

    return {
        "dry_run": True,
        "dataset": str(dataset),
        "examples": len(samples),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "microbatches_per_epoch": microbatches_per_epoch,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "steps": optimizer_steps,
        "token_budget": {
            "estimated_train_tokens_per_epoch": tokens_per_epoch,
            "estimated_total_train_tokens": total_tokens,
            "method": "UTF-8 character count / 4 plus fixed prompt overhead",
        },
        "estimates": estimates,
    }


def build_modal_app(gpu: str = "A100-80GB", volume_name: str = DEFAULT_VOLUME) -> tuple[Any, Any]:
    """Build the Modal app lazily so local dry-runs do not require ``modal``."""

    try:
        import modal
    except ImportError as exc:
        raise RuntimeError("Modal cloud execution requires the modal package") from exc

    app = modal.App("jev-0.8b-train")
    volume = modal.Volume.from_name(volume_name, create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch>=2.5.0",
            "transformers>=4.57.0",
            "accelerate>=1.1.0",
            "peft>=0.14.0",
            "safetensors>=0.4.5",
            "sentencepiece>=0.2.0",
            "numpy>=2.0.0",
            "pydantic>=2.9.0",
            "fastapi>=0.115.0",
            "httpx>=0.27.0",
        )
        .add_local_dir(PROJECT_ROOT, remote_path="/root/jev")
    )

    @app.function(
        image=image,
        gpu=gpu,
        volumes={"/vol": volume},
        timeout=24 * 60 * 60,
        serialized=True,
    )
    def train_remote(request: dict[str, Any]) -> dict[str, Any]:
        import sys

        sys.path.insert(0, "/root/jev")
        from train.train_local import TrainConfig, train_local

        output_dir = Path(request["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        config = TrainConfig(
            train_dataset=request["train_dataset"],
            val_dataset=request.get("val_dataset"),
            output_dir=output_dir,
            model_name_or_path=request.get("model", "Qwen/Qwen3.5-0.8B"),
            attention_mode=request.get("attention_mode", "causal"),
            layout="header",
            repeat_mode="auto",
            max_row_tokens=int(request.get("max_row_tokens", 4096)),
            epochs=int(request.get("epochs", 3)),
            batch_size=int(request.get("batch_size", 4)),
            grad_accum=int(request.get("grad_accum", 8)),
            learning_rate=float(request.get("learning_rate", 2e-5)),
            alpha_kl=float(request.get("alpha_kl", 0.5)),
            lambda_brier=float(request.get("lambda_brier", 0.25)),
            order_kl_weight=float(request.get("order_kl_weight", 0.1)),
            seed=int(request.get("seed", 42)),
            use_lora=not bool(request.get("full_parameter", True)),
            device="cuda",
            dtype="bfloat16",
            save_merged=True,
            gradient_checkpointing=True,
        )
        summary = train_local(config)
        volume.commit()
        return summary

    return app, train_remote


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run or cost-estimate Phase 3 Modal GPU training")
    parser.add_argument("--train-dataset", default="/vol/datasets/train.jsonl")
    parser.add_argument("--val-dataset", default=None)
    parser.add_argument("--output-dir", default="/vol/checkpoints/jev-0.8b")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--gpu", choices=sorted(GPU_ASSUMPTIONS), default="A100-80GB")
    parser.add_argument("--volume-name", default=DEFAULT_VOLUME)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-row-tokens", type=int, default=4096)
    parser.add_argument("--alpha-kl", type=float, default=0.5)
    parser.add_argument("--lambda-brier", type=float, default=0.25)
    parser.add_argument("--order-kl-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attention-mode", choices=["causal", "bidirectional_prompt"], default="causal")
    parser.add_argument("--lora-cloud", dest="full_parameter", action="store_false")
    parser.set_defaults(full_parameter=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.dry_run:
        plan = estimate_training_plan(
            args.train_dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
        )
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan

    app, train_remote = build_modal_app(gpu=args.gpu, volume_name=args.volume_name)
    request = {
        "train_dataset": args.train_dataset,
        "val_dataset": args.val_dataset,
        "output_dir": args.output_dir,
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "max_row_tokens": args.max_row_tokens,
        "alpha_kl": args.alpha_kl,
        "lambda_brier": args.lambda_brier,
        "order_kl_weight": args.order_kl_weight,
        "seed": args.seed,
        "attention_mode": args.attention_mode,
        "full_parameter": args.full_parameter,
    }
    with app.run():
        summary = train_remote.remote(request)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
