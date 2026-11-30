"""WiSE-FT weight-space merge and optional validation temperature calibration."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

METADATA_FILENAMES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)

TIED_EMBEDDING_KEYS = (
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
)


def _load_safetensors_dir(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a complete HF safetensors checkpoint directory into one state dict."""

    checkpoint_dir = Path(path)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoint_dir}")

    single_file = checkpoint_dir / "model.safetensors"
    if single_file.is_file():
        return dict(load_file(single_file))

    state: dict[str, torch.Tensor] = {}

    def load_shard(shard_path: Path) -> None:
        if not shard_path.is_file():
            raise FileNotFoundError(f"safetensors shard not found: {shard_path}")
        for key, tensor in load_file(shard_path).items():
            if key in state:
                raise ValueError(f"duplicate safetensors key across shards: {key}")
            state[key] = tensor

    index_file = checkpoint_dir / "model.safetensors.index.json"
    if index_file.is_file():
        index = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid or empty weight_map in {index_file}")
        shard_names = sorted({str(shard) for shard in weight_map.values()})
        for shard_name in shard_names:
            load_shard(checkpoint_dir / shard_name)
        missing = sorted(set(map(str, weight_map)) - set(state))
        if missing:
            raise ValueError(f"weight_map keys missing from shards: {missing[:5]}")
        return state

    shard_files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"no safetensors files found in {checkpoint_dir}")
    for shard_file in shard_files:
        load_shard(shard_file)
    return state


def _load_tie_word_embeddings(base_path: Path, finetuned_path: Path) -> bool:
    for checkpoint_dir in (base_path, finetuned_path):
        config_path = checkpoint_dir / "config.json"
        if not config_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(config, dict):
            continue
        tied = config.get("tie_word_embeddings")
        if tied is None:
            text_config = config.get("text_config")
            if isinstance(text_config, dict):
                tied = text_config.get("tie_word_embeddings")
        if tied is not None:
            return bool(tied)
    return False


def _find_tied_embedding_key(base_state: dict[str, torch.Tensor], shape: torch.Size) -> str | None:
    for embed_key in TIED_EMBEDDING_KEYS:
        embed_tensor = base_state.get(embed_key)
        if embed_tensor is not None and tuple(embed_tensor.shape) == tuple(shape):
            return embed_key
    return None


def _copy_checkpoint_metadata(finetuned_dir: Path, output_dir: Path) -> list[str]:
    copied: list[str] = []
    for filename in METADATA_FILENAMES:
        source = finetuned_dir / filename
        if source.is_file():
            shutil.copy2(source, output_dir / filename)
            copied.append(filename)
    return copied


def _disable_tie_word_embeddings(config_path: Path) -> None:
    if not config_path.is_file():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError(f"config.json must contain a JSON object: {config_path}")
    config["tie_word_embeddings"] = False
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        text_config["tie_word_embeddings"] = False
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _remove_stale_output_artifacts(output_dir: Path) -> None:
    for filename in ("calibration.json", "model.safetensors.index.json"):
        (output_dir / filename).unlink(missing_ok=True)
    for shard_path in output_dir.glob("*.safetensors"):
        shard_path.unlink()


def merge_checkpoints(
    base_dir: str | Path,
    finetuned_dir: str | Path,
    output_dir: str | Path,
    *,
    alpha: float = 0.40,
) -> dict[str, Any]:
    """Interpolate fine-tuned weights toward/away from base with WiSE-FT arithmetic."""

    alpha = float(alpha)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0.0, 1.0]")

    base_path = Path(base_dir)
    finetuned_path = Path(finetuned_dir)
    output_path = Path(output_dir)
    tie_word_embeddings = _load_tie_word_embeddings(base_path, finetuned_path)
    base_state = _load_safetensors_dir(base_path)
    finetuned_state = _load_safetensors_dir(finetuned_path)
    if not finetuned_state:
        raise ValueError(f"fine-tuned checkpoint contains no tensors: {finetuned_path}")

    merged: dict[str, torch.Tensor] = {}
    emitted_fallback_lm_head = False
    for key in sorted(finetuned_state):
        finetuned_tensor = finetuned_state[key]
        if key in base_state:
            base_tensor = base_state[key]
        else:
            embed_key = None
            if key == "lm_head.weight" and tie_word_embeddings:
                embed_key = _find_tied_embedding_key(base_state, finetuned_tensor.shape)
            if embed_key is None:
                raise KeyError(f"fine-tuned key missing from base checkpoint: {key}")
            if embed_key in finetuned_state and torch.equal(
                finetuned_tensor,
                finetuned_state[embed_key],
            ):
                continue
            base_tensor = base_state[embed_key]
            emitted_fallback_lm_head = True
        if tuple(base_tensor.shape) != tuple(finetuned_tensor.shape):
            raise ValueError(
                f"shape mismatch for {key}: base={tuple(base_tensor.shape)} "
                f"finetuned={tuple(finetuned_tensor.shape)}"
            )
        merged_tensor = (1.0 - alpha) * base_tensor.float() + alpha * finetuned_tensor.float()
        merged[key] = merged_tensor.to(finetuned_tensor.dtype)

    output_path.mkdir(parents=True, exist_ok=True)
    _remove_stale_output_artifacts(output_path)
    save_file(merged, output_path / "model.safetensors", metadata={"format": "pt"})
    copied_metadata = _copy_checkpoint_metadata(finetuned_path, output_path)
    if emitted_fallback_lm_head:
        _disable_tie_word_embeddings(output_path / "config.json")
    return {
        "base": str(base_path),
        "finetuned": str(finetuned_path),
        "alpha": alpha,
        "merged_keys": len(merged),
        "copied_metadata_files": copied_metadata,
    }


def _import_transformers_stack() -> tuple[Any, Any, Any, Any]:
    try:
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )
    except ImportError as exc:
        raise RuntimeError("--val-dataset requires the optional transformers dependencies") from exc
    return AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


def _load_merged_model(output_dir: Path, device: str) -> tuple[Any, Any]:
    AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer = (
        _import_transformers_stack()
    )
    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    config = AutoConfig.from_pretrained(output_dir)
    model_cls = (
        AutoModelForImageTextToText
        if getattr(config, "model_type", None) == "qwen3_5"
        else AutoModelForCausalLM
    )
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    try:
        model = model_cls.from_pretrained(output_dir, dtype=dtype)
    except TypeError:
        model = model_cls.from_pretrained(output_dir, torch_dtype=dtype)
    return model.to(device), tokenizer


def evaluate_and_calibrate(
    output_dir: str | Path,
    val_dataset: str | Path,
    *,
    device: str,
    max_row_tokens: int = 3584,
    twice_max_tokens: int = 1536,
    eval_batch_size: int = 8,
    max_batch_tokens: int = 4096,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """Evaluate a merged checkpoint and write its per-primitive temperature calibration."""

    from data.schema import load_jsonl
    from train.colab_distill_and_train import (
        _calibrated_metrics,
        _evaluate_val,
        _fit_temperatures,
    )
    from train.dataset import DecisionTrainDataset
    from train.train_local import extract_decoder

    output_path = Path(output_dir)
    model, tokenizer = _load_merged_model(output_path, device)
    try:
        val_samples = load_jsonl(val_dataset)
        dataset = DecisionTrainDataset(
            val_samples,
            tokenizer,
            layout="header",
            repeat_mode="auto",
            max_row_tokens=max_row_tokens,
            twice_max_tokens=twice_max_tokens,
            permute_choices=False,
            include_order_pair=False,
            seed=42,
        )
        decoder = extract_decoder(model)
        lm_head = model.get_output_embeddings()
        raw_val, raw_logits = _evaluate_val(
            model,
            decoder,
            lm_head,
            dataset,
            device,
            eval_batch_size=eval_batch_size,
            max_batch_tokens=max_batch_tokens,
        )
        temperatures = _fit_temperatures(raw_logits)
        calibrated_val_overall = _calibrated_metrics(raw_logits, temperatures)
        (output_path / "calibration.json").write_text(
            json.dumps(
                {
                    "temperatures": temperatures,
                    "raw_val_overall": raw_val["overall"],
                    "calibrated_val_overall": calibrated_val_overall,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return raw_val, temperatures, calibrated_val_overall
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge base and fine-tuned HF checkpoints with WiSE-FT interpolation"
    )
    parser.add_argument("--base", required=True, help="base HF checkpoint directory")
    parser.add_argument("--finetuned", required=True, help="fine-tuned HF checkpoint directory")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.40,
        help="fine-tuned interpolation weight in (0.0, 1.0]",
    )
    parser.add_argument("--output-dir", required=True, help="output checkpoint directory")
    parser.add_argument(
        "--val-dataset",
        default=None,
        help="optional held-out val.jsonl used for temperature calibration",
    )
    parser.add_argument("--max-row-tokens", type=int, default=3584)
    parser.add_argument("--twice-max-tokens", type=int, default=1536)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-batch-tokens", type=int, default=4096)
    parser.add_argument(
        "--device",
        default=None,
        help="evaluation device (default: cuda:0 when available, otherwise cpu)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not 0.0 < args.alpha <= 1.0:
        parser.error("--alpha must be in (0.0, 1.0]")
    if args.max_row_tokens < 1:
        parser.error("--max-row-tokens must be positive")
    if args.twice_max_tokens < 0:
        parser.error("--twice-max-tokens must be non-negative")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    if args.max_batch_tokens < 0:
        parser.error("--max-batch-tokens must be non-negative")

    output_dir = Path(args.output_dir)
    summary = merge_checkpoints(
        args.base,
        args.finetuned,
        output_dir,
        alpha=args.alpha,
    )

    raw_val: dict[str, Any] | None = None
    temperatures: dict[str, float] | None = None
    calibrated_val_overall: dict[str, Any] | None = None
    if args.val_dataset:
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        raw_val, temperatures, calibrated_val_overall = evaluate_and_calibrate(
            output_dir,
            args.val_dataset,
            device=device,
            max_row_tokens=args.max_row_tokens,
            twice_max_tokens=args.twice_max_tokens,
            eval_batch_size=args.eval_batch_size,
            max_batch_tokens=args.max_batch_tokens,
        )

    summary.update(
        {
            "raw_val": raw_val,
            "calibrated_val_overall": calibrated_val_overall,
            "calibration_temperatures": temperatures,
        }
    )
    (output_dir / "wise_ft_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[wise-ft] merged_keys={summary['merged_keys']} alpha={args.alpha} -> {output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
