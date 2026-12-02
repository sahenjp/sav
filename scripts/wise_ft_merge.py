"""WiSE-FT weight-space merge and optional validation temperature calibration."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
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

LAYER_INDEX_RE = re.compile(r"\.layers\.(\d+)\.")

TOKENIZER_METADATA_FILENAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)


def _validate_alpha_value(value: float, name: str, *, allow_zero: bool) -> float:
    value = float(value)
    lower_ok = 0.0 <= value if allow_zero else 0.0 < value
    if not lower_ok or value > 1.0:
        interval = "[0.0, 1.0]" if allow_zero else "(0.0, 1.0]"
        raise ValueError(f"{name} must be in {interval}")
    return value


def _resolve_key_alpha(
    key: str,
    *,
    alpha: float,
    num_layers: int,
    alpha_early: float | None = None,
    alpha_mid: float | None = None,
    alpha_late: float | None = None,
    alpha_ssm: float | None = None,
    alpha_attn: float | None = None,
    alpha_mlp: float | None = None,
) -> float:
    """Resolve the WiSE-FT alpha for one tensor key with component-over-band precedence."""

    base_alpha = _validate_alpha_value(alpha, "alpha", allow_zero=False)
    overrides = {
        "alpha_early": alpha_early,
        "alpha_mid": alpha_mid,
        "alpha_late": alpha_late,
        "alpha_ssm": alpha_ssm,
        "alpha_attn": alpha_attn,
        "alpha_mlp": alpha_mlp,
    }
    resolved_overrides = {
        name: None if value is None else _validate_alpha_value(value, name, allow_zero=True)
        for name, value in overrides.items()
    }

    component: str | None = None
    if ".linear_attn." in key or ".ssm." in key or ".conv1d." in key:
        component = "ssm"
    elif ".self_attn." in key:
        component = "attn"
    elif ".mlp." in key:
        component = "mlp"
    if component is not None:
        component_alpha = resolved_overrides[f"alpha_{component}"]
        if component_alpha is not None:
            return component_alpha

    layer_match = LAYER_INDEX_RE.search(key)
    if layer_match is not None and num_layers > 0:
        layer_index = int(layer_match.group(1))
        if layer_index < num_layers / 3 and resolved_overrides["alpha_early"] is not None:
            return float(resolved_overrides["alpha_early"])
        if (
            num_layers / 3 <= layer_index < 2 * num_layers / 3
            and resolved_overrides["alpha_mid"] is not None
        ):
            return float(resolved_overrides["alpha_mid"])
        if layer_index >= 2 * num_layers / 3 and resolved_overrides["alpha_late"] is not None:
            return float(resolved_overrides["alpha_late"])
    return base_alpha


def _infer_num_layers(keys: Any) -> int:
    layer_indices = [
        int(match.group(1))
        for key in keys
        if isinstance(key, str) and (match := LAYER_INDEX_RE.search(key)) is not None
    ]
    return max(layer_indices) + 1 if layer_indices else 0


def _alpha_policy(
    *,
    alpha: float,
    num_layers: int,
    alpha_early: float | None,
    alpha_mid: float | None,
    alpha_late: float | None,
    alpha_ssm: float | None,
    alpha_attn: float | None,
    alpha_mlp: float | None,
) -> dict[str, Any]:
    return {
        "alpha": float(alpha),
        "alpha_early": alpha_early,
        "alpha_mid": alpha_mid,
        "alpha_late": alpha_late,
        "alpha_ssm": alpha_ssm,
        "alpha_attn": alpha_attn,
        "alpha_mlp": alpha_mlp,
        "num_layers": num_layers,
        "layer_band_rule": (
            "early: idx < num_layers / 3; "
            "mid: num_layers / 3 <= idx < 2 * num_layers / 3; "
            "late: idx >= 2 * num_layers / 3"
        ),
        "precedence": "component override > layer-band override > alpha",
    }


def _write_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    (output_dir / "wise_ft_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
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
    alpha_early: float | None = None,
    alpha_mid: float | None = None,
    alpha_late: float | None = None,
    alpha_ssm: float | None = None,
    alpha_attn: float | None = None,
    alpha_mlp: float | None = None,
) -> dict[str, Any]:
    """Interpolate fine-tuned weights toward/away from base with WiSE-FT arithmetic."""

    alpha = _validate_alpha_value(alpha, "alpha", allow_zero=False)

    base_path = Path(base_dir)
    finetuned_path = Path(finetuned_dir)
    output_path = Path(output_dir)
    tie_word_embeddings = _load_tie_word_embeddings(base_path, finetuned_path)
    base_state = _load_safetensors_dir(base_path)
    finetuned_state = _load_safetensors_dir(finetuned_path)
    if not finetuned_state:
        raise ValueError(f"fine-tuned checkpoint contains no tensors: {finetuned_path}")
    num_layers = _infer_num_layers(list(base_state) + list(finetuned_state))
    alpha_policy = _alpha_policy(
        alpha=alpha,
        num_layers=num_layers,
        alpha_early=alpha_early,
        alpha_mid=alpha_mid,
        alpha_late=alpha_late,
        alpha_ssm=alpha_ssm,
        alpha_attn=alpha_attn,
        alpha_mlp=alpha_mlp,
    )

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
        key_alpha = _resolve_key_alpha(
            key,
            alpha=alpha,
            num_layers=num_layers,
            alpha_early=alpha_early,
            alpha_mid=alpha_mid,
            alpha_late=alpha_late,
            alpha_ssm=alpha_ssm,
            alpha_attn=alpha_attn,
            alpha_mlp=alpha_mlp,
        )
        merged_tensor = (1.0 - key_alpha) * base_tensor.float() + key_alpha * finetuned_tensor.float()
        merged[key] = merged_tensor.to(finetuned_tensor.dtype)

    output_path.mkdir(parents=True, exist_ok=True)
    _remove_stale_output_artifacts(output_path)
    save_file(merged, output_path / "model.safetensors", metadata={"format": "pt"})
    copied_metadata = _copy_checkpoint_metadata(finetuned_path, output_path)
    if emitted_fallback_lm_head:
        _disable_tie_word_embeddings(output_path / "config.json")
    summary = {
        "base": str(base_path),
        "finetuned": str(finetuned_path),
        "alpha": alpha,
        "alpha_policy": alpha_policy,
        "merged_keys": len(merged),
        "copied_metadata_files": copied_metadata,
    }
    _write_summary(output_path, summary)
    return summary


def _load_lora_adapter_tensors(adapter_path: Path) -> dict[str, torch.Tensor]:
    safetensors_path = adapter_path / "adapter_model.safetensors"
    if safetensors_path.is_file():
        return dict(load_file(safetensors_path))

    bin_path = adapter_path / "adapter_model.bin"
    if not bin_path.is_file():
        raise FileNotFoundError(
            f"neither adapter_model.safetensors nor adapter_model.bin found in {adapter_path}"
        )
    loaded = torch.load(bin_path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and isinstance(loaded.get("state_dict"), dict):
        loaded = loaded["state_dict"]
    if not isinstance(loaded, dict):
        raise TypeError(f"adapter checkpoint must contain a tensor state dict: {bin_path}")
    tensors: dict[str, torch.Tensor] = {}
    for key, value in loaded.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"adapter checkpoint entry is not a tensor: {key}")
        tensors[str(key)] = value
    return tensors


def _parse_lora_key(key: str) -> tuple[str, str] | None:
    normalized = key.removeprefix("base_model.model.")
    for matrix_name in ("A", "B"):
        for suffix in (
            f".lora_{matrix_name}.default.weight",
            f".lora_{matrix_name}.weight",
        ):
            if normalized.endswith(suffix):
                module_key = normalized[: -len(suffix)]
                if not module_key:
                    return None
                return f"{module_key}.weight", matrix_name
    return None


def _pattern_value(patterns: Any, module_key: str) -> Any:
    if not isinstance(patterns, dict) or not patterns:
        return None
    for pattern, value in patterns.items():
        if re.match(rf"(.*\.)?({pattern})$", module_key):
            return value
    return None


def _lora_scaling(adapter_config: dict[str, Any], module_key: str) -> tuple[float, int, float]:
    if "r" not in adapter_config:
        raise ValueError("adapter_config.json is missing required field: r")
    rank_value = _pattern_value(adapter_config.get("rank_pattern"), module_key)
    if rank_value is None:
        rank_value = adapter_config["r"]
    rank = int(rank_value)
    if rank < 1:
        raise ValueError(f"LoRA rank must be positive for {module_key}: {rank}")

    alpha_value = _pattern_value(adapter_config.get("alpha_pattern"), module_key)
    if alpha_value is None:
        alpha_value = adapter_config.get("lora_alpha", rank)
    lora_alpha = float(alpha_value)
    denominator = math.sqrt(rank) if bool(adapter_config.get("use_rslora", False)) else float(rank)
    return lora_alpha / denominator, rank, lora_alpha


def _copy_lora_metadata(base_dir: Path, adapter_dir: Path, output_dir: Path) -> list[str]:
    copied = _copy_checkpoint_metadata(base_dir, output_dir)
    for filename in TOKENIZER_METADATA_FILENAMES:
        source = adapter_dir / filename
        if source.is_file():
            shutil.copy2(source, output_dir / filename)
            if filename not in copied:
                copied.append(filename)
    return copied


def merge_lora_adapter(
    base_dir: str | Path,
    adapter_dir: str | Path,
    output_dir: str | Path,
    *,
    alpha: float = 1.0,
    alpha_early: float | None = None,
    alpha_mid: float | None = None,
    alpha_late: float | None = None,
    alpha_ssm: float | None = None,
    alpha_attn: float | None = None,
    alpha_mlp: float | None = None,
) -> dict[str, Any]:
    """Merge a PEFT LoRA adapter into an exact base checkpoint on CPU without requantization."""

    alpha = _validate_alpha_value(alpha, "alpha", allow_zero=False)
    base_path = Path(base_dir)
    adapter_path = Path(adapter_dir)
    output_path = Path(output_dir)
    adapter_config_path = adapter_path / "adapter_config.json"
    if not adapter_config_path.is_file():
        raise FileNotFoundError(f"adapter config not found: {adapter_config_path}")
    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    if not isinstance(adapter_config, dict):
        raise TypeError(f"adapter_config.json must contain a JSON object: {adapter_config_path}")

    base_state = _load_safetensors_dir(base_path)
    adapter_state = _load_lora_adapter_tensors(adapter_path)
    if not adapter_state:
        raise ValueError(f"LoRA adapter contains no tensors: {adapter_path}")
    num_layers = _infer_num_layers(list(base_state) + list(adapter_state))
    alpha_policy = _alpha_policy(
        alpha=alpha,
        num_layers=num_layers,
        alpha_early=alpha_early,
        alpha_mid=alpha_mid,
        alpha_late=alpha_late,
        alpha_ssm=alpha_ssm,
        alpha_attn=alpha_attn,
        alpha_mlp=alpha_mlp,
    )

    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for adapter_key, tensor in adapter_state.items():
        parsed = _parse_lora_key(adapter_key)
        if parsed is None:
            raise KeyError(f"unsupported LoRA adapter key: {adapter_key}")
        target_key, matrix_name = parsed
        if target_key not in base_state:
            raise KeyError(
                f"LoRA adapter target missing from base checkpoint: {target_key} "
                f"(adapter key: {adapter_key})"
            )
        pair = lora_pairs.setdefault(target_key, {})
        if matrix_name in pair:
            raise ValueError(f"duplicate LoRA {matrix_name} matrix for target: {target_key}")
        pair[matrix_name] = tensor

    for target_key, pair in lora_pairs.items():
        if "A" not in pair or "B" not in pair:
            raise KeyError(f"incomplete LoRA A/B pair for target: {target_key}")
        matrix_a = pair["A"]
        matrix_b = pair["B"]
        if matrix_a.ndim != 2 or matrix_b.ndim != 2 or matrix_a.shape[0] != matrix_b.shape[1]:
            raise ValueError(
                f"invalid LoRA matrix shapes for {target_key}: "
                f"A={tuple(matrix_a.shape)} B={tuple(matrix_b.shape)}"
            )
        expected_shape = (matrix_b.shape[0], matrix_a.shape[1])
        if tuple(base_state[target_key].shape) != expected_shape:
            raise ValueError(
                f"LoRA delta shape mismatch for {target_key}: "
                f"base={tuple(base_state[target_key].shape)} delta={expected_shape}"
            )

    merged = dict(base_state)
    adapted_lora_keys = 0
    with torch.no_grad():
        for target_key in sorted(lora_pairs):
            key_alpha = _resolve_key_alpha(
                target_key,
                alpha=alpha,
                num_layers=num_layers,
                alpha_early=alpha_early,
                alpha_mid=alpha_mid,
                alpha_late=alpha_late,
                alpha_ssm=alpha_ssm,
                alpha_attn=alpha_attn,
                alpha_mlp=alpha_mlp,
            )
            if key_alpha == 0.0:
                continue
            module_key = target_key[: -len(".weight")]
            scaling, _, _ = _lora_scaling(adapter_config, module_key)
            matrix_a = lora_pairs[target_key]["A"]
            matrix_b = lora_pairs[target_key]["B"]
            base_tensor = base_state[target_key]
            delta = (scaling * key_alpha) * (matrix_b.float() @ matrix_a.float())
            merged[target_key] = (base_tensor.float() + delta).to(base_tensor.dtype)
            adapted_lora_keys += 1

    output_path.mkdir(parents=True, exist_ok=True)
    _remove_stale_output_artifacts(output_path)
    merged_key_count = len(merged)
    matched_lora_modules = len(lora_pairs)
    save_file(merged, output_path / "model.safetensors", metadata={"format": "pt"})
    copied_metadata = _copy_lora_metadata(base_path, adapter_path, output_path)

    del merged, base_state, adapter_state, lora_pairs
    gc.collect()

    summary = {
        "base": str(base_path),
        "lora_adapter": str(adapter_path),
        "alpha": alpha,
        "alpha_policy": alpha_policy,
        "merged_keys": merged_key_count,
        "matched_lora_modules": matched_lora_modules,
        "adapted_lora_keys": adapted_lora_keys,
        "copied_metadata_files": copied_metadata,
    }
    _write_summary(output_path, summary)
    return summary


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
    merge_source = parser.add_mutually_exclusive_group(required=True)
    merge_source.add_argument("--finetuned", help="fine-tuned HF checkpoint directory")
    merge_source.add_argument(
        "--lora-adapter",
        help="PEFT LoRA adapter directory to merge losslessly into the base checkpoint",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help=(
            "fine-tuned interpolation weight in (0.0, 1.0] "
            "(default: 0.40 with --finetuned, 1.0 with --lora-adapter)"
        ),
    )
    for name, help_text in (
        ("early", "alpha override for early layers in [0.0, 1.0]"),
        ("mid", "alpha override for middle layers in [0.0, 1.0]"),
        ("late", "alpha override for late layers in [0.0, 1.0]"),
        ("ssm", "alpha override for SSM/linear-attention/conv1d components in [0.0, 1.0]"),
        ("attn", "alpha override for self-attention components in [0.0, 1.0]"),
        ("mlp", "alpha override for MLP components in [0.0, 1.0]"),
    ):
        parser.add_argument(f"--alpha-{name}", type=float, default=None, help=help_text)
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
    if args.alpha is None:
        args.alpha = 1.0 if args.lora_adapter is not None else 0.40
    if not 0.0 < args.alpha <= 1.0:
        parser.error("--alpha must be in (0.0, 1.0]")
    for override_name in ("early", "mid", "late", "ssm", "attn", "mlp"):
        override_value = getattr(args, f"alpha_{override_name}")
        if override_value is not None and not 0.0 <= override_value <= 1.0:
            parser.error(f"--alpha-{override_name} must be in [0.0, 1.0]")
    if args.max_row_tokens < 1:
        parser.error("--max-row-tokens must be positive")
    if args.twice_max_tokens < 0:
        parser.error("--twice-max-tokens must be non-negative")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    if args.max_batch_tokens < 0:
        parser.error("--max-batch-tokens must be non-negative")

    output_dir = Path(args.output_dir)
    merge_kwargs = {
        "alpha": args.alpha,
        "alpha_early": args.alpha_early,
        "alpha_mid": args.alpha_mid,
        "alpha_late": args.alpha_late,
        "alpha_ssm": args.alpha_ssm,
        "alpha_attn": args.alpha_attn,
        "alpha_mlp": args.alpha_mlp,
    }
    if args.finetuned is not None:
        summary = merge_checkpoints(
            args.base,
            args.finetuned,
            output_dir,
            **merge_kwargs,
        )
    else:
        summary = merge_lora_adapter(
            args.base,
            args.lora_adapter,
            output_dir,
            **merge_kwargs,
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
