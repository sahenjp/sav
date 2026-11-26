"""Local candidate-logit LoRA training for System-1 decision rows."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from data.schema import load_jsonl
from train.dataset import CompiledTrainingExample, DecisionTrainDataset
from train.loss import candidate_decision_loss_torch, order_consistency_kl_torch

LINEAR_TARGET_SUFFIXES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
}
VISION_NAME_MARKERS = ("vision_model", "visual")


@dataclass
class TrainConfig:
    """Configuration for one local training run."""

    train_dataset: str | Path
    output_dir: str | Path
    val_dataset: str | Path | None = None
    model_name_or_path: str = "Qwen/Qwen3.5-0.8B"
    attention_mode: Literal["causal", "bidirectional_prompt"] = "causal"
    layout: Literal["header", "decider"] = "header"
    repeat_mode: Literal["auto", "never", "always"] = "auto"
    max_row_tokens: int = 4096
    twice_max_tokens: int = 2048
    epochs: int = 3
    batch_size: int = 1
    grad_accum: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    warmup_steps: int | None = None
    max_steps: int | None = None
    alpha_kl: float = 0.5
    lambda_brier: float = 0.25
    order_kl_weight: float = 0.0
    permute_choices: bool = True
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_lora: bool = True
    device: str | None = None
    dtype: str | None = None
    eval_every_steps: int | None = None
    save_merged: bool = False
    gradient_checkpointing: bool = True


def _import_torch_stack() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )
    except ImportError as exc:
        raise RuntimeError("train_local requires the optional torch dependencies") from exc
    return torch, AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    return value


def _select_device(torch: Any, requested: str | None) -> str:
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_model_and_tokenizer(config: TrainConfig) -> tuple[Any, Any, Any, str]:
    torch, AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer = (
        _import_torch_stack()
    )
    device = _select_device(torch, config.device)
    dtype_name = config.dtype or ("bfloat16" if device.startswith("cuda") else "float32")
    torch_dtype = getattr(torch, dtype_name, None)
    if torch_dtype is None:
        raise ValueError(f"unsupported torch dtype: {dtype_name!r}")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)
    probe_config = None
    try:
        probe_config = AutoConfig.from_pretrained(config.model_name_or_path)
    except Exception:  # noqa: BLE001 - probing must not mask the model-load fallback
        probe_config = None
    model_type = getattr(probe_config, "model_type", None)
    model_class = AutoModelForImageTextToText if model_type == "qwen3_5" else AutoModelForCausalLM
    load_kwargs = {"dtype": torch_dtype}
    try:
        model = model_class.from_pretrained(config.model_name_or_path, **load_kwargs)
    except TypeError:
        model = model_class.from_pretrained(config.model_name_or_path, torch_dtype=torch_dtype)
    model = model.to(device)
    return model, tokenizer, torch, device


def _base_model(model: Any) -> Any:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def extract_decoder(model: Any) -> Any:
    """Return the text decoder module used by ``TorchDecisionEngine``."""

    base = _base_model(model)
    inner = getattr(base, "model", base)
    decoder = getattr(inner, "language_model", inner)
    if not hasattr(decoder, "layers") and hasattr(base, "transformer"):
        decoder = base.transformer
    return decoder


def discover_text_linear_targets(model: Any, torch: Any) -> list[str]:
    """Find exact decoder linear-module names while excluding vision towers."""

    base = _base_model(model)
    targets: list[str] = []
    for name, module in base.named_modules():
        lowered = name.lower()
        if any(marker in lowered for marker in VISION_NAME_MARKERS):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in LINEAR_TARGET_SUFFIXES and isinstance(module, torch.nn.Linear):
            targets.append(name)
    if not targets:
        raise RuntimeError("no supported text-decoder linear projection modules found for LoRA")
    return sorted(targets)


def _enable_gradient_checkpointing(model: Any, decoder: Any) -> None:
    target = model if hasattr(model, "gradient_checkpointing_enable") else decoder
    if not hasattr(target, "gradient_checkpointing_enable"):
        return
    try:
        target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        target.gradient_checkpointing_enable()
    from contextlib import suppress

    for owner in (model, _base_model(model), decoder):
        if hasattr(owner, "enable_input_require_grads"):
            with suppress(Exception):
                owner.enable_input_require_grads()


def _set_use_cache_false(model: Any, decoder: Any) -> None:
    for owner in (model, _base_model(model), decoder):
        config = getattr(owner, "config", None)
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = False


def _full_attention_modules(decoder: Any) -> list[Any]:
    layer_types = getattr(getattr(decoder, "config", None), "layer_types", None)
    layers = getattr(decoder, "layers", None)
    modules = []
    if layer_types is not None and layers is not None:
        for layer, layer_type in zip(layers, layer_types, strict=False):
            if layer_type != "full_attention":
                continue
            target = getattr(layer, "self_attn", None)
            if target is None:
                candidates = [
                    module
                    for module in layer.modules()
                    if module is not layer and module.__class__.__name__.endswith("Attention")
                ]
                target = candidates[0] if candidates else None
            if target is not None:
                modules.append(target)
        expected = list(layer_types).count("full_attention")
        if len(modules) != expected:
            raise RuntimeError(f"expected {expected} full_attention modules, found {len(modules)}")
        return modules
    return [
        module for module in decoder.modules() if module.__class__.__name__.endswith("Attention")
    ]


def _make_bidirectional_hook(torch: Any, module: Any) -> Any:
    try:
        parameters = list(inspect.signature(module.forward).parameters)
        attention_index = parameters.index("attention_mask")
    except (ValueError, TypeError):
        attention_index = -1

    def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        hidden_states = args[0] if args else kwargs.get("hidden_states")
        if hidden_states is None or len(hidden_states.shape) < 2:
            return None
        batch_size, sequence_length = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        zero_mask = torch.zeros(
            (batch_size, 1, sequence_length, sequence_length),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        new_kwargs = dict(kwargs)
        if 0 <= attention_index < len(args):
            new_args = list(args)
            new_args[attention_index] = zero_mask
            return tuple(new_args), new_kwargs
        new_kwargs["attention_mask"] = zero_mask
        return args, new_kwargs

    return hook


def register_bidirectional_prompt_hooks(decoder: Any, torch: Any) -> list[Any]:
    """Register the same zero-mask pre-hooks used by ``TorchDecisionEngine``."""

    handles = []
    for module in _full_attention_modules(decoder):
        handles.append(
            module.register_forward_pre_hook(
                _make_bidirectional_hook(torch, module),
                with_kwargs=True,
            )
        )
    layer_types = getattr(getattr(decoder, "config", None), "layer_types", None)
    if layer_types is not None:
        expected = list(layer_types).count("full_attention")
        if len(handles) != expected:
            for handle in handles:
                handle.remove()
            raise RuntimeError(
                f"registered {len(handles)} bidirectional attention hooks, expected {expected}"
            )
    if not handles:
        raise RuntimeError("no attention modules found for bidirectional_prompt mode")
    return handles


def _last_hidden_state(outputs: Any) -> Any:
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is not None:
        return hidden
    if isinstance(outputs, (tuple, list)) and outputs:
        return outputs[0]
    raise RuntimeError("decoder output did not contain last_hidden_state")


def _candidate_logits(
    torch: Any,
    decoder: Any,
    lm_head: Any,
    input_ids: list[int],
    candidate_ids: list[int],
    device: str,
) -> Any:
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    outputs = decoder(input_ids=ids, attention_mask=None, use_cache=False)
    hidden = _last_hidden_state(outputs)
    final_state = hidden[:, -1, :][0].float()
    candidates = torch.tensor(candidate_ids, dtype=torch.long, device=device)
    candidate_weights = lm_head.weight.index_select(0, candidates).float()
    return candidate_weights @ final_state


def _example_loss(
    torch: Any,
    decoder: Any,
    lm_head: Any,
    example: CompiledTrainingExample,
    device: str,
    config: TrainConfig,
) -> tuple[Any, Any]:
    if example.hard_index is None and example.teacher_probs is None:
        raise ValueError(f"{example.sample_id}: hard_label and/or target_dist is required")
    logits = _candidate_logits(
        torch,
        decoder,
        lm_head,
        example.input_ids,
        example.candidate_ids,
        device,
    )
    loss = candidate_decision_loss_torch(
        logits,
        hard_index=example.hard_index,
        teacher_probs=example.teacher_probs,
        alpha_kl=config.alpha_kl,
        lambda_brier=config.lambda_brier,
    )

    if (
        config.order_kl_weight > 0
        and example.perm_input_ids is not None
        and example.perm_candidate_ids is not None
        and example.perm_indices is not None
    ):
        perm_logits = _candidate_logits(
            torch,
            decoder,
            lm_head,
            example.perm_input_ids,
            example.perm_candidate_ids,
            device,
        )
        loss = loss + config.order_kl_weight * order_consistency_kl_torch(
            logits,
            perm_logits,
            example.perm_indices,
        )
    return loss, logits


def _classification_metrics(rows: list[tuple[list[float], int]]) -> dict[str, float | None]:
    if not rows:
        return {"accuracy": None, "ece": None, "brier": None}
    correct: list[bool] = []
    confidence: list[float] = []
    brier_total = 0.0
    for probabilities, label in rows:
        predicted = int(np.argmax(probabilities))
        correct.append(predicted == label)
        confidence.append(float(max(probabilities)))
        brier_total += sum(
            (probability - (1.0 if index == label else 0.0)) ** 2
            for index, probability in enumerate(probabilities)
        )

    n_bins = 15
    correct_array = np.asarray(correct, dtype=bool)
    confidence_array = np.asarray(confidence, dtype=np.float64)
    bin_ids = np.minimum((confidence_array * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        selected = bin_ids == bin_id
        if np.any(selected):
            ece += (float(selected.sum()) / len(rows)) * abs(
                float(correct_array[selected].mean()) - float(confidence_array[selected].mean())
            )
    return {
        "accuracy": float(correct_array.mean()),
        "ece": float(ece),
        "brier": float(brier_total / len(rows)),
    }


def _validate(
    torch: Any,
    model: Any,
    decoder: Any,
    lm_head: Any,
    dataset: DecisionTrainDataset,
    device: str,
    config: TrainConfig,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    rows: list[tuple[list[float], int]] = []
    with torch.no_grad():
        for example in dataset:
            if example.hard_index is None and example.teacher_probs is None:
                continue
            loss, logits = _example_loss(torch, decoder, lm_head, example, device, config)
            losses.append(float(loss.detach().cpu()))
            if example.hard_index is not None:
                probabilities = torch.softmax(logits.detach().float(), dim=0).cpu().tolist()
                rows.append((probabilities, example.hard_index))
    if was_training:
        model.train()

    metrics = _classification_metrics(rows)
    return {
        "loss": float(sum(losses) / len(losses)) if losses else None,
        "accuracy": metrics["accuracy"],
        "ece": metrics["ece"],
        "brier": metrics["brier"],
        "count": len(rows),
    }


def _composite_score(metrics: dict[str, Any]) -> float:
    accuracy = metrics.get("accuracy")
    ece = metrics.get("ece")
    if accuracy is not None and ece is not None:
        return float(accuracy) - 0.5 * float(ece)
    loss = metrics.get("loss")
    return -float(loss) if loss is not None else float("-inf")


def _copy_adapter_state(model: Any, get_peft_model_state_dict: Any) -> dict[str, Any]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in get_peft_model_state_dict(model).items()
    }


def train_local(config: TrainConfig) -> dict[str, Any]:
    """Train a candidate-logit decision adapter and return the run summary."""

    if config.epochs <= 0:
        raise ValueError("epochs must be positive")
    if config.batch_size <= 0 or config.grad_accum <= 0:
        raise ValueError("batch_size and grad_accum must be positive")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    random.seed(config.seed)
    np.random.seed(config.seed)
    started = time.perf_counter()
    model, tokenizer, torch, device = _load_model_and_tokenizer(config)
    torch.manual_seed(config.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.reset_peak_memory_stats()

    target_modules: list[str] = []
    get_peft_model_state_dict = None
    set_peft_model_state_dict = None
    if config.use_lora:
        try:
            from peft import LoraConfig, get_peft_model
            from peft import get_peft_model_state_dict as _get_peft_state
            from peft import set_peft_model_state_dict as _set_peft_state
        except ImportError as exc:
            raise RuntimeError("LoRA training requires the optional peft dependency") from exc

        get_peft_model_state_dict = _get_peft_state
        set_peft_model_state_dict = _set_peft_state
        target_modules = discover_text_linear_targets(model, torch)
        for parameter in model.parameters():
            parameter.requires_grad = False
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    else:
        for parameter in model.parameters():
            parameter.requires_grad = True

    decoder = extract_decoder(model)
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError("model does not expose output embeddings / lm_head")
    _set_use_cache_false(model, decoder)
    if config.gradient_checkpointing:
        _enable_gradient_checkpointing(model, decoder)

    hook_handles = []
    if config.attention_mode == "bidirectional_prompt":
        hook_handles = register_bidirectional_prompt_hooks(decoder, torch)

    train_samples = load_jsonl(config.train_dataset)
    val_samples = load_jsonl(config.val_dataset) if config.val_dataset is not None else train_samples
    train_dataset = DecisionTrainDataset(
        train_samples,
        tokenizer,
        layout=config.layout,
        repeat_mode=config.repeat_mode,
        max_row_tokens=config.max_row_tokens,
        twice_max_tokens=config.twice_max_tokens,
        permute_choices=config.permute_choices,
        include_order_pair=config.order_kl_weight > 0,
        seed=config.seed,
    )
    val_dataset = DecisionTrainDataset(
        val_samples,
        tokenizer,
        layout=config.layout,
        repeat_mode=config.repeat_mode,
        max_row_tokens=config.max_row_tokens,
        twice_max_tokens=config.twice_max_tokens,
        permute_choices=False,
        include_order_pair=False,
        seed=config.seed,
    )
    if len(train_dataset) == 0:
        raise ValueError("no train examples remain after max_row_tokens filtering")
    if len(val_dataset) == 0:
        raise ValueError("no validation examples remain after max_row_tokens filtering")

    from torch.utils.data import DataLoader

    def identity_collate(batch: list[CompiledTrainingExample]) -> list[CompiledTrainingExample]:
        return batch

    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=identity_collate,
    )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("no trainable parameters found")
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    microbatches_per_epoch = math.ceil(len(train_dataset) / config.batch_size)
    updates_per_epoch = math.ceil(microbatches_per_epoch / config.grad_accum)
    total_updates = updates_per_epoch * config.epochs
    if config.max_steps is not None:
        total_updates = min(total_updates, config.max_steps)
    total_updates = max(1, total_updates)
    warmup_steps = config.warmup_steps
    if warmup_steps is None:
        warmup_steps = int(total_updates * config.warmup_ratio)
    warmup_steps = max(0, warmup_steps)

    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        remaining = max(1, total_updates - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / remaining))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    validation_history: list[dict[str, Any]] = []
    train_losses: list[dict[str, float | int]] = []
    best_validation: dict[str, Any] | None = None
    best_score = float("-inf")
    best_state: dict[str, Any] | None = None

    def snapshot_state() -> dict[str, Any]:
        if config.use_lora:
            assert get_peft_model_state_dict is not None
            return _copy_adapter_state(model, get_peft_model_state_dict)
        return {
            name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
        }

    def run_validation(epoch: int, step: int, reason: str) -> None:
        nonlocal best_validation, best_score, best_state
        metrics = _validate(torch, model, decoder, lm_head, val_dataset, device, config)
        metrics.update({"epoch": epoch, "step": step, "reason": reason})
        score = _composite_score(metrics)
        metrics["selection_score"] = score
        validation_history.append(metrics)
        if score > best_score:
            best_score = score
            best_validation = dict(metrics)
            best_state = snapshot_state()

    model.train()
    global_step = 0
    stop_training = False
    for epoch in range(config.epochs):
        if stop_training:
            break
        train_dataset.set_epoch(epoch)
        pending_microbatches = 0
        scaled_loss_sum = 0.0
        for batch in loader:
            losses = []
            for example in batch:
                loss, _logits = _example_loss(
                    torch,
                    decoder,
                    lm_head,
                    example,
                    device,
                    config,
                )
                losses.append(loss)
            batch_loss = torch.stack(losses).mean() / config.grad_accum
            batch_loss.backward()
            pending_microbatches += 1
            scaled_loss_sum += float(batch_loss.detach().cpu())

            should_step = pending_microbatches >= config.grad_accum
            if should_step:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                mean_loss = scaled_loss_sum * config.grad_accum / pending_microbatches
                train_losses.append({"step": global_step, "loss": mean_loss})
                pending_microbatches = 0
                scaled_loss_sum = 0.0
                if config.eval_every_steps and global_step % config.eval_every_steps == 0:
                    run_validation(epoch, global_step, "eval_every_steps")
                if config.max_steps is not None and global_step >= config.max_steps:
                    stop_training = True
                    break

        if pending_microbatches and not stop_training:
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            mean_loss = scaled_loss_sum * config.grad_accum / pending_microbatches
            train_losses.append({"step": global_step, "loss": mean_loss})
        if stop_training:
            break
        run_validation(epoch, global_step, "epoch_end")

    if not validation_history:
        run_validation(config.epochs - 1, global_step, "final")

    if best_state is not None:
        if config.use_lora:
            assert set_peft_model_state_dict is not None
            set_peft_model_state_dict(model, best_state)
        else:
            model.load_state_dict(best_state)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    if config.use_lora:
        model.save_pretrained(adapter_dir)

    peak_vram_mb = 0.0
    if device.startswith("cuda"):
        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    wall_time_seconds = float(time.perf_counter() - started)

    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    non_lora_trainable_count = 0
    if config.use_lora:
        non_lora_trainable_count = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and "lora_" not in name.lower()
        )

    merged_saved = False
    if config.save_merged:
        merged_dir = output_dir / "merged"
        merged_model = model.merge_and_unload() if config.use_lora else model
        merged_model.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        merged_saved = True

    for handle in hook_handles:
        handle.remove()

    summary = {
        "config": _json_safe(asdict(config)),
        "device": device,
        "attention_mode": config.attention_mode,
        "train_examples": len(train_dataset),
        "validation_examples": len(val_dataset),
        "skipped_train_overflow": train_dataset.skipped_overflow,
        "skipped_validation_overflow": val_dataset.skipped_overflow,
        "lora_target_modules": target_modules,
        "trainable_parameter_count": trainable_count,
        "non_lora_trainable_parameter_count": non_lora_trainable_count,
        "optimizer_steps": global_step,
        "train_losses": train_losses,
        "validation_history": validation_history,
        "best_validation": best_validation,
        "peak_vram_mb": peak_vram_mb,
        "wall_time_seconds": wall_time_seconds,
        "adapter_path": str(adapter_dir) if config.use_lora else None,
        "merged_path": str(output_dir / "merged") if merged_saved else None,
    }
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(_json_safe(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Jev candidate-logit LoRA adapter locally")
    parser.add_argument("--train-dataset", required=True)
    parser.add_argument("--val-dataset", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B", dest="model_name_or_path")
    parser.add_argument(
        "--attention-mode",
        choices=["causal", "bidirectional_prompt"],
        default="causal",
    )
    parser.add_argument("--layout", choices=["header", "decider"], default="header")
    parser.add_argument("--repeat-mode", choices=["auto", "never", "always"], default="auto")
    parser.add_argument("--max-row-tokens", type=int, default=4096)
    parser.add_argument("--twice-max-tokens", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--alpha-kl", type=float, default=0.5)
    parser.add_argument("--lambda-brier", type=float, default=0.25)
    parser.add_argument("--order-kl-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--eval-every-steps", type=int, default=None)
    parser.add_argument("--save-merged", action="store_true")
    parser.add_argument("--full-parameter", action="store_true")
    parser.add_argument("--no-permute-choices", dest="permute_choices", action="store_false")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.set_defaults(permute_choices=True, gradient_checkpointing=True)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    config = TrainConfig(
        train_dataset=args.train_dataset,
        val_dataset=args.val_dataset,
        output_dir=args.output_dir,
        model_name_or_path=args.model_name_or_path,
        attention_mode=args.attention_mode,
        layout=args.layout,
        repeat_mode=args.repeat_mode,
        max_row_tokens=args.max_row_tokens,
        twice_max_tokens=args.twice_max_tokens,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        alpha_kl=args.alpha_kl,
        lambda_brier=args.lambda_brier,
        order_kl_weight=args.order_kl_weight,
        permute_choices=args.permute_choices,
        seed=args.seed,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_lora=not args.full_parameter,
        device=args.device,
        dtype=args.dtype,
        eval_every_steps=args.eval_every_steps,
        save_merged=args.save_merged,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    summary = train_local(config)
    print(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
