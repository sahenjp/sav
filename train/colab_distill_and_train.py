"""Colab A100/L4 pipeline: Piccolo-4B soft-label distillation + full-parameter Qwen3.5-0.8B SFT + RLCD.

Stages:
1. Optional teacher soft-label distillation using ``agentscope-ai/Piccolo-4B`` (bidirectional prompt
   mode) with an agreement guard so mistaken teacher predictions never override authoritative
   ground-truth safety/NSFW/Japanese hard labels.
2. Full-parameter BF16 Mode-A (Causal + header + flex_twice) training of ``Qwen/Qwen3.5-0.8B``
   (vision tower frozen) with candidate-logit CE + teacher KL + Brier + order-consistency KL +
   anti-overconfidence logit L2.
3. Stage-2 RLCD calibration polish focused on ordinal ``score``, benign hard negatives, Japanese,
   agent harness, safety/NSFW, and hard reasoning, with a general reasoning/routing anchor.
4. Per-primitive temperature calibration on held-out ``val.jsonl`` written to ``calibration.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import defaultdict
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from data.schema import DecisionSample, load_jsonl, save_jsonl
from sav.engine.torch_engine import TorchDecisionEngine
from sav.layout import render_question
from train.dataset import (
    CompiledTrainingExample,
    DecisionTrainDataset,
    hard_label_index,
    sample_to_request,
)
from train.loss import candidate_decision_loss_torch, order_consistency_kl_torch
from train.train_local import (
    LINEAR_TARGET_SUFFIXES,
    VISION_NAME_MARKERS,
    _classification_metrics,
    _set_use_cache_false,
    discover_text_linear_targets,
    extract_decoder,
)


def _save_jsonl_atomic(path: Path, samples: list[DecisionSample]) -> None:
    """Write JSONL through a temporary sibling file before atomically replacing the target."""

    tmp_path = path.with_name(path.name + ".tmp")
    save_jsonl(tmp_path, samples)
    tmp_path.replace(path)


def _select_distill_indices(
    samples: list[DecisionSample], max_distill: int, seed: int
) -> list[int]:
    """Prioritize hard-reasoning rows, then round-robin the remaining slices."""

    eligible_idx = [i for i, sample in enumerate(samples) if sample.target_dist is None]
    rng = random.Random(seed)
    hard_indices = [
        i for i in eligible_idx if samples[i].source.startswith("hard_reasoning")
    ]
    rng.shuffle(hard_indices)
    chosen_idx = hard_indices[:max_distill]
    if len(chosen_idx) >= max_distill:
        return chosen_idx

    hard_set = set(hard_indices)
    by_slice: dict[str, list[int]] = defaultdict(list)
    for idx in eligible_idx:
        if idx not in hard_set:
            by_slice[samples[idx].slice].append(idx)
    for indices in by_slice.values():
        rng.shuffle(indices)

    while len(chosen_idx) < max_distill:
        progressed = False
        for slice_name in sorted(by_slice):
            indices = by_slice[slice_name]
            if not indices:
                continue
            chosen_idx.append(indices.pop(0))
            progressed = True
            if len(chosen_idx) >= max_distill:
                break
        if not progressed:
            break
    return chosen_idx


def _deterministic_balanced_subset(
    samples: list[DecisionSample], max_count: int, seed: int
) -> list[DecisionSample]:
    """Take a deterministic slice-balanced subset for small pilot runs."""

    if max_count <= 0 or len(samples) <= max_count:
        return list(samples)
    rng = random.Random(seed)
    by_slice: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        by_slice[sample.slice].append(index)
    for indices in by_slice.values():
        rng.shuffle(indices)

    chosen: list[int] = []
    while len(chosen) < max_count:
        progressed = False
        for slice_name in sorted(by_slice):
            indices = by_slice[slice_name]
            if not indices:
                continue
            chosen.append(indices.pop(0))
            progressed = True
            if len(chosen) >= max_count:
                break
        if not progressed:
            break
    return [samples[index] for index in chosen]


def distill_with_teacher(
    samples: list[DecisionSample],
    *,
    teacher_model: str,
    max_distill: int,
    device: str,
    seed: int,
    out_path: Path,
    max_row_tokens: int = 3584,
    twice_max_tokens: int = 1536,
    checkpoint_every: int = 2000,
) -> tuple[list[DecisionSample], dict[str, Any]]:
    """Run single-forward bidirectional teacher scoring with agreement guard."""

    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    t0 = time.perf_counter()
    print(f"[distill] Loading teacher {teacher_model} on {device} (bidirectional_prompt)...", flush=True)
    engine = TorchDecisionEngine(
        teacher_model,
        attention_mode="bidirectional_prompt",
        device=device,
        dtype="bfloat16" if device.startswith("cuda") else "float32",
        max_row_tokens=max_row_tokens,
        twice_max_tokens=twice_max_tokens,
    )

    chosen_idx = _select_distill_indices(samples, max_distill, seed)

    enriched = [s.model_copy(deep=True) for s in samples]
    attempted = 0
    agreed = 0
    disagreed = 0
    skipped = 0

    try:
        for n, idx in enumerate(chosen_idx, start=1):
            sample = enriched[idx]
            try:
                req = sample_to_request(sample)
                _, _, option_keys, _ = render_question(req.questions["q"])
                hard_idx = hard_label_index(sample, option_keys)
                ans = engine.decide(req).answers["q"]
                probs = [float(ans.probabilities[key]) for key in option_keys]
                total = sum(probs)
                if total <= 0 or not all(math.isfinite(p) for p in probs):
                    skipped += 1
                else:
                    probs = [p / total for p in probs]
                    attempted += 1
                    pred_idx = int(np.argmax(probs))
                    if hard_idx is None or pred_idx == hard_idx:
                        sample.target_dist = [round(p, 6) for p in probs]
                        # Ensure exact sum == 1.0
                        diff = 1.0 - sum(sample.target_dist)
                        sample.target_dist[pred_idx] = round(sample.target_dist[pred_idx] + diff, 6)
                        agreed += 1
                    else:
                        disagreed += 1
            except ValueError:  # Unrepresentable supervision or a row over the layout limit
                skipped += 1

            if n % checkpoint_every == 0:
                _save_jsonl_atomic(out_path, enriched)

            if n % 1000 == 0 or n == len(chosen_idx):
                elapsed = time.perf_counter() - t0
                print(
                    f"[distill] {n}/{len(chosen_idx)} ({n/max(elapsed,1e-6):.1f} ex/s) "
                    f"agreed={agreed} disagreed={disagreed} skipped={skipped}",
                    flush=True,
                )
    finally:
        engine.close()
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _save_jsonl_atomic(out_path, enriched)
    stats = {
        "teacher_model": teacher_model,
        "requested": len(chosen_idx),
        "attempted": attempted,
        "agreed_soft_attached": agreed,
        "disagreed_kept_hard": disagreed,
        "skipped": skipped,
        "agreement_rate": round(agreed / max(1, attempted), 4),
        "wall_time_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[distill] DONE: {json.dumps(stats)}", flush=True)
    return enriched, stats


def _last_hidden_state(outputs: Any) -> torch.Tensor:
    hidden = getattr(outputs, "last_hidden_state", None)
    if hidden is not None:
        return hidden
    if isinstance(outputs, (tuple, list)) and outputs:
        return outputs[0]
    raise RuntimeError("decoder output did not contain last_hidden_state")


def _valid_pad_token_id(candidates: list[Any], vocab_size: int) -> int:
    """Choose a filler token that is guaranteed to be inside the embedding matrix."""

    for candidate in candidates:
        if candidate is None:
            continue
        try:
            token_id = int(candidate)
        except (TypeError, ValueError):
            continue
        if 0 <= token_id < vocab_size:
            return token_id
    return 0


def _forward_candidate_logits(
    decoder: Any,
    lm_head: Any,
    input_ids: list[int],
    candidate_ids: list[int],
    device: str,
) -> torch.Tensor:
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    outputs = decoder(input_ids=ids, attention_mask=None, use_cache=False)
    hidden = _last_hidden_state(outputs)
    final_state = hidden[0, -1].float()
    cands = torch.tensor(candidate_ids, dtype=torch.long, device=device)
    weights = lm_head.weight.index_select(0, cands).float()
    return weights @ final_state


def _forward_candidate_logits_batch(
    decoder: Any,
    lm_head: Any,
    input_ids_list: list[list[int]],
    candidate_ids_list: list[list[int]],
    device: str,
    pad_token_id: int,
) -> list[torch.Tensor]:
    """Run one right-padded causal forward and extract each row's final-position logits.

    Causal attention prevents right-padded suffix tokens from affecting the real tokens,
    so no attention mask is needed for correctness. Padding only aligns the batch tensor.
    """

    if len(input_ids_list) != len(candidate_ids_list):
        raise ValueError("input_ids_list and candidate_ids_list must have the same length")
    if not input_ids_list:
        return []
    if len(input_ids_list) == 1:
        return [
            _forward_candidate_logits(
                decoder, lm_head, input_ids_list[0], candidate_ids_list[0], device
            )
        ]
    if any(len(ids) == 0 for ids in input_ids_list):
        raise ValueError("input_ids rows must not be empty")
    if not 0 <= int(pad_token_id) < int(lm_head.weight.shape[0]):
        raise ValueError("pad_token_id is outside the model embedding vocabulary")

    max_len = max(len(ids) for ids in input_ids_list)
    padded = torch.full(
        (len(input_ids_list), max_len),
        int(pad_token_id),
        dtype=torch.long,
        device=device,
    )
    for row, ids in enumerate(input_ids_list):
        padded[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    outputs = decoder(input_ids=padded, attention_mask=None, use_cache=False)
    hidden = _last_hidden_state(outputs)
    logits_rows: list[torch.Tensor] = []
    for row, (ids, candidate_ids) in enumerate(zip(input_ids_list, candidate_ids_list, strict=True)):
        final_state = hidden[row, len(ids) - 1].float()
        cands = torch.tensor(candidate_ids, dtype=torch.long, device=device)
        weights = lm_head.weight.index_select(0, cands).float()
        logits_rows.append(weights @ final_state)
    return logits_rows


def _verify_causal_batch_parity(
    decoder: Any,
    lm_head: Any,
    examples: list[CompiledTrainingExample],
    device: str,
    pad_token_id: int,
    dtype: Any,
) -> tuple[bool, float]:
    """Compare single-row and right-padded batched logits on up to four varied lengths."""

    by_length: dict[int, list[CompiledTrainingExample]] = defaultdict(list)
    for example in examples:
        if example.input_ids and example.candidate_ids:
            by_length[len(example.input_ids)].append(example)

    selected: list[CompiledTrainingExample] = []
    while len(selected) < 4:
        progressed = False
        for length in sorted(by_length):
            if by_length[length]:
                selected.append(by_length[length].pop(0))
                progressed = True
                if len(selected) >= 4:
                    break
        if not progressed:
            break
    if len(selected) < 2:
        return True, 0.0

    was_training = bool(getattr(decoder, "training", False))
    try:
        if hasattr(decoder, "eval"):
            decoder.eval()
        with torch.inference_mode():
            single_logits = [
                _forward_candidate_logits(
                    decoder, lm_head, ex.input_ids, ex.candidate_ids, device
                )
                for ex in selected
            ]
            batched_logits = _forward_candidate_logits_batch(
                decoder,
                lm_head,
                [ex.input_ids for ex in selected],
                [ex.candidate_ids for ex in selected],
                device,
                pad_token_id,
            )
        max_abs_diff = 0.0
        max_prob_diff = 0.0
        for single, batched in zip(single_logits, batched_logits, strict=True):
            if tuple(single.shape) != tuple(batched.shape):
                return False, float("inf")
            max_abs_diff = max(
                max_abs_diff, float((single - batched).abs().max().detach().cpu())
            )
            max_prob_diff = max(
                max_prob_diff,
                float(
                    (torch.softmax(single, dim=0) - torch.softmax(batched, dim=0))
                    .abs()
                    .max()
                    .detach()
                    .cpu()
                ),
            )
    except Exception:  # noqa: BLE001 - batching is optional; callers fall back to row-wise inference
        return False, float("inf")
    finally:
        if hasattr(decoder, "train"):
            decoder.train(was_training)

    half_precision = dtype in (torch.bfloat16, torch.float16) or str(dtype) in {
        "torch.bfloat16",
        "torch.float16",
        "bfloat16",
        "float16",
    }
    if half_precision:
        return (max_abs_diff <= 0.25 and max_prob_diff <= 0.02), max_abs_diff
    return max_abs_diff <= 1e-4, max_abs_diff


def _evaluate_val(
    model: Any,
    decoder: Any,
    lm_head: Any,
    val_dataset: DecisionTrainDataset,
    device: str,
    eval_batch_size: int = 1,
    max_batch_tokens: int = 0,
) -> tuple[dict[str, Any], list[tuple[str, list[float], int]]]:
    model.eval()
    rows_all: list[tuple[list[float], int]] = []
    raw_logits_by_kind: list[tuple[str, list[float], int]] = []
    per_slice: dict[str, list[tuple[list[float], int]]] = {}
    per_kind: dict[str, list[tuple[list[float], int]]] = {}

    def record(example: CompiledTrainingExample, logits: torch.Tensor) -> None:
        assert example.hard_index is not None
        probs = torch.softmax(logits, dim=0).cpu().tolist()
        rows_all.append((probs, example.hard_index))
        raw_logits_by_kind.append((example.kind, logits.cpu().tolist(), example.hard_index))
        per_slice.setdefault(example.slice, []).append((probs, example.hard_index))
        per_kind.setdefault(example.kind, []).append((probs, example.hard_index))

    valid_indices = [
        index
        for index, example in enumerate(val_dataset.examples)
        if example.hard_index is not None
    ]
    eval_batch_size = max(1, int(eval_batch_size))
    if eval_batch_size > 1:
        valid_indices.sort(
            key=lambda index: (len(val_dataset.examples[index].input_ids), index)
        )

    pad_token_id = _valid_pad_token_id(
        [getattr(getattr(decoder, "config", None), "pad_token_id", None)],
        int(lm_head.weight.shape[0]),
    )

    with torch.inference_mode():
        for start in range(0, len(valid_indices), eval_batch_size):
            indices = valid_indices[start : start + eval_batch_size]
            candidate_examples = [val_dataset[index] for index in indices]
            example_groups = _split_by_token_budget(
                candidate_examples,
                [len(example.input_ids) for example in candidate_examples],
                max_batch_tokens,
            )
            for examples in example_groups:
                if eval_batch_size == 1:
                    logits_rows = [
                        _forward_candidate_logits(
                            decoder,
                            lm_head,
                            examples[0].input_ids,
                            examples[0].candidate_ids,
                            device,
                        )
                    ]
                else:
                    logits_rows = _forward_candidate_logits_batch(
                        decoder,
                        lm_head,
                        [example.input_ids for example in examples],
                        [example.candidate_ids for example in examples],
                        device,
                        int(pad_token_id),
                    )
                for example, logits in zip(examples, logits_rows, strict=True):
                    record(example, logits)

    model.train()
    return (
        {
            "count": len(rows_all),
            "overall": _classification_metrics(rows_all),
            "by_slice": {k: _classification_metrics(v) for k, v in sorted(per_slice.items())},
            "by_type": {k: _classification_metrics(v) for k, v in sorted(per_kind.items())},
        },
        raw_logits_by_kind,
    )


def _fit_temperatures(raw_records: list[tuple[str, list[float], int]]) -> dict[str, float]:
    temps: dict[str, float] = {}
    for kind in ("noul", "choice", "score"):
        subset = [
            (np.asarray(logits, dtype=np.float64), y) for k, logits, y in raw_records if k == kind
        ]
        if len(subset) < 15:
            temps[kind] = 1.0
            continue

        def nll(temp: float, items: list[tuple[np.ndarray, int]] = subset) -> float:
            total = 0.0
            for logits, y in items:
                scaled = logits / temp
                scaled -= scaled.max()
                log_probs = scaled - math.log(float(np.exp(scaled).sum()))
                total -= float(log_probs[y])
            return total / len(items)

        res = minimize_scalar(nll, bounds=(0.5, 2.5), method="bounded")
        temps[kind] = round(float(res.x), 4)
    return temps


def _calibrated_metrics(
    raw_records: list[tuple[str, list[float], int]],
    temps: dict[str, float],
) -> dict[str, Any]:
    rows: list[tuple[list[float], int]] = []
    for kind, logits, y in raw_records:
        t = temps.get(kind, 1.0)
        arr = np.asarray(logits, dtype=np.float64) / t
        arr -= arr.max()
        exp = np.exp(arr)
        rows.append(((exp / exp.sum()).tolist(), y))
    return _classification_metrics(rows)


def _build_rlcd_polish_subset(
    samples: list[DecisionSample], seed: int, max_samples: int = 0
) -> list[DecisionSample]:
    rng = random.Random(seed)
    core = [
        s
        for s in samples
        if (
            s.type == "score"
            or s.is_hard_negative
            or s.source.startswith("hard_reasoning")
            or s.slice in {"ja_core", "agent_harness", "safety_malicious", "nsfw_moderation"}
        )
    ]
    core_ids = {s.id for s in core}
    anchor = [
        s
        for s in samples
        if s.slice in {"general_reasoning_nli", "routing_workflow"} and s.id not in core_ids
    ]
    rng.shuffle(core)
    rng.shuffle(anchor)
    n_anchor = min(len(anchor), max(1500, int(len(core) * 0.45)))
    combined = core + anchor[:n_anchor]
    rng.shuffle(combined)
    if max_samples > 0:
        return _deterministic_balanced_subset(combined, max_samples, seed + 17)
    return combined


def _split_by_token_budget(
    items: list[Any], lengths: list[int], max_batch_tokens: int
) -> list[list[Any]]:
    """Split items so batch_rows * max_row_len fits the token budget when possible."""

    if len(items) != len(lengths):
        raise ValueError("items and lengths must have the same length")
    if max_batch_tokens <= 0:
        return [list(items)] if items else []

    batches: list[list[Any]] = []
    current: list[Any] = []
    current_max_len = 0
    for item, length in zip(items, lengths, strict=True):
        row_len = max(1, int(length))
        if current:
            prospective_max_len = max(current_max_len, row_len)
            if (len(current) + 1) * prospective_max_len > max_batch_tokens:
                batches.append(current)
                current = []
                current_max_len = 0
        current.append(item)
        current_max_len = max(current_max_len, row_len)
    if current:
        batches.append(current)
    return batches


def _forward_order_perm_logits(
    decoder: Any,
    lm_head: Any,
    examples: list[Any],
    order_positions: list[int],
    device: str,
    pad_token_id: int,
    max_batch_tokens: int = 0,
) -> list[torch.Tensor]:
    """Forward order-permuted rows in token-budgeted sub-batches."""

    if not order_positions:
        return []
    lengths = []
    for position in order_positions:
        perm_input_ids = examples[position].perm_input_ids
        if perm_input_ids is None:
            raise ValueError("order-permuted row is missing perm_input_ids")
        lengths.append(len(perm_input_ids))

    perm_logits_rows: list[torch.Tensor] = []
    position_groups = _split_by_token_budget(order_positions, lengths, max_batch_tokens)
    for positions in position_groups:
        perm_logits_rows.extend(
            _forward_candidate_logits_batch(
                decoder,
                lm_head,
                [examples[position].perm_input_ids for position in positions],
                [examples[position].perm_candidate_ids for position in positions],
                device,
                int(pad_token_id),
            )
        )
    return perm_logits_rows


def _length_bucketed_microbatches(
    train_dataset: DecisionTrainDataset,
    micro_batch_size: int,
    seed: str,
    max_batch_tokens: int = 0,
) -> list[list[int]]:
    """Sort by length in large buckets, then locally shuffle exact-size micro-batches."""

    indices = sorted(
        range(len(train_dataset)),
        key=lambda index: (len(train_dataset.examples[index].input_ids), index),
    )
    rng = random.Random(seed)
    bucket_size = micro_batch_size * 16
    microbatches: list[list[int]] = []
    for bucket_start in range(0, len(indices), bucket_size):
        bucket = indices[bucket_start : bucket_start + bucket_size]
        rng.shuffle(bucket)
        for start in range(0, len(bucket), micro_batch_size):
            microbatch = bucket[start : start + micro_batch_size]
            if not microbatch:
                continue
            lengths = [
                len(train_dataset.examples[index].input_ids) for index in microbatch
            ]
            microbatches.extend(_split_by_token_budget(microbatch, lengths, max_batch_tokens))
    rng.shuffle(microbatches)
    return microbatches


def _build_optimizer(
    trainable: list[torch.nn.Parameter],
    *,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    device: str,
) -> Any:
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            trainable,
            lr=lr,
            weight_decay=weight_decay,
            fused=(device.startswith("cuda") and torch.cuda.is_available()),
        )
    if optimizer_name == "paged_adamw_8bit":
        if not device.startswith("cuda"):
            raise ValueError("paged_adamw_8bit requires a CUDA device")
        try:
            import bitsandbytes
        except ImportError as exc:
            raise RuntimeError(
                "--optimizer paged_adamw_8bit requires bitsandbytes; "
                "install bitsandbytes or use --optimizer adamw"
            ) from exc
        return bitsandbytes.optim.PagedAdamW8bit(
            trainable,
            lr=lr,
            weight_decay=weight_decay,
        )
    raise ValueError(f"unsupported optimizer: {optimizer_name}")


def _is_peft_model(model: Any) -> bool:
    return all(
        hasattr(model, attribute)
        for attribute in ("merge_adapter", "unmerge_adapter", "get_base_model")
    )


def _clean_merged_peft_state_dict(base_model: Any) -> dict[str, torch.Tensor]:
    """Return base-model weights without adapter parameters or PEFT ``base_layer`` prefixes."""

    clean_state_dict: dict[str, torch.Tensor] = {}
    cpu_copies: dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], torch.Tensor] = {}
    for key, tensor in base_model.state_dict().items():
        if (
            ".lora_" in key
            or ".modules_to_save" in key
            or key.startswith(("lora_", "modules_to_save"))
        ):
            continue
        clean_key = key.replace(".base_layer.", ".")
        if clean_key in clean_state_dict:
            raise RuntimeError(f"duplicate checkpoint key after cleaning PEFT prefixes: {clean_key}")
        copy_key = (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
        if copy_key not in cpu_copies:
            cpu_copies[copy_key] = tensor.detach().cpu()
        clean_state_dict[clean_key] = cpu_copies[copy_key]
    if not clean_state_dict:
        raise RuntimeError("merged PEFT checkpoint state dict is empty")
    return clean_state_dict


def _verify_standalone_checkpoint_loads(best_dir: Path) -> None:
    """Verify the checkpoint through the same plain AutoModel classes used after training."""

    config = AutoConfig.from_pretrained(best_dir)
    model_cls = (
        AutoModelForImageTextToText
        if getattr(config, "model_type", None) == "qwen3_5"
        else AutoModelForCausalLM
    )
    try:
        try:
            probe = model_cls.from_pretrained(best_dir, device_map="meta", use_kernels=False)
        except TypeError:
            probe = model_cls.from_pretrained(best_dir, device_map="meta")
    except Exception as exc:
        raise RuntimeError(f"standalone checkpoint failed plain AutoModel load verification: {best_dir}") from exc
    del probe


def _save_standalone_checkpoint(model: Any, best_dir: Path, tokenizer: Any) -> None:
    """Save a plain merged checkpoint while preserving live PEFT training state."""

    best_dir.mkdir(parents=True, exist_ok=True)
    if not _is_peft_model(model):
        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)
        return

    merged = False
    try:
        model.merge_adapter()
        merged = True
        base_model = model.get_base_model()
        clean_state_dict = _clean_merged_peft_state_dict(base_model)
        base_model.save_pretrained(best_dir, state_dict=clean_state_dict)
        tokenizer.save_pretrained(best_dir)
    finally:
        if merged:
            model.unmerge_adapter()

    if (best_dir / "adapter_config.json").exists():
        raise RuntimeError(f"PEFT adapter config was unexpectedly written to standalone checkpoint: {best_dir}")
    _verify_standalone_checkpoint_loads(best_dir)


_QUANTIZED_LINEAR_TYPE_NAMES = {"Linear4bit", "Linear8bitLt"}


def _is_lora_target_linear(module: Any) -> bool:
    return isinstance(module, torch.nn.Linear) or type(module).__name__ in _QUANTIZED_LINEAR_TYPE_NAMES


def _find_lora_targets(model: Any) -> list[str]:
    """Find decoder linear-module names, including bitsandbytes quantized linears."""

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    targets: list[str] = []
    for name, module in base.named_modules():
        lowered = name.lower()
        if any(marker in lowered for marker in VISION_NAME_MARKERS):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in LINEAR_TARGET_SUFFIXES and _is_lora_target_linear(module):
            targets.append(name)
    if not targets:
        raise RuntimeError("no supported text-decoder linear projection modules found for LoRA")
    return sorted(targets)


def _save_qlora_adapter_checkpoint(
    model: Any, best_dir: Path, tokenizer: Any, meta: dict[str, Any]
) -> None:
    """Save only the PEFT adapter (never merged into 4-bit weights) plus tokenizer and metadata."""

    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    (best_dir / "qlora_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    missing = [
        name
        for name in ("adapter_model.safetensors", "adapter_config.json")
        if not (best_dir / name).exists()
    ]
    if missing:
        raise RuntimeError(f"QLoRA adapter save incomplete at {best_dir}: missing {missing}")


def _load_qlora_adapter_state(model: Any, best_dir: Path) -> None:
    """Restore saved PEFT adapter weights onto the live quantized base model."""

    try:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("QLoRA adapter reload requires peft and safetensors") from exc

    adapter_path = best_dir / "adapter_model.safetensors"
    if not adapter_path.exists():
        raise RuntimeError(f"missing QLoRA adapter checkpoint: {adapter_path}")
    load_result = set_peft_model_state_dict(model, load_file(adapter_path))
    unexpected = list(getattr(load_result, "unexpected_keys", None) or [])
    missing_lora = [
        key for key in (getattr(load_result, "missing_keys", None) or []) if "lora_" in key
    ]
    if unexpected or missing_lora:
        raise RuntimeError(
            "QLoRA adapter state dict mismatch: "
            f"unexpected={unexpected[:5]} missing_lora={missing_lora[:5]}"
        )


def _anchor_kl_loss(
    student_logits: torch.Tensor,
    base_logits: torch.Tensor,
    *,
    hard_index: int | None = None,
    mode: str = "all",
) -> torch.Tensor:
    """KL(base || student) anchor against the no-adapter base model distribution."""

    if mode not in ("all", "correct_only"):
        raise ValueError(f"unsupported anchor KL mode: {mode}")
    detached_base = base_logits.detach().float()
    p_ref = torch.softmax(detached_base, dim=0)
    log_p_ref = torch.log_softmax(detached_base, dim=0)
    log_p_stu = torch.log_softmax(student_logits.float(), dim=0)
    kl = torch.clamp(torch.sum(p_ref * (log_p_ref - log_p_stu)), min=0.0)
    if mode == "correct_only":
        base_hard_index = int(torch.argmax(detached_base).item())
        if hard_index is None or base_hard_index != int(hard_index):
            return student_logits.new_tensor(0.0)
    return kl


def run_stage(
    *,
    stage_name: str,
    model: Any,
    decoder: Any,
    lm_head: Any,
    train_dataset: DecisionTrainDataset,
    val_dataset: DecisionTrainDataset,
    device: str,
    epochs: int,
    lr: float,
    grad_accum: int,
    alpha_kl: float,
    lambda_brier: float,
    order_kl_weight: float,
    logit_l2_weight: float,
    weight_decay: float,
    warmup_ratio: float,
    best_score: float,
    best_dir: Path,
    tokenizer: Any,
    log_every: int = 40,
    micro_batch_size: int = 1,
    optimizer_name: str = "adamw",
    max_batch_tokens: int = 0,
    adapter_meta: dict[str, Any] | None = None,
    anchor_kl_weight: float = 0.0,
    anchor_kl_mode: str = "all",
) -> tuple[float, list[dict[str, Any]]]:
    if grad_accum < 1:
        raise ValueError("grad_accum must be positive")
    micro_batch_size = max(1, int(micro_batch_size))
    max_batch_tokens = max(0, int(max_batch_tokens))
    if anchor_kl_weight < 0.0:
        raise ValueError("anchor_kl_weight must be non-negative")
    if anchor_kl_mode not in ("all", "correct_only"):
        raise ValueError(f"unsupported anchor KL mode: {anchor_kl_mode}")
    if anchor_kl_weight > 0.0 and not hasattr(model, "disable_adapter"):
        raise ValueError("--anchor-kl-weight requires a PEFT LoRA model with disable_adapter()")
    pad_token_id = _valid_pad_token_id(
        [
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(getattr(decoder, "config", None), "pad_token_id", None),
        ],
        int(lm_head.weight.shape[0]),
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = _build_optimizer(
        trainable,
        optimizer_name=optimizer_name,
        lr=lr,
        weight_decay=weight_decay,
        device=device,
    )

    def supervised(example: CompiledTrainingExample) -> bool:
        return example.hard_index is not None or example.teacher_probs is not None

    valid_count = sum(1 for example in train_dataset.examples if supervised(example))
    steps_per_epoch = max(1, math.ceil(max(1, valid_count) / grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def accumulation_group_size(group_index: int) -> int:
        start = group_index * grad_accum
        end = min(start + grad_accum, valid_count)
        return max(1, end - start)

    def losses_for_part(
        examples: list[CompiledTrainingExample],
        logits_rows: list[torch.Tensor],
        base_logits_rows: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        losses: list[torch.Tensor] = []
        order_positions: list[int] = []
        for position, (example, logits) in enumerate(
            zip(examples, logits_rows, strict=True)
        ):
            loss = candidate_decision_loss_torch(
                logits,
                hard_index=example.hard_index,
                teacher_probs=example.teacher_probs,
                alpha_kl=alpha_kl,
                lambda_brier=lambda_brier,
            )
            if logit_l2_weight > 0:
                centered = logits - logits.mean()
                loss = loss + logit_l2_weight * centered.pow(2).mean()
            if base_logits_rows is not None:
                loss = loss + anchor_kl_weight * _anchor_kl_loss(
                    logits,
                    base_logits_rows[position],
                    hard_index=example.hard_index,
                    mode=anchor_kl_mode,
                )
            losses.append(loss)
            if (
                order_kl_weight > 0
                and example.perm_input_ids is not None
                and example.perm_candidate_ids is not None
                and example.perm_indices is not None
            ):
                order_positions.append(position)

        if order_positions:
            perm_logits_rows = _forward_order_perm_logits(
                decoder,
                lm_head,
                examples,
                order_positions,
                device,
                int(pad_token_id),
                max_batch_tokens=max_batch_tokens,
            )
            for position, perm_logits in zip(order_positions, perm_logits_rows, strict=True):
                example = examples[position]
                losses[position] = losses[position] + order_kl_weight * order_consistency_kl_torch(
                    logits_rows[position], perm_logits, example.perm_indices
                )
        return losses

    history: list[dict[str, Any]] = []
    global_step = 0
    model.train()

    for epoch in range(epochs):
        train_dataset.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        group_index = 0
        group_size = accumulation_group_size(group_index)
        pending = 0
        running_loss = 0.0
        processed_valid = 0
        t_ep = time.perf_counter()
        microbatches = _length_bucketed_microbatches(
            train_dataset,
            micro_batch_size,
            f"{stage_name}:{epoch}",
            max_batch_tokens=max_batch_tokens,
        )

        for indices in microbatches:
            candidate_examples = [train_dataset[index] for index in indices]
            candidate_examples = [example for example in candidate_examples if supervised(example)]
            example_groups = _split_by_token_budget(
                candidate_examples,
                [len(example.input_ids) for example in candidate_examples],
                max_batch_tokens,
            )
            for batch_examples in example_groups:
                offset = 0
                while offset < len(batch_examples):
                    capacity = group_size - pending
                    if capacity <= 0:
                        raise RuntimeError("accumulation group boundary was not reset correctly")
                    part = batch_examples[offset : offset + capacity]
                    offset += len(part)

                    base_logits_rows = None
                    if anchor_kl_weight > 0.0:
                        with torch.no_grad(), model.disable_adapter():
                            base_logits_rows = _forward_candidate_logits_batch(
                                decoder,
                                lm_head,
                                [example.input_ids for example in part],
                                [example.candidate_ids for example in part],
                                device,
                                int(pad_token_id),
                            )
                    logits_rows = _forward_candidate_logits_batch(
                        decoder,
                        lm_head,
                        [example.input_ids for example in part],
                        [example.candidate_ids for example in part],
                        device,
                        int(pad_token_id),
                    )
                    losses = losses_for_part(part, logits_rows, base_logits_rows)
                    scaled_loss = torch.stack([loss / group_size for loss in losses]).sum()
                    scaled_loss.backward()

                    running_loss += sum(float(loss.detach().cpu()) for loss in losses)
                    pending += len(part)
                    processed_valid += len(part)

                    if pending == group_size:
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        global_step += 1
                        avg_loss = running_loss / max(1, pending)
                        if global_step % log_every == 0 or global_step == total_steps:
                            elapsed = time.perf_counter() - t_ep
                            speed = processed_valid / max(elapsed, 1e-6)
                            eta_m = ((valid_count - processed_valid) / max(speed, 1e-6)) / 60.0
                            print(
                                f"[{stage_name}] ep={epoch+1}/{epochs} step={global_step}/{total_steps} "
                                f"loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                                f"speed={speed:.1f} ex/s eta_ep={eta_m:.1f}m",
                                flush=True,
                            )
                        pending = 0
                        running_loss = 0.0
                        group_index += 1
                        group_size = accumulation_group_size(group_index)

        if pending != 0:
            raise RuntimeError(
                f"accumulation ended with {pending} pending examples; expected exact group sizes"
            )

        val_metrics, _ = _evaluate_val(
            model,
            decoder,
            lm_head,
            val_dataset,
            device,
            eval_batch_size=micro_batch_size,
            max_batch_tokens=max_batch_tokens,
        )
        ov = val_metrics["overall"]
        acc = float(ov["accuracy"] or 0.0)
        ece = float(ov["ece"] or 1.0)
        brier = float(ov["brier"] or 1.0)
        score = acc - 0.5 * ece - 0.2 * brier
        val_metrics["stage"] = stage_name
        val_metrics["epoch"] = epoch + 1
        val_metrics["selection_score"] = score
        history.append(val_metrics)
        print(
            f"[{stage_name} VAL ep={epoch+1}] acc={acc:.4f} ece={ece:.4f} brier={brier:.4f} "
            f"score={score:.4f} types={ {k: round(v['accuracy'], 3) for k, v in val_metrics['by_type'].items()} } "
            f"slices={ {k: round(v['accuracy'], 3) for k, v in val_metrics['by_slice'].items()} }",
            flush=True,
        )
        if score > best_score:
            best_score = score
            if adapter_meta is not None:
                _save_qlora_adapter_checkpoint(model, best_dir, tokenizer, adapter_meta)
            else:
                _save_standalone_checkpoint(model, best_dir, tokenizer)
            print(f"[{stage_name}] Saved new best checkpoint -> {best_dir} (score={best_score:.4f})", flush=True)

    return best_score, history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Piccolo-4B distillation + 0.8B full SFT/RLCD")
    parser.add_argument("--train-dataset", required=True)
    parser.add_argument("--val-dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--teacher-model", default="agentscope-ai/Piccolo-4B")
    parser.add_argument("--teacher-twice-max-tokens", type=int, default=3000)
    parser.add_argument("--max-distill", type=int, default=14000)
    parser.add_argument("--skip-distill", action="store_true")
    parser.add_argument("--distilled-train-dataset", default="")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--epochs-sft", type=int, default=2)
    parser.add_argument("--epochs-rlcd", type=int, default=1)
    parser.add_argument("--rlcd-max-samples", type=int, default=0)
    parser.add_argument("--lr-sft", type=float, default=2.2e-5)
    parser.add_argument("--lr-rlcd", type=float, default=5e-6)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=0)
    parser.add_argument("--max-batch-tokens", type=int, default=0)
    parser.add_argument("--optimizer", choices=["adamw", "paged_adamw_8bit"], default="adamw")
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--lora-alpha", type=int, default=0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--qlora-4bit", action="store_true")
    parser.add_argument("--max-row-tokens", type=int, default=3584)
    parser.add_argument("--twice-max-tokens", type=int, default=1536)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--alpha-kl", type=float, default=0.45)
    parser.add_argument("--lambda-brier", type=float, default=0.45)
    parser.add_argument("--order-kl-weight", type=float, default=0.15)
    parser.add_argument("--logit-l2", type=float, default=0.003)
    parser.add_argument("--anchor-kl-weight", type=float, default=0.0)
    parser.add_argument("--anchor-kl-mode", choices=("all", "correct_only"), default="all")
    parser.add_argument("--train-max-row-tokens", type=int, default=None)
    parser.add_argument("--train-twice-max-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.micro_batch_size < 0:
        parser.error("--micro-batch-size must be non-negative")
    if args.max_batch_tokens < 0:
        parser.error("--max-batch-tokens must be non-negative")
    if args.rlcd_max_samples < 0:
        parser.error("--rlcd-max-samples must be non-negative")
    if args.max_train_samples < 0 or args.max_val_samples < 0:
        parser.error("--max-train-samples and --max-val-samples must be non-negative")
    if args.lora_rank < 0:
        parser.error("--lora-rank must be non-negative")
    if args.lora_alpha < 0:
        parser.error("--lora-alpha must be non-negative")
    if not 0.0 <= args.lora_dropout < 1.0:
        parser.error("--lora-dropout must satisfy 0.0 <= value < 1.0")
    if args.anchor_kl_weight < 0.0:
        parser.error("--anchor-kl-weight must be non-negative")
    if args.qlora_4bit and args.lora_rank <= 0:
        parser.error("--qlora-4bit requires --lora-rank > 0")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if args.qlora_4bit and not device.startswith("cuda"):
        raise RuntimeError("--qlora-4bit requires a CUDA device")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    train_samples = load_jsonl(args.train_dataset)
    val_samples = load_jsonl(args.val_dataset)

    distilled_input = Path(args.distilled_train_dataset) if args.distilled_train_dataset else None
    use_pre_distilled = distilled_input is not None and distilled_input.is_file()
    if distilled_input is not None and not use_pre_distilled:
        print(f"[train] distilled dataset not found, falling back to raw train dataset: {distilled_input}", flush=True)
    if use_pre_distilled:
        assert distilled_input is not None
        train_samples = load_jsonl(distilled_input)
        print(f"[train] Loaded pre-distilled train dataset: {distilled_input}", flush=True)

    if args.max_train_samples > 0:
        train_samples = _deterministic_balanced_subset(
            train_samples, args.max_train_samples, args.seed
        )
    if args.max_val_samples > 0:
        val_samples = _deterministic_balanced_subset(
            val_samples, args.max_val_samples, args.seed + 1
        )
    if args.max_train_samples > 0 or args.max_val_samples > 0:
        print(
            f"[train] Pilot subset: train={len(train_samples)} val={len(val_samples)}",
            flush=True,
        )

    distill_stats: dict[str, Any] = {"skipped": True}
    if use_pre_distilled:
        distill_stats = {
            "skipped": True,
            "reason": "loaded_distilled_train_dataset",
            "path": str(distilled_input),
        }
    elif not args.skip_distill and args.teacher_model and args.max_distill > 0:
        distilled_path = out_dir / "train_distilled.jsonl"
        train_samples, distill_stats = distill_with_teacher(
            train_samples,
            teacher_model=args.teacher_model,
            max_distill=args.max_distill,
            device=device,
            seed=args.seed,
            out_path=distilled_path,
            max_row_tokens=args.max_row_tokens,
            twice_max_tokens=args.teacher_twice_max_tokens,
        )

    print(f"[train] Loading student {args.model} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    model_cls = (
        AutoModelForImageTextToText
        if getattr(cfg, "model_type", None) == "qwen3_5"
        else AutoModelForCausalLM
    )
    if args.qlora_4bit:
        try:
            import bitsandbytes as _bnb  # noqa: F401
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("--qlora-4bit requires bitsandbytes") from exc
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        print("[train] QLoRA: loading 4-bit NF4 base weights (double-quant, BF16 compute)...", flush=True)
        model = model_cls.from_pretrained(
            args.model, quantization_config=bnb_config, device_map={"": 0}
        )
    else:
        model = model_cls.from_pretrained(args.model, dtype=dtype).to(device)
    lora_alpha = 0
    target_modules: list[str] = []
    if args.lora_rank > 0:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise RuntimeError("--lora-rank requires the optional peft dependency") from exc

        target_modules = (
            _find_lora_targets(model)
            if args.qlora_4bit
            else discover_text_linear_targets(model, torch)
        )
        for parameter in model.parameters():
            parameter.requires_grad = False
        del parameter
        lora_alpha = args.lora_alpha or 2 * args.lora_rank
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)

    decoder = extract_decoder(model)
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError("model does not expose output embeddings / lm_head")
    _set_use_cache_false(model, decoder)
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        if args.lora_rank > 0:
            owners = [model, decoder]
            if hasattr(model, "get_base_model"):
                owners.insert(1, model.get_base_model())
            for owner in owners:
                if hasattr(owner, "enable_input_require_grads"):
                    with suppress(Exception):
                        owner.enable_input_require_grads()
            del owner, owners

    trainable_n = 0
    total_n = 0
    if args.lora_rank > 0:
        non_lora_trainable: list[str] = []
        for name, p in model.named_parameters():
            total_n += p.numel()
            if any(m in name.lower() for m in VISION_NAME_MARKERS):
                p.requires_grad = False
            if p.requires_grad:
                trainable_n += p.numel()
                if "lora_" not in name:
                    non_lora_trainable.append(name)
        if non_lora_trainable:
            raise RuntimeError(
                "non-LoRA parameters are trainable in LoRA mode: "
                + ",".join(non_lora_trainable[:5])
            )
        print(
            f"[train] LoRA text decoder: r={args.lora_rank} alpha={lora_alpha} "
            f"dropout={args.lora_dropout} targets={len(target_modules)} "
            f"trainable_params={trainable_n} ({trainable_n/1e6:.3f}M) / "
            f"total_params={total_n} ({total_n/1e6:.1f}M)",
            flush=True,
        )
    else:
        for name, p in model.named_parameters():
            total_n += p.numel()
            if any(m in name.lower() for m in VISION_NAME_MARKERS):
                p.requires_grad = False
            else:
                p.requires_grad = True
                trainable_n += p.numel()
        print(f"[train] Full-parameter text decoder: trainable={trainable_n/1e6:.1f}M / {total_n/1e6:.1f}M", flush=True)
    del p

    train_max_row_tokens = (
        args.max_row_tokens if args.train_max_row_tokens is None else args.train_max_row_tokens
    )
    train_twice_max_tokens = (
        args.twice_max_tokens if args.train_twice_max_tokens is None else args.train_twice_max_tokens
    )
    train_ds = DecisionTrainDataset(
        train_samples,
        tokenizer,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=train_max_row_tokens,
        twice_max_tokens=train_twice_max_tokens,
        permute_choices=True,
        include_order_pair=args.order_kl_weight > 0,
        seed=args.seed,
    )
    val_ds = DecisionTrainDataset(
        val_samples,
        tokenizer,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=train_max_row_tokens,
        twice_max_tokens=train_twice_max_tokens,
        permute_choices=False,
        include_order_pair=False,
        seed=args.seed,
    )
    print(f"[train] Compiled: train={len(train_ds)} (skipped={train_ds.skipped_overflow}), val={len(val_ds)}", flush=True)

    micro_batch_size = (
        args.micro_batch_size
        if args.micro_batch_size > 0
        else (8 if device.startswith("cuda") else 1)
    )
    pad_token_id = _valid_pad_token_id(
        [
            getattr(tokenizer, "pad_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(cfg, "pad_token_id", None),
        ],
        int(lm_head.weight.shape[0]),
    )

    parity_max_abs_diff = 0.0
    if micro_batch_size > 1:
        parity_ok, parity_max_abs_diff = _verify_causal_batch_parity(
            decoder,
            lm_head,
            train_ds.examples,
            device,
            int(pad_token_id),
            dtype,
        )
        if parity_ok:
            print(
                f"[train] causal micro-batch parity ok: max_abs_diff={parity_max_abs_diff:.3e}",
                flush=True,
            )
        else:
            print(
                "[train] WARNING: causal micro-batch parity failed "
                f"(max_abs_diff={parity_max_abs_diff:.3e}); falling back to micro_batch_size=1",
                flush=True,
            )
            micro_batch_size = 1

    best_dir = out_dir / "adapter" if args.qlora_4bit else out_dir / "merged"
    adapter_meta = (
        {
            "base_model": args.model,
            "lora_rank": args.lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": args.lora_dropout,
        }
        if args.qlora_4bit
        else None
    )
    best_score = float("-inf")
    best_score, hist_sft = run_stage(
        stage_name="stage1_sft_distill",
        model=model,
        decoder=decoder,
        lm_head=lm_head,
        train_dataset=train_ds,
        val_dataset=val_ds,
        device=device,
        epochs=args.epochs_sft,
        lr=args.lr_sft,
        grad_accum=args.grad_accum,
        alpha_kl=args.alpha_kl,
        lambda_brier=args.lambda_brier,
        order_kl_weight=args.order_kl_weight,
        logit_l2_weight=args.logit_l2,
        weight_decay=0.02,
        warmup_ratio=0.05,
        best_score=best_score,
        best_dir=best_dir,
        tokenizer=tokenizer,
        micro_batch_size=micro_batch_size,
        optimizer_name=args.optimizer,
        max_batch_tokens=args.max_batch_tokens,
        adapter_meta=adapter_meta,
        anchor_kl_weight=args.anchor_kl_weight,
        anchor_kl_mode=args.anchor_kl_mode,
    )

    hist_rlcd: list[dict[str, Any]] = []
    if args.epochs_rlcd > 0:
        rlcd_samples = _build_rlcd_polish_subset(
            train_samples,
            args.seed + 99,
            max_samples=args.rlcd_max_samples,
        )
        rlcd_ds = DecisionTrainDataset(
            rlcd_samples,
            tokenizer,
            layout="header",
            repeat_mode="auto",
            max_row_tokens=train_max_row_tokens,
            twice_max_tokens=train_twice_max_tokens,
            permute_choices=True,
            include_order_pair=True,
            seed=args.seed + 99,
        )
        print(f"[stage2_rlcd] Polish samples: {len(rlcd_ds)}", flush=True)
        best_score, hist_rlcd = run_stage(
            stage_name="stage2_rlcd",
            model=model,
            decoder=decoder,
            lm_head=lm_head,
            train_dataset=rlcd_ds,
            val_dataset=val_ds,
            device=device,
            epochs=args.epochs_rlcd,
            lr=args.lr_rlcd,
            grad_accum=args.grad_accum,
            alpha_kl=0.55,
            lambda_brier=0.85,
            order_kl_weight=0.25,
            logit_l2_weight=max(args.logit_l2, 0.005),
            weight_decay=0.02,
            warmup_ratio=0.1,
            best_score=best_score,
            best_dir=best_dir,
            tokenizer=tokenizer,
            micro_batch_size=micro_batch_size,
            optimizer_name=args.optimizer,
            max_batch_tokens=args.max_batch_tokens,
            adapter_meta=adapter_meta,
            anchor_kl_weight=args.anchor_kl_weight,
            anchor_kl_mode=args.anchor_kl_mode,
        )

    # Reload best checkpoint and fit per-primitive temperature calibration
    if args.qlora_4bit:
        _load_qlora_adapter_state(model, best_dir)
        best_model = model
        best_dec = decoder
        best_head = lm_head
    else:
        if hasattr(model, "to"):
            model.to("cpu")
        del model, decoder, lm_head
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        with torch.no_grad():
            best_model = model_cls.from_pretrained(best_dir, dtype=dtype).to(device)
        best_dec = extract_decoder(best_model)
        best_head = best_model.get_output_embeddings()
    final_val, raw_logits = _evaluate_val(
        best_model,
        best_dec,
        best_head,
        val_ds,
        device,
        eval_batch_size=micro_batch_size,
        max_batch_tokens=args.max_batch_tokens,
    )
    temps = _fit_temperatures(raw_logits)
    cal_ov = _calibrated_metrics(raw_logits, temps)
    (best_dir / "calibration.json").write_text(
        json.dumps(
            {
                "temperatures": temps,
                "raw_val_overall": final_val["overall"],
                "calibrated_val_overall": cal_ov,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = {
        "model": args.model,
        "teacher_distillation": distill_stats,
        "device": device,
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "micro_batch_size": micro_batch_size,
        "optimizer": args.optimizer,
        "lora_rank": args.lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": args.lora_dropout,
        "anchor_kl_weight": args.anchor_kl_weight,
        "anchor_kl_mode": args.anchor_kl_mode,
        "train_max_row_tokens": train_max_row_tokens,
        "train_twice_max_tokens": train_twice_max_tokens,
        "qlora_4bit": args.qlora_4bit,
        "max_batch_tokens": args.max_batch_tokens,
        "rlcd_max_samples": args.rlcd_max_samples,
        "causal_batch_parity_max_abs_diff": parity_max_abs_diff,
        "best_selection_score": best_score,
        "calibration_temperatures": temps,
        "raw_val": final_val,
        "calibrated_val_overall": cal_ov,
        "history": hist_sft + hist_rlcd,
    }
    (out_dir / "colab_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] wall={summary['wall_time_s']}s temps={temps} "
        f"raw_ECE={final_val['overall']['ece']:.4f} -> cal_ECE={cal_ov['ece']:.4f} "
        f"val_acc={final_val['overall']['accuracy']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
