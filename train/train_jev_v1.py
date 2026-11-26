"""Two-stage Jev-grade 0.8B LoRA + RLCD calibration trainer optimized for RTX 3070 (8GB) or cloud GPUs.

Stage 1: Balanced multi-slice SFT + soft-label KL + Brier + order-consistency KL + anti-overconfidence logit L2.
Stage 2: RLCD calibration polish focused on ordinal `score`, benign hard negatives, soft-label, and JA/agent slices.
Stage 3: Merge LoRA into standalone BF16 weights and fit per-primitive temperature calibration on held-out val.jsonl.
"""

from __future__ import annotations

import argparse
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
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from data.schema import DecisionSample, load_jsonl
from train.dataset import CompiledTrainingExample, DecisionTrainDataset
from train.loss import candidate_decision_loss_torch, order_consistency_kl_torch
from train.train_local import (
    _classification_metrics,
    _set_use_cache_false,
    discover_text_linear_targets,
    extract_decoder,
)


def _forward_candidate_logits(
    decoder: Any,
    lm_head: Any,
    input_ids: list[int],
    candidate_ids: list[int],
    device: str,
) -> torch.Tensor:
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    outputs = decoder(input_ids=ids, attention_mask=None, use_cache=False)
    hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
    final_state = hidden[0, -1].float()
    cands = torch.tensor(candidate_ids, dtype=torch.long, device=device)
    weights = lm_head.weight.index_select(0, cands).float()
    return weights @ final_state


def _balanced_stage1_subset(
    samples: list[DecisionSample],
    max_per_slice: int,
    seed: int,
) -> list[DecisionSample]:
    """Select up to ``max_per_slice`` per slice with round-robin diversity across data sources."""

    rng = random.Random(seed)
    by_slice: dict[str, list[DecisionSample]] = defaultdict(list)
    for sample in samples:
        by_slice[sample.slice].append(sample)

    selected: list[DecisionSample] = []
    for slice_name in sorted(by_slice):
        items = list(by_slice[slice_name])
        if len(items) <= max_per_slice:
            selected.extend(items)
            continue

        by_source: dict[str, list[DecisionSample]] = defaultdict(list)
        for item in items:
            by_source[item.source].append(item)

        # Within each source, put hard negatives and score items ahead of regular items
        queues: list[list[DecisionSample]] = []
        for src in sorted(by_source):
            src_items = by_source[src]
            priority = [s for s in src_items if s.is_hard_negative or s.type == "score"]
            rest = [s for s in src_items if not (s.is_hard_negative or s.type == "score")]
            rng.shuffle(priority)
            rng.shuffle(rest)
            queues.append(priority + rest)

        picked: list[DecisionSample] = []
        offsets = [0] * len(queues)
        while len(picked) < max_per_slice:
            progressed = False
            for q_idx, queue in enumerate(queues):
                if offsets[q_idx] < len(queue):
                    picked.append(queue[offsets[q_idx]])
                    offsets[q_idx] += 1
                    progressed = True
                    if len(picked) >= max_per_slice:
                        break
            if not progressed:
                break
        selected.extend(picked)

    rng.shuffle(selected)
    return selected


def _rlcd_stage2_subset(
    samples: list[DecisionSample],
    max_samples: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    core = [
        s
        for s in samples
        if (
            s.type == "score"
            or s.is_hard_negative
            or s.target_dist is not None
            or s.slice in {"ja_core", "agent_harness"}
        )
    ]
    anchor = [s for s in samples if s.slice in {"general_reasoning_nli", "routing_workflow"} and s not in core]
    rng.shuffle(core)
    rng.shuffle(anchor)
    # Keep 80% calibration-critical + 20% general reasoning/routing anchor to prevent drift
    n_core = min(len(core), int(max_samples * 0.8))
    n_anchor = min(len(anchor), max_samples - n_core)
    combined = core[:n_core] + anchor[:n_anchor]
    rng.shuffle(combined)
    return combined


def _evaluate_val(
    model: Any,
    decoder: Any,
    lm_head: Any,
    val_dataset: DecisionTrainDataset,
    device: str,
) -> tuple[dict[str, Any], list[tuple[str, list[float], int]]]:
    model.eval()
    rows_all: list[tuple[list[float], int]] = []
    raw_logits: list[tuple[str, list[float], int]] = []
    per_slice: dict[str, list[tuple[list[float], int]]] = defaultdict(list)
    per_type: dict[str, list[tuple[list[float], int]]] = defaultdict(list)

    with torch.inference_mode():
        for ex in val_dataset:
            if ex.hard_index is None:
                continue
            logits = _forward_candidate_logits(decoder, lm_head, ex.input_ids, ex.candidate_ids, device)
            probs = torch.softmax(logits, dim=0).cpu().tolist()
            rows_all.append((probs, ex.hard_index))
            raw_logits.append((ex.kind, logits.cpu().tolist(), ex.hard_index))
            per_slice[ex.slice].append((probs, ex.hard_index))
            per_type[ex.kind].append((probs, ex.hard_index))

    model.train()
    return (
        {
            "count": len(rows_all),
            "overall": _classification_metrics(rows_all),
            "by_slice": {k: _classification_metrics(v) for k, v in sorted(per_slice.items())},
            "by_type": {k: _classification_metrics(v) for k, v in sorted(per_type.items())},
        },
        raw_logits,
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

        res = minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded")
        temps[kind] = round(float(res.x), 4)
    return temps


def _calibrated_val_metrics(
    raw_records: list[tuple[str, list[float], int]],
    temps: dict[str, float],
) -> dict[str, Any]:
    rows: list[tuple[list[float], int]] = []
    for kind, logits, y in raw_records:
        t = temps.get(kind, 1.0)
        arr = np.asarray(logits, dtype=np.float64) / t
        arr -= arr.max()
        exp = np.exp(arr)
        probs = (exp / exp.sum()).tolist()
        rows.append((probs, y))
    return _classification_metrics(rows)


def _run_stage(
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
    logit_l2: float,
    weight_decay: float,
    warmup_ratio: float,
    best_score: float,
    best_state: dict[str, torch.Tensor] | None,
    log_every: int = 25,
) -> tuple[float, dict[str, torch.Tensor] | None, list[dict[str, Any]]]:
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=lr,
        weight_decay=weight_decay,
        fused=(device.startswith("cuda") and torch.cuda.is_available()),
    )
    steps_per_epoch = max(1, math.ceil(len(train_dataset) / grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def identity_collate(batch: list[CompiledTrainingExample]) -> list[CompiledTrainingExample]:
        return batch

    loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=identity_collate)
    history: list[dict[str, Any]] = []
    global_step = 0
    model.train()

    for epoch in range(epochs):
        train_dataset.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        running_loss = 0.0
        t_ep = time.perf_counter()

        for ex_idx, batch in enumerate(loader, start=1):
            ex = batch[0]
            if ex.hard_index is None and ex.teacher_probs is None:
                continue
            logits = _forward_candidate_logits(decoder, lm_head, ex.input_ids, ex.candidate_ids, device)
            loss = candidate_decision_loss_torch(
                logits,
                hard_index=ex.hard_index,
                teacher_probs=ex.teacher_probs,
                alpha_kl=alpha_kl,
                lambda_brier=lambda_brier,
            )
            if logit_l2 > 0:
                centered = logits - logits.mean()
                loss = loss + logit_l2 * centered.pow(2).mean()
            if (
                order_kl_weight > 0
                and ex.perm_input_ids is not None
                and ex.perm_candidate_ids is not None
                and ex.perm_indices is not None
            ):
                perm_logits = _forward_candidate_logits(
                    decoder, lm_head, ex.perm_input_ids, ex.perm_candidate_ids, device
                )
                loss = loss + order_kl_weight * order_consistency_kl_torch(
                    logits, perm_logits, ex.perm_indices
                )

            (loss / grad_accum).backward()
            running_loss += float(loss.detach().cpu())
            pending += 1

            if pending >= grad_accum or ex_idx == len(train_dataset):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                avg_loss = running_loss / max(1, pending)
                if global_step % log_every == 0 or global_step == total_steps:
                    elapsed = time.perf_counter() - t_ep
                    speed = ex_idx / max(elapsed, 1e-6)
                    eta_min = ((len(train_dataset) - ex_idx) / max(speed, 1e-6)) / 60.0
                    print(
                        f"[{stage_name}] ep={epoch+1}/{epochs} step={global_step}/{total_steps} "
                        f"loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"speed={speed:.2f} ex/s eta_ep={eta_min:.1f}m",
                        flush=True,
                    )
                pending = 0
                running_loss = 0.0

        val_metrics, _ = _evaluate_val(model, decoder, lm_head, val_dataset, device)
        ov = val_metrics["overall"]
        acc = float(ov["accuracy"] or 0.0)
        ece = float(ov["ece"] or 1.0)
        brier = float(ov["brier"] or 1.0)
        score = acc - 0.5 * ece - 0.2 * brier
        val_metrics["stage"] = stage_name
        val_metrics["epoch"] = epoch + 1
        val_metrics["selection_score"] = score
        history.append(val_metrics)
        slices_str = {k: round(v["accuracy"], 3) for k, v in val_metrics["by_slice"].items()}
        types_str = {k: round(v["accuracy"], 3) for k, v in val_metrics["by_type"].items()}
        print(
            f"[{stage_name} VAL ep={epoch+1}] acc={acc:.4f} ece={ece:.4f} brier={brier:.4f} "
            f"score={score:.4f} types={types_str} slices={slices_str}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {
                k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
            }
            print(f"[{stage_name}] New best adapter snapshot (score={best_score:.4f})", flush=True)

    return best_score, best_state, history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-stage Jev-0.8B v1 LoRA + RLCD trainer")
    parser.add_argument("--train-dataset", required=True)
    parser.add_argument("--val-dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-per-slice", type=int, default=1600)
    parser.add_argument("--rlcd-samples", type=int, default=2800)
    parser.add_argument("--val-limit", type=int, default=600)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs-sft", type=int, default=1)
    parser.add_argument("--epochs-rlcd", type=int, default=1)
    parser.add_argument("--lr-sft", type=float, default=1.5e-4)
    parser.add_argument("--lr-rlcd", type=float, default=3.5e-5)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-row-tokens", type=int, default=1536)
    parser.add_argument("--twice-max-tokens", type=int, default=512)
    parser.add_argument("--alpha-kl", type=float, default=0.5)
    parser.add_argument("--lambda-brier", type=float, default=0.45)
    parser.add_argument("--order-kl-weight", type=float, default=0.15)
    parser.add_argument("--logit-l2", type=float, default=0.004)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", action="store_false", dest="gradient_checkpointing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    model_cls = (
        AutoModelForImageTextToText
        if getattr(cfg, "model_type", None) == "qwen3_5"
        else AutoModelForCausalLM
    )
    base_model = model_cls.from_pretrained(args.model, dtype=dtype).to(device)
    target_modules = discover_text_linear_targets(base_model, torch)
    for p in base_model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    decoder = extract_decoder(model)
    lm_head = model.get_output_embeddings()
    _set_use_cache_false(model, decoder)

    if args.gradient_checkpointing:
        with suppress(Exception):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for owner in (model, model.get_base_model(), decoder):
            if hasattr(owner, "enable_input_require_grads"):
                with suppress(Exception):
                    owner.enable_input_require_grads()

    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_n = sum(p.numel() for p in model.parameters())
    print(
        f"Jev-0.8B v1 on {device} ({dtype}) | LoRA r={args.lora_r} targets={len(target_modules)} "
        f"| trainable={trainable_n/1e6:.2f}M / {total_n/1e6:.1f}M | grad_ckpt={args.gradient_checkpointing}",
        flush=True,
    )

    all_train = load_jsonl(args.train_dataset)
    all_val = load_jsonl(args.val_dataset)
    if args.val_limit and len(all_val) > args.val_limit:
        val_samples = _balanced_stage1_subset(all_val, max(1, args.val_limit // 6), args.seed)
    else:
        val_samples = all_val

    stage1_samples = _balanced_stage1_subset(all_train, args.max_per_slice, args.seed)
    stage1_ds = DecisionTrainDataset(
        stage1_samples,
        tokenizer,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=args.max_row_tokens,
        twice_max_tokens=args.twice_max_tokens,
        permute_choices=True,
        include_order_pair=args.order_kl_weight > 0,
        seed=args.seed,
    )
    val_ds = DecisionTrainDataset(
        val_samples,
        tokenizer,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=args.max_row_tokens,
        twice_max_tokens=args.twice_max_tokens,
        permute_choices=False,
        include_order_pair=False,
        seed=args.seed,
    )
    print(
        f"Datasets compiled: stage1={len(stage1_ds)} (skipped={stage1_ds.skipped_overflow}), val={len(val_ds)}",
        flush=True,
    )

    best_score = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None

    best_score, best_state, hist1 = _run_stage(
        stage_name="stage1_sft",
        model=model,
        decoder=decoder,
        lm_head=lm_head,
        train_dataset=stage1_ds,
        val_dataset=val_ds,
        device=device,
        epochs=args.epochs_sft,
        lr=args.lr_sft,
        grad_accum=args.grad_accum,
        alpha_kl=args.alpha_kl,
        lambda_brier=args.lambda_brier,
        order_kl_weight=args.order_kl_weight,
        logit_l2=args.logit_l2,
        weight_decay=0.02,
        warmup_ratio=0.05,
        best_score=best_score,
        best_state=best_state,
    )

    out_dir = Path(args.output_dir)
    stage1_ckpt = out_dir / "adapter_stage1"
    if best_state is not None:
        cur_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        set_peft_model_state_dict(model, best_state)
        stage1_ckpt.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(stage1_ckpt)
        tokenizer.save_pretrained(stage1_ckpt)
        set_peft_model_state_dict(model, cur_state)

    hist2: list[dict[str, Any]] = []
    if args.epochs_rlcd > 0 and args.rlcd_samples > 0:
        stage2_samples = _rlcd_stage2_subset(all_train, args.rlcd_samples, args.seed + 77)
        stage2_ds = DecisionTrainDataset(
            stage2_samples,
            tokenizer,
            layout="header",
            repeat_mode="auto",
            max_row_tokens=args.max_row_tokens,
            twice_max_tokens=args.twice_max_tokens,
            permute_choices=True,
            include_order_pair=True,
            seed=args.seed + 77,
        )
        print(f"Stage 2 RLCD polish dataset: {len(stage2_ds)} samples", flush=True)
        best_score, best_state, hist2 = _run_stage(
            stage_name="stage2_rlcd",
            model=model,
            decoder=decoder,
            lm_head=lm_head,
            train_dataset=stage2_ds,
            val_dataset=val_ds,
            device=device,
            epochs=args.epochs_rlcd,
            lr=args.lr_rlcd,
            grad_accum=args.grad_accum,
            alpha_kl=0.6,
            lambda_brier=0.85,
            order_kl_weight=0.25,
            logit_l2=max(args.logit_l2, 0.006),
            weight_decay=0.02,
            warmup_ratio=0.1,
            best_score=best_score,
            best_state=best_state,
        )

    if best_state is not None:
        set_peft_model_state_dict(model, best_state)

    # Fit per-primitive temperature calibration on full held-out val.jsonl
    full_val_ds = DecisionTrainDataset(
        all_val,
        tokenizer,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=args.max_row_tokens,
        twice_max_tokens=args.twice_max_tokens,
        permute_choices=False,
        include_order_pair=False,
        seed=args.seed,
    )
    final_val, raw_logits = _evaluate_val(model, decoder, lm_head, full_val_ds, device)
    temps = _fit_temperatures(raw_logits)
    cal_ov = _calibrated_val_metrics(raw_logits, temps)
    print(
        f"Calibration on full val ({len(full_val_ds)}): temps={temps} "
        f"| raw ECE={final_val['overall']['ece']:.4f} -> calibrated ECE={cal_ov['ece']:.4f}",
        flush=True,
    )

    out_dir = Path(args.output_dir)
    adapter_dir = out_dir / "adapter"
    merged_dir = out_dir / "merged"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    (merged_dir / "calibration.json").write_text(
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
        "device": device,
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "stage1_examples": len(stage1_ds),
        "val_examples": len(full_val_ds),
        "best_selection_score": best_score,
        "calibration_temperatures": temps,
        "raw_val": final_val,
        "calibrated_val_overall": cal_ov,
        "history": hist1 + hist2,
    }
    (out_dir / "train_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"COMPLETE in {summary['wall_time_s']}s | peak VRAM {summary['peak_vram_mb']} MiB | merged={merged_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
