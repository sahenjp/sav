"""Colab A100/L4 full-parameter 0.8B Jev-grade SFT + RLCD calibration trainer.

Designed to run directly on a Colab GPU VM (`colab exec` / `colab run`) with:
- Full-parameter BF16 training on the Qwen3.5-0.8B text decoder (vision tower frozen)
- Stage 1: Multi-slice candidate-logit SFT + soft-label KL + Brier + order-consistency KL
- Stage 2: RLCD calibration polish (strictly proper scoring rules on hard/ordinal/calibration slices)
- Stage 3: Per-primitive temperature calibration check on held-out val.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
    VISION_NAME_MARKERS,
    _classification_metrics,
    _set_use_cache_false,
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


def _evaluate_val(
    model: Any,
    decoder: Any,
    lm_head: Any,
    val_dataset: DecisionTrainDataset,
    device: str,
) -> tuple[dict[str, Any], list[tuple[str, list[float], int]]]:
    model.eval()
    rows_all: list[tuple[list[float], int]] = []
    raw_logits_by_kind: list[tuple[str, list[float], int]] = []
    per_slice: dict[str, list[tuple[list[float], int]]] = {}
    per_kind: dict[str, list[tuple[list[float], int]]] = {}

    with torch.inference_mode():
        for ex in val_dataset:
            if ex.hard_index is None:
                continue
            logits = _forward_candidate_logits(decoder, lm_head, ex.input_ids, ex.candidate_ids, device)
            probs = torch.softmax(logits, dim=0).cpu().tolist()
            rows_all.append((probs, ex.hard_index))
            raw_logits_by_kind.append((ex.kind, logits.cpu().tolist(), ex.hard_index))
            per_slice.setdefault(ex.slice, []).append((probs, ex.hard_index))
            per_kind.setdefault(ex.kind, []).append((probs, ex.hard_index))

    model.train()
    overall = _classification_metrics(rows_all)
    return (
        {
            "count": len(rows_all),
            "overall": overall,
            "by_slice": {k: _classification_metrics(v) for k, v in sorted(per_slice.items())},
            "by_type": {k: _classification_metrics(v) for k, v in sorted(per_kind.items())},
        },
        raw_logits_by_kind,
    )


def _fit_temperatures(raw_records: list[tuple[str, list[float], int]]) -> dict[str, float]:
    temps: dict[str, float] = {}
    for kind in ("noul", "choice", "score"):
        subset = [(np.asarray(logits, dtype=np.float64), y) for k, logits, y in raw_records if k == kind]
        if len(subset) < 10:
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


def _filter_rlcd_polish_samples(samples: list[DecisionSample]) -> list[DecisionSample]:
    """Select calibration-critical samples for Stage 2 RLCD polish."""

    picked: list[DecisionSample] = []
    for s in samples:
        if (
            s.type == "score"
            or s.is_hard_negative
            or s.target_dist is not None
            or s.slice in {"safety_malicious", "nsfw_moderation", "ja_core", "agent_harness"}
        ):
            picked.append(s)
    return picked if len(picked) >= 100 else list(samples)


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
    log_every: int = 25,
) -> tuple[float, list[dict[str, Any]]]:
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
        t_stage = time.perf_counter()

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
            if logit_l2_weight > 0:
                centered = logits - logits.mean()
                loss = loss + logit_l2_weight * (centered.pow(2).mean())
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
                    elapsed = time.perf_counter() - t_stage
                    ex_per_sec = ex_idx / max(elapsed, 1e-6)
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"[{stage_name}] ep={epoch+1}/{epochs} step={global_step}/{total_steps} "
                        f"loss={avg_loss:.4f} lr={cur_lr:.2e} speed={ex_per_sec:.1f} ex/s",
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
        print(
            f"[{stage_name} VAL ep={epoch+1}] acc={acc:.4f} ece={ece:.4f} brier={brier:.4f} "
            f"score={score:.4f} slices={ {k: round(v['accuracy'], 3) for k, v in val_metrics['by_slice'].items()} }",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(f"[{stage_name}] Saved new best checkpoint to {best_dir} (score={best_score:.4f})", flush=True)

    return best_score, history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab full-parameter 0.8B Jev trainer")
    parser.add_argument("--train-dataset", required=True)
    parser.add_argument("--val-dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--epochs-sft", type=int, default=2)
    parser.add_argument("--epochs-rlcd", type=int, default=1)
    parser.add_argument("--lr-sft", type=float, default=2.5e-5)
    parser.add_argument("--lr-rlcd", type=float, default=6e-6)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--max-row-tokens", type=int, default=2048)
    parser.add_argument("--twice-max-tokens", type=int, default=1024)
    parser.add_argument("--alpha-kl", type=float, default=0.5)
    parser.add_argument("--lambda-brier", type=float, default=0.5)
    parser.add_argument("--order-kl-weight", type=float, default=0.15)
    parser.add_argument("--logit-l2", type=float, default=0.003)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    print(f"Starting Colab Jev 0.8B full-parameter run on {device} ({dtype})", flush=True)
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    model_cls = AutoModelForImageTextToText if getattr(cfg, "model_type", None) == "qwen3_5" else AutoModelForCausalLM
    model = model_cls.from_pretrained(args.model, dtype=dtype).to(device)
    decoder = extract_decoder(model)
    lm_head = model.get_output_embeddings()
    _set_use_cache_false(model, decoder)

    # Freeze vision tower only; train full text decoder + embeddings/lm_head
    trainable_params = 0
    total_params = 0
    for name, p in model.named_parameters():
        total_params += p.numel()
        if any(m in name.lower() for m in VISION_NAME_MARKERS):
            p.requires_grad = False
        else:
            p.requires_grad = True
            trainable_params += p.numel()
    print(f"Parameters: trainable={trainable_params/1e6:.1f}M / total={total_params/1e6:.1f}M", flush=True)

    train_samples = load_jsonl(args.train_dataset)
    if args.max_train_samples and len(train_samples) > args.max_train_samples:
        rng = random.Random(args.seed)
        rng.shuffle(train_samples)
        train_samples = train_samples[: args.max_train_samples]
    val_samples = load_jsonl(args.val_dataset)

    train_ds = DecisionTrainDataset(
        train_samples,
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
    print(f"Compiled datasets: train={len(train_ds)} (skipped={train_ds.skipped_overflow}), val={len(val_ds)}", flush=True)

    out_dir = Path(args.output_dir)
    best_dir = out_dir / "merged"
    best_score = float("-inf")

    best_score, hist_sft = run_stage(
        stage_name="stage1_sft",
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
    )

    hist_rlcd: list[dict[str, Any]] = []
    if args.epochs_rlcd > 0:
        rlcd_samples = _filter_rlcd_polish_samples(train_samples)
        rlcd_ds = DecisionTrainDataset(
            rlcd_samples,
            tokenizer,
            layout="header",
            repeat_mode="auto",
            max_row_tokens=args.max_row_tokens,
            twice_max_tokens=args.twice_max_tokens,
            permute_choices=True,
            include_order_pair=True,
            seed=args.seed + 100,
        )
        print(f"Stage 2 RLCD calibration polish: {len(rlcd_ds)} samples", flush=True)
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
            alpha_kl=0.6,
            lambda_brier=0.85,
            order_kl_weight=0.25,
            logit_l2_weight=max(args.logit_l2, 0.005),
            weight_decay=0.02,
            warmup_ratio=0.1,
            best_score=best_score,
            best_dir=best_dir,
            tokenizer=tokenizer,
        )

    # Reload best checkpoint to fit per-primitive temperature calibration on val
    best_model = model_cls.from_pretrained(best_dir, dtype=dtype).to(device)
    best_dec = extract_decoder(best_model)
    best_head = best_model.get_output_embeddings()
    final_val, raw_logits = _evaluate_val(best_model, best_dec, best_head, val_ds, device)
    temps = _fit_temperatures(raw_logits)
    (best_dir / "calibration.json").write_text(
        json.dumps({"temperatures": temps, "val_metrics": final_val}, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "model": args.model,
        "device": device,
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0,
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "best_selection_score": best_score,
        "calibration_temperatures": temps,
        "final_val": final_val,
        "history": hist_sft + hist_rlcd,
    }
    (out_dir / "colab_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DONE! Calibration temps:", temps, "Wall time:", summary["wall_time_s"], "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
