"""Colab A100/L4 pipeline: Piccolo-4B soft-label distillation + full-parameter Qwen3.5-0.8B SFT + RLCD.

Stages:
1. Optional teacher soft-label distillation using ``agentscope-ai/Piccolo-4B`` (bidirectional prompt
   mode) with an agreement guard so mistaken teacher predictions never override authoritative
   ground-truth safety/NSFW/Japanese hard labels.
2. Full-parameter BF16 Mode-A (Causal + header + flex_twice) training of ``Qwen/Qwen3.5-0.8B``
   (vision tower frozen) with candidate-logit CE + teacher KL + Brier + order-consistency KL +
   anti-overconfidence logit L2.
3. Stage-2 RLCD calibration polish focused on ordinal ``score``, benign hard negatives, Japanese,
   agent harness, safety/NSFW, plus a 25% general reasoning/routing anchor to prevent drift.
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

from data.schema import DecisionSample, load_jsonl, save_jsonl
from sav.engine.torch_engine import TorchDecisionEngine
from sav.schema import SystemOneRequest
from train.dataset import CompiledTrainingExample, DecisionTrainDataset
from train.loss import candidate_decision_loss_torch, order_consistency_kl_torch
from train.train_local import (
    VISION_NAME_MARKERS,
    _classification_metrics,
    _set_use_cache_false,
    extract_decoder,
)


def _hard_label_index(sample: DecisionSample) -> int | None:
    label = sample.hard_label
    if label is None:
        return None
    if sample.type == "noul":
        if isinstance(label, bool):
            return int(label)
        return 1 if str(label).strip().lower() in {"yes", "true", "1"} else 0
    if isinstance(sample.criteria, dict):
        keys = list(sample.criteria.keys())
    elif isinstance(sample.criteria, list):
        keys = [str(x) for x in sample.criteria]
    else:
        keys = []
    if isinstance(label, int) and not isinstance(label, bool):
        return label if 0 <= label < len(keys) else None
    s = str(label)
    if s in keys:
        return keys.index(s)
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < len(keys):
            return idx
    return None


def distill_with_teacher(
    samples: list[DecisionSample],
    *,
    teacher_model: str,
    max_distill: int,
    device: str,
    seed: int,
    out_path: Path,
) -> tuple[list[DecisionSample], dict[str, Any]]:
    """Run single-forward bidirectional teacher scoring with agreement guard."""

    t0 = time.perf_counter()
    print(f"[distill] Loading teacher {teacher_model} on {device} (bidirectional_prompt)...", flush=True)
    engine = TorchDecisionEngine(
        teacher_model,
        attention_mode="bidirectional_prompt",
        device=device,
        dtype="bfloat16" if device.startswith("cuda") else "float32",
        max_row_tokens=2048,
        twice_max_tokens=1024,
    )

    # Prioritize samples without existing soft distributions, balanced across slices
    eligible_idx = [i for i, s in enumerate(samples) if s.target_dist is None]
    rng = random.Random(seed)
    by_slice: dict[str, list[int]] = defaultdict(list)
    for idx in eligible_idx:
        by_slice[samples[idx].slice].append(idx)
    chosen_idx: list[int] = []
    per_slice_cap = max(1, max_distill // max(1, len(by_slice)))
    leftovers: list[int] = []
    for sl in sorted(by_slice):
        idxs = list(by_slice[sl])
        rng.shuffle(idxs)
        chosen_idx.extend(idxs[:per_slice_cap])
        leftovers.extend(idxs[per_slice_cap:])
    if len(chosen_idx) < max_distill and leftovers:
        rng.shuffle(leftovers)
        chosen_idx.extend(leftovers[: max_distill - len(chosen_idx)])

    enriched = [s.model_copy(deep=True) for s in samples]
    attempted = 0
    agreed = 0
    disagreed = 0
    skipped = 0

    for n, idx in enumerate(chosen_idx, start=1):
        sample = enriched[idx]
        q_spec: dict[str, Any] = {"type": sample.type, "instructions": sample.question}
        if sample.criteria is not None:
            q_spec["criteria"] = sample.criteria
        if sample.values is not None and sample.type == "score":
            q_spec["values"] = sample.values
        try:
            req = SystemOneRequest(
                model="teacher",
                state=sample.state,
                questions={"q": q_spec},
                layout="header",
                repeat_mode="auto",
            )
            resp = engine.decide(req)
            ans = resp.answers["q"]
            if sample.type == "noul":
                probs = [float(ans.probabilities["no"]), float(ans.probabilities["yes"])]
            elif isinstance(sample.criteria, dict):
                probs = [float(ans.probabilities[k]) for k in sample.criteria]
            elif isinstance(sample.criteria, list):
                probs = [float(ans.probabilities[str(k)]) for k in sample.criteria]
            else:
                probs = [float(v) for v in ans.probabilities.values()]
            total = sum(probs)
            if total <= 0 or not all(math.isfinite(p) for p in probs):
                skipped += 1
                continue
            probs = [p / total for p in probs]
            attempted += 1
            hard_idx = _hard_label_index(sample)
            pred_idx = int(np.argmax(probs))
            if hard_idx is None or pred_idx == hard_idx:
                sample.target_dist = [round(p, 6) for p in probs]
                # Ensure exact sum == 1.0
                diff = 1.0 - sum(sample.target_dist)
                sample.target_dist[pred_idx] = round(sample.target_dist[pred_idx] + diff, 6)
                agreed += 1
            else:
                disagreed += 1
        except Exception:  # noqa: BLE001 - skip overflow/edge examples cleanly
            skipped += 1

        if n % 1000 == 0 or n == len(chosen_idx):
            elapsed = time.perf_counter() - t0
            print(
                f"[distill] {n}/{len(chosen_idx)} ({n/max(elapsed,1e-6):.1f} ex/s) "
                f"agreed={agreed} disagreed={disagreed} skipped={skipped}",
                flush=True,
            )

    engine.close()
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    save_jsonl(out_path, enriched)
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


def _build_rlcd_polish_subset(samples: list[DecisionSample], seed: int) -> list[DecisionSample]:
    rng = random.Random(seed)
    core = [
        s
        for s in samples
        if (
            s.type == "score"
            or s.is_hard_negative
            or s.slice in {"ja_core", "agent_harness", "safety_malicious", "nsfw_moderation"}
        )
    ]
    anchor = [s for s in samples if s.slice in {"general_reasoning_nli", "routing_workflow"}]
    rng.shuffle(core)
    rng.shuffle(anchor)
    n_anchor = min(len(anchor), max(500, len(core) // 3))
    combined = core + anchor[:n_anchor]
    rng.shuffle(combined)
    return combined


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
            if logit_l2_weight > 0:
                centered = logits - logits.mean()
                loss = loss + logit_l2_weight * centered.pow(2).mean()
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
                    eta_m = ((len(train_dataset) - ex_idx) / max(speed, 1e-6)) / 60.0
                    print(
                        f"[{stage_name}] ep={epoch+1}/{epochs} step={global_step}/{total_steps} "
                        f"loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"speed={speed:.1f} ex/s eta_ep={eta_m:.1f}m",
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
            f"score={score:.4f} types={ {k: round(v['accuracy'], 3) for k, v in val_metrics['by_type'].items()} } "
            f"slices={ {k: round(v['accuracy'], 3) for k, v in val_metrics['by_slice'].items()} }",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(f"[{stage_name}] Saved new best checkpoint -> {best_dir} (score={best_score:.4f})", flush=True)

    return best_score, history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Piccolo-4B distillation + 0.8B full SFT/RLCD")
    parser.add_argument("--train-dataset", required=True)
    parser.add_argument("--val-dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--teacher-model", default="agentscope-ai/Piccolo-4B")
    parser.add_argument("--max-distill", type=int, default=14000)
    parser.add_argument("--skip-distill", action="store_true")
    parser.add_argument("--epochs-sft", type=int, default=2)
    parser.add_argument("--epochs-rlcd", type=int, default=1)
    parser.add_argument("--lr-sft", type=float, default=2.2e-5)
    parser.add_argument("--lr-rlcd", type=float, default=5e-6)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--max-row-tokens", type=int, default=2048)
    parser.add_argument("--twice-max-tokens", type=int, default=1024)
    parser.add_argument("--alpha-kl", type=float, default=0.45)
    parser.add_argument("--lambda-brier", type=float, default=0.45)
    parser.add_argument("--order-kl-weight", type=float, default=0.15)
    parser.add_argument("--logit-l2", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    train_samples = load_jsonl(args.train_dataset)
    val_samples = load_jsonl(args.val_dataset)

    distill_stats: dict[str, Any] = {"skipped": True}
    if not args.skip_distill and args.teacher_model and args.max_distill > 0:
        distilled_path = out_dir / "train_distilled.jsonl"
        train_samples, distill_stats = distill_with_teacher(
            train_samples,
            teacher_model=args.teacher_model,
            max_distill=args.max_distill,
            device=device,
            seed=args.seed,
            out_path=distilled_path,
        )

    print(f"[train] Loading student {args.model} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    model_cls = (
        AutoModelForImageTextToText
        if getattr(cfg, "model_type", None) == "qwen3_5"
        else AutoModelForCausalLM
    )
    model = model_cls.from_pretrained(args.model, dtype=dtype).to(device)
    decoder = extract_decoder(model)
    lm_head = model.get_output_embeddings()
    _set_use_cache_false(model, decoder)

    trainable_n = 0
    total_n = 0
    for name, p in model.named_parameters():
        total_n += p.numel()
        if any(m in name.lower() for m in VISION_NAME_MARKERS):
            p.requires_grad = False
        else:
            p.requires_grad = True
            trainable_n += p.numel()
    print(f"[train] Full-parameter text decoder: trainable={trainable_n/1e6:.1f}M / {total_n/1e6:.1f}M", flush=True)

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
    print(f"[train] Compiled: train={len(train_ds)} (skipped={train_ds.skipped_overflow}), val={len(val_ds)}", flush=True)

    best_dir = out_dir / "merged"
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
    )

    hist_rlcd: list[dict[str, Any]] = []
    if args.epochs_rlcd > 0:
        rlcd_samples = _build_rlcd_polish_subset(train_samples, args.seed + 99)
        rlcd_ds = DecisionTrainDataset(
            rlcd_samples,
            tokenizer,
            layout="header",
            repeat_mode="auto",
            max_row_tokens=args.max_row_tokens,
            twice_max_tokens=args.twice_max_tokens,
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
        )

    # Reload best checkpoint and fit per-primitive temperature calibration
    best_model = model_cls.from_pretrained(best_dir, dtype=dtype).to(device)
    best_dec = extract_decoder(best_model)
    best_head = best_model.get_output_embeddings()
    final_val, raw_logits = _evaluate_val(best_model, best_dec, best_head, val_ds, device)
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
