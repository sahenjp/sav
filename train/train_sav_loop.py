"""Train SavLoop-v2: kototok TokAlign + Relaxed Recursive Depth-Wise LoRA + ARLoop Depth Attention
+ LEV Multi-Step Joint Readout & Adaptive Stopper + Teacher Distillation + Per-Bucket Calibration.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from transformers import AutoModelForImageTextToText, AutoTokenizer

from data.schema import DecisionSample, load_jsonl
from sav.engine.base import option_count_bucket
from sav.kototok_transplant import (
    prepare_kototok_tokenizer,
    save_transplant_report,
    transplant_embeddings_tokalign,
)
from sav.layout import DecisionLayout
from sav.loop_model import LOOP_TWICE_MAX_TOKENS, SavLoopModel
from train.dataset import DecisionTrainDataset
from train.loss import candidate_decision_loss_torch, order_consistency_kl_torch
from train.train_local import _classification_metrics
from train.train_sav_v1 import _balanced_stage1_subset, _rlcd_stage2_subset

ROOT = Path(__file__).resolve().parents[1]


def _precompute_teacher_probs(
    teacher_model_dir: str,
    samples: list[DecisionSample],
    device: str,
    cache_path: Path,
) -> dict[str, list[float]]:
    """Run frozen sav-0.8b-v1 once to cache soft teacher distributions for distillation."""
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(teacher_model_dir)
    model = AutoModelForImageTextToText.from_pretrained(teacher_model_dir, dtype=torch.bfloat16).to(device)
    model.eval()
    decoder = model.model.language_model
    lm_head = model.get_output_embeddings()

    ds = DecisionTrainDataset(
        samples,
        tok,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=1024,
        twice_max_tokens=512,
        permute_choices=False,
        include_order_pair=False,
    )

    out_map: dict[str, list[float]] = {}
    with torch.inference_mode():
        for idx, ex in enumerate(ds):
            ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
            hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[0, -1].float()
            cands = torch.tensor(ex.candidate_ids, dtype=torch.long, device=device)
            logits = lm_head.weight.index_select(0, cands).float() @ hidden
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            out_map[ex.sample_id] = [round(float(p), 6) for p in probs]
            if (idx + 1) % 500 == 0 or (idx + 1) == len(ds):
                print(
                    f"[teacher] {idx + 1}/{len(ds)} cached in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out_map), encoding="utf-8")

    del model, decoder, lm_head
    torch.cuda.empty_cache()
    return out_map


def _attach_teacher_probs(
    samples: list[DecisionSample],
    teacher_map: dict[str, list[float]],
) -> list[DecisionSample]:
    enriched: list[DecisionSample] = []
    for s in samples:
        if s.target_dist is not None:
            enriched.append(s)
            continue
        tp = teacher_map.get(s.id)
        if tp is not None:
            s_copy = s.model_copy(update={"target_dist": tp})
            enriched.append(s_copy)
        else:
            enriched.append(s)
    return enriched


def _fit_bucket_temperatures(
    raw_records: list[tuple[str, int, list[float], int]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Fit both per-primitive and per-(kind, option_count_bucket) temperatures (Khan & Misri 2026)."""
    prim_temps: dict[str, float] = {}
    for kind in ("noul", "choice", "score"):
        subset = [
            (np.asarray(logits, dtype=np.float64), y) for k, _n, logits, y in raw_records if k == kind
        ]
        prim_temps[kind] = _fit_single_temp(subset, default=1.0)

    by_bucket: dict[str, list[tuple[np.ndarray, int]]] = defaultdict(list)
    for kind, n_opts, logits, y in raw_records:
        b = option_count_bucket(kind, n_opts)
        by_bucket[b].append((np.asarray(logits, dtype=np.float64), y))

    bucket_temps: dict[str, float] = {}
    for b, subset in sorted(by_bucket.items()):
        kind = b.split(":")[0]
        bucket_temps[b] = _fit_single_temp(subset, default=prim_temps.get(kind, 1.0), min_count=15)
    return prim_temps, bucket_temps


def _fit_single_temp(
    subset: list[tuple[np.ndarray, int]],
    *,
    default: float = 1.0,
    min_count: int = 15,
) -> float:
    if len(subset) < min_count:
        return round(float(default), 4)

    def nll(temp: float) -> float:
        total = 0.0
        for logits, y in subset:
            scaled = logits / temp
            scaled = scaled - scaled.max()
            log_p = scaled - math.log(float(np.exp(scaled).sum()))
            total -= float(log_p[y])
        return total / len(subset)

    res = minimize_scalar(nll, bounds=(0.4, 3.0), method="bounded")
    return round(float(res.x), 4)


def _bucket_macro_ece(
    raw_records: list[tuple[str, int, list[float], int]],
    prim_temps: dict[str, float],
    bucket_temps: dict[str, float] | None = None,
) -> dict[str, Any]:
    pooled_rows: list[tuple[list[float], int]] = []
    by_bucket: dict[str, list[tuple[list[float], int]]] = defaultdict(list)
    for kind, n_opts, logits, y in raw_records:
        b = option_count_bucket(kind, n_opts)
        t = (
            bucket_temps.get(b, prim_temps.get(kind, 1.0))
            if bucket_temps is not None
            else prim_temps.get(kind, 1.0)
        )
        arr = np.asarray(logits, dtype=np.float64) / t
        arr -= arr.max()
        exp = np.exp(arr)
        probs = (exp / exp.sum()).tolist()
        pooled_rows.append((probs, y))
        by_bucket[b].append((probs, y))

    overall = _classification_metrics(pooled_rows)
    b_eces = {b: _classification_metrics(rows)["ece"] for b, rows in sorted(by_bucket.items()) if len(rows) >= 5}
    macro_ece = float(np.mean(list(b_eces.values()))) if b_eces else overall["ece"]
    return {
        "overall": overall,
        "bucket_macro_ece": macro_ece,
        "per_bucket_ece": b_eces,
    }


def _evaluate_loop_val(
    model: SavLoopModel,
    val_ds: DecisionTrainDataset,
    device: str,
    *,
    num_loops: int = 3,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate all loop depths 1..num_loops and fit adaptive stopper threshold on val."""
    model.eval()
    per_step_rows: dict[int, list[tuple[list[float], int]]] = {s: [] for s in range(1, num_loops + 1)}
    per_step_raw: dict[int, list[tuple[str, int, list[float], int]]] = {s: [] for s in range(1, num_loops + 1)}
    stopper_trace: list[tuple[list[float], list[int], int]] = []  # (stop_probs, step_preds, gold)

    n_eval = len(val_ds) if limit is None else min(limit, len(val_ds))
    with torch.inference_mode():
        for i in range(n_eval):
            ex = val_ds[i]
            if ex.hard_index is None:
                continue
            ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
            cands = torch.tensor(ex.candidate_ids, dtype=torch.long, device=device)
            out = model.forward_steps(ids, cands, num_loops=num_loops, return_all_steps=True)
            step_preds = []
            stop_probs = []
            for s_idx, (lg, st) in enumerate(zip(out["step_logits"], out["stop_logits"], strict=True), start=1):
                probs = torch.softmax(lg, dim=-1).cpu().tolist()
                per_step_rows[s_idx].append((probs, ex.hard_index))
                per_step_raw[s_idx].append((ex.kind, len(ex.candidate_ids), lg.cpu().tolist(), ex.hard_index))
                step_preds.append(int(np.argmax(probs)))
                stop_probs.append(float(torch.sigmoid(st).item()))
            stopper_trace.append((stop_probs, step_preds, ex.hard_index))

    model.train()
    step_metrics = {
        s: _classification_metrics(rows) for s, rows in per_step_rows.items()
    }

    # Sweep adaptive threshold to maximize compute savings with <0.5pt drop vs deepest step
    deep_acc = step_metrics[num_loops]["accuracy"]
    best_thr: float | None = None
    best_save = -1.0
    best_adapt_acc = deep_acc
    best_avg_steps = float(num_loops)

    for thr in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        correct = 0
        total_steps = 0
        for s_probs, s_preds, gold in stopper_trace:
            chosen_idx = num_loops - 1
            for s_i in range(num_loops - 1):
                if s_probs[s_i] >= thr:
                    chosen_idx = s_i
                    break
            total_steps += chosen_idx + 1
            if s_preds[chosen_idx] == gold:
                correct += 1
        acc = correct / max(1, len(stopper_trace))
        avg_s = total_steps / max(1, len(stopper_trace))
        save = 1.0 - (avg_s / float(num_loops))
        if acc >= deep_acc - 0.005 and save > best_save:
            best_save = save
            best_thr = thr
            best_adapt_acc = acc
            best_avg_steps = avg_s

    return {
        "count": len(stopper_trace),
        "by_depth": step_metrics,
        "raw_by_depth": per_step_raw,
        "adaptive": {
            "threshold": best_thr,
            "accuracy": best_adapt_acc,
            "avg_steps": round(best_avg_steps, 3),
            "compute_saved_pct": round(max(0.0, best_save) * 100.0, 2),
        },
    }


def _configure_trainable_params(model: SavLoopModel, *, lr_embed: float, lr_lora: float, lr_ctrl: float) -> list[dict[str, Any]]:
    """Freeze heavy 24L/16L backbone weights in BF16; train kototok embeddings + depth LoRAs + loop controls."""
    for p in model.parameters():
        p.requires_grad = False

    model.embed_tokens.weight.requires_grad = True
    embed_params = [model.embed_tokens.weight]

    lora_params: list[torch.nn.Parameter] = []
    for mod in (*model._prelude_lora, *model._depth_lora_modules, *model._coda_lora):
        for p in (*mod.lora_a, *mod.lora_b):
            p.requires_grad = True
            lora_params.append(p)

    ctrl_params: list[torch.nn.Parameter] = []
    for p in (*model.depth_attn.parameters(), model.loop_gate_logits, *model.stopper.parameters(), *model.norm.parameters()):
        p.requires_grad = True
        ctrl_params.append(p)

    n_train = sum(p.numel() for p in (*embed_params, *lora_params, *ctrl_params))
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"[params] total={n_tot/1e6:.2f}M | trainable={n_train/1e6:.2f}M "
        f"(embed={sum(p.numel() for p in embed_params)/1e6:.2f}M, "
        f"lora={sum(p.numel() for p in lora_params)/1e6:.2f}M, "
        f"ctrl={sum(p.numel() for p in ctrl_params)/1e6:.3f}M)",
        flush=True,
    )
    return [
        {"params": embed_params, "lr": lr_embed, "weight_decay": 0.0},
        {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
        {"params": ctrl_params, "lr": lr_ctrl, "weight_decay": 0.0},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compact SavLoop-v2 model with kototok")
    parser.add_argument("--source-model", default=str(ROOT / "var/models/sav-0.8b-v1/merged"))
    parser.add_argument("--kototok-dir", default=str(ROOT / "var/kototok_v2/hf_tok_48k"))
    parser.add_argument("--train-file", default=str(ROOT / "data/processed_v3/train.jsonl"))
    parser.add_argument("--val-file", default=str(ROOT / "data/processed_v3/val.jsonl"))
    parser.add_argument("--out-dir", default=str(ROOT / "var/models/sav-v2-loop-556m"))
    parser.add_argument("--variant", choices=["24l", "16l"], default="24l")
    parser.add_argument("--max-loops", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--stage1-per-slice", type=int, default=550)
    parser.add_argument("--stage2-samples", type=int, default=1000)
    parser.add_argument("--stage1-epochs", type=int, default=1)
    parser.add_argument("--stage2-epochs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-row-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_loops < 2:
        parser.error("--max-loops must be at least 2")

    t_start = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = out_dir / "tokenizer_staging"

    print(f"=== SavLoop-v2 Training ({args.variant}, max_loops={args.max_loops}) ===", flush=True)
    koto_tok = prepare_kototok_tokenizer(args.kototok_dir, args.source_model, tok_dir)
    src_tok = AutoTokenizer.from_pretrained(args.source_model)
    layout = DecisionLayout(koto_tok)
    print(f"[tok] kototok vocab={len(koto_tok)}, DecisionLayout labels={len(layout.labels)}", flush=True)

    train_all = load_jsonl(args.train_file)
    val_all = load_jsonl(args.val_file)
    stage1_samples = _balanced_stage1_subset(train_all, max_per_slice=args.stage1_per_slice, seed=args.seed)
    stage2_samples = _rlcd_stage2_subset(train_all, max_samples=args.stage2_samples, seed=args.seed + 1)

    # Precompute frozen sav-0.8b-v1 teacher probabilities once for distillation
    unique_samples: dict[str, DecisionSample] = {}
    for s in (*stage1_samples, *stage2_samples):
        unique_samples[s.id] = s
    teacher_cache = out_dir.parent / "teacher_probs_v1_cache.json"
    teacher_map = _precompute_teacher_probs(
        args.source_model, list(unique_samples.values()), device=device, cache_path=teacher_cache
    )
    stage1_samples = _attach_teacher_probs(stage1_samples, teacher_map)
    stage2_samples = _attach_teacher_probs(stage2_samples, teacher_map)
    print(
        f"[data] stage1={len(stage1_samples)}, stage2={len(stage2_samples)}, val={len(val_all)}, "
        f"teacher_cached={len(teacher_map)}",
        flush=True,
    )

    # Build TokAlign embeddings & SavLoopModel
    src_model_cpu = AutoModelForImageTextToText.from_pretrained(args.source_model, dtype=torch.bfloat16)
    W_koto, t_stats = transplant_embeddings_tokalign(
        src_model_cpu.model.language_model.embed_tokens.weight, src_tok, koto_tok
    )
    del src_model_cpu

    if args.variant == "24l":
        prelude_l, core_l, coda_l = 8, 8, 8
        src_indices = list(range(24))
    else:
        prelude_l, core_l, coda_l = 4, 8, 4
        src_indices = list(range(4)) + list(range(8, 16)) + list(range(20, 24))

    model = SavLoopModel.from_source_qwen35(
        args.source_model,
        W_koto,
        prelude_layers=prelude_l,
        core_layers=core_l,
        coda_layers=coda_l,
        source_layer_indices=src_indices,
        max_loops=args.max_loops,
        default_eval_loops=2,
        depth_lora_rank=args.lora_rank,
        depth_lora_alpha=float(args.lora_rank),
        pad_token_id=koto_tok.pad_token_id,
        eos_token_id=koto_tok.eos_token_id,
        bos_token_id=koto_tok.bos_token_id,
        dtype=torch.bfloat16,
    ).to(device)
    model.depth_attn = model.depth_attn.float()
    model.loop_gate_logits.data = model.loop_gate_logits.data.float()
    model.stopper = model.stopper.float()
    model.set_gradient_checkpointing(True)

    breakdown = model.parameter_breakdown()
    print(f"[arch] breakdown (M): { {k: round(v/1e6, 2) for k, v in breakdown.items()} }", flush=True)

    # Datasets compiled with kototok tokenizer
    ds_stage1 = DecisionTrainDataset(
        stage1_samples,
        koto_tok,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=args.max_row_tokens,
        twice_max_tokens=LOOP_TWICE_MAX_TOKENS,
        permute_choices=True,
        include_order_pair=True,
        seed=args.seed,
    )
    ds_stage2 = DecisionTrainDataset(
        stage2_samples,
        koto_tok,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=args.max_row_tokens,
        twice_max_tokens=LOOP_TWICE_MAX_TOKENS,
        permute_choices=True,
        include_order_pair=True,
        seed=args.seed + 7,
    )
    ds_val = DecisionTrainDataset(
        val_all,
        koto_tok,
        layout="header",
        repeat_mode="auto",
        max_row_tokens=args.max_row_tokens,
        twice_max_tokens=LOOP_TWICE_MAX_TOKENS,
        permute_choices=False,
        include_order_pair=False,
        seed=args.seed,
    )

    def run_stage(
        stage_name: str,
        ds: DecisionTrainDataset,
        epochs: int,
        lr_embed: float,
        lr_lora: float,
        lr_ctrl: float,
        alpha_kl: float,
        lambda_brier: float,
        order_w: float,
        self_distill_w: float,
        stopper_w: float,
    ) -> None:
        param_groups = _configure_trainable_params(model, lr_embed=lr_embed, lr_lora=lr_lora, lr_ctrl=lr_ctrl)
        opt = torch.optim.AdamW(param_groups, fused=(device == "cuda"))
        total_opt_steps = max(1, math.ceil(len(ds) / args.grad_accum) * epochs)
        warmup = max(1, int(total_opt_steps * 0.08))

        def lr_fn(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = min(1.0, (step - warmup) / max(1, total_opt_steps - warmup))
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        model.train()
        opt.zero_grad(set_to_none=True)
        rng = random.Random(args.seed + (100 if stage_name == "stage2" else 0))

        opt_step = 0
        running_loss = 0.0
        running_n = 0
        t_stage = time.perf_counter()

        for ep in range(epochs):
            ds.set_epoch(ep)
            indices = list(range(len(ds)))
            rng.shuffle(indices)

            for step_i, idx in enumerate(indices, start=1):
                ex = ds[idx]
                if ex.hard_index is None and ex.teacher_probs is None:
                    continue

                # Kolokolov (2026): sample R starting from R=2 so gates stay active (0.6-0.9), never R=1 only!
                r_train = rng.choice([2, args.max_loops]) if args.max_loops >= 3 else 2

                ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
                cands = torch.tensor(ex.candidate_ids, dtype=torch.long, device=device)
                out = model.forward_steps(ids, cands, num_loops=r_train, return_all_steps=True)
                step_logits = out["step_logits"]
                stop_logits = out["stop_logits"]

                # Final deepest loop task loss (CE + Teacher KL + Brier)
                z_deep = step_logits[-1]
                loss_deep = candidate_decision_loss_torch(
                    z_deep,
                    hard_index=ex.hard_index,
                    teacher_probs=ex.teacher_probs,
                    alpha_kl=alpha_kl,
                    lambda_brier=lambda_brier,
                )

                # Intermediate loop steps: LEV joint task loss + LoopOPD self-distillation from deepest loop
                deep_probs = torch.softmax(z_deep.detach(), dim=-1)
                deep_pred = int(deep_probs.argmax().item())
                loss_inter = torch.tensor(0.0, device=device)
                loss_stop = torch.tensor(0.0, device=device)
                n_inter = max(1, len(step_logits) - 1)
                for r_idx in range(len(step_logits) - 1):
                    z_r = step_logits[r_idx]
                    l_task_r = candidate_decision_loss_torch(
                        z_r,
                        hard_index=ex.hard_index,
                        teacher_probs=ex.teacher_probs,
                        alpha_kl=alpha_kl,
                        lambda_brier=lambda_brier,
                    )
                    log_p_r = torch.log_softmax(z_r, dim=-1)
                    l_self = F.kl_div(log_p_r, deep_probs, reduction="sum")
                    loss_inter = loss_inter + (0.5 * l_task_r + self_distill_w * l_self) / n_inter

                    # LEV stopper target: does step r already agree with deepest step?
                    agree = 1.0 if int(z_r.detach().argmax().item()) == deep_pred else 0.0
                    loss_stop = loss_stop + F.binary_cross_entropy_with_logits(
                        stop_logits[r_idx], torch.tensor(agree, device=device)
                    ) / n_inter

                # Anti-overconfidence logit regularization
                loss_l2 = 1e-4 * (z_deep.pow(2).mean())

                # Order-flip consistency KL on 35% of choice items (keeps latency reasonable)
                loss_ord = torch.tensor(0.0, device=device)
                if (
                    order_w > 0
                    and ex.perm_input_ids is not None
                    and ex.perm_candidate_ids is not None
                    and ex.perm_indices is not None
                    and rng.random() < 0.35
                ):
                    p_ids = torch.tensor([ex.perm_input_ids], dtype=torch.long, device=device)
                    p_cands = torch.tensor(ex.perm_candidate_ids, dtype=torch.long, device=device)
                    p_out = model.forward_steps(p_ids, p_cands, num_loops=2, return_all_steps=False)
                    loss_ord = order_consistency_kl_torch(z_deep, p_out["logits"], ex.perm_indices)

                total_loss = loss_deep + 0.5 * loss_inter + stopper_w * loss_stop + order_w * loss_ord + loss_l2
                (total_loss / args.grad_accum).backward()

                running_loss += float(total_loss.detach().item())
                running_n += 1

                if step_i % args.grad_accum == 0 or step_i == len(indices):
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                    )
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1
                    if opt_step % 25 == 0 or step_i == len(indices):
                        gates = [round(float(torch.sigmoid(g).item()), 3) for g in model.loop_gate_logits]
                        print(
                            f"[{stage_name}] ep={ep+1} opt={opt_step}/{total_opt_steps} "
                            f"loss={running_loss/max(1,running_n):.4f} gates={gates} "
                            f"elapsed={time.perf_counter()-t_stage:.1f}s",
                            flush=True,
                        )
                        running_loss = 0.0
                        running_n = 0

    # Stage 1: Full balanced distillation + looped adaptation
    run_stage(
        "stage1",
        ds_stage1,
        epochs=args.stage1_epochs,
        lr_embed=5e-5,
        lr_lora=2.5e-4,
        lr_ctrl=1e-3,
        alpha_kl=0.55,
        lambda_brier=0.25,
        order_w=0.20,
        self_distill_w=0.25,
        stopper_w=0.15,
    )

    # Quick mid-val check (400 samples)
    mid_val = _evaluate_loop_val(model, ds_val, device, num_loops=args.max_loops, limit=400)
    print(
        f"[mid-val 400] R=1:{mid_val['by_depth'][1]['accuracy']*100:.2f}% | "
        f"R=2:{mid_val['by_depth'][2]['accuracy']*100:.2f}% | "
        f"R={args.max_loops}:{mid_val['by_depth'][args.max_loops]['accuracy']*100:.2f}% | "
        f"adaptive:{mid_val['adaptive']}",
        flush=True,
    )

    # Stage 2: RLCD calibration & hard-negative / JA / score polish
    run_stage(
        "stage2",
        ds_stage2,
        epochs=args.stage2_epochs,
        lr_embed=1.5e-5,
        lr_lora=8e-5,
        lr_ctrl=4e-4,
        alpha_kl=0.40,
        lambda_brier=0.45,
        order_w=0.25,
        self_distill_w=0.20,
        stopper_w=0.20,
    )

    # Full held-out validation evaluation across depths + Per-Bucket Temperature Calibration!
    print("[val] Evaluating full held-out val set across depths 1..max_loops...", flush=True)
    full_val = _evaluate_loop_val(model, ds_val, device, num_loops=args.max_loops, limit=None)
    best_depth = max(full_val["by_depth"], key=lambda d: full_val["by_depth"][d]["accuracy"])
    model.config.default_eval_loops = int(best_depth)
    model.config.adaptive_threshold = full_val["adaptive"]["threshold"]

    prim_temps, bucket_temps = _fit_bucket_temperatures(full_val["raw_by_depth"][best_depth])
    calib_prim = _bucket_macro_ece(full_val["raw_by_depth"][best_depth], prim_temps, bucket_temps=None)
    calib_bucket = _bucket_macro_ece(full_val["raw_by_depth"][best_depth], prim_temps, bucket_temps=bucket_temps)

    print(
        f"[val full={full_val['count']}] "
        + " | ".join(
            f"R={d}: acc={m['accuracy']*100:.2f}% ece={m['ece']:.4f}"
            for d, m in sorted(full_val["by_depth"].items())
        ),
        flush=True,
    )
    print(f"[val adaptive] {full_val['adaptive']}", flush=True)
    print(
        f"[calib best_depth={best_depth}] prim_ECE={calib_prim['overall']['ece']:.4f} "
        f"(bucket_macro={calib_prim['bucket_macro_ece']:.4f}) -> "
        f"per_bucket_ECE={calib_bucket['overall']['ece']:.4f} "
        f"(bucket_macro={calib_bucket['bucket_macro_ece']:.4f})",
        flush=True,
    )

    # Save final checkpoint + kototok tokenizer + calibration.json + summary
    model.save_pretrained(out_dir)
    koto_tok.save_pretrained(out_dir)
    shutil.rmtree(tok_dir, ignore_errors=True)

    calib_payload = {
        "best_depth": int(best_depth),
        "adaptive_threshold": model.config.adaptive_threshold,
        "temperatures": prim_temps,
        "bucket_temperatures": bucket_temps,
        "val_uncalibrated": full_val["by_depth"][best_depth],
        "val_calibrated_primitive": calib_prim,
        "val_calibrated_bucket": calib_bucket,
    }
    (out_dir / "calibration.json").write_text(
        json.dumps(calib_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    save_transplant_report(
        out_dir,
        {
            "variant": args.variant,
            "kototok_vocab_size": len(koto_tok),
            "transplant_stats": t_stats,
            "parameter_breakdown": breakdown,
            "loop_gates": [round(float(torch.sigmoid(g).item()), 4) for g in model.loop_gate_logits],
            "val_by_depth": full_val["by_depth"],
            "val_adaptive": full_val["adaptive"],
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
        },
    )
    print(f"[done] Saved SavLoop-v2 checkpoint to {out_dir} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
