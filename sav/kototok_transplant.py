"""Build a compact kototok HF tokenizer with chat template and TokAlign embedding transplant."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from sav.layout import DecisionLayout

CHAT_SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
)


def prepare_kototok_tokenizer(
    kototok_hf_dir: str | Path,
    source_model_dir: str | Path,
    output_dir: str | Path,
) -> PreTrainedTokenizerFast:
    """Copy a kototok HF tokenizer, attach source chat special tokens/template, and verify DecisionLayout."""
    koto_path = Path(kototok_hf_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok_json = koto_path / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"kototok tokenizer.json not found at {tok_json}")

    source_tok = AutoTokenizer.from_pretrained(str(source_model_dir))
    koto_tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_json))

    # Add chat special tokens that match the source model's chat_template
    to_add = [t for t in CHAT_SPECIAL_TOKENS if t not in koto_tok.get_vocab()]
    if to_add:
        koto_tok.add_special_tokens({"additional_special_tokens": to_add})
    koto_tok.eos_token = "<|im_end|>"
    koto_tok.pad_token = "<|endoftext|>"

    if getattr(source_tok, "chat_template", None):
        koto_tok.chat_template = source_tok.chat_template

    # Save first, reload cleanly, and validate DecisionLayout invariants
    koto_tok.save_pretrained(str(out_path))
    reloaded = AutoTokenizer.from_pretrained(str(out_path))
    layout = DecisionLayout(reloaded)
    if len(layout.labels) != 255:
        raise RuntimeError(f"expected 255 decision labels, got {len(layout.labels)}")
    return reloaded


def transplant_embeddings_tokalign(
    source_embed_weight: torch.Tensor,
    source_tok: Any,
    target_tok: Any,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Transplant source embeddings into a compact kototok vocabulary via exact + norm-matched subword init."""
    src_w = source_embed_weight.detach().float().cpu()
    vocab_size = len(target_tok)
    hidden_size = int(src_w.shape[1])
    out_w = torch.zeros((vocab_size, hidden_size), dtype=torch.float32)

    src_vocab = source_tok.get_vocab()
    mean_vec = src_w.mean(dim=0)

    stats = {"exact_special": 0, "exact_1tok": 0, "multi_subword": 0, "fallback_mean": 0}
    special_set = set(CHAT_SPECIAL_TOKENS)

    for tid in range(vocab_size):
        raw_tok = target_tok.convert_ids_to_tokens(tid)
        if raw_tok in special_set and raw_tok in src_vocab:
            out_w[tid] = src_w[int(src_vocab[raw_tok])]
            stats["exact_special"] += 1
            continue

        decoded = target_tok.decode([tid], skip_special_tokens=False)
        qids = source_tok.encode(decoded, add_special_tokens=False) if decoded else []
        if len(qids) == 1:
            out_w[tid] = src_w[qids[0]]
            stats["exact_1tok"] += 1
        elif len(qids) > 1:
            vecs = src_w[qids]
            avg = vecs.mean(dim=0)
            avg_norm = avg.norm().clamp(min=1e-6)
            ref_norm = vecs.norm(dim=-1).mean()
            out_w[tid] = avg * (ref_norm / avg_norm)
            stats["multi_subword"] += 1
        else:
            out_w[tid] = mean_vec
            stats["fallback_mean"] += 1

    return out_w, stats


def save_transplant_report(out_dir: str | Path, payload: dict[str, Any]) -> None:
    out_path = Path(out_dir) / "transplant_meta.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.is_file():
        shutil.copy2(src, dst)
