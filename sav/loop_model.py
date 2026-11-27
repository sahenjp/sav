"""SavLoop: Compact Looped Decision Transformer with kototok vocabulary, Relaxed Recursive
Depth-Wise LoRA, ARLoop Sliding-Window Depth Attention, Parcae/ODE Bounded Damping, and
LEV Multi-Step Adaptive Stopper.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModelForImageTextToText
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

LOOP_TWICE_MAX_TOKENS = 512


@dataclass
class SavLoopConfig:
    """Architecture configuration for SavLoopModel."""

    base_model_type: str = "qwen3_5_text"
    vocab_size: int = 50859
    hidden_size: int = 1024
    num_unique_layers: int = 24
    prelude_layers: int = 8
    core_layers: int = 8
    coda_layers: int = 8
    max_loops: int = 3
    default_eval_loops: int = 2
    depth_lora_rank: int = 16
    depth_lora_alpha: float = 16.0
    depth_attn_window: int = 4
    init_step0_gate: float = 0.85
    init_loop_gate: float = 0.50
    adaptive_threshold: float | None = None
    source_layer_indices: list[int] | None = None
    text_config: dict[str, Any] | None = None


class DepthLoRALinear(nn.Module):
    """Shared linear projection with per-loop-step Relaxed Recursive LoRA adapters."""

    def __init__(
        self,
        base_linear: nn.Linear,
        max_loops: int,
        rank: int = 16,
        alpha: float = 16.0,
    ):
        super().__init__()
        self.base = base_linear
        self.max_loops = int(max_loops)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(max(1, rank))
        self.active_step: int = 0

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dtype = base_linear.weight.dtype
        device = base_linear.weight.device

        self.lora_a = nn.ParameterList()
        self.lora_b = nn.ParameterList()
        for _ in range(self.max_loops):
            a = nn.Parameter(torch.empty((rank, in_f), dtype=dtype, device=device))
            b = nn.Parameter(torch.zeros((out_f, rank), dtype=dtype, device=device))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.lora_a.append(a)
            self.lora_b.append(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.rank <= 0:
            return out
        step = min(max(0, self.active_step), self.max_loops - 1)
        a = self.lora_a[step]
        b = self.lora_b[step]
        delta = F.linear(F.linear(x, a), b) * self.scaling
        return out + delta


class SlidingWindowDepthAttention(nn.Module):
    """ARLoop-style selective depth-attention over the most recent W recurrent states."""

    def __init__(self, hidden_size: int, max_loops: int, window: int = 4):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_loops = int(max_loops)
        self.window = int(window)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        # Per-step learned query vector over depth states (zero-init -> smooth bias toward latest state)
        self.step_queries = nn.Parameter(torch.zeros(max_loops, hidden_size))
        self.recency_bias = nn.Parameter(torch.tensor(2.0))

    def forward(self, history: list[torch.Tensor], step: int) -> torch.Tensor:
        if len(history) == 1:
            return history[0]
        recent = history[-self.window :]
        stacked = torch.stack(recent, dim=0)  # [W, B, L, D]
        normed = self.norm(stacked)
        q = self.step_queries[min(step, self.max_loops - 1)].to(dtype=normed.dtype)
        scores = torch.einsum("w b l d, d -> w b l", normed, q) / math.sqrt(self.hidden_size)
        # Mild recency bias so initialization starts close to standard residual recurrence
        w = len(recent)
        rec = torch.linspace(-1.0, 0.0, w, device=scores.device, dtype=scores.dtype)
        scores = scores + (self.recency_bias.to(dtype=scores.dtype) * rec).view(w, 1, 1)
        weights = torch.softmax(scores, dim=0).unsqueeze(-1)  # [W, B, L, 1]
        return (stacked * weights).sum(dim=0)


class AdaptiveStopper(nn.Module):
    """LEV-style lightweight stopper predicting whether step r already matches deepest step."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.net = nn.Sequential(
            nn.Linear(hidden_size + 4, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, final_hidden: torch.Tensor, cand_logits: torch.Tensor, step_frac: float) -> torch.Tensor:
        h = self.norm(final_hidden.float())
        probs = torch.softmax(cand_logits.float(), dim=-1)
        sorted_p, _ = torch.sort(probs, descending=True)
        top1 = sorted_p[0]
        margin = sorted_p[0] - (sorted_p[1] if sorted_p.numel() > 1 else torch.tensor(0.0, device=h.device))
        k = max(2, int(probs.numel()))
        ent = -(probs * torch.log(probs.clamp(min=1e-9))).sum() / math.log(float(k))
        feats = torch.stack(
            [
                top1,
                margin,
                ent,
                torch.tensor(float(step_frac), device=h.device, dtype=torch.float32),
            ]
        )
        x = torch.cat([h, feats], dim=-1)
        return self.net(x).squeeze(-1)


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


CORE_LORA_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _wrap_core_with_depth_lora(
    core_layers: nn.ModuleList,
    max_loops: int,
    rank: int,
    alpha: float,
) -> list[DepthLoRALinear]:
    wrapped: list[DepthLoRALinear] = []
    if rank <= 0:
        return wrapped
    for layer in core_layers:
        for parent_name, parent_mod in list(layer.named_modules()):
            for child_name, child in list(parent_mod.named_children()):
                if isinstance(child, nn.Linear) and child_name in CORE_LORA_TARGET_SUFFIXES:
                    mod = DepthLoRALinear(child, max_loops=max_loops, rank=rank, alpha=alpha)
                    setattr(parent_mod, child_name, mod)
                    wrapped.append(mod)
    return wrapped


class SavLoopModel(nn.Module):
    """Text-only compact Looped Decision Transformer built on Qwen3.5 hybrid blocks + kototok."""

    def __init__(self, config: SavLoopConfig, text_model: Qwen3_5TextModel):
        super().__init__()
        self.config = config
        self.embed_tokens = text_model.embed_tokens
        self.rotary_emb = text_model.rotary_emb
        self.norm = text_model.norm

        layers = list(text_model.layers)
        expected = config.prelude_layers + config.core_layers + config.coda_layers
        if len(layers) != expected:
            raise ValueError(f"expected {expected} layers, got {len(layers)}")

        p = config.prelude_layers
        c = config.core_layers
        self.prelude = nn.ModuleList(layers[:p])
        self.core = nn.ModuleList(layers[p : p + c])
        self.coda = nn.ModuleList(layers[p + c :])

        self.layer_types = list(text_model.config.layer_types)
        self.prelude_types = self.layer_types[:p]
        self.core_types = self.layer_types[p : p + c]
        self.coda_types = self.layer_types[p + c :]

        # Optional single-step adapters on prelude/coda during training (rank=8 -> merged on save or kept tiny)
        self.outer_lora_rank = max(0, config.depth_lora_rank // 2)
        self._prelude_lora = _wrap_core_with_depth_lora(
            self.prelude, max_loops=1, rank=self.outer_lora_rank, alpha=config.depth_lora_alpha / 2.0
        )
        self._coda_lora = _wrap_core_with_depth_lora(
            self.coda, max_loops=1, rank=self.outer_lora_rank, alpha=config.depth_lora_alpha / 2.0
        )

        # Relaxed Recursive Depth-Wise LoRA on shared core
        self._depth_lora_modules = _wrap_core_with_depth_lora(
            self.core,
            max_loops=config.max_loops,
            rank=config.depth_lora_rank,
            alpha=config.depth_lora_alpha,
        )

        # ARLoop sliding-window depth attention residual
        self.depth_attn = SlidingWindowDepthAttention(
            hidden_size=config.hidden_size,
            max_loops=config.max_loops,
            window=config.depth_attn_window,
        )

        # Parcae/ODE bounded per-loop residual damping gates
        init_gates = [_logit(config.init_step0_gate)] + [
            _logit(config.init_loop_gate) for _ in range(max(0, config.max_loops - 1))
        ]
        self.loop_gate_logits = nn.Parameter(torch.tensor(init_gates, dtype=torch.float32))

        # LEV lightweight adaptive stopper
        self.stopper = AdaptiveStopper(hidden_size=config.hidden_size)
        self.gradient_checkpointing = False

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def _set_core_step(self, step: int) -> None:
        for mod in self._depth_lora_modules:
            mod.active_step = step

    def _run_block(
        self,
        block: nn.ModuleList,
        block_types: list[str],
        h: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        causal_mask: torch.Tensor,
        pos_ids: torch.Tensor,
        core_step: int | None = None,
    ) -> torch.Tensor:
        for layer, ltype in zip(block, block_types, strict=True):
            attn_mask = causal_mask if ltype == "full_attention" else None
            if self.gradient_checkpointing and self.training:
                def _fn(hidden: torch.Tensor, _layer=layer, _mask=attn_mask, _step=core_step) -> torch.Tensor:
                    previous_steps: list[int] = []
                    if _step is not None:
                        previous_steps = [mod.active_step for mod in self._depth_lora_modules]
                        self._set_core_step(_step)
                    try:
                        out = _layer(
                            hidden,
                            position_embeddings=pos_emb,
                            attention_mask=_mask,
                            position_ids=pos_ids,
                            use_cache=False,
                        )
                    finally:
                        if _step is not None:
                            for mod, previous_step in zip(self._depth_lora_modules, previous_steps, strict=True):
                                mod.active_step = previous_step
                    return out[0] if isinstance(out, tuple) else out

                h = torch.utils.checkpoint.checkpoint(_fn, h, use_reentrant=False)
            else:
                out = layer(
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                )
                h = out[0] if isinstance(out, tuple) else out
        return h

    def _readout_logits(self, h: torch.Tensor, candidate_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self.norm(h)
        final_h = normed[0, -1].float()
        w = self.embed_tokens.weight.index_select(0, candidate_ids).float()
        return w @ final_h, final_h

    def forward_steps(
        self,
        input_ids: torch.Tensor,
        candidate_ids: torch.Tensor,
        *,
        num_loops: int | None = None,
        return_all_steps: bool = True,
        adaptive_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run Prelude -> R loops of Shared Core -> Coda readout(s) + adaptive stopper."""
        r_max = int(num_loops if num_loops is not None else self.config.default_eval_loops)
        r_max = max(1, min(r_max, self.config.max_loops))

        h = self.embed_tokens(input_ids)
        seq_len = int(input_ids.shape[1])
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        pos_3d = pos_ids.unsqueeze(0).expand(3, -1, -1)
        pos_emb = self.rotary_emb(h, pos_3d)
        causal_mask = torch.triu(
            torch.full((1, 1, seq_len, seq_len), float("-inf"), dtype=h.dtype, device=input_ids.device),
            diagonal=1,
        )

        # Prelude
        h = self._run_block(self.prelude, self.prelude_types, h, pos_emb, causal_mask, pos_ids)
        history: list[torch.Tensor] = [h]

        step_logits: list[torch.Tensor] = []
        stop_logits: list[torch.Tensor] = []
        steps_executed = 0

        for step in range(r_max):
            steps_executed = step + 1
            h_in = self.depth_attn(history, step)
            self._set_core_step(step)
            h_core = self._run_block(self.core, self.core_types, h_in, pos_emb, causal_mask, pos_ids, core_step=step)
            alpha = torch.sigmoid(self.loop_gate_logits[step]).to(dtype=h.dtype)
            h_next = h_in + alpha * (h_core - h_in)
            history.append(h_next)

            need_readout = return_all_steps or (adaptive_threshold is not None) or (step == r_max - 1)
            if need_readout:
                h_out = self._run_block(self.coda, self.coda_types, h_next, pos_emb, causal_mask, pos_ids)
                logits_r, final_h = self._readout_logits(h_out, candidate_ids)
                stop_r = self.stopper(final_h.detach(), logits_r.detach(), float(step + 1) / float(self.config.max_loops))
                step_logits.append(logits_r)
                stop_logits.append(stop_r)
                if (
                    adaptive_threshold is not None
                    and step < r_max - 1
                    and float(torch.sigmoid(stop_r).item()) >= float(adaptive_threshold)
                ):
                    break

        return {
            "logits": step_logits[-1],
            "step_logits": step_logits,
            "stop_logits": stop_logits,
            "steps_executed": steps_executed,
        }

    def parameter_breakdown(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        embed = self.embed_tokens.weight.numel()
        depth_lora = sum(
            p.numel()
            for m in (*self._prelude_lora, *self._depth_lora_modules, *self._coda_lora)
            for p in (*m.lora_a, *m.lora_b)
        )
        control = (
            sum(p.numel() for p in self.depth_attn.parameters())
            + self.loop_gate_logits.numel()
            + sum(p.numel() for p in self.stopper.parameters())
        )
        backbone = total - embed - depth_lora - control
        return {
            "total": int(total),
            "embed": int(embed),
            "backbone_layers": int(backbone),
            "depth_lora": int(depth_lora),
            "loop_control": int(control),
        }

    @classmethod
    def from_source_qwen35(
        cls,
        source_model_dir: str | Path,
        kototok_embed_weight: torch.Tensor,
        *,
        prelude_layers: int = 8,
        core_layers: int = 8,
        coda_layers: int = 8,
        source_layer_indices: list[int] | None = None,
        max_loops: int = 3,
        default_eval_loops: int = 2,
        depth_lora_rank: int = 16,
        depth_lora_alpha: float = 16.0,
        pad_token_id: int | None = None,
        eos_token_id: int | None = None,
        bos_token_id: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> SavLoopModel:
        """Construct a text-only SavLoopModel initialized from a pretrained Qwen3.5 checkpoint."""
        src = AutoModelForImageTextToText.from_pretrained(str(source_model_dir), dtype=dtype)
        text_model: Qwen3_5TextModel = src.model.language_model
        full_layers = list(text_model.layers)
        full_types = list(text_model.config.layer_types)

        if source_layer_indices is None:
            source_layer_indices = list(range(len(full_layers)))
        if len(source_layer_indices) != (prelude_layers + core_layers + coda_layers):
            raise ValueError("source_layer_indices length must equal prelude + core + coda layers")

        text_model.layers = nn.ModuleList([full_layers[i] for i in source_layer_indices])
        text_model.config.num_hidden_layers = len(source_layer_indices)
        text_model.config.layer_types = [full_types[i] for i in source_layer_indices]
        text_model.config.vocab_size = int(kototok_embed_weight.shape[0])
        text_model.config.pad_token_id = pad_token_id
        text_model.config.eos_token_id = eos_token_id
        text_model.config.bos_token_id = bos_token_id
        text_model.config.use_cache = False

        new_embed = nn.Embedding(
            int(kototok_embed_weight.shape[0]),
            int(kototok_embed_weight.shape[1]),
            dtype=dtype,
        )
        new_embed.weight.data.copy_(kototok_embed_weight.to(dtype=dtype))
        text_model.embed_tokens = new_embed

        cfg = SavLoopConfig(
            vocab_size=int(kototok_embed_weight.shape[0]),
            hidden_size=int(kototok_embed_weight.shape[1]),
            num_unique_layers=len(source_layer_indices),
            prelude_layers=prelude_layers,
            core_layers=core_layers,
            coda_layers=coda_layers,
            max_loops=max_loops,
            default_eval_loops=default_eval_loops,
            depth_lora_rank=depth_lora_rank,
            depth_lora_alpha=depth_lora_alpha,
            source_layer_indices=list(source_layer_indices),
            text_config=text_model.config.to_dict(),
        )
        return cls(cfg, text_model)

    def save_pretrained(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "sav_loop_config.json").write_text(
            json.dumps(asdict(self.config), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(out / "model.safetensors"))

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> SavLoopModel:
        root = Path(model_dir)
        raw_cfg = json.loads((root / "sav_loop_config.json").read_text(encoding="utf-8"))
        cfg = SavLoopConfig(**raw_cfg)
        text_cfg_dict = dict(cfg.text_config or {})
        text_cfg_dict.pop("model_type", None)
        text_cfg = AutoConfig.for_model(cfg.base_model_type, **text_cfg_dict)
        text_model = Qwen3_5TextModel(text_cfg).to(dtype=dtype)
        model = cls(cfg, text_model)
        # Set control head dtypes before copying weights to preserve their precision.
        model.depth_attn = model.depth_attn.float()
        model.loop_gate_logits.data = model.loop_gate_logits.data.float()
        model.stopper = model.stopper.float()
        state = load_file(str(root / "model.safetensors"))
        model.load_state_dict(state, strict=True)
        if device:
            model = model.to(device)
        return model
