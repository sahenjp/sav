"""DecisionEngine implementation serving SavLoopModel checkpoints."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ..layout import CompiledRow
from .base import DecisionEngine


class SavLoopDecisionEngine(DecisionEngine):
    """Serve a compact kototok + Looped Decision Transformer checkpoint."""

    backend = "loop"

    def __init__(
        self,
        model_dir: str,
        *,
        attention_mode: Literal["causal", "bidirectional_prompt"] = "causal",
        device: str | None = None,
        dtype: str | None = None,
        num_loops: int | None = None,
        adaptive_threshold: float | None = None,
        max_row_tokens: int = 32768,
        twice_max_tokens: int | None = None,
    ):
        if attention_mode != "causal":
            raise ValueError("the loop backend supports only causal attention")

        import torch
        from transformers import AutoTokenizer

        from ..loop_model import LOOP_TWICE_MAX_TOKENS, SavLoopModel

        self.torch = torch
        self.model_name_or_path = model_dir
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        torch_dtype = getattr(torch, dtype) if dtype else torch.bfloat16
        self.model = SavLoopModel.from_pretrained(model_dir, device=device, dtype=torch_dtype)
        self.model.eval()
        self.device = torch.device(device) if device else next(self.model.parameters()).device
        default_loops = (
            self.model.config.max_loops
            if adaptive_threshold is not None
            else self.model.config.default_eval_loops
        )
        self.num_loops = num_loops if num_loops is not None else default_loops
        self.adaptive_threshold = adaptive_threshold
        self.last_steps_executed: int = self.num_loops

        super().__init__(
            tokenizer,
            attention_mode=attention_mode,
            max_row_tokens=max_row_tokens,
            twice_max_tokens=(LOOP_TWICE_MAX_TOKENS if twice_max_tokens is None else twice_max_tokens),
        )
        self.load_calibration_if_present(model_dir)

    def _candidate_logits(self, row: CompiledRow) -> Sequence[float]:
        torch = self.torch
        ids = torch.tensor([row.input_ids], dtype=torch.long, device=self.device)
        cands = torch.tensor(row.candidate_ids, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = self.model.forward_steps(
                ids,
                cands,
                num_loops=self.num_loops,
                return_all_steps=False,
                adaptive_threshold=self.adaptive_threshold,
            )
            self.last_steps_executed = int(out["steps_executed"])
            return out["logits"].detach().float().cpu().tolist()
