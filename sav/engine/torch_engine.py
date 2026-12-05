"""PyTorch/Transformers decision engine.

Torch and Transformers are imported lazily inside the constructor so the rest of the
package remains importable in lightweight environments.
"""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Sequence
from contextlib import suppress
from typing import Any, Literal

from ..layout import CompiledRow
from .base import DecisionEngine


def resolve_torch_device_and_dtype(
    torch_module: Any,
    device: str | None,
    dtype: str | None,
) -> tuple[Any, Any]:
    """Resolve device/dtyp strings, honoring ``"auto"`` for zero-config selection.

    ``device="auto"`` picks cuda, then Apple Silicon MPS, then CPU. ``device=None`` (or
    an empty string) keeps the historical backward-compatible behavior: no device
    pinning at load time. ``dtype="auto"`` picks bfloat16/float16 on CUDA (bf16 only
    when supported), float16 on MPS, and float32 on CPU.
    """
    resolved_device = None
    if device == "auto":
        if torch_module.cuda.is_available():
            resolved_device = torch_module.device("cuda")
        else:
            mps = getattr(torch_module.backends, "mps", None)
            if mps is not None and mps.is_available():
                resolved_device = torch_module.device("mps")
            else:
                resolved_device = torch_module.device("cpu")
    elif device:
        resolved_device = torch_module.device(device)

    if dtype == "auto":
        device_type = resolved_device.type if resolved_device is not None else "cpu"
        if device_type == "cuda":
            resolved_dtype = (
                torch_module.bfloat16 if torch_module.cuda.is_bf16_supported() else torch_module.float16
            )
        elif device_type == "mps":
            resolved_dtype = torch_module.float16
        else:
            resolved_dtype = torch_module.float32
    elif dtype:
        resolved_dtype = getattr(torch_module, dtype)
    else:
        resolved_dtype = None
    return resolved_device, resolved_dtype


def resolve_4bit_compute_dtype(torch_module: Any, device_type: str, torch_dtype: Any) -> Any:
    """4-bit compute dtype follows the resolved auto dtype policy.

    An explicit ``--dtype`` wins; otherwise bfloat16 is used on bf16-capable
    CUDA (sm_80+ / ROCm) and float16 on older CUDA / MPS instead of always
    falling back to float16.
    """
    if torch_dtype is not None:
        return torch_dtype
    if device_type == "cuda" and torch_module.cuda.is_bf16_supported():
        return torch_module.bfloat16
    return torch_module.float16


class TorchDecisionEngine(DecisionEngine):
    """Evaluate candidate labels from the final hidden state in one forward pass."""

    backend = "torch"

    def __init__(
        self,
        model_name_or_path: str,
        *,
        attention_mode: Literal["causal", "bidirectional_prompt"] = "causal",
        device: str | None = None,
        dtype: str | None = None,
        max_row_tokens: int = 32768,
        twice_max_tokens: int = 2048,
        tta_rotations: int = 0,
        tta_gate_confidence: float | None = None,
        load_in_4bit: bool = False,
        max_batch_size: int = 8,
        echo_long_questions: bool = False,
    ):
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoModelForImageTextToText,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "TorchDecisionEngine requires the optional torch dependencies"
            ) from exc

        self.torch = torch
        self.model_name_or_path = model_name_or_path
        self.load_in_4bit = load_in_4bit
        self.max_batch_size = max_batch_size

        resolved_device, torch_dtype = resolve_torch_device_and_dtype(torch, device, dtype)
        target_device = resolved_device if resolved_device is not None else torch.device("cpu")
        bitsandbytes_config = None
        if load_in_4bit:
            if importlib.util.find_spec("bitsandbytes") is None:
                raise RuntimeError(
                    "load_in_4bit requires the bitsandbytes package to be installed"
                )
            if target_device.type == "cpu":
                raise RuntimeError("load_in_4bit requires a non-CPU device")
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "load_in_4bit requires a transformers version with BitsAndBytesConfig"
                ) from exc
            bitsandbytes_config = BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

        probe_config = None
        try:
            from transformers import AutoConfig

            probe_config = AutoConfig.from_pretrained(model_name_or_path)
        except Exception:  # noqa: BLE001 - config probing must not mask model-load fallback
            probe_config = None

        load_kwargs = {"dtype": torch_dtype} if torch_dtype is not None else {}
        if load_in_4bit:
            self.device = target_device
            # Compute dtype follows the auto dtype policy (bf16 on bf16-capable
            # CUDA, fp16 otherwise) instead of an unconditional fp16 fallback.
            resolved_dtype = resolve_4bit_compute_dtype(torch, target_device.type, torch_dtype)
            load_kwargs["dtype"] = resolved_dtype
            load_kwargs["quantization_config"] = bitsandbytes_config(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=resolved_dtype,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = {"": self.device}
        if attention_mode == "bidirectional_prompt":
            load_kwargs["attn_implementation"] = "sdpa"
        elif target_device.type in ("cuda", "mps"):
            load_kwargs.setdefault("attn_implementation", "sdpa")
        model_type = getattr(probe_config, "model_type", None)
        model_class = AutoModelForImageTextToText if model_type == "qwen3_5" else AutoModelForCausalLM
        try:
            self.model = model_class.from_pretrained(model_name_or_path, **load_kwargs)
        except TypeError:
            fallback_kwargs = dict(load_kwargs)
            if "dtype" in fallback_kwargs:
                fallback_kwargs["torch_dtype"] = fallback_kwargs.pop("dtype")
            try:
                self.model = model_class.from_pretrained(model_name_or_path, **fallback_kwargs)
            except TypeError:
                fallback_kwargs.pop("attn_implementation", None)
                self.model = model_class.from_pretrained(model_name_or_path, **fallback_kwargs)

        if resolved_device is not None and not load_in_4bit:
            self.model = self.model.to(resolved_device)
        if not load_in_4bit:
            self.device = (
                resolved_device if resolved_device is not None else next(self.model.parameters()).device
            )
        self.model.eval()

        inner = getattr(self.model, "model", self.model)
        self.decoder = getattr(inner, "language_model", inner)
        self.lm_head = self.model.get_output_embeddings()
        if self.lm_head is None:
            raise RuntimeError("model does not expose output embeddings / lm_head")

        super().__init__(
            tokenizer,
            attention_mode=attention_mode,
            max_row_tokens=max_row_tokens,
            twice_max_tokens=twice_max_tokens,
            tta_rotations=tta_rotations,
            tta_gate_confidence=tta_gate_confidence,
            echo_long_questions=echo_long_questions,
        )
        self.load_calibration_if_present(model_name_or_path)

        self._hook_handles = []
        if attention_mode == "bidirectional_prompt":
            self._hook_handles = self._register_bidirectional_prompt_hooks()

    def _full_attention_modules(self) -> list:
        layer_types = getattr(getattr(self.decoder, "config", None), "layer_types", None)
        layers = getattr(self.decoder, "layers", None)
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
                raise RuntimeError(
                    f"expected {expected} full_attention modules, found {len(modules)}"
                )
            return modules

        return [
            module
            for module in self.decoder.modules()
            if module.__class__.__name__.endswith("Attention")
        ]

    def _make_bidirectional_hook(self, module):
        torch = self.torch
        try:
            parameters = list(inspect.signature(module.forward).parameters)
            attention_index = parameters.index("attention_mask")
        except (ValueError, TypeError):
            attention_index = -1

        def hook(_module, args, kwargs):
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

    def _register_bidirectional_prompt_hooks(self) -> list:
        modules = self._full_attention_modules()
        handles = []
        for module in modules:
            handles.append(
                module.register_forward_pre_hook(
                    self._make_bidirectional_hook(module),
                    with_kwargs=True,
                )
            )

        layer_types = getattr(getattr(self.decoder, "config", None), "layer_types", None)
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

    def _last_hidden_state(self, outputs):
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is not None:
            return hidden
        if isinstance(outputs, (tuple, list)) and outputs:
            return outputs[0]
        raise RuntimeError("decoder output did not contain last_hidden_state")

    def _candidate_logits(self, row: CompiledRow) -> Sequence[float]:
        torch = self.torch
        input_ids = torch.tensor([row.input_ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            outputs = self.decoder(
                input_ids=input_ids,
                attention_mask=None,
                use_cache=False,
            )
            hidden = self._last_hidden_state(outputs)
            final_state = hidden[0, -1].float()
            candidate_ids = torch.tensor(row.candidate_ids, dtype=torch.long, device=self.device)
            candidate_weights = self.lm_head.weight.index_select(0, candidate_ids).float()
            logits = candidate_weights @ final_state
        return logits.detach().cpu().tolist()

    def _is_oom(self, exc: BaseException) -> bool:
        """True for accelerator out-of-memory errors across torch versions."""
        torch = self.torch
        oom_cls = getattr(torch, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _clear_accelerator_cache(self) -> None:
        """Release reserved CUDA/MPS memory after an out-of-memory event."""
        torch = self.torch
        with suppress(Exception):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        with suppress(Exception):
            if mps is not None and mps.is_available():
                mps.empty_cache()

    def _candidate_logits_batch(self, rows: Sequence[CompiledRow]) -> list[list[float]]:
        """Evaluate every row's candidates in one padded forward pass when possible.

        Requests larger than ``max_batch_size`` rows are processed in chunks to
        bound peak memory, and an accelerator out-of-memory error falls back to
        per-row evaluation for the failing chunk.
        """
        if len(rows) <= 1 or self.attention_mode == "bidirectional_prompt":
            return [list(self._candidate_logits(row)) for row in rows]

        results: list[list[float]] = []
        chunk_size = max(1, int(self.max_batch_size))
        for start in range(0, len(rows), chunk_size):
            chunk = rows[start : start + chunk_size]
            if len(chunk) == 1:
                results.append(list(self._candidate_logits(chunk[0])))
                continue
            try:
                results.extend(self._candidate_logits_forward_chunk(chunk))
            except Exception as exc:  # re-raised below unless it is an OOM
                if not self._is_oom(exc):
                    raise
                self._clear_accelerator_cache()
                results.extend([list(self._candidate_logits(row)) for row in chunk])
        return results

    def _candidate_logits_forward_chunk(self, rows: Sequence[CompiledRow]) -> list[list[float]]:
        """Batched forward pass for one chunk of at least two rows."""
        torch = self.torch
        lengths = [len(row.input_ids) for row in rows]
        max_len = max(lengths)
        pad_token_id = getattr(self.layout.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = 0

        with torch.inference_mode():
            batch_ids = torch.full(
                (len(rows), max_len), int(pad_token_id), dtype=torch.long, device=self.device
            )
            attention_mask = torch.zeros((len(rows), max_len), dtype=torch.long, device=self.device)
            for index, row in enumerate(rows):
                length = lengths[index]
                batch_ids[index, :length] = torch.as_tensor(row.input_ids, dtype=torch.long, device=self.device)
                attention_mask[index, :length] = 1
            outputs = self.decoder(
                input_ids=batch_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            hidden = self._last_hidden_state(outputs)
            results: list[list[float]] = []
            for index, row in enumerate(rows):
                final_state = hidden[index, lengths[index] - 1].float()
                candidate_ids = torch.tensor(row.candidate_ids, dtype=torch.long, device=self.device)
                candidate_weights = self.lm_head.weight.index_select(0, candidate_ids).float()
                logits = candidate_weights @ final_state
                results.append(logits.detach().cpu().tolist())
        return results

    def close(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
