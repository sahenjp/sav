"""OpenAI-compatible completions decision engine.

Works with any server that exposes the OpenAI ``/v1/completions`` shape:
vLLM, SGLang, llama.cpp llama-server, MLX-LM, TGI, and friends.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..layout import CompiledRow
from .base import DecisionEngine


def _token_id_from_token_id_key(key: str) -> int | None:
    if key.startswith("token_id:"):
        suffix = key.split(":", 1)[1]
        try:
            return int(suffix)
        except ValueError:
            return None
    return None


def _resolve_token_id(token: Any, tokenizer: Any) -> int | None:
    """Resolve a reported token (id, string, or bytes) to a tokenizer id."""
    if isinstance(token, bool):
        return None
    if isinstance(token, int):
        return token
    if isinstance(token, (bytes, bytearray)):
        token = bytes(token).decode("utf-8", errors="ignore")
    if not isinstance(token, str) or not token:
        return None
    token_id = _token_id_from_token_id_key(token)
    if token_id is not None:
        return token_id
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        try:
            converted = convert(token)
        except Exception:  # noqa: BLE001 - tokenizer adapters must not break parsing
            converted = None
        if isinstance(converted, int) and converted >= 0:
            return int(converted)
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            ids = encode(token, add_special_tokens=False)
        except TypeError:
            ids = encode(token)
        except Exception:  # noqa: BLE001
            return None
        if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], int):
            return int(ids[0])
    return None


def _entry_logprob(value: Any) -> float | None:
    if isinstance(value, dict):
        logprob = value.get("logprob")
        if isinstance(logprob, bool) or not isinstance(logprob, (int, float)):
            return None
        value = logprob
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    logprob = float(value)
    return logprob if math.isfinite(logprob) else None


def _token_id_from_entry(entry: dict[str, Any]) -> int | None:
    """Return the explicit integer token id of a modern OpenAI logprob entry."""
    for key in ("id", "token_id"):
        value = entry.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return int(value)
    return None


def _collect_from_top_entry(
    entry: Any,
    tokenizer: Any,
    by_token_id: dict[int, float],
) -> None:
    if isinstance(entry, dict):
        for key, value in entry.items():
            logprob = _entry_logprob(value)
            if logprob is None:
                continue
            token_id = _token_id_from_token_id_key(key) if isinstance(key, str) else None
            if token_id is None:
                raw_token = key
                if isinstance(value, dict):
                    raw_token = value.get("token", value.get("bytes"))
                    if raw_token is None:
                        raw_token = key
                token_id = _resolve_token_id(raw_token, tokenizer)
            if token_id is not None:
                by_token_id[token_id] = logprob
    elif isinstance(entry, list):
        for item in entry:
            if not isinstance(item, dict):
                continue
            logprob = _entry_logprob(item)
            if logprob is None:
                continue
            token_id = _token_id_from_entry(item)
            if token_id is None:
                raw_token = item.get("token", item.get("bytes", item.get("id")))
                token_id = _resolve_token_id(raw_token, tokenizer)
            if token_id is not None:
                by_token_id[token_id] = logprob


def _collect_from_content_entry(
    entry: Any,
    tokenizer: Any,
    by_token_id: dict[int, float],
) -> None:
    """Collect candidate logprobs from a modern OpenAI ``logprobs.content`` entry.

    Used by llama-server and modern OpenAI ``/v1/completions`` responses: the
    entry itself (the chosen token) and each member of its ``top_logprobs``
    list carry an optional integer ``id``/``token_id``, a ``token`` string,
    and a ``logprob``. Explicit integer ids are used directly; otherwise the
    token string is resolved through the tokenizer.
    """
    if not isinstance(entry, dict):
        return
    items: list[Any] = [entry]
    top = entry.get("top_logprobs")
    if isinstance(top, list):
        items.extend(top)
    for item in items:
        if not isinstance(item, dict):
            continue
        logprob = _entry_logprob(item)
        if logprob is None:
            continue
        token_id = _token_id_from_entry(item)
        if token_id is None:
            token_id = _resolve_token_id(item.get("token", item.get("bytes")), tokenizer)
        if token_id is not None:
            by_token_id[token_id] = logprob


def extract_candidate_logits_from_openai_completion(
    payload: dict[str, Any],
    candidate_ids: Sequence[int],
    tokenizer: Any,
    bias: float = 50.0,
    allow_partial: bool = True,
) -> list[float]:
    """Extract relative candidate logits from an OpenAI-style completion payload.

    Handles the ``token_id:<int>`` top_logprobs keys reported by vLLM/SGLang,
    raw token-string keys, ``tokens``/``token_logprobs`` arrays, and the modern
    OpenAI/llama-server ``logprobs.content`` entries (explicit integer ids or
    tokenizer-resolved token strings), and subtracts the engine's logit bias
    so relative candidate logits are recovered exactly.

    Servers that compute ``top_logprobs`` pre-sampling (llama-server,
    OpenAI) can drop rejected candidates from the reported top-k even though
    they were biased into the sample space. When ``allow_partial`` is true
    and at least one candidate is present, missing tail candidates are
    assigned ``min_found_logit - 10.0`` (so the softmax gives them < 5e-5
    mass) instead of raising. If no candidate at all is present, the strict
    ``ValueError`` is raised regardless.
    """
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("completion payload does not contain choices")
    logprobs_obj = choices[0].get("logprobs")

    by_token_id: dict[int, float] = {}
    if isinstance(logprobs_obj, dict):
        top = logprobs_obj.get("top_logprobs")
        if isinstance(top, list) and top:
            _collect_from_top_entry(top[0], tokenizer, by_token_id)
        content = logprobs_obj.get("content")
        if not by_token_id and isinstance(content, list) and content:
            _collect_from_content_entry(content[0], tokenizer, by_token_id)
        if not by_token_id:
            tokens = logprobs_obj.get("tokens")
            token_logprobs = logprobs_obj.get("token_logprobs")
            if isinstance(tokens, list) and isinstance(token_logprobs, list):
                for raw_token, logprob in zip(tokens, token_logprobs, strict=False):
                    value = _entry_logprob(logprob)
                    if value is None:
                        continue
                    token_id = _resolve_token_id(raw_token, tokenizer)
                    if token_id is not None:
                        by_token_id[token_id] = value
    elif isinstance(logprobs_obj, list) and logprobs_obj:
        _collect_from_top_entry(logprobs_obj[0], tokenizer, by_token_id)

    if not by_token_id:
        raise ValueError("completion payload does not contain candidate logprobs")
    missing = [token_id for token_id in candidate_ids if token_id not in by_token_id]
    if missing:
        found_logits = [by_token_id[token_id] for token_id in candidate_ids if token_id in by_token_id]
        if not found_logits or not allow_partial:
            raise ValueError(f"candidate token ids missing from OpenAI logprobs: {missing}")
        # Pre-sampling servers may omit rejected tail candidates from the
        # reported top-k; floor them just below the weakest present candidate
        # (softmax mass < 5e-5) instead of crashing.
        floor_logit = min(found_logits) - 10.0
        return [
            (by_token_id.get(token_id, floor_logit)) - bias for token_id in candidate_ids
        ]
    return [by_token_id[token_id] - bias for token_id in candidate_ids]


class OpenAIDecisionEngine(DecisionEngine):
    """Decision engine for an OpenAI-compatible /v1/completions endpoint."""

    backend = "openai"
    logit_bias_value = 50.0

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        tokenizer: Any | None = None,
        tokenizer_path: str | None = None,
        api_key: str | None = None,
        attention_mode: str = "causal",
        timeout: float = 30.0,
        max_row_tokens: int = 32768,
        twice_max_tokens: int = 2048,
        tta_rotations: int = 0,
        tta_gate_confidence: float | None = None,
        echo_long_questions: bool = False,
        send_token_ids: bool = True,
        extra_body: dict[str, Any] | None = None,
        max_logprobs: int | None = None,
    ):
        if tokenizer is None and tokenizer_path is None:
            raise ValueError("OpenAIDecisionEngine requires tokenizer or tokenizer_path")
        self.base_url = self._normalize_base_url(base_url)
        self.model = model
        self.model_name_or_path = tokenizer_path or model
        self.send_token_ids = send_token_ids
        self.max_logprobs = max_logprobs
        self.extra_body: dict[str, Any] = dict(extra_body) if extra_body else {}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self.client = httpx.Client(base_url=self.base_url, timeout=timeout, headers=headers)
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        super().__init__(
            self.tokenizer,
            attention_mode=attention_mode,  # type: ignore[arg-type]
            max_row_tokens=max_row_tokens,
            twice_max_tokens=twice_max_tokens,
            tta_rotations=tta_rotations,
            tta_gate_confidence=tta_gate_confidence,
            echo_long_questions=echo_long_questions,
        )
        if tokenizer_path is not None:
            self.load_calibration_if_present(tokenizer_path)

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        """Accept both http://host:port and http://host:port/v1 base URLs."""
        trimmed = base_url.rstrip("/")
        split = urlsplit(trimmed)
        if split.scheme and split.path in ("", "/"):
            return f"{trimmed}/v1"
        return trimmed

    def _requested_logprobs(self, candidate_count: int) -> int:
        """Top-k size to request, honoring server-side logprobs limits.

        Stock OpenAI ``/v1/completions`` caps ``logprobs`` at 5, while local
        OpenAI-compatible servers (vLLM, SGLang, llama-server, MLX-LM, TGI)
        accept >= 20. An explicit ``max_logprobs`` always wins; otherwise
        ``api.openai.com`` (and *.openai.com) is clamped to 5 and every other
        host gets ``max(candidate_count, 20)`` so biased candidates survive
        high-confidence predictions.
        """
        if self.max_logprobs is not None:
            return min(max(candidate_count, 20), self.max_logprobs)
        hostname = (urlsplit(self.base_url).hostname or "").lower()
        if hostname == "api.openai.com" or hostname.endswith(".openai.com"):
            return min(max(candidate_count, 5), 5)
        return max(candidate_count, 20)

    def _completion_payload(self, row: CompiledRow) -> dict[str, Any]:
        if self.send_token_ids:
            prompt: str | list[int] = list(row.input_ids)
        else:
            prompt = self.tokenizer.decode(row.input_ids)
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 1.0,
            # Servers with pre-sampling top_logprobs (llama-server, OpenAI)
            # can omit rejected candidates from a small top-k; ask for at least
            # 20 so biased candidates survive high-confidence predictions.
            "logprobs": self._requested_logprobs(len(row.candidate_ids)),
            "logit_bias": {
                str(token_id): self.logit_bias_value for token_id in row.candidate_ids
            },
        }
        payload.update(self.extra_body)
        return payload

    def _candidate_logits(self, row: CompiledRow) -> Sequence[float]:
        response = self.client.post("/completions", json=self._completion_payload(row))
        response.raise_for_status()
        return extract_candidate_logits_from_openai_completion(
            response.json(),
            row.candidate_ids,
            self.tokenizer,
            bias=self.logit_bias_value,
        )

    def close(self) -> None:
        self.client.close()
