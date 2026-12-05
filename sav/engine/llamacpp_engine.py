"""llama.cpp llama-server backed decision engine."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import httpx

from ..layout import CompiledRow
from .base import DecisionEngine


def _entry_token_id(entry: dict[str, Any]) -> int | None:
    for key in ("id", "token_id", "tok_id"):
        value = entry.get(key)
        if isinstance(value, int):
            return value
    token = entry.get("token")
    if isinstance(token, int):
        return token
    return None


def extract_candidate_logits_from_completion(
    payload: dict[str, Any],
    candidate_ids: Sequence[int],
    bias: float = 50.0,
) -> list[float]:
    """Extract unbiased relative candidate logits from a llama.cpp completion payload.

    The engine adds the same positive bias to every candidate token. Subtracting that
    constant restores each candidate's relative logit position while irrelevant tokens
    remain outside the returned top-probability list.
    """
    completion_probabilities = payload.get("completion_probabilities")
    if not isinstance(completion_probabilities, list) or not completion_probabilities:
        raise ValueError("completion payload does not contain completion_probabilities")
    first = completion_probabilities[0]
    if not isinstance(first, dict):
        raise TypeError("completion_probabilities[0] is malformed")
    probability_entries = first.get("probs")
    if not isinstance(probability_entries, list):
        probability_entries = first.get("top_logprobs")
    if not isinstance(probability_entries, list):
        probability_entries = first.get("top_probs")
    if not isinstance(probability_entries, list):
        raise TypeError(
            "completion_probabilities[0] does not contain a probs/top_logprobs/top_probs list"
        )

    by_token_id: dict[int, float] = {}
    for entry in probability_entries:
        if not isinstance(entry, dict):
            continue
        token_id = _entry_token_id(entry)
        if token_id is None:
            continue
        logprob = entry.get("logprob")
        if isinstance(logprob, (int, float)) and math.isfinite(float(logprob)):
            raw_logit = float(logprob)
        else:
            probability = entry.get("prob")
            if not isinstance(probability, (int, float)) or float(probability) <= 0.0:
                continue
            raw_logit = math.log(float(probability))
        by_token_id[token_id] = raw_logit - bias

    missing = [token_id for token_id in candidate_ids if token_id not in by_token_id]
    if missing:
        raise ValueError(f"candidate token ids missing from llama.cpp probabilities: {missing}")
    return [by_token_id[token_id] for token_id in candidate_ids]


class LlamaCppTokenizer:
    """Tokenizer adapter using llama-server's /tokenize endpoint."""

    chat_template = None

    def __init__(self, client: httpx.Client):
        self.client = client

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        response = self.client.post("/tokenize", json={"content": text, "add_special": False})
        response.raise_for_status()
        payload = response.json()
        tokens = payload.get("tokens")
        if not isinstance(tokens, list):
            raise TypeError("llama-server /tokenize response does not contain tokens")
        result: list[int] = []
        for token in tokens:
            if isinstance(token, int):
                result.append(token)
            elif isinstance(token, dict):
                token_id = _entry_token_id(token)
                if token_id is None:
                    raise RuntimeError(f"cannot parse token entry from /tokenize: {token!r}")
                result.append(token_id)
            else:
                raise TypeError(f"cannot parse token from /tokenize: {token!r}")
        return result


class LlamaCppDecisionEngine(DecisionEngine):
    """Decision engine for an already-running llama.cpp server."""

    backend = "llamacpp"
    logit_bias_value = 50.0

    def __init__(
        self,
        base_url: str,
        *,
        tokenizer: Any | None = None,
        tokenizer_path: str | None = None,
        attention_mode: str = "causal",
        timeout: float = 30.0,
        max_row_tokens: int = 32768,
        twice_max_tokens: int = 2048,
        tta_rotations: int = 0,
        tta_gate_confidence: float | None = None,
        echo_long_questions: bool = False,
        cache_prompt: bool = True,
    ):
        self.cache_prompt = cache_prompt
        self.base_url = base_url.rstrip("/")
        self.model_name_or_path = tokenizer_path or "llama-server"
        self.client = httpx.Client(base_url=self.base_url, timeout=timeout)
        if tokenizer is not None:
            self.tokenizer = tokenizer
        elif tokenizer_path is not None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        else:
            self.tokenizer = LlamaCppTokenizer(self.client)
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

    def _completion_payload(self, row: CompiledRow) -> dict[str, Any]:
        logit_bias = [[token_id, self.logit_bias_value] for token_id in row.candidate_ids]
        candidate_count = len(logit_bias)
        return {
            "prompt": list(row.input_ids),
            "n_predict": 1,
            "cache_prompt": self.cache_prompt,
            "temperature": 1.0,
            "samplers": ["top_k"],
            "top_k": candidate_count,
            "top_p": 1.0,
            "min_p": 0.0,
            "typical_p": 1.0,
            "repeat_penalty": 1.0,
            "n_probs": candidate_count,
            "post_sampling_probs": True,
            "logit_bias": logit_bias,
        }

    def _candidate_logits(self, row: CompiledRow) -> Sequence[float]:
        response = self.client.post("/completion", json=self._completion_payload(row))
        response.raise_for_status()
        return extract_candidate_logits_from_completion(
            response.json(),
            row.candidate_ids,
            bias=self.logit_bias_value,
        )

    def close(self) -> None:
        self.client.close()
