"""Deterministic zero-dependency engine used for tests and local smoke checks."""

from __future__ import annotations

import hashlib
import re
import string
from collections.abc import Callable, Sequence

from ..layout import CompiledRow
from .base import DecisionEngine


class MockTokenizer:
    """Small reversible regex tokenizer with merge-safe one-token A..Z/AA..ZZ labels."""

    chat_template = None
    _pattern = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)

    def __init__(self):
        alphabet = string.ascii_uppercase
        labels = list(alphabet) + [first + second for first in alphabet for second in alphabet]
        self.vocab: dict[str, int] = {label: index for index, label in enumerate(labels)}
        self.inverse_vocab: dict[int, str] = {index: label for label, index in self.vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        pieces = self._pattern.findall(text)
        ids: list[int] = []
        for piece in pieces:
            token_id = self.vocab.get(piece)
            if token_id is None:
                token_id = len(self.vocab)
                self.vocab[piece] = token_id
                self.inverse_vocab[token_id] = piece
            ids.append(token_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.inverse_vocab.get(int(token_id), "�") for token_id in ids)


class MockDecisionEngine(DecisionEngine):
    """Deterministic hash-logit engine; optionally accepts a test logit callback."""

    backend = "mock"

    def __init__(
        self,
        *,
        seed: str = "sav-mock",
        logit_callback: Callable[[CompiledRow], Sequence[float]] | None = None,
        attention_mode: str = "causal",
        max_row_tokens: int = 32768,
        twice_max_tokens: int = 2048,
        echo_long_questions: bool = False,
    ):
        self.seed = seed
        self.logit_callback = logit_callback
        self.tokenizer = MockTokenizer()
        super().__init__(
            self.tokenizer,
            attention_mode=attention_mode,  # type: ignore[arg-type]
            max_row_tokens=max_row_tokens,
            twice_max_tokens=twice_max_tokens,
            echo_long_questions=echo_long_questions,
        )

    def _hash_logit(self, row: CompiledRow, key: str) -> float:
        digest = hashlib.sha256(f"{self.seed}\0{row.question_id}\0{key}".encode()).digest()
        integer = int.from_bytes(digest[:8], "big", signed=False)
        return (integer / float(2**64 - 1)) * 10.0 - 5.0

    def _candidate_logits(self, row: CompiledRow) -> Sequence[float]:
        if self.logit_callback is not None:
            return self.logit_callback(row)
        return [self._hash_logit(row, key) for key in row.option_keys]
