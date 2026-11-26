"""Unified decision-sample schema and benchmark hygiene utilities."""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

SLICE_NAMES = (
    "safety_malicious",
    "nsfw_moderation",
    "agent_harness",
    "routing_workflow",
    "general_reasoning_nli",
    "ja_core",
)


class DecisionSample(BaseModel):
    """One System-1 decision benchmark/training example."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    id: str
    state: Any
    question: str
    type: Literal["noul", "choice", "score"]
    criteria: list[str] | dict[str, str | None] | None = None
    values: list[float] | None = None
    hard_label: str | int | bool | None = None
    target_dist: list[float] | None = None
    slice: str
    lang: Literal["en", "ja", "mixed"] = "en"
    source: str = "synthetic"
    is_hard_negative: bool = False
    notes: str = ""

    @field_validator("slice")
    @classmethod
    def _validate_slice(cls, value: str) -> str:
        if value not in SLICE_NAMES:
            raise ValueError(f"slice must be one of {SLICE_NAMES}, got {value!r}")
        return value

    @field_validator("target_dist")
    @classmethod
    def _validate_target_dist(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("target_dist must not be empty")
        if any((not math.isfinite(v)) or v < 0 for v in value):
            raise ValueError("target_dist entries must be finite non-negative numbers")
        total = sum(value)
        if not math.isclose(total, 1.0, rel_tol=1e-3, abs_tol=1e-3):
            raise ValueError(f"target_dist must sum to approximately 1.0, got {total}")
        return value

    @field_validator("hard_label")
    @classmethod
    def _validate_hard_label_by_type(
        cls, value: str | int | bool | None, info: Any
    ) -> str | int | bool | None:
        sample_type = info.data.get("type")
        if sample_type == "noul" and value is not None:
            if isinstance(value, str):
                if value.strip().lower() not in {"yes", "no"}:
                    raise ValueError("noul hard_label strings must be 'yes' or 'no'")
            elif not isinstance(value, bool):
                raise ValueError("noul hard_label must be 'yes'/'no' or a boolean")
        return value


def load_jsonl(path: str | Path) -> list[DecisionSample]:
    """Load a JSON Lines file into validated ``DecisionSample`` objects."""

    samples: list[DecisionSample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                samples.append(DecisionSample.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"{path}:{line_number}: invalid DecisionSample") from exc
    return samples


def save_jsonl(path: str | Path, samples: list[DecisionSample]) -> None:
    """Write validated samples to JSON Lines with stable UTF-8 output."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(
                json.dumps(sample.model_dump(mode="json"), ensure_ascii=False)
                + "\n"
            )


def _option_count(sample: DecisionSample) -> int:
    if isinstance(sample.criteria, dict):
        return len(sample.criteria)
    if isinstance(sample.criteria, list):
        return len(sample.criteria)
    if sample.values is not None:
        return len(sample.values)
    if sample.target_dist is not None:
        return len(sample.target_dist)
    return 2 if sample.type == "noul" else 0


def permute_choice_sample(
    sample: DecisionSample, rng: random.Random
) -> tuple[DecisionSample, list[int]]:
    """Shuffle a ``choice`` sample's options.

    The returned permutation uses the common indexing convention
    ``permuted_options = [old_options[i] for i in permutation]``: entry ``j`` is
    the original option index now occupying new position ``j``. Non-choice
    samples are returned unchanged with the identity permutation.
    """

    option_count = _option_count(sample)
    if sample.type != "choice" or option_count < 2:
        return sample.model_copy(deep=True), list(range(option_count))

    permutation = list(range(option_count))
    rng.shuffle(permutation)
    permuted = sample.model_copy(deep=True)

    if isinstance(sample.criteria, dict):
        old_keys = list(sample.criteria.keys())
        permuted.criteria = {old_keys[i]: sample.criteria[old_keys[i]] for i in permutation}
    elif isinstance(sample.criteria, list):
        permuted.criteria = [sample.criteria[i] for i in permutation]
    elif option_count:
        permuted.criteria = [str(i) for i in permutation]

    if sample.values is not None and len(sample.values) == option_count:
        permuted.values = [sample.values[i] for i in permutation]
    if sample.target_dist is not None and len(sample.target_dist) == option_count:
        permuted.target_dist = [sample.target_dist[i] for i in permutation]

    if isinstance(sample.hard_label, bool):
        pass
    elif isinstance(sample.hard_label, int) and 0 <= sample.hard_label < option_count:
        permuted.hard_label = permutation.index(sample.hard_label)
    return permuted, permutation


def _normalize_component(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except TypeError:
            text = str(value)
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _normalized_pair(sample: DecisionSample) -> tuple[str, str]:
    return _normalize_component(sample.state), _normalize_component(sample.question)


def _normalized_text(sample: DecisionSample) -> str:
    state, question = _normalized_pair(sample)
    return f"{state}\n{question}"


def _char_ngrams(text: str, ngram: int) -> set[str]:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return set()
    if len(compact) <= ngram:
        return {compact}
    return {compact[i : i + ngram] for i in range(len(compact) - ngram + 1)}


def _word_ngrams(text: str, ngram: int) -> set[str]:
    tokens = re.findall(r"\w+", text, flags=re.UNICODE)
    if not tokens:
        return set()
    if len(tokens) <= ngram:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _similarity(left: str, right: str, ngram: int) -> float:
    return max(
        _jaccard(_char_ngrams(left, ngram), _char_ngrams(right, ngram)),
        _jaccard(_word_ngrams(left, ngram), _word_ngrams(right, ngram)),
    )


def _jaccard_ge(left: set[str], right: set[str], threshold: float) -> bool:
    len_l, len_r = len(left), len(right)
    if len_l == 0 and len_r == 0:
        return 1.0 >= threshold
    if len_l == 0 or len_r == 0:
        return 0.0 >= threshold
    # Exact upper bound: |A ∩ B| / |A ∪ B| <= min(|A|, |B|) / max(|A|, |B|)
    if min(len_l, len_r) < threshold * max(len_l, len_r):
        return False
    inter = len(left & right)
    return inter / (len_l + len_r - inter) >= threshold


def filter_benchmark_leakage(
    train_samples: list[DecisionSample],
    eval_samples: list[DecisionSample],
    ngram: int = 5,
    jaccard_threshold: float = 0.7,
) -> tuple[list[DecisionSample], list[str]]:
    """Remove train samples that exactly or near-duplicate an eval sample."""

    if ngram <= 0:
        raise ValueError("ngram must be positive")
    if not 0 <= jaccard_threshold <= 1:
        raise ValueError("jaccard_threshold must be between 0 and 1")

    eval_pairs = {_normalized_pair(sample) for sample in eval_samples}
    eval_char_sets = [_char_ngrams(_normalized_text(sample), ngram) for sample in eval_samples]
    eval_word_sets = [_word_ngrams(_normalized_text(sample), ngram) for sample in eval_samples]
    kept: list[DecisionSample] = []
    dropped_ids: list[str] = []

    for sample in train_samples:
        pair = _normalized_pair(sample)
        if pair in eval_pairs:
            dropped_ids.append(sample.id)
            continue
        text = _normalized_text(sample)
        cset = _char_ngrams(text, ngram)
        wset = _word_ngrams(text, ngram)
        leaked = any(
            _jaccard_ge(cset, ec, jaccard_threshold) or _jaccard_ge(wset, ew, jaccard_threshold)
            for ec, ew in zip(eval_char_sets, eval_word_sets, strict=True)
        )
        if leaked:
            dropped_ids.append(sample.id)
        else:
            kept.append(sample)

    return kept, dropped_ids
