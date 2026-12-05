"""Typed request and response schema for the /v1/systemone API."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FORBIDDEN_QUESTION_KEYS = {"gold", "answers", "expected", "labels"}


def _reject_supervision_keys(value: Any, path: str = "question") -> None:
    """Recursively reject supervision leakage keys in a question payload."""
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key).lower()
            if key_text in FORBIDDEN_QUESTION_KEYS:
                raise ValueError(f"supervision leakage key {key_text!r} is not allowed in {path}")
            _reject_supervision_keys(child, f"{path}.{key_text}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_supervision_keys(child, f"{path}[{index}]")


def _validate_entries(entries: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    if not 2 <= len(entries) <= 255:
        raise ValueError("criteria must contain between 2 and 255 options")
    keys = [key for key, _ in entries]
    if len(set(keys)) != len(keys):
        raise ValueError("criteria option keys must be unique")
    if any(key == "" for key in keys):
        raise ValueError("criteria option keys must be non-empty")
    return entries


def criteria_entries(criteria: list[str] | dict[str, str | None]) -> list[tuple[str, str | None]]:
    """Return stable ``(key, text)`` entries for choice criteria.

    Choice list shorthand follows the Piccolo/FlexDM contract and uses each option
    string as its own key. Dict form uses the mapping keys and treats values as
    human-readable option text, falling back to the key.
    """
    if isinstance(criteria, list):
        entries = [(str(option), None) for option in criteria]
    else:
        entries = [(str(key), text) for key, text in criteria.items()]
    return _validate_entries(entries)


def score_criteria_entries(criteria: list[str] | dict[str, str | None]) -> list[tuple[str, str | None]]:
    """Return stable ``(key, text)`` entries for ordered score criteria.

    Score list shorthand uses numeric string keys (``"0"``, ``"1"``, ...), matching
    the native ordered-score mapping.
    """
    if isinstance(criteria, list):
        entries = [(str(index), str(option)) for index, option in enumerate(criteria)]
    else:
        entries = [(str(key), text) for key, text in criteria.items()]
    return _validate_entries(entries)


class _QuestionBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instructions: str = ""

    @model_validator(mode="before")
    @classmethod
    def reject_supervision_keys(cls, data: Any) -> Any:
        _reject_supervision_keys(data)
        return data


class NoulQuestion(_QuestionBase):
    """Binary yes/no-style question whose answer is the probability of ``yes``."""

    type: Literal["noul"] = "noul"
    criteria: dict[str | bool, str] | None = None


class ChoiceQuestion(_QuestionBase):
    """Categorical multiple-choice question."""

    type: Literal["choice"] = "choice"
    criteria: list[str] | dict[str, str | None]

    @field_validator("criteria")
    @classmethod
    def validate_criteria(cls, value: list[str] | dict[str, str | None]) -> list[str] | dict[str, str | None]:
        criteria_entries(value)
        return value


class ScoreQuestion(_QuestionBase):
    """Ordered rubric question answered as an expected numeric score."""

    type: Literal["score"] = "score"
    criteria: list[str] | dict[str, str | None]
    values: list[float] | None = None

    @field_validator("criteria")
    @classmethod
    def validate_criteria(cls, value: list[str] | dict[str, str | None]) -> list[str] | dict[str, str | None]:
        score_criteria_entries(value)
        return value

    @model_validator(mode="after")
    def default_and_validate_values(self) -> ScoreQuestion:
        entries = score_criteria_entries(self.criteria)
        if self.values is None:
            parsed: list[float] = []
            numeric = True
            for key, _ in entries:
                try:
                    parsed.append(float(key))
                except (TypeError, ValueError):
                    numeric = False
                    break
            self.values = parsed if numeric else [float(index) for index in range(len(entries))]

        if len(self.values) != len(entries):
            raise ValueError("score values must have the same length as criteria")
        if any(not math.isfinite(value) for value in self.values):
            raise ValueError("score values must be finite")
        return self


QuestionSpec = Annotated[
    NoulQuestion | ChoiceQuestion | ScoreQuestion,
    Field(discriminator="type"),
]


class SystemOneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "sav-0.8b"
    state: Any
    questions: dict[str, QuestionSpec]
    layout: Literal["header", "decider"] = "header"
    repeat_mode: Literal["auto", "never", "always", "echo"] = "auto"
    temperature: float | None = None
    escalation_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    escalation_min_margin: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("questions")
    @classmethod
    def validate_questions(cls, value: dict[str, QuestionSpec]) -> dict[str, QuestionSpec]:
        if not value:
            raise ValueError("questions must be non-empty")
        if any(not question_id.strip() for question_id in value):
            raise ValueError("question ids must be non-empty")
        return value

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("temperature must be positive and finite")
        return value


class NoulAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"] = "noul"
    noul: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]

    @model_validator(mode="after")
    def validate_probabilities(self) -> NoulAnswer:
        if set(self.probabilities) != {"no", "yes"}:
            raise ValueError("noul probabilities must contain exactly 'no' and 'yes'")
        return self


class ChoiceAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)


class ScoreAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["score"] = "score"
    score: float
    probabilities: dict[str, float]
    values: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)


AnswerSpec = Annotated[
    NoulAnswer | ChoiceAnswer | ScoreAnswer,
    Field(discriminator="type"),
]


class UsageInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(ge=0)
    questions: int = Field(ge=0)
    repeated: bool
    question_echo: bool = False
    latency_ms: float = Field(ge=0.0)
    attention_mode: str
    escalated_questions: list[str] | None = None
    cascade_threshold: float | None = None
    fast_latency_ms: float | None = None
    heavy_latency_ms: float | None = None


class SystemOneResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    answers: dict[str, AnswerSpec]
    usage: UsageInfo
