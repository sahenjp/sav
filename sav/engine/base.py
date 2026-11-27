"""Shared decision-engine machinery."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, Literal

from ..layout import CompiledRow, DecisionLayout
from ..schema import (
    AnswerSpec,
    ChoiceAnswer,
    NoulAnswer,
    ScoreAnswer,
    SystemOneRequest,
    SystemOneResponse,
    UsageInfo,
)


def softmax_temperature(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable softmax with temperature."""
    if not logits:
        raise ValueError("logits must be non-empty")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    values = [float(logit) for logit in logits]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("logits must be finite")

    maximum = max(values)
    exponents = [math.exp((value - maximum) / temperature) for value in values]
    total = math.fsum(exponents)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("softmax normalization failed")
    probabilities = [value / total for value in exponents]
    if any(not math.isfinite(value) for value in probabilities):
        raise ValueError("softmax produced non-finite probabilities")
    return probabilities


def logits_to_answer(
    row: CompiledRow,
    logits: Sequence[float],
    temperature: float = 1.0,
) -> AnswerSpec:
    """Convert candidate logits for one compiled row into its typed answer."""
    if len(logits) != len(row.option_keys):
        raise ValueError(
            f"expected {len(row.option_keys)} candidate logits for {row.question_id!r}, "
            f"got {len(logits)}"
        )
    probabilities_list = softmax_temperature(logits, temperature=temperature)
    probabilities = {
        key: probability for key, probability in zip(row.option_keys, probabilities_list, strict=True)
    }
    best_index = max(range(len(probabilities_list)), key=probabilities_list.__getitem__)
    confidence = probabilities_list[best_index]

    if row.kind == "noul":
        return NoulAnswer(
            noul=probabilities["yes"],
            probabilities={"no": probabilities["no"], "yes": probabilities["yes"]},
        )
    if row.kind == "choice":
        return ChoiceAnswer(
            choice=row.option_keys[best_index],
            probabilities=probabilities,
            confidence=confidence,
        )
    if row.kind == "score":
        if row.score_values is None:
            raise ValueError(f"score row {row.question_id!r} is missing score values")
        values = {
            key: value for key, value in zip(row.option_keys, row.score_values, strict=True)
        }
        expected = math.fsum(
            probability * value for probability, value in zip(probabilities_list, row.score_values, strict=True)
        )
        return ScoreAnswer(
            score=expected,
            probabilities=probabilities,
            values=values,
            confidence=confidence,
        )
    raise ValueError(f"unsupported compiled row kind: {row.kind!r}")


def option_count_bucket(kind: str, num_options: int) -> str:
    """Group typed questions into calibration buckets by primitive and option count."""
    if kind == "noul":
        return "noul:2"
    if kind == "score":
        return "score:2-5" if num_options <= 5 else "score:6+"
    if num_options <= 2:
        return "choice:2"
    if num_options <= 5:
        return "choice:3-5"
    if num_options <= 10:
        return "choice:6-10"
    return "choice:11+"


class DecisionEngine(ABC):
    """Base class implementing the shared compile/infer/answer decision path."""

    backend = "base"
    default_temperatures: ClassVar[dict[str, float]] = {"noul": 1.0, "choice": 1.0, "score": 1.0}

    def __init__(
        self,
        tokenizer,
        *,
        attention_mode: Literal["causal", "bidirectional_prompt"] = "causal",
        max_row_tokens: int = 32768,
        twice_max_tokens: int = 2048,
    ):
        if attention_mode not in ("causal", "bidirectional_prompt"):
            raise ValueError(f"unsupported attention_mode: {attention_mode!r}")
        self.attention_mode = attention_mode
        self.default_temperatures = dict(type(self).default_temperatures)
        self.bucket_temperatures: dict[str, float] = {}
        self.layout = DecisionLayout(
            tokenizer,
            max_row_tokens=max_row_tokens,
            twice_max_tokens=twice_max_tokens,
        )

    def load_calibration_if_present(self, model_dir: str) -> None:
        """Load optional per-primitive and per-bucket temperature calibration from ``calibration.json``."""
        import json
        from pathlib import Path

        calib_path = Path(model_dir) / "calibration.json"
        if not calib_path.is_file():
            return
        try:
            payload = json.loads(calib_path.read_text(encoding="utf-8"))
            temps = payload.get("temperatures")
            if isinstance(temps, dict):
                for kind in ("noul", "choice", "score"):
                    val = temps.get(kind)
                    if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0:
                        self.default_temperatures[kind] = float(val)
            btemps = payload.get("bucket_temperatures")
            if isinstance(btemps, dict):
                for bucket, val in btemps.items():
                    if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0:
                        self.bucket_temperatures[str(bucket)] = float(val)
        except Exception:  # noqa: BLE001 - optional calibration file must not break loading
            return

    @abstractmethod
    def _candidate_logits(self, row: CompiledRow) -> Sequence[float]:
        """Return logits in exactly ``row.option_keys`` order."""

    def temperature_for(self, req: SystemOneRequest, kind: str, num_options: int | None = None) -> float:
        if req.temperature is not None:
            return req.temperature
        if num_options is not None and self.bucket_temperatures:
            bucket = option_count_bucket(kind, num_options)
            if bucket in self.bucket_temperatures:
                return self.bucket_temperatures[bucket]
        return self.default_temperatures[kind]

    def decide(self, req: SystemOneRequest) -> SystemOneResponse:
        started = time.perf_counter()
        rows, meta = self.layout.compile_request(req)
        answers = {}
        for row in rows:
            logits = self._candidate_logits(row)
            answers[row.question_id] = logits_to_answer(
                row,
                logits,
                temperature=self.temperature_for(req, row.kind, len(row.option_keys)),
            )

        latency_ms = (time.perf_counter() - started) * 1000.0
        return SystemOneResponse(
            model=req.model,
            answers=answers,
            usage=UsageInfo(
                input_tokens=int(meta["input_tokens"]),
                questions=len(req.questions),
                repeated=bool(meta["repeated"]),
                latency_ms=latency_ms,
                attention_mode=self.attention_mode,
            ),
        )
