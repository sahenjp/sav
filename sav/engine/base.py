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
    ChoiceQuestion,
    NoulAnswer,
    ScoreAnswer,
    SystemOneRequest,
    SystemOneResponse,
    UsageInfo,
    criteria_entries,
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
        tta_rotations: int = 0,
        tta_gate_confidence: float | None = None,
        echo_long_questions: bool = False,
    ):
        if attention_mode not in ("causal", "bidirectional_prompt"):
            raise ValueError(f"unsupported attention_mode: {attention_mode!r}")
        if tta_rotations < 0:
            raise ValueError(f"tta_rotations must be non-negative, got {tta_rotations!r}")
        if tta_gate_confidence is not None:
            gate = float(tta_gate_confidence)
            if not math.isfinite(gate) or not 0.0 <= gate <= 1.0:
                raise ValueError(
                    f"tta_gate_confidence must be finite and in [0.0, 1.0], got {tta_gate_confidence!r}"
                )
            tta_gate_confidence = gate
        self.attention_mode = attention_mode
        self.twice_max_tokens = twice_max_tokens
        self.tta_rotations = tta_rotations
        self.tta_gate_confidence = tta_gate_confidence
        self.echo_long_questions = bool(echo_long_questions)
        self.default_temperatures = dict(type(self).default_temperatures)
        self.bucket_temperatures: dict[str, float] = {}
        self.layout = DecisionLayout(
            tokenizer,
            max_row_tokens=max_row_tokens,
            twice_max_tokens=twice_max_tokens,
            echo_long_questions=self.echo_long_questions,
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

    def _candidate_logits_batch(self, rows: Sequence[CompiledRow]) -> list[Sequence[float]]:
        """Return candidate logits for several rows, batched when the engine supports it."""
        return [self._candidate_logits(row) for row in rows]

    def temperature_for(self, req: SystemOneRequest, kind: str, num_options: int | None = None) -> float:
        if req.temperature is not None:
            return req.temperature
        if num_options is not None and self.bucket_temperatures:
            bucket = option_count_bucket(kind, num_options)
            if bucket in self.bucket_temperatures:
                return self.bucket_temperatures[bucket]
        return self.default_temperatures[kind]

    @staticmethod
    def _mean_center(logits: Sequence[float]) -> list[float]:
        mean = math.fsum(float(logit) for logit in logits) / len(logits)
        return [float(logit) - mean for logit in logits]

    def _rotation_shifts(self, num_options: int) -> list[int]:
        if self.tta_rotations == 1:
            return [0, max(1, num_options // 2)]
        n_passes = min(num_options, self.tta_rotations + 1)
        return sorted({(index * num_options) // n_passes for index in range(n_passes)})

    @staticmethod
    def _rotated_choice_request(
        req: SystemOneRequest,
        row: CompiledRow,
        shift: int,
    ) -> SystemOneRequest:
        question = req.questions[row.question_id]
        if not isinstance(question, ChoiceQuestion):
            raise TypeError(f"question {row.question_id!r} is not a choice question")
        text_by_key = dict(criteria_entries(question.criteria))
        rotated_keys = row.option_keys[shift:] + row.option_keys[:shift]
        rotated_criteria = {key: text_by_key[key] for key in rotated_keys}
        rotated_question = ChoiceQuestion(
            instructions=question.instructions,
            criteria=rotated_criteria,
        )
        updated_questions = dict(req.questions)
        updated_questions[row.question_id] = rotated_question
        return req.model_copy(update={"questions": updated_questions})

    def _choice_tta_logits(
        self,
        req: SystemOneRequest,
        row: CompiledRow,
        logits_0: Sequence[float],
        temperature: float,
    ) -> tuple[Sequence[float], int]:
        probabilities_0 = softmax_temperature(logits_0, temperature=temperature)
        if self.tta_gate_confidence is not None and max(probabilities_0) >= self.tta_gate_confidence:
            return logits_0, 0

        num_options = len(row.option_keys)
        pass_logits = [self._mean_center(logits_0)]
        extra_input_tokens = 0
        for shift in self._rotation_shifts(num_options)[1:]:
            rotated_req = self._rotated_choice_request(req, row, shift)
            rotated_rows, _ = self.layout.compile_request(rotated_req)
            rotated_row = next(
                (compiled_row for compiled_row in rotated_rows if compiled_row.question_id == row.question_id),
                None,
            )
            if rotated_row is None:
                raise RuntimeError("rotated choice request did not compile the target row")
            extra_input_tokens += len(rotated_row.input_ids)
            rotated_logits = list(self._candidate_logits(rotated_row))
            if len(rotated_logits) != num_options:
                raise ValueError(
                    f"expected {num_options} rotated candidate logits for {row.question_id!r}, "
                    f"got {len(rotated_logits)}"
                )
            unrotated = [rotated_logits[(index - shift) % num_options] for index in range(num_options)]
            pass_logits.append(self._mean_center(unrotated))

        num_passes = len(pass_logits)
        averaged = [
            math.fsum(pass_values[index] for pass_values in pass_logits) / num_passes
            for index in range(num_options)
        ]
        return averaged, extra_input_tokens

    def decide(self, req: SystemOneRequest) -> SystemOneResponse:
        started = time.perf_counter()
        rows, meta = self.layout.compile_request(req)
        answers = {}
        extra_input_tokens = 0
        if self.tta_rotations == 0 and len(rows) > 1:
            batch_logits = self._candidate_logits_batch(rows)
            for row, logits in zip(rows, batch_logits, strict=True):
                temperature = self.temperature_for(req, row.kind, len(row.option_keys))
                answers[row.question_id] = logits_to_answer(
                    row,
                    logits,
                    temperature=temperature,
                )
        else:
            for row in rows:
                temperature = self.temperature_for(req, row.kind, len(row.option_keys))
                logits = self._candidate_logits(row)
                if self.tta_rotations > 0 and row.kind == "choice" and len(row.option_keys) >= 2:
                    logits, rotated_tokens = self._choice_tta_logits(req, row, logits, temperature)
                    extra_input_tokens += rotated_tokens
                answers[row.question_id] = logits_to_answer(
                    row,
                    logits,
                    temperature=temperature,
                )

        latency_ms = (time.perf_counter() - started) * 1000.0
        return SystemOneResponse(
            model=req.model,
            answers=answers,
            usage=UsageInfo(
                input_tokens=int(meta["input_tokens"]) + extra_input_tokens,
                questions=len(req.questions),
                repeated=bool(meta["repeated"]),
                question_echo=bool(meta.get("question_echo", False)),
                latency_ms=latency_ms,
                attention_mode=self.attention_mode,
            ),
        )
