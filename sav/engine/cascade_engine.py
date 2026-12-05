"""Confidence-based System-1 -> System-2 cascade decision engine."""

from __future__ import annotations

import math
from collections.abc import Mapping

from ..layout import render_question, render_state
from ..schema import SystemOneRequest, SystemOneResponse, UsageInfo


class CascadeDecisionEngine:
    """Route low-confidence questions from a fast engine to a heavy engine.

    The fast (System-1) engine answers every question first. Questions whose
    top-label probability falls below the escalation threshold are re-asked to
    the heavy (System-2) engine, and its answers replace the fast ones in the
    merged response. Compatible with the ``DecisionEngine`` surface used by the
    serving layer: ``backend``, ``attention_mode``, ``model_name_or_path``,
    ``decide()`` and ``close()``.
    """

    backend = "cascade"

    def __init__(
        self,
        fast_engine,
        heavy_engine,
        *,
        threshold: float = 0.80,
        max_fast_tokens: int | None = None,
        min_margin: float | None = None,
        model_name: str = "sav-cascade",
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"cascade threshold must be in [0.0, 1.0], got {threshold!r}")
        if max_fast_tokens is not None and max_fast_tokens < 1:
            raise ValueError(f"max_fast_tokens must be greater than or equal to 1, got {max_fast_tokens!r}")
        if min_margin is not None:
            if not 0.0 <= min_margin <= 1.0:
                raise ValueError(f"cascade min_margin must be in [0.0, 1.0], got {min_margin!r}")
            min_margin = float(min_margin)
        self.fast_engine = fast_engine
        self.heavy_engine = heavy_engine
        self.threshold = float(threshold)
        self.max_fast_tokens = max_fast_tokens
        self.min_margin = min_margin
        self.model_name_or_path = model_name
        self.attention_mode = getattr(fast_engine, "attention_mode", "causal")

    @staticmethod
    def _top2_margin(probs: Mapping[str, float]) -> float:
        """Gap between the two strongest answer probabilities (1.0 when fewer than two)."""
        ordered = sorted((float(value) for value in probs.values()), reverse=True)
        if len(ordered) < 2:
            return 1.0
        return ordered[0] - ordered[1]

    def _should_escalate(self, probs: Mapping[str, float], eff_threshold: float, eff_min_margin: float | None) -> bool:
        if not probs:
            return True
        values = [float(value) for value in probs.values()]
        if any(not math.isfinite(value) for value in values):
            return True
        if max(values) < eff_threshold:
            return True
        return eff_min_margin is not None and self._top2_margin(probs) < eff_min_margin

    def decide(self, request: SystemOneRequest) -> SystemOneResponse:
        eff_threshold = (
            request.escalation_threshold
            if request.escalation_threshold is not None
            else self.threshold
        )
        eff_min_margin = (
            request.escalation_min_margin
            if request.escalation_min_margin is not None
            else self.min_margin
        )

        if self.max_fast_tokens is not None:
            layout = getattr(self.fast_engine, "layout", None)
            if layout is not None:
                _rows, meta = layout.compile_request(request)
                # Compare the single-pass request size; the old per-row max
                # silently doubled the estimate whenever the layout repeated.
                est_tokens = int(meta["request_once_tokens"])
            else:
                rendered_parts = [render_state(request.state)]
                for question in request.questions.values():
                    question_text, option_texts, _option_keys, _score_values = render_question(question)
                    rendered_parts.append(question_text)
                    rendered_parts.extend(option_texts)
                est_tokens = len("\n".join(rendered_parts)) // 4

            if est_tokens > self.max_fast_tokens:
                heavy_resp = self.heavy_engine.decide(request)
                usage = heavy_resp.usage.model_copy(
                    update={
                        "escalated_questions": list(request.questions.keys()),
                        "cascade_threshold": eff_threshold,
                        "fast_latency_ms": 0.0,
                        "heavy_latency_ms": heavy_resp.usage.latency_ms,
                    }
                )
                return heavy_resp.model_copy(update={"usage": usage})

        fast_resp = self.fast_engine.decide(request)
        uncertain_qids = [
            qid
            for qid, ans in fast_resp.answers.items()
            if self._should_escalate(ans.probabilities, eff_threshold, eff_min_margin)
        ]

        if not uncertain_qids:
            usage = fast_resp.usage.model_copy(
                update={
                    "escalated_questions": [],
                    "cascade_threshold": eff_threshold,
                    "fast_latency_ms": fast_resp.usage.latency_ms,
                    "heavy_latency_ms": 0.0,
                }
            )
            return fast_resp.model_copy(update={"usage": usage})

        sub_req = SystemOneRequest(
            model=request.model,
            state=request.state,
            questions={qid: request.questions[qid] for qid in uncertain_qids},
            layout=request.layout,
            repeat_mode=request.repeat_mode,
            temperature=request.temperature,
        )
        heavy_resp = self.heavy_engine.decide(sub_req)

        merged_answers = dict(fast_resp.answers)
        for qid in uncertain_qids:
            if qid not in heavy_resp.answers:
                raise RuntimeError(f"heavy engine response missing escalated question {qid!r}")
            merged_answers[qid] = heavy_resp.answers[qid]
        usage = UsageInfo(
            input_tokens=fast_resp.usage.input_tokens + heavy_resp.usage.input_tokens,
            questions=len(request.questions),
            repeated=fast_resp.usage.repeated or heavy_resp.usage.repeated,
            question_echo=fast_resp.usage.question_echo or heavy_resp.usage.question_echo,
            latency_ms=fast_resp.usage.latency_ms + heavy_resp.usage.latency_ms,
            attention_mode=self.attention_mode,
            escalated_questions=list(uncertain_qids),
            cascade_threshold=eff_threshold,
            fast_latency_ms=fast_resp.usage.latency_ms,
            heavy_latency_ms=heavy_resp.usage.latency_ms,
        )
        return SystemOneResponse(
            model=fast_resp.model,
            answers=merged_answers,
            usage=usage,
        )

    def close(self) -> None:
        try:
            self.fast_engine.close()
        finally:
            self.heavy_engine.close()
