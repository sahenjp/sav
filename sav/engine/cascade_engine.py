"""Confidence-based System-1 -> System-2 cascade decision engine."""

from __future__ import annotations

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
        model_name: str = "sav-cascade",
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"cascade threshold must be in [0.0, 1.0], got {threshold!r}")
        if max_fast_tokens is not None and max_fast_tokens < 1:
            raise ValueError(f"max_fast_tokens must be greater than or equal to 1, got {max_fast_tokens!r}")
        self.fast_engine = fast_engine
        self.heavy_engine = heavy_engine
        self.threshold = float(threshold)
        self.max_fast_tokens = max_fast_tokens
        self.model_name_or_path = model_name
        self.attention_mode = getattr(fast_engine, "attention_mode", "causal")

    def decide(self, request: SystemOneRequest) -> SystemOneResponse:
        eff_threshold = (
            request.escalation_threshold
            if request.escalation_threshold is not None
            else self.threshold
        )

        if self.max_fast_tokens is not None:
            layout = getattr(self.fast_engine, "layout", None)
            if layout is not None:
                rows, _ = layout.compile_request(request)
                est_tokens = max(len(row.input_ids) for row in rows)
            else:
                rendered_parts = [render_state(request.state)]
                for question in request.questions.values():
                    question_text, option_texts, _option_keys, _score_values = render_question(question)
                    rendered_parts.append(question_text)
                    rendered_parts.extend(option_texts)
                est_tokens = len("\n".join(rendered_parts)) // 4
                if request.repeat_mode == "always":
                    est_tokens *= 2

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
            if max(ans.probabilities.values()) < eff_threshold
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
