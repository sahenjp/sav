import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from sav.engine.cascade_engine import CascadeDecisionEngine
from sav.engine.llamacpp_engine import LlamaCppDecisionEngine
from sav.engine.mock_engine import MockTokenizer
from sav.layout import CompiledRow, DecisionLayout, render_question, render_state
from sav.schema import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneRequest,
    SystemOneResponse,
    UsageInfo,
)
from sav.server import create_app
from sav.server import main as server_main


def _choice_answer(probs: dict[str, float]) -> ChoiceAnswer:
    best = max(probs, key=probs.get)
    return ChoiceAnswer(choice=best, probabilities=dict(probs), confidence=probs[best])


def _noul_answer(yes: float) -> NoulAnswer:
    return NoulAnswer(noul=yes, probabilities={"yes": yes, "no": 1.0 - yes})


def _score_answer(probs: dict[str, float]) -> ScoreAnswer:
    values = {key: float(key) for key in probs}
    score = sum(probs[key] * values[key] for key in probs)
    return ScoreAnswer(
        score=score,
        probabilities=dict(probs),
        values=values,
        confidence=max(probs.values()),
    )


class StubEngine:
    """Scripted engine returning canned answers keyed by question id."""

    backend = "stub"
    attention_mode = "causal"
    model_name_or_path = "stub-model"

    def __init__(
        self,
        answers: dict[str, ChoiceAnswer],
        *,
        input_tokens: int = 10,
        latency_ms: float = 5.0,
        fail_on_close: bool = False,
    ):
        self._answers = answers
        self.input_tokens = input_tokens
        self.latency_ms = latency_ms
        self.fail_on_close = fail_on_close
        self.calls: list[SystemOneRequest] = []
        self.closed = False

    def decide(self, request: SystemOneRequest) -> SystemOneResponse:
        self.calls.append(request)
        return SystemOneResponse(
            model=request.model,
            answers={qid: self._answers[qid] for qid in request.questions},
            usage=UsageInfo(
                input_tokens=self.input_tokens,
                questions=len(request.questions),
                repeated=False,
                latency_ms=self.latency_ms,
                attention_mode=self.attention_mode,
            ),
        )

    def close(self) -> None:
        self.closed = True
        if self.fail_on_close:
            raise RuntimeError("fast close failed")


def _request(**overrides) -> SystemOneRequest:
    payload = {
        "model": "sav-test",
        "state": {"text": "ctx"},
        "questions": {
            "q1": ChoiceQuestion(criteria={"a": "A", "b": "B"}),
            "q2": ChoiceQuestion(criteria={"a": "A", "b": "B"}),
        },
        "layout": "header",
        "repeat_mode": "never",
    }
    payload.update(overrides)
    return SystemOneRequest(**payload)


def _completion_payloads_sent(**engine_kwargs) -> list[dict]:
    """POST one completion through a MockTransport and return captured payloads."""
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "completion_probabilities": [
                    {"probs": [{"id": 1, "logprob": 60.0}, {"id": 2, "logprob": 40.0}]}
                ]
            },
        )

    engine = LlamaCppDecisionEngine(
        "http://testserver", tokenizer=MockTokenizer(), **engine_kwargs
    )
    engine.client.close()
    engine.client = httpx.Client(
        base_url="http://testserver", transport=httpx.MockTransport(handler)
    )
    try:
        row = CompiledRow(
            question_id="q",
            kind="choice",
            option_keys=["a", "b"],
            score_values=None,
            candidate_ids=[1, 2],
            input_ids=[10, 11],
            repeated=False,
        )
        engine._candidate_logits(row)
    finally:
        engine.close()
    return captured


def test_llamacpp_sends_cache_prompt_true_by_default():
    payloads = _completion_payloads_sent()
    assert payloads and payloads[0]["cache_prompt"] is True


def test_llamacpp_sends_cache_prompt_false_when_disabled():
    payloads = _completion_payloads_sent(cache_prompt=False)
    assert payloads and payloads[0]["cache_prompt"] is False


def test_cascade_fast_path_only_does_not_call_heavy():
    answers = {
        "q1": _choice_answer({"a": 0.95, "b": 0.05}),
        "q2": _choice_answer({"b": 0.90, "a": 0.10}),
    }
    fast = StubEngine(answers, input_tokens=40, latency_ms=11.0)
    heavy = StubEngine(answers, input_tokens=80, latency_ms=7.0)
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.80)

    resp = engine.decide(_request())

    assert heavy.calls == []
    assert list(resp.answers) == ["q1", "q2"]
    assert resp.answers["q1"].choice == "a"
    assert resp.usage.escalated_questions == []
    assert resp.usage.cascade_threshold == pytest.approx(0.80)
    assert resp.usage.fast_latency_ms == pytest.approx(11.0)
    assert resp.usage.heavy_latency_ms == pytest.approx(0.0)
    assert resp.usage.input_tokens == 40


def test_cascade_partial_escalation_merges_in_order():
    fast = StubEngine(
        {
            "q1": _choice_answer({"a": 0.95, "b": 0.05}),
            "q2": _choice_answer({"a": 0.55, "b": 0.45}),
        },
        input_tokens=40,
        latency_ms=11.0,
    )
    heavy = StubEngine(
        {"q2": _choice_answer({"b": 0.99, "a": 0.01})},
        input_tokens=80,
        latency_ms=7.0,
    )
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.80)

    resp = engine.decide(_request())

    assert len(heavy.calls) == 1
    sub = heavy.calls[0]
    assert list(sub.questions) == ["q2"]
    assert sub.state == {"text": "ctx"}
    assert sub.model == "sav-test"
    assert sub.layout == "header"
    assert sub.repeat_mode == "never"
    assert list(resp.answers) == ["q1", "q2"]
    assert resp.answers["q1"].choice == "a"
    assert resp.answers["q2"].choice == "b"
    assert resp.answers["q2"].confidence == pytest.approx(0.99)
    assert resp.usage.escalated_questions == ["q2"]
    assert resp.usage.input_tokens == 120
    assert resp.usage.latency_ms == pytest.approx(18.0)
    assert resp.usage.fast_latency_ms == pytest.approx(11.0)
    assert resp.usage.heavy_latency_ms == pytest.approx(7.0)


def test_cascade_per_request_threshold_zero_disables_escalation():
    fast = StubEngine({"q1": _choice_answer({"a": 0.51, "b": 0.49}),
                       "q2": _choice_answer({"a": 0.51, "b": 0.49})})
    heavy = StubEngine({"q1": _choice_answer({"a": 0.9, "b": 0.1}),
                        "q2": _choice_answer({"a": 0.9, "b": 0.1})})
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.80)

    resp = engine.decide(_request(escalation_threshold=0.0))

    assert heavy.calls == []
    assert resp.usage.escalated_questions == []
    assert resp.usage.cascade_threshold == pytest.approx(0.0)


def test_cascade_per_request_threshold_one_forces_escalation():
    fast = StubEngine({"q1": _choice_answer({"a": 0.95, "b": 0.05}),
                       "q2": _choice_answer({"a": 0.95, "b": 0.05})})
    heavy = StubEngine({"q1": _choice_answer({"b": 0.9, "a": 0.1}),
                        "q2": _choice_answer({"b": 0.9, "a": 0.1})})
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.80)

    resp = engine.decide(_request(escalation_threshold=1.0))

    assert len(heavy.calls) == 1
    assert list(heavy.calls[0].questions) == ["q1", "q2"]
    assert resp.usage.escalated_questions == ["q1", "q2"]
    assert resp.usage.cascade_threshold == pytest.approx(1.0)


def test_cascade_threshold_validation():
    fast = StubEngine({})
    heavy = StubEngine({})
    with pytest.raises(ValueError, match="threshold"):
        CascadeDecisionEngine(fast, heavy, threshold=1.5)
    with pytest.raises(ValueError, match="threshold"):
        CascadeDecisionEngine(fast, heavy, threshold=-0.1)


def test_cascade_close_closes_both_even_if_fast_raises():
    fast = StubEngine({}, fail_on_close=True)
    heavy = StubEngine({})
    engine = CascadeDecisionEngine(fast, heavy)

    with pytest.raises(RuntimeError, match="fast close failed"):
        engine.close()

    assert fast.closed and heavy.closed


def test_escalation_threshold_schema_bounds():
    with pytest.raises(ValidationError):
        _request(escalation_threshold=1.5)
    with pytest.raises(ValidationError):
        _request(escalation_threshold=-0.1)


def test_cascade_fastapi_systemone_and_health():
    fast = StubEngine(
        {
            "conf": _choice_answer({"a": 0.95, "b": 0.05}),
            "unsure": _choice_answer({"a": 0.55, "b": 0.45}),
        },
        input_tokens=30,
        latency_ms=10.0,
    )
    heavy = StubEngine(
        {"unsure": _choice_answer({"b": 0.99, "a": 0.01})},
        input_tokens=60,
        latency_ms=20.0,
    )
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.80)
    client = TestClient(create_app(engine))

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["backend"] == "cascade"
    assert body["cascade_threshold"] == pytest.approx(0.80)

    response = client.post(
        "/v1/systemone",
        json={
            "model": "sav-test",
            "state": {"text": "ctx"},
            "questions": {
                "conf": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
                "unsure": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
            },
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answers"]["conf"]["choice"] == "a"
    assert body["answers"]["unsure"]["choice"] == "b"
    assert body["usage"]["escalated_questions"] == ["unsure"]
    assert body["usage"]["cascade_threshold"] == pytest.approx(0.80)
    assert body["usage"]["input_tokens"] == 90
    assert body["usage"]["fast_latency_ms"] == pytest.approx(10.0)
    assert body["usage"]["heavy_latency_ms"] == pytest.approx(20.0)

    engine.close()
    assert fast.closed and heavy.closed


def test_cascade_supports_noul_and_score_answers():
    fast = StubEngine(
        {
            "q1": _noul_answer(0.95),
            "q2": _score_answer({"0": 0.5, "1": 0.5}),
        },
        input_tokens=40,
        latency_ms=11.0,
    )
    heavy = StubEngine(
        {"q2": _score_answer({"0": 0.05, "1": 0.95})},
        input_tokens=80,
        latency_ms=7.0,
    )
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.80)

    resp = engine.decide(
        _request(
            questions={
                "q1": NoulQuestion(),
                "q2": ScoreQuestion(criteria={"0": "low", "1": "high"}),
            }
        )
    )

    assert len(heavy.calls) == 1
    assert list(heavy.calls[0].questions) == ["q2"]
    assert list(resp.answers) == ["q1", "q2"]
    assert resp.answers["q1"].noul == pytest.approx(0.95)
    assert resp.answers["q2"].score == pytest.approx(0.95)
    assert resp.usage.escalated_questions == ["q2"]
    assert resp.usage.input_tokens == 120


class _OmittingHeavyEngine(StubEngine):
    """Heavy stub that drops every escalated question from its response."""

    def decide(self, request: SystemOneRequest) -> SystemOneResponse:
        self.calls.append(request)
        return SystemOneResponse(
            model=request.model,
            answers={},
            usage=UsageInfo(
                input_tokens=self.input_tokens,
                questions=len(request.questions),
                repeated=False,
                latency_ms=self.latency_ms,
                attention_mode=self.attention_mode,
            ),
        )


def test_cascade_missing_escalated_answer_raises():
    fast = StubEngine(
        {
            "q1": _choice_answer({"a": 0.5, "b": 0.5}),
            "q2": _choice_answer({"a": 0.9, "b": 0.1}),
        }
    )
    heavy = _OmittingHeavyEngine({})
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.80)

    with pytest.raises(RuntimeError, match="missing escalated question 'q1'"):
        engine.decide(_request())

    assert len(heavy.calls) == 1


def test_server_rejects_out_of_range_cascade_threshold(monkeypatch, capsys):
    from sav.engine import llamacpp_engine

    def _forbidden(*args, **kwargs):
        raise AssertionError("engine must not be constructed for invalid threshold")

    monkeypatch.setattr(llamacpp_engine, "LlamaCppDecisionEngine", _forbidden)

    for bad in ("-0.5", "1.5"):
        with pytest.raises(SystemExit) as exc_info:
            server_main(["--backend", "cascade", "--cascade-threshold", bad])
        assert exc_info.value.code == 2
    assert "cascade-threshold" in capsys.readouterr().err

    with pytest.raises(AssertionError, match="must not be constructed"):
        server_main(["--backend", "cascade", "--cascade-threshold", "0.8"])


# ---------------------------------------------------------------------------
# max_fast_tokens token-length fix (request_once_tokens, no doubled repeat)
# ---------------------------------------------------------------------------


class LayoutStubEngine(StubEngine):
    """Stub engine exposing a real prompt layout for cascade token estimates."""

    def __init__(self, answers, *, twice_max_tokens: int = 2048, **kwargs):
        super().__init__(answers, **kwargs)
        self.layout = DecisionLayout(MockTokenizer(), twice_max_tokens=twice_max_tokens)


def _single_question_request(**overrides) -> SystemOneRequest:
    payload = {
        "model": "sav-test",
        "state": {"text": "ctx"},
        "questions": {"q1": ChoiceQuestion(criteria={"a": "A", "b": "B"})},
        "layout": "header",
        "repeat_mode": "never",
    }
    payload.update(overrides)
    return SystemOneRequest(**payload)


def test_cascade_max_fast_tokens_uses_request_once_tokens_not_doubled_repeat():
    answers = {"q1": _choice_answer({"a": 0.95, "b": 0.05})}
    fast = LayoutStubEngine(answers, latency_ms=1.0)
    heavy = StubEngine({"q1": _choice_answer({"b": 0.99, "a": 0.01})}, latency_ms=2.5)

    request = _single_question_request(repeat_mode="always")
    _rows, meta = fast.layout.compile_request(request)
    once_tokens = meta["request_once_tokens"]
    repeated_rows, _ = fast.layout.compile_request(request)
    assert max(len(row.input_ids) for row in repeated_rows) > once_tokens

    # the repeated rows exceed the budget, but the once-token estimate fits
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=once_tokens)
    response = engine.decide(request)

    assert len(fast.calls) == 1
    assert heavy.calls == []
    assert response.usage.escalated_questions == []
    assert response.answers["q1"].choice == "a"

    # bypass still triggers when the single-pass size itself exceeds the budget
    bypass = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=once_tokens - 1)
    response = bypass.decide(request)

    assert len(fast.calls) == 1
    assert len(heavy.calls) == 1
    assert response.usage.escalated_questions == ["q1"]
    assert response.usage.fast_latency_ms == 0.0


def _fallback_char_estimate(request: SystemOneRequest) -> int:
    parts = [render_state(request.state)]
    for question in request.questions.values():
        question_text, option_texts, _option_keys, _score_values = render_question(question)
        parts.append(question_text)
        parts.extend(option_texts)
    return len("\n".join(parts)) // 4


def test_cascade_fallback_estimate_ignores_repeat_mode():
    answers = {"q1": _choice_answer({"a": 0.95, "b": 0.05})}
    fast = StubEngine(answers, latency_ms=1.0)
    heavy = StubEngine({"q1": _choice_answer({"b": 0.99, "a": 0.01})}, latency_ms=2.5)

    once_request = _single_question_request(repeat_mode="never")
    repeated_request = _single_question_request(repeat_mode="always")
    budget = _fallback_char_estimate(once_request)
    assert budget >= 1

    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=budget)

    engine.decide(once_request)
    assert len(fast.calls) == 1
    assert heavy.calls == []

    # repeating no longer doubles the fallback estimate into a bypass
    engine.decide(repeated_request)
    assert len(fast.calls) == 2
    assert heavy.calls == []


# ---------------------------------------------------------------------------
# min_margin top-2 escalation
# ---------------------------------------------------------------------------


def test_top2_margin_helper_math():
    assert CascadeDecisionEngine._top2_margin({"a": 0.90, "b": 0.10}) == pytest.approx(0.80)
    assert CascadeDecisionEngine._top2_margin({"a": 0.90, "b": 0.04, "c": 0.03, "d": 0.03}) == pytest.approx(0.86)
    assert CascadeDecisionEngine._top2_margin({"a": 0.5, "b": 0.5}) == pytest.approx(0.0)
    assert CascadeDecisionEngine._top2_margin({"a": 1.0}) == 1.0
    assert CascadeDecisionEngine._top2_margin({}) == 1.0


def test_min_margin_escalates_close_top2_even_above_threshold():
    fast = StubEngine(
        {
            "noul": _noul_answer(0.90),
            "pick": _choice_answer({"a": 0.90, "b": 0.04, "c": 0.03, "d": 0.03}),
        },
        latency_ms=1.0,
    )
    heavy = StubEngine({"noul": _noul_answer(0.99)}, latency_ms=2.5)
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.85, min_margin=0.85)

    request = SystemOneRequest(
        model="sav-test",
        state={"text": "ctx"},
        questions={
            "noul": NoulQuestion(),
            "pick": ChoiceQuestion(criteria={"a": "A", "b": "B", "c": "C", "d": "D"}),
        },
        layout="header",
        repeat_mode="never",
    )
    response = engine.decide(request)

    # noul: top 0.90 >= 0.85 but margin 0.80 < 0.85 -> escalate
    # pick: top 0.90 >= 0.85 and margin 0.86 >= 0.85 -> keep the fast answer
    assert len(heavy.calls) == 1
    assert list(heavy.calls[0].questions) == ["noul"]
    assert response.usage.escalated_questions == ["noul"]
    assert response.answers["noul"].noul == pytest.approx(0.99)
    assert response.answers["pick"].choice == "a"
    assert response.answers["pick"].confidence == pytest.approx(0.90)


def test_per_request_escalation_min_margin_overrides_engine_margin():
    answers = {"q1": _choice_answer({"a": 0.90, "b": 0.10})}
    fast = StubEngine(answers)
    heavy = StubEngine({"q1": _choice_answer({"b": 0.99, "a": 0.01})})

    # engine margin unset, per-request margin 0.85 -> escalate (margin 0.80)
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.85)
    response = engine.decide(_single_question_request(escalation_min_margin=0.85))
    assert response.usage.escalated_questions == ["q1"]
    assert len(heavy.calls) == 1

    # engine margin 0.85, per-request margin 0.0 disables margin escalation
    fast2 = StubEngine(answers)
    heavy2 = StubEngine({"q1": _choice_answer({"b": 0.99, "a": 0.01})})
    engine2 = CascadeDecisionEngine(fast2, heavy2, threshold=0.85, min_margin=0.85)
    response = engine2.decide(_single_question_request(escalation_min_margin=0.0))
    assert response.usage.escalated_questions == []
    assert heavy2.calls == []


def test_cascade_min_margin_validation():
    fast = StubEngine({})
    heavy = StubEngine({})
    for invalid in (1.5, -0.1):
        with pytest.raises(ValueError, match="min_margin"):
            CascadeDecisionEngine(fast, heavy, min_margin=invalid)

    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, min_margin=0.85)
    assert engine.min_margin == pytest.approx(0.85)


def test_escalation_min_margin_schema_bounds():
    with pytest.raises(ValidationError):
        _single_question_request(escalation_min_margin=1.5)
    with pytest.raises(ValidationError):
        _single_question_request(escalation_min_margin=-0.1)


# ---------------------------------------------------------------------------
# fail-closed probability validation
# ---------------------------------------------------------------------------


def test_nan_and_infinite_probabilities_escalate_to_heavy_engine():
    for bad_value in (float("nan"), float("inf"), float("-inf")):
        fast = StubEngine(
            {
                "q1": ChoiceAnswer(
                    choice="a",
                    probabilities={"a": bad_value, "b": 0.5},
                    confidence=0.5,
                )
            }
        )
        heavy = StubEngine({"q1": _choice_answer({"b": 0.99, "a": 0.01})})
        engine = CascadeDecisionEngine(fast, heavy, threshold=0.8)

        response = engine.decide(_single_question_request())

        assert response.usage.escalated_questions == ["q1"]
        assert len(heavy.calls) == 1
        assert response.answers["q1"].choice == "b"


def test_empty_probabilities_escalate_to_heavy_engine_instead_of_crashing():
    fast = StubEngine({"q1": ChoiceAnswer(choice="a", probabilities={}, confidence=0.0)})
    heavy = StubEngine({"q1": _choice_answer({"b": 0.99, "a": 0.01})})
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8)

    response = engine.decide(_single_question_request())

    assert response.usage.escalated_questions == ["q1"]
    assert len(heavy.calls) == 1
    assert response.answers["q1"].choice == "b"
