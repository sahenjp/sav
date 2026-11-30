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
from sav.layout import CompiledRow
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
