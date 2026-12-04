import inspect
import json
import sys
from pathlib import Path
from typing import ClassVar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from sav.engine.base import DecisionEngine
from sav.engine.cascade_engine import CascadeDecisionEngine
from sav.engine.llamacpp_engine import LlamaCppDecisionEngine
from sav.engine.mock_engine import MockDecisionEngine, MockTokenizer
from sav.engine.torch_engine import TorchDecisionEngine
from sav.layout import CompiledRow, DecisionLayout, render_question, render_state
from sav.schema import NoulAnswer, SystemOneRequest, SystemOneResponse, UsageInfo
from sav.server import create_app
from sav.server import main as server_main


def client_with_engine(engine=None):
    return TestClient(create_app(engine or MockDecisionEngine()))


def valid_payload():
    return {
        "model": "sav-test",
        "state": {"text": "hello", "items": list(range(8))},
        "questions": {
            "correct": {"type": "noul", "instructions": "Is this correct?"},
            "color": {
                "type": "choice",
                "instructions": "Pick a color.",
                "criteria": {"red": "Red", "blue": "Blue"},
            },
            "quality": {
                "type": "score",
                "instructions": "Rate quality.",
                "criteria": {"0": "bad", "1": "ok", "2": "great"},
            },
        },
        "layout": "header",
        "repeat_mode": "never",
    }


class CountingCascadeEngine:
    backend = "counting-cascade"
    attention_mode = "causal"
    model_name_or_path = "counting-cascade"

    def __init__(self, yes_probability=0.99, latency_ms=1.0):
        self.yes_probability = yes_probability
        self.latency_ms = latency_ms
        self.calls = 0

    def decide(self, request):
        self.calls += 1
        answers = {
            question_id: NoulAnswer(
                noul=self.yes_probability,
                probabilities={
                    "no": 1.0 - self.yes_probability,
                    "yes": self.yes_probability,
                },
            )
            for question_id in request.questions
        }
        return SystemOneResponse(
            model=request.model,
            answers=answers,
            usage=UsageInfo(
                input_tokens=10,
                questions=len(request.questions),
                repeated=False,
                latency_ms=self.latency_ms,
                attention_mode=self.attention_mode,
            ),
        )

    def close(self):
        pass


def cascade_test_request(state):
    return SystemOneRequest.model_validate(
        {
            "model": "sav-test",
            "state": state,
            "questions": {
                "correct": {"type": "noul", "instructions": "Is this correct?"},
            },
            "layout": "header",
            "repeat_mode": "never",
        }
    )


def cascade_repeat_request(state, repeat_mode):
    return SystemOneRequest.model_validate(
        {
            "model": "sav-test",
            "state": state,
            "questions": {
                "correct": {"type": "noul", "instructions": "Is this correct?"},
            },
            "layout": "header",
            "repeat_mode": repeat_mode,
        }
    )


def fallback_char_estimate(request):
    """Mirror the cascade engine's no-layout character heuristic."""
    parts = [render_state(request.state)]
    for question in request.questions.values():
        question_text, option_texts, _option_keys, _score_values = render_question(question)
        parts.append(question_text)
        parts.extend(option_texts)
    return len("\n".join(parts)) // 4


class LayoutCountingEngine(CountingCascadeEngine):
    """Counting engine exposing a real prompt layout for cascade token estimates."""

    def __init__(self, *, twice_max_tokens=2048, latency_ms=1.0):
        super().__init__(latency_ms=latency_ms)
        self.layout = DecisionLayout(MockTokenizer(), twice_max_tokens=twice_max_tokens)


def test_cascade_max_fast_tokens_short_request_uses_confident_fast_engine():
    fast = CountingCascadeEngine(latency_ms=1.0)
    heavy = CountingCascadeEngine(latency_ms=2.5)
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=8)

    response = engine.decide(cascade_test_request("tiny"))

    assert fast.calls == 1
    assert heavy.calls == 0
    assert response.usage.escalated_questions == []
    assert response.usage.fast_latency_ms == pytest.approx(1.0)
    assert response.usage.heavy_latency_ms == 0.0


def test_cascade_max_fast_tokens_long_request_bypasses_fast_engine():
    fast = CountingCascadeEngine(latency_ms=1.0)
    heavy = CountingCascadeEngine(latency_ms=2.5)
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=8)

    response = engine.decide(cascade_test_request("x" * 80))

    fast_calls = fast.calls
    heavy_calls = heavy.calls
    assert fast_calls == 0
    assert heavy_calls == 1
    assert response.usage.fast_latency_ms == 0.0
    assert response.usage.heavy_latency_ms == pytest.approx(2.5)
    assert response.usage.escalated_questions == ["correct"]
    assert response.usage.cascade_threshold == pytest.approx(0.8)


def test_cascade_max_fast_tokens_constructor_validation():
    fast = CountingCascadeEngine()
    heavy = CountingCascadeEngine()
    for invalid in (0, -1):
        with pytest.raises(ValueError, match="max_fast_tokens"):
            CascadeDecisionEngine(fast, heavy, max_fast_tokens=invalid)


def test_cascade_layout_repeat_always_bypasses_when_repeated_row_exceeds_limit():
    fast = LayoutCountingEngine(latency_ms=1.0)
    heavy = CountingCascadeEngine(latency_ms=2.5)
    once_rows, _ = fast.layout.compile_request(cascade_repeat_request("tiny context", "never"))
    once_max = max(len(row.input_ids) for row in once_rows)
    twice_rows, _ = fast.layout.compile_request(cascade_repeat_request("tiny context", "always"))
    twice_max = max(len(row.input_ids) for row in twice_rows)
    assert once_max < twice_max

    # the budget admits the single-pass row but not the repeated row
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=once_max)

    response = engine.decide(cascade_repeat_request("tiny context", "always"))

    assert fast.calls == 0
    assert heavy.calls == 1
    assert response.usage.escalated_questions == ["correct"]
    assert response.usage.fast_latency_ms == 0.0
    assert response.usage.heavy_latency_ms == pytest.approx(2.5)


def test_cascade_layout_repeat_auto_bypasses_only_when_twice_max_tokens_repeats():
    repeating = LayoutCountingEngine(twice_max_tokens=2048, latency_ms=1.0)
    repeating_heavy = CountingCascadeEngine(latency_ms=2.5)
    once_rows, _ = repeating.layout.compile_request(cascade_repeat_request("tiny context", "never"))
    once_max = max(len(row.input_ids) for row in once_rows)
    auto_rows, auto_meta = repeating.layout.compile_request(
        cascade_repeat_request("tiny context", "auto")
    )
    assert auto_meta["repeated"] is True
    auto_max = max(len(row.input_ids) for row in auto_rows)
    assert auto_max > once_max

    engine = CascadeDecisionEngine(
        repeating, repeating_heavy, threshold=0.8, max_fast_tokens=once_max
    )

    response = engine.decide(cascade_repeat_request("tiny context", "auto"))

    assert repeating.calls == 0
    assert repeating_heavy.calls == 1
    assert response.usage.escalated_questions == ["correct"]
    assert response.usage.fast_latency_ms == 0.0

    # a tight twice_max_tokens keeps the auto request single-pass, so the
    # repeated-row budget is never exceeded and the fast engine answers
    tight = LayoutCountingEngine(twice_max_tokens=1, latency_ms=1.0)
    tight_heavy = CountingCascadeEngine(latency_ms=2.5)
    tight_rows, tight_meta = tight.layout.compile_request(cascade_repeat_request("tiny context", "auto"))
    assert tight_meta["repeated"] is False
    assert max(len(row.input_ids) for row in tight_rows) == once_max

    engine = CascadeDecisionEngine(tight, tight_heavy, threshold=0.8, max_fast_tokens=once_max)

    response = engine.decide(cascade_repeat_request("tiny context", "auto"))

    assert tight.calls == 1
    assert tight_heavy.calls == 0
    assert response.usage.escalated_questions == []
    assert response.usage.fast_latency_ms == pytest.approx(1.0)


def test_cascade_fallback_multi_question_long_text_bypasses_with_tiny_state():
    fast = CountingCascadeEngine(latency_ms=1.0)
    heavy = CountingCascadeEngine(latency_ms=2.5)
    tiny_state = {"note": "tiny"}
    long_request = SystemOneRequest.model_validate(
        {
            "model": "sav-test",
            "state": tiny_state,
            "questions": {
                f"q{index}": {
                    "type": "choice",
                    "instructions": f"Decide carefully for question {index}. " * 8,
                    "criteria": {f"opt{index}a": "Alpha " * 30, f"opt{index}b": "Beta " * 30},
                }
                for index in range(4)
            },
            "layout": "header",
            "repeat_mode": "never",
        }
    )
    short_request = cascade_test_request(tiny_state)
    short_estimate = fallback_char_estimate(short_request)
    long_estimate = fallback_char_estimate(long_request)
    assert short_estimate < long_estimate

    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=short_estimate)

    response = engine.decide(short_request)
    assert fast.calls == 1
    assert heavy.calls == 0

    response = engine.decide(long_request)
    assert fast.calls == 1
    assert heavy.calls == 1
    assert response.usage.escalated_questions == list(long_request.questions)
    assert response.usage.fast_latency_ms == 0.0
    assert response.usage.heavy_latency_ms == pytest.approx(2.5)


def test_cascade_fallback_repeat_always_doubles_estimate_into_bypass():
    fast = CountingCascadeEngine(latency_ms=1.0)
    heavy = CountingCascadeEngine(latency_ms=2.5)
    once_request = cascade_repeat_request("x" * 32, "never")
    once_estimate = fallback_char_estimate(once_request)
    assert once_estimate >= 1

    # the single-pass estimate fits the budget exactly
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=once_estimate)

    response = engine.decide(once_request)
    assert fast.calls == 1
    assert heavy.calls == 0

    # repeating the same request doubles the fallback estimate past the budget
    response = engine.decide(cascade_repeat_request("x" * 32, "always"))

    assert fast.calls == 1
    assert heavy.calls == 1
    assert response.usage.escalated_questions == ["correct"]
    assert response.usage.fast_latency_ms == 0.0
    assert response.usage.heavy_latency_ms == pytest.approx(2.5)


def test_systemone_returns_all_answer_types():
    client = client_with_engine()
    response = client.post("/v1/systemone", json=valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "sav-test"
    assert set(body["answers"]) == {"correct", "color", "quality"}
    assert body["answers"]["correct"]["type"] == "noul"
    assert set(body["answers"]["correct"]["probabilities"]) == {"no", "yes"}
    assert 0.0 <= body["answers"]["correct"]["noul"] <= 1.0
    assert body["answers"]["color"]["type"] == "choice"
    assert body["answers"]["color"]["choice"] in {"red", "blue"}
    assert body["answers"]["quality"]["type"] == "score"
    assert 0.0 <= body["answers"]["quality"]["score"] <= 2.0
    assert body["usage"]["questions"] == 3
    assert body["usage"]["repeated"] is False
    assert body["usage"]["input_tokens"] > 0
    assert body["usage"]["attention_mode"] == "causal"


def test_systemone_deterministic_logits_can_be_injected():
    def callback(row):
        return [100.0 if index == len(row.option_keys) - 1 else 0.0 for index in range(len(row.option_keys))]

    client = client_with_engine(MockDecisionEngine(logit_callback=callback))
    response = client.post("/v1/systemone", json=valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["answers"]["correct"]["noul"] == pytest.approx(1.0)
    assert body["answers"]["color"]["choice"] == "blue"
    assert body["answers"]["quality"]["score"] == pytest.approx(2.0, abs=1e-5)


def test_health_and_metrics():
    client = client_with_engine()
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model": "sav-0.8b",
        "attention_mode": "causal",
        "backend": "mock",
        "twice_max_tokens": 2048,
        "tta_rotations": 0,
    }

    assert client.post("/v1/systemone", json=valid_payload()).status_code == 200
    metrics = client.get("/v1/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert body["request_count"] >= 2
    assert body["error_count"] == 0
    assert body["latency_p50_ms"] >= 0.0
    assert body["latency_p95_ms"] >= body["latency_p50_ms"]
    assert body["latency_mean_ms"] >= 0.0


def test_invalid_schema_and_supervision_keys_are_422():
    client = client_with_engine()
    response = client.post("/v1/systemone", json={"state": "x", "questions": {}})
    assert response.status_code == 422

    payload = valid_payload()
    payload["questions"]["correct"]["gold"] = "yes"
    response = client.post("/v1/systemone", json=payload)
    assert response.status_code == 422
    assert "supervision leakage" in str(response.json())


def test_row_overflow_is_400():
    client = client_with_engine(MockDecisionEngine(max_row_tokens=10))
    response = client.post("/v1/systemone", json=valid_payload())
    assert response.status_code == 400
    assert "exceeding max_row_tokens" in response.json()["detail"]


def test_metrics_counts_errors():
    client = client_with_engine()
    response = client.post("/v1/systemone", json={"bad": "payload"})
    assert response.status_code == 422
    metrics = client.get("/v1/metrics").json()
    assert metrics["error_count"] >= 1


def test_playground_webui_served_at_root():
    client = client_with_engine()
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Sav-0.8B Local Playground" in response.text
    assert "/v1/systemone" in response.text


def test_llamacpp_completion_payload_limits_sampling_to_candidates():
    engine = LlamaCppDecisionEngine("http://testserver", tokenizer=MockTokenizer())
    try:
        rows = [
            CompiledRow(
                question_id="noul",
                kind="noul",
                option_keys=["no", "yes"],
                score_values=None,
                candidate_ids=[10, 11],
                input_ids=[1, 2],
                repeated=False,
            ),
            CompiledRow(
                question_id="choice",
                kind="choice",
                option_keys=["a", "b", "c", "d"],
                score_values=None,
                candidate_ids=[10, 11, 12, 13],
                input_ids=[1, 2],
                repeated=False,
            ),
        ]

        for row in rows:
            payload = engine._completion_payload(row)
            candidate_count = len(row.candidate_ids)
            assert payload["samplers"] == ["top_k"]
            assert payload["top_k"] == candidate_count
            assert payload["n_probs"] == candidate_count
            assert payload["logit_bias"] == [
                [token_id, engine.logit_bias_value] for token_id in row.candidate_ids
            ]
            assert payload["temperature"] == 1.0
            assert payload["post_sampling_probs"] is True
            assert payload["cache_prompt"] is engine.cache_prompt
            assert payload["n_predict"] == 1
    finally:
        engine.close()


class PositionBiasDecisionEngine(DecisionEngine):
    """Test engine combining small per-key evidence with strong position bias."""

    backend = "position-bias"

    def __init__(self, **kwargs):
        self.tokenizer = MockTokenizer()
        self.rows_seen = []
        super().__init__(self.tokenizer, **kwargs)

    def _candidate_logits(self, row):
        self.rows_seen.append(row)
        position_bias = [10.0, 0.0, -10.0, 0.0]
        logits = []
        for index, key in enumerate(row.option_keys):
            evidence = 2.0 if key == "c" else 0.0
            bias = position_bias[index] if index < len(position_bias) else 0.0
            logits.append(evidence + bias)
        return logits


def tta_request_payload():
    return {
        "model": "sav-test",
        "state": {"text": "context"},
        "questions": {
            "pick": {
                "type": "choice",
                "instructions": "Pick the correct letter.",
                "criteria": {"a": "Alpha", "b": "Beta", "c": "Gamma", "d": "Delta"},
            },
            "correct": {"type": "noul", "instructions": "Is this correct?"},
            "quality": {
                "type": "score",
                "instructions": "Rate quality.",
                "criteria": {"0": "bad", "1": "good"},
            },
        },
        "layout": "header",
        "repeat_mode": "never",
    }


def test_choice_tta_cancels_position_bias_without_rotating_noul_or_score():
    req = SystemOneRequest.model_validate(tta_request_payload())

    baseline = PositionBiasDecisionEngine(tta_rotations=0)
    baseline_response = baseline.decide(req)
    assert baseline_response.answers["pick"].choice == "a"

    engine = PositionBiasDecisionEngine(tta_rotations=1)
    response = engine.decide(req)

    assert response.answers["pick"].choice == "c"
    choice_rows = [row for row in engine.rows_seen if row.question_id == "pick"]
    assert len(choice_rows) == 2
    assert choice_rows[0].option_keys == ["a", "b", "c", "d"]
    assert choice_rows[1].option_keys == ["c", "d", "a", "b"]
    assert [row.question_id for row in engine.rows_seen].count("correct") == 1
    assert [row.question_id for row in engine.rows_seen].count("quality") == 1
    assert response.usage.input_tokens == sum(len(row.input_ids) for row in engine.rows_seen)
    assert response.usage.input_tokens > baseline_response.usage.input_tokens


def test_choice_tta_preserves_multi_question_header_context():
    req = SystemOneRequest.model_validate(
        {
            "model": "sav-test",
            "state": "context",
            "questions": {
                "pick": {
                    "type": "choice",
                    "instructions": "Pick the correct letter.",
                    "criteria": {"a": "Alpha", "b": "Beta", "c": "Gamma", "d": "Delta"},
                },
                "companion": {
                    "type": "noul",
                    "instructions": "Choose the companion option.",
                },
            },
            "layout": "header",
            "repeat_mode": "never",
        }
    )
    engine = PositionBiasDecisionEngine(tta_rotations=1)

    engine.decide(req)

    rotated_rows = [
        row
        for row in engine.rows_seen
        if row.question_id == "pick" and row.option_keys == ["c", "d", "a", "b"]
    ]
    assert len(rotated_rows) == 1
    prompt = engine.tokenizer.decode(rotated_rows[0].input_ids)
    assert "Pick the correct letter." in prompt
    assert "Choose the companion option." in prompt
    assert (
        prompt.index("c: Gamma")
        < prompt.index("d: Delta")
        < prompt.index("a: Alpha")
        < prompt.index("b: Beta")
    )

    companion_rows = [row for row in engine.rows_seen if row.question_id == "companion"]
    assert len(companion_rows) == 1
    assert companion_rows[0].option_keys == ["no", "yes"]


class FixedChoiceDecisionEngine(DecisionEngine):
    """Test engine returning configured logits for the unrotated choice row."""

    backend = "fixed-choice"

    def __init__(self, initial_logits, **kwargs):
        self.tokenizer = MockTokenizer()
        self.initial_logits = list(initial_logits)
        self.rows_seen = []
        super().__init__(self.tokenizer, **kwargs)

    def _candidate_logits(self, row):
        self.rows_seen.append(row)
        if row.option_keys == ["a", "b", "c", "d"]:
            return list(self.initial_logits)
        return [0.0 for _ in row.option_keys]


def single_choice_request():
    return SystemOneRequest.model_validate(
        {
            "model": "sav-test",
            "state": "context",
            "questions": {
                "pick": {
                    "type": "choice",
                    "instructions": "Pick one.",
                    "criteria": {"a": "Alpha", "b": "Beta", "c": "Gamma", "d": "Delta"},
                }
            },
            "layout": "header",
            "repeat_mode": "never",
        }
    )


def test_tta_gate_confidence_skips_rotation_when_pass0_is_confident():
    engine = FixedChoiceDecisionEngine(
        [10.0, 0.0, 0.0, 0.0],
        tta_rotations=1,
        tta_gate_confidence=0.9,
    )

    response = engine.decide(single_choice_request())

    assert response.answers["pick"].choice == "a"
    assert len(engine.rows_seen) == 1
    assert engine.rows_seen[0].option_keys == ["a", "b", "c", "d"]


def test_tta_gate_confidence_runs_rotation_when_pass0_is_below_gate():
    engine = FixedChoiceDecisionEngine(
        [0.0, 0.0, 0.0, 0.0],
        tta_rotations=1,
        tta_gate_confidence=0.9,
    )

    engine.decide(single_choice_request())

    assert len(engine.rows_seen) == 2
    assert engine.rows_seen[0].option_keys == ["a", "b", "c", "d"]
    assert engine.rows_seen[1].option_keys == ["c", "d", "a", "b"]


def test_tta_constructor_validation():
    with pytest.raises(ValueError, match="tta_rotations"):
        PositionBiasDecisionEngine(tta_rotations=-1)

    for bad_gate in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tta_gate_confidence"):
            PositionBiasDecisionEngine(tta_rotations=1, tta_gate_confidence=bad_gate)

    for good_gate in (None, 0.0, 1.0):
        engine = PositionBiasDecisionEngine(tta_rotations=1, tta_gate_confidence=good_gate)
        assert engine.tta_gate_confidence == good_gate


def test_llamacpp_and_torch_constructors_accept_tta_options():
    engine = LlamaCppDecisionEngine(
        "http://testserver",
        tokenizer=MockTokenizer(),
        twice_max_tokens=123,
        tta_rotations=3,
        tta_gate_confidence=0.7,
    )
    try:
        assert engine.layout.twice_max_tokens == 123
        assert engine.tta_rotations == 3
        assert engine.tta_gate_confidence == pytest.approx(0.7)
    finally:
        engine.close()

    parameters = inspect.signature(TorchDecisionEngine).parameters
    assert "twice_max_tokens" in parameters
    assert "tta_rotations" in parameters
    assert "tta_gate_confidence" in parameters


def test_health_reports_twice_max_tokens_and_tta_rotations_when_available():
    engine = PositionBiasDecisionEngine(twice_max_tokens=123, tta_rotations=2)
    client = TestClient(create_app(engine))

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["attention_mode"] == "causal"
    assert body["backend"] == "position-bias"
    assert body["twice_max_tokens"] == 123
    assert body["tta_rotations"] == 2


def test_health_reports_load_in_4bit_when_enabled():
    engine = PositionBiasDecisionEngine()
    engine.load_in_4bit = True
    client = TestClient(create_app(engine))

    body = client.get("/health").json()

    assert body["load_in_4bit"] is True


def test_health_reports_cascade_heavy_tta_configuration():
    fast = PositionBiasDecisionEngine(twice_max_tokens=2048, tta_rotations=0)
    heavy = PositionBiasDecisionEngine(twice_max_tokens=321, tta_rotations=2)
    engine = CascadeDecisionEngine(fast, heavy, threshold=0.8, max_fast_tokens=123)
    client = TestClient(create_app(engine))

    body = client.get("/health").json()

    assert body["backend"] == "cascade"
    assert body["twice_max_tokens"] == 321
    assert body["tta_rotations"] == 2
    assert body["cascade_max_fast_tokens"] == 123


def test_server_rejects_invalid_twice_and_tta_flag_values(capsys):
    invalid_argv = [
        ["--twice-max-tokens", "0"],
        ["--twice-max-tokens", "-1"],
        ["--tta-rotations", "-1"],
        ["--tta-gate-confidence", "-0.1"],
        ["--tta-gate-confidence", "1.1"],
        ["--tta-gate-confidence", "nan"],
    ]
    for argv in invalid_argv:
        with pytest.raises(SystemExit) as exc_info:
            server_main(argv)
        assert exc_info.value.code == 2

    error_output = capsys.readouterr().err
    assert "--twice-max-tokens" in error_output
    assert "--tta-rotations" in error_output
    assert "--tta-gate-confidence" in error_output


class FakeCliEngine:
    instances: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.backend = "fake-cli"
        self.attention_mode = kwargs.get("attention_mode", "causal")
        self.model_name_or_path = args[0] if args else "fake-cli"
        self.closed = False
        type(self).instances.append(self)

    def close(self):
        self.closed = True


def test_server_passes_twice_and_tta_flags_to_torch_and_llamacpp(monkeypatch):
    import uvicorn

    import sav.engine.llamacpp_engine as llamacpp_module
    import sav.engine.torch_engine as torch_module

    runs = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: runs.append((args, kwargs)))
    monkeypatch.setattr(torch_module, "TorchDecisionEngine", FakeCliEngine)
    monkeypatch.setattr(llamacpp_module, "LlamaCppDecisionEngine", FakeCliEngine)

    FakeCliEngine.instances = []
    server_main(
        [
            "--backend",
            "torch",
            "--twice-max-tokens",
            "777",
            "--tta-rotations",
            "2",
            "--tta-gate-confidence",
            "0.4",
        ]
    )
    torch_engine = FakeCliEngine.instances[0]
    assert torch_engine.kwargs["twice_max_tokens"] == 777
    assert torch_engine.kwargs["tta_rotations"] == 2
    assert torch_engine.kwargs["tta_gate_confidence"] == pytest.approx(0.4)
    assert torch_engine.closed

    FakeCliEngine.instances = []
    server_main(
        [
            "--backend",
            "llamacpp",
            "--twice-max-tokens",
            "778",
            "--tta-rotations",
            "3",
            "--tta-gate-confidence",
            "0.5",
        ]
    )
    llamacpp_engine = FakeCliEngine.instances[0]
    assert llamacpp_engine.kwargs["twice_max_tokens"] == 778
    assert llamacpp_engine.kwargs["tta_rotations"] == 3
    assert llamacpp_engine.kwargs["tta_gate_confidence"] == pytest.approx(0.5)
    assert llamacpp_engine.closed
    assert len(runs) == 2


def test_server_cascade_applies_tta_flags_only_to_heavy_engine(monkeypatch):
    import uvicorn

    import sav.engine.llamacpp_engine as llamacpp_module

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(llamacpp_module, "LlamaCppDecisionEngine", FakeCliEngine)
    FakeCliEngine.instances = []

    server_main(
        [
            "--backend",
            "cascade",
            "--twice-max-tokens",
            "777",
            "--tta-rotations",
            "2",
            "--tta-gate-confidence",
            "0.4",
        ]
    )

    fast_engine, heavy_engine = FakeCliEngine.instances
    assert fast_engine.kwargs["twice_max_tokens"] == 2048
    assert fast_engine.kwargs["tta_rotations"] == 0
    assert fast_engine.kwargs["tta_gate_confidence"] is None
    assert heavy_engine.kwargs["twice_max_tokens"] == 777
    assert heavy_engine.kwargs["tta_rotations"] == 2
    assert heavy_engine.kwargs["tta_gate_confidence"] == pytest.approx(0.4)
    assert fast_engine.closed and heavy_engine.closed


def test_server_passes_cascade_max_fast_tokens_to_cascade_engine(monkeypatch):
    import uvicorn

    import sav.engine.cascade_engine as cascade_module
    import sav.engine.llamacpp_engine as llamacpp_module

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(llamacpp_module, "LlamaCppDecisionEngine", FakeCliEngine)
    monkeypatch.setattr(cascade_module, "CascadeDecisionEngine", FakeCliEngine)
    FakeCliEngine.instances = []

    server_main(
        [
            "--backend",
            "cascade",
            "--cascade-max-fast-tokens",
            "321",
        ]
    )

    cascade_engine = FakeCliEngine.instances[-1]
    assert cascade_engine.kwargs["max_fast_tokens"] == 321


def test_server_passes_load_in_4bit_to_torch_engine(monkeypatch):
    import uvicorn

    import sav.engine.torch_engine as torch_module

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch_module, "TorchDecisionEngine", FakeCliEngine)
    FakeCliEngine.instances = []

    server_main(["--backend", "torch", "--device", "cuda", "--load-in-4bit"])

    torch_engine = FakeCliEngine.instances[0]
    assert torch_engine.kwargs["load_in_4bit"] is True


def test_server_rejects_invalid_cascade_max_fast_tokens_and_load_in_4bit(capsys):
    invalid_argv = [
        ["--cascade-max-fast-tokens", "0"],
        ["--cascade-max-fast-tokens", "-1"],
        ["--load-in-4bit"],
        ["--backend", "torch", "--load-in-4bit"],
        ["--backend", "torch", "--device", "cpu", "--load-in-4bit"],
        ["--backend", "llamacpp", "--device", "cuda", "--load-in-4bit"],
    ]
    for argv in invalid_argv:
        with pytest.raises(SystemExit) as exc_info:
            server_main(argv)
        assert exc_info.value.code == 2

    error_output = capsys.readouterr().err
    assert "--cascade-max-fast-tokens" in error_output
    assert "--load-in-4bit" in error_output


def test_server_rejects_cascade_max_fast_tokens_for_non_cascade_backends(capsys):
    invalid_argv = [
        ["--backend", "llamacpp", "--cascade-max-fast-tokens", "128"],
        ["--backend", "torch", "--cascade-max-fast-tokens", "128"],
    ]
    for argv in invalid_argv:
        with pytest.raises(SystemExit) as exc_info:
            server_main(argv)
        assert exc_info.value.code == 2

    error_output = capsys.readouterr().err
    assert "--cascade-max-fast-tokens" in error_output
    assert "only supported with --backend cascade" in error_output



def test_server_openai_backend_cli_wiring(monkeypatch):
    import uvicorn

    import sav.engine.openai_engine as openai_module

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(openai_module, "OpenAIDecisionEngine", FakeCliEngine)
    FakeCliEngine.instances = []

    server_main(
        [
            "--backend",
            "openai",
            "--model",
            "sav-openai",
            "--tokenizer",
            "tokenizer-dir",
            "--openai-url",
            "http://127.0.0.1:9001/v1",
            "--openai-api-key",
            "sk-cli",
            "--twice-max-tokens",
            "555",
        ]
    )

    engine = FakeCliEngine.instances[0]
    assert engine.args == ("http://127.0.0.1:9001/v1",)
    assert engine.kwargs["model"] == "sav-openai"
    assert engine.kwargs["tokenizer_path"] == "tokenizer-dir"
    assert engine.kwargs["api_key"] == "sk-cli"
    assert engine.kwargs["send_token_ids"] is True
    assert engine.kwargs["twice_max_tokens"] == 555
    assert engine.closed


def test_server_openai_backend_env_api_key_and_text_prompt(monkeypatch):
    import uvicorn

    import sav.engine.openai_engine as openai_module

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(openai_module, "OpenAIDecisionEngine", FakeCliEngine)
    monkeypatch.setenv("SAV_OPENAI_API_KEY", "sk-env")
    FakeCliEngine.instances = []

    server_main(["--backend", "openai", "--openai-text-prompt"])
    env_engine = FakeCliEngine.instances[0]
    assert env_engine.args == ("http://127.0.0.1:8001/v1",)
    assert env_engine.kwargs["api_key"] == "sk-env"
    assert env_engine.kwargs["send_token_ids"] is False
    assert env_engine.closed

    FakeCliEngine.instances = []
    server_main(
        ["--backend", "openai", "--openai-api-key", "sk-cli", "--openai-text-prompt"]
    )
    cli_engine = FakeCliEngine.instances[0]
    assert cli_engine.kwargs["api_key"] == "sk-cli"
    assert cli_engine.kwargs["send_token_ids"] is False


def test_health_reports_openai_url_for_openai_backend():
    from sav.engine.openai_engine import OpenAIDecisionEngine

    engine = OpenAIDecisionEngine(
        "http://127.0.0.1:8001/v1",
        model="sav-openai",
        tokenizer=MockTokenizer(),
    )
    try:
        client = TestClient(create_app(engine))
        body = client.get("/health").json()
        assert body["backend"] == "openai"
        assert body["openai_url"] == "http://127.0.0.1:8001/v1"
        assert body["model"] == "sav-openai"
    finally:
        engine.close()


def test_redact_url_strips_credentials_query_and_fragment():
    from sav.server import _redact_url

    assert (
        _redact_url("http://user:secret@127.0.0.1:8001/v1?api_key=urlsecret#frag")
        == "http://127.0.0.1:8001/v1"
    )
    assert _redact_url("http://[2001:db8::1]:8001/v1") == "http://[2001:db8::1]:8001/v1"
    assert (
        _redact_url("http://user:pass@[2001:db8::1]/v1?key=x") == "http://[2001:db8::1]/v1"
    )
    assert _redact_url("http://127.0.0.1:8001/v1") == "http://127.0.0.1:8001/v1"
    assert _redact_url("not-a-url") == "not-a-url"
    assert _redact_url("") == ""
    assert _redact_url("   ") == ""


def test_redact_url_is_fail_closed_on_invalid_port():
    from sav.server import _redact_url

    # Out-of-range port used to raise inside .port and leak the raw URL.
    redacted = _redact_url("http://user:secret@host:99999/v1?api_key=urlsecret#frag")
    assert redacted == "http://host:99999/v1"
    assert "secret" not in redacted
    assert "urlsecret" not in redacted
    assert "frag" not in redacted


def test_redact_url_handles_schemeless_userinfo():
    from sav.server import _redact_url

    redacted = _redact_url("user:secret@host/v1?api_key=urlsecret#frag")
    assert redacted == "host/v1"
    assert "secret" not in redacted
    assert "urlsecret" not in redacted
    assert "frag" not in redacted


def test_health_redacts_credentials_embedded_in_openai_url():
    from sav.engine.openai_engine import OpenAIDecisionEngine

    engine = OpenAIDecisionEngine(
        "http://user:secret@127.0.0.1:8001/v1?api_key=urlsecret#frag",
        model="sav-openai",
        tokenizer=MockTokenizer(),
    )
    try:
        client = TestClient(create_app(engine))
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["openai_url"] == "http://127.0.0.1:8001/v1"
        raw = json.dumps(body)
        assert "secret" not in raw
        assert "urlsecret" not in raw
        assert "user:" not in raw
    finally:
        engine.close()


def test_health_redacts_llama_url_for_llamacpp_backend():
    engine = LlamaCppDecisionEngine(
        "http://user:secret@127.0.0.1:8081",
        tokenizer=MockTokenizer(),
    )
    try:
        client = TestClient(create_app(engine))
        body = client.get("/health").json()
        assert body["backend"] == "llamacpp"
        assert body["llama_url"] == "http://127.0.0.1:8081"
        assert "secret" not in json.dumps(body)
    finally:
        engine.close()


def test_server_torch_device_auto_resolves_before_engine(monkeypatch):
    import uvicorn

    import sav.engine.torch_engine as torch_module
    import sav.server as server_module

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch_module, "TorchDecisionEngine", FakeCliEngine)
    monkeypatch.setattr(server_module, "detect_torch_device", lambda: "cuda")
    FakeCliEngine.instances = []

    server_main(["--backend", "torch", "--device", "auto"])

    torch_engine = FakeCliEngine.instances[0]
    assert torch_engine.kwargs["device"] == "cuda"
    assert torch_engine.closed


def test_server_torch_device_auto_on_cpu_rejects_load_in_4bit(monkeypatch, capsys):
    import sav.server as server_module

    monkeypatch.setattr(server_module, "detect_torch_device", lambda: "cpu")
    with pytest.raises(SystemExit) as exc_info:
        server_main(["--backend", "torch", "--device", "auto", "--load-in-4bit"])
    assert exc_info.value.code == 2
    assert "--load-in-4bit" in capsys.readouterr().err
