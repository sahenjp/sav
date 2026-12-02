import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient

from sav.engine.llamacpp_engine import LlamaCppDecisionEngine
from sav.engine.mock_engine import MockDecisionEngine, MockTokenizer
from sav.layout import CompiledRow
from sav.server import create_app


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
