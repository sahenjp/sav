from __future__ import annotations

from fastapi.testclient import TestClient

from eval.run_eval import DEFAULT_DATASET, run_eval_against_url
from jev.engine.mock_engine import MockDecisionEngine
from jev.server import create_app


def test_full_60_item_eval_against_real_fastapi_server():
    app = create_app(MockDecisionEngine())
    client = TestClient(app)
    report = run_eval_against_url(
        base_url="http://testserver",
        dataset=DEFAULT_DATASET,
        model="jev-0.8b-mock",
        check_order_flip=True,
        client=client,
    )
    assert report["num_records"] == 60
    errors = [rec["error"] for rec in report["records"] if rec.get("error") is not None]
    assert errors == []
    metrics = report["metrics"]
    assert metrics["count"] == 60
    assert set(metrics["by_slice"].keys()) == {
        "safety_malicious",
        "nsfw_moderation",
        "agent_harness",
        "routing_workflow",
        "general_reasoning_nli",
        "ja_core",
    }
    assert all(slice_m["count"] == 10 for slice_m in metrics["by_slice"].values())
    assert metrics["order_flip_consistency"] is not None
    assert metrics["ece"] is not None
    assert metrics["brier"] is not None
