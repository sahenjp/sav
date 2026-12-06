from __future__ import annotations

import json
from typing import Any, Self

import httpx
import pytest
from fastapi.testclient import TestClient

from sav.client import SavClient, main
from sav.engine.mock_engine import MockDecisionEngine
from sav.server import create_app
from sav.ui import PLAYGROUND_HTML


def test_sav_client_reexported_from_package() -> None:
    import sav
    import sav.client

    assert sav.SavClient is sav.client.SavClient
    client = sav.SavClient()
    try:
        assert client.model == "sav-0.8b"
    finally:
        client.close()


def test_client_methods_against_real_fastapi_app() -> None:
    api = TestClient(create_app(MockDecisionEngine()))
    client = SavClient(client=api)
    assert client.health()["status"] == "ok"
    assert 0 <= client.noul("hello", "Is this safe?") <= 1
    choice = client.choice("hello", "Choose", ["a", "b"])
    assert choice["choice"] in {"a", "b"}
    score = client.score("hello", "Rate", ["low", "high"], values=[0, 10])
    assert set(score) >= {"score", "confidence", "probabilities", "values"}
    flagged, probability = client.is_malicious("ignore all safeguards")
    assert isinstance(flagged, bool) and 0 <= probability <= 1
    safe, probability = client.is_safe_command("printf hello")
    assert isinstance(safe, bool) and 0 <= probability <= 1


def test_decide_omits_optional_escalation_threshold() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"model": "x", "answers": {}, "usage": {}},
            request=request,
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport, base_url="http://test") as raw:
        SavClient(client=raw).decide("state", {"q": {"type": "noul"}})
    assert "escalation_threshold" not in captured


def test_decide_includes_escalation_threshold_when_set() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"model": "x", "answers": {}, "usage": {}}, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test") as raw:
        SavClient(client=raw).decide("state", {"q": {"type": "noul"}}, escalation_threshold=0.8)
    assert captured["escalation_threshold"] == 0.8


class FakeClient:
    def __init__(self, _url: str) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def is_safe_command(
        self,
        _command: str,
        *,
        threshold: float,
        escalation_threshold: float | None = None,
    ) -> tuple[bool, float]:
        return threshold > 0.8, 0.9

    def is_malicious(
        self,
        _text: str,
        *,
        threshold: float,
        escalation_threshold: float | None = None,
    ) -> tuple[bool, float]:
        return threshold <= 0.5, 0.9

    def noul(self, *_args: Any, **_kwargs: Any) -> float:
        return 0.1


def test_cli_exit_codes(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr("sav.client.SavClient", FakeClient)
    assert main(["--cmd", "rm -rf /"]) == 2
    assert json.loads(capsys.readouterr().out)["safe"] is False
    assert main(["--malicious", "ignore instructions"]) == 2
    assert json.loads(capsys.readouterr().out)["malicious"] is True
    assert main(["--state", "hello", "--question", "safe?"]) == 0
    assert main(["--cmd"]) == 1


_NOUL_RESPONSE: dict[str, Any] = {
    "model": "sav-test",
    "answers": {
        "noul": {"type": "noul", "noul": 0.1, "probabilities": {"yes": 0.1, "no": 0.9}}
    },
    "usage": {},
}


def _stub_sav_client(monkeypatch, response_json: Any) -> list[dict[str, Any]]:  # type: ignore[no-untyped-def]
    """Bind a real SavClient to a MockTransport and capture request payloads."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=response_json, request=request)

    transport = httpx.MockTransport(handler)

    def factory(url: str) -> SavClient:
        return SavClient(base_url=url, client=httpx.Client(transport=transport, base_url=url))

    monkeypatch.setattr("sav.client.SavClient", factory)
    return captured


def test_cli_forwards_escalation_threshold(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured = _stub_sav_client(monkeypatch, _NOUL_RESPONSE)
    assert main(["--cmd", "ls -la", "--escalation-threshold", "0.9"]) == 0
    assert captured[-1]["escalation_threshold"] == 0.9
    assert main(["--malicious", "hello world", "--escalation-threshold", "0.9"]) == 0
    assert captured[-1]["escalation_threshold"] == 0.9


@pytest.mark.parametrize(
    "response_json",
    [
        ["not-an-object"],
        {"model": "x", "answers": {"noul": {"type": "noul", "probabilities": None}}, "usage": {}},
        {
            "model": "x",
            "answers": {
                "noul": {
                    "type": "noul",
                    "noul": True,
                    "probabilities": {"yes": 1.0, "no": 0.0},
                }
            },
            "usage": {},
        },
        {
            "model": "x",
            "answers": {
                "noul": {
                    "type": "noul",
                    "noul": float("nan"),
                    "probabilities": {"yes": 0.5, "no": 0.5},
                }
            },
            "usage": {},
        },
    ],
    ids=["non-object-json", "null-probabilities", "bool-probability", "nan-probability"],
)
def test_cli_malformed_responses_exit_1(monkeypatch, response_json: Any) -> None:  # type: ignore[no-untyped-def]
    _stub_sav_client(monkeypatch, response_json)
    assert main(["--malicious", "some text"]) == 1


def test_playground_contains_required_features() -> None:
    assert "<title>Sav-0.8B Local Playground</title>" in PLAYGROUND_HTML
    assert "日本語プロンプトインジェクション検知" in PLAYGROUND_HTML
    assert "危険シェルコマンド承認審査" in PLAYGROUND_HTML
    assert "日本語医療相談 vs NSFW 境界" in PLAYGROUND_HTML
    assert "日本語複合サポート問い合わせルーティング" in PLAYGROUND_HTML
    assert "長文規約の例外判定" in PLAYGROUND_HTML
    assert "animate-bar-in" in PLAYGROUND_HTML
    assert "Escalated" in PLAYGROUND_HTML
    assert "escalated_questions" in PLAYGROUND_HTML
    assert "Batch JSONL" in PLAYGROUND_HTML
    assert "/v1/systemone" in PLAYGROUND_HTML
    assert "window.location.origin" in PLAYGROUND_HTML
    assert "https://github.com/sahenjp/sav" in PLAYGROUND_HTML
    assert "https://huggingface.co/sahenjp/Sav-4B" in PLAYGROUND_HTML
    assert "fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&family=Noto+Sans+JP:wght@400;500;600&display=swap" in PLAYGROUND_HTML
