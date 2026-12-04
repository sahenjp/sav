import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sav.engine.mock_engine import MockTokenizer
from sav.engine.openai_engine import (
    OpenAIDecisionEngine,
    extract_candidate_logits_from_openai_completion,
)
from sav.layout import CompiledRow

TOKENIZER = MockTokenizer()
YES_ID = TOKENIZER.encode("yes")[0]
NO_ID = TOKENIZER.encode("no")[0]


def make_row() -> CompiledRow:
    return CompiledRow(
        question_id="q1",
        kind="choice",
        option_keys=["yes", "no"],
        score_values=None,
        candidate_ids=[YES_ID, NO_ID],
        input_ids=[TOKENIZER.encode("A")[0], TOKENIZER.encode("B")[0], TOKENIZER.encode("C")[0]],
        repeated=False,
    )


def make_engine(**kwargs) -> OpenAIDecisionEngine:
    defaults = {
        "model": "sav-test",
        "tokenizer": MockTokenizer(),
    }
    defaults.update(kwargs)
    return OpenAIDecisionEngine("http://127.0.0.1:8001/v1", **defaults)


# ---------------------------------------------------------------------------
# payload construction
# ---------------------------------------------------------------------------


def test_completion_payload_sends_token_ids_and_logit_bias():
    engine = make_engine()
    row = make_row()
    payload = engine._completion_payload(row)
    assert payload["model"] == "sav-test"
    assert payload["prompt"] == row.input_ids
    assert payload["max_tokens"] == 1
    assert payload["temperature"] == 1.0
    assert payload["logprobs"] == 20
    assert payload["logit_bias"] == {str(YES_ID): 50.0, str(NO_ID): 50.0}


def test_completion_payload_requests_20_logprobs_for_2_candidates():
    engine = make_engine()
    payload = engine._completion_payload(make_row())
    assert payload["logprobs"] == 20
    engine.close()


def test_completion_payload_requests_25_logprobs_for_25_candidates():
    engine = make_engine()
    base_row = make_row()
    row = CompiledRow(
        question_id=base_row.question_id,
        kind=base_row.kind,
        option_keys=base_row.option_keys,
        score_values=None,
        candidate_ids=list(range(100, 125)),
        input_ids=base_row.input_ids,
        repeated=False,
    )
    payload = engine._completion_payload(row)
    assert payload["logprobs"] == 25
    engine.close()


def test_completion_payload_text_prompt_decodes_tokens():
    engine = make_engine(send_token_ids=False)
    row = make_row()
    payload = engine._completion_payload(row)
    assert payload["prompt"] == "ABC"
    assert payload["logit_bias"] == {str(YES_ID): 50.0, str(NO_ID): 50.0}


def test_completion_payload_extra_body_is_merged():
    engine = make_engine(extra_body={"top_k": 5, "max_tokens": 4})
    payload = engine._completion_payload(make_row())
    assert payload["top_k"] == 5
    assert payload["max_tokens"] == 4
    assert payload["logprobs"] == 20
    engine.close()


def test_completion_payload_stock_openai_host_clamps_logprobs_to_5():
    # api.openai.com caps /v1/completions logprobs at 5; requesting 20 fails.
    engine = OpenAIDecisionEngine(
        "https://api.openai.com/v1", model="sav-test", tokenizer=MockTokenizer()
    )
    payload = engine._completion_payload(make_row())
    assert payload["logprobs"] == 5
    engine.close()


def test_completion_payload_openai_subdomain_host_clamps_logprobs_to_5():
    engine = OpenAIDecisionEngine(
        "https://foo.api.openai.com/v1", model="sav-test", tokenizer=MockTokenizer()
    )
    payload = engine._completion_payload(make_row())
    assert payload["logprobs"] == 5
    engine.close()


def test_completion_payload_openai_host_clamps_even_with_many_candidates():
    engine = OpenAIDecisionEngine(
        "https://api.openai.com/v1", model="sav-test", tokenizer=MockTokenizer()
    )
    base_row = make_row()
    row = CompiledRow(
        question_id=base_row.question_id,
        kind=base_row.kind,
        option_keys=base_row.option_keys,
        score_values=None,
        candidate_ids=list(range(100, 125)),
        input_ids=base_row.input_ids,
        repeated=False,
    )
    payload = engine._completion_payload(row)
    assert payload["logprobs"] == 5
    engine.close()


def test_completion_payload_explicit_max_logprobs_override():
    # Explicit max_logprobs wins for any host, including local servers.
    engine = make_engine(max_logprobs=5)
    assert engine._completion_payload(make_row())["logprobs"] == 5
    engine.close()
    engine = make_engine(max_logprobs=8)
    assert engine._completion_payload(make_row())["logprobs"] == 8
    engine.close()
    engine = make_engine(max_logprobs=30)
    assert engine._completion_payload(make_row())["logprobs"] == 20
    engine.close()


def test_completion_payload_explicit_max_logprobs_never_below_candidate_count_needed():
    engine = make_engine(max_logprobs=30)
    base_row = make_row()
    row = CompiledRow(
        question_id=base_row.question_id,
        kind=base_row.kind,
        option_keys=base_row.option_keys,
        score_values=None,
        candidate_ids=list(range(100, 125)),
        input_ids=base_row.input_ids,
        repeated=False,
    )
    # 25 candidates, explicit cap 30 -> request exactly 25.
    assert engine._completion_payload(row)["logprobs"] == 25
    engine.close()


def test_engine_requires_tokenizer_or_tokenizer_path():
    with pytest.raises(ValueError, match="tokenizer"):
        OpenAIDecisionEngine("http://127.0.0.1:8001/v1", model="sav-test")


def test_engine_sets_bearer_token_header_only_with_api_key():
    assert make_engine().client.headers.get("authorization") is None
    engine = make_engine(api_key="sk-test-123")
    assert engine.client.headers["authorization"] == "Bearer sk-test-123"


def test_engine_normalizes_base_url_without_v1_suffix():
    engine = OpenAIDecisionEngine(
        "http://127.0.0.1:8001/", model="sav-test", tokenizer=MockTokenizer()
    )
    assert engine.base_url == "http://127.0.0.1:8001/v1"
    engine.close()


# ---------------------------------------------------------------------------
# logprobs extraction
# ---------------------------------------------------------------------------


def openai_payload(top_logprobs) -> dict:
    return {
        "choices": [
            {
                "text": "yes",
                "logprobs": {"top_logprobs": [top_logprobs]},
            }
        ]
    }


def test_extract_vllm_token_id_format_recovers_relative_logits():
    payload = openai_payload(
        {
            f"token_id:{YES_ID}": {"logprob": 1.5},
            f"token_id:{NO_ID}": {"logprob": 0.5},
            "token_id:699": {"logprob": -3.0},
        }
    )
    logits = extract_candidate_logits_from_openai_completion(
        payload, [YES_ID, NO_ID], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-48.5, -49.5])


def test_extract_token_string_format_uses_tokenizer_lookup():
    payload = openai_payload({"yes": {"logprob": 2.0}, "no": {"logprob": 1.0}})
    logits = extract_candidate_logits_from_openai_completion(
        payload, [YES_ID, NO_ID], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-48.0, -49.0])


def test_extract_direct_float_logprob_values():
    payload = openai_payload({f"token_id:{YES_ID}": 1.25, f"token_id:{NO_ID}": 0.25})
    logits = extract_candidate_logits_from_openai_completion(
        payload, [YES_ID, NO_ID], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-48.75, -49.75])


def test_extract_tokens_and_token_logprobs_fallback():
    payload = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["yes", "no"],
                    "token_logprobs": [0.75, 0.25],
                }
            }
        ]
    }
    logits = extract_candidate_logits_from_openai_completion(
        payload, [YES_ID, NO_ID], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-49.25, -49.75])


def test_extract_chat_style_list_top_logprobs():
    payload = {
        "choices": [
            {
                "logprobs": {
                    "top_logprobs": [
                        [
                            {"token": "yes", "logprob": 1.5, "bytes": b"yes"},
                            {"token": "no", "logprob": 0.5, "bytes": b"no"},
                        ]
                    ]
                }
            }
        ]
    }
    logits = extract_candidate_logits_from_openai_completion(
        payload, [YES_ID, NO_ID], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-48.5, -49.5])


def test_extract_llama_server_content_format_with_integer_ids():
    payload = {
        "choices": [
            {
                "text": "A",
                "logprobs": {
                    "content": [
                        {
                            "id": 32,
                            "token": "A",
                            "logprob": -2.104,
                            "top_logprobs": [
                                {"id": 32, "token": "A", "logprob": -2.104},
                                {"id": 33, "token": "B", "logprob": -2.125},
                            ],
                        }
                    ]
                },
            }
        ]
    }
    logits = extract_candidate_logits_from_openai_completion(
        payload, [32, 33], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-52.104, -52.125])


def test_extract_content_format_token_only_entries_resolve_via_tokenizer():
    payload = {
        "choices": [
            {
                "text": "yes",
                "logprobs": {
                    "content": [
                        {
                            "token": "yes",
                            "logprob": 1.5,
                            "top_logprobs": [
                                {"token": "yes", "logprob": 1.5},
                                {"token": "no", "logprob": 0.5},
                            ],
                        }
                    ]
                },
            }
        ]
    }
    logits = extract_candidate_logits_from_openai_completion(
        payload, [YES_ID, NO_ID], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-48.5, -49.5])


def test_extract_partial_missing_candidate_recovers_with_floor():
    # Pre-sampling servers can drop a rejected tail candidate from top-k;
    # with at least one candidate present, the missing one is floored at
    # min_found - 10.0 (softmax mass < 5e-5) instead of crashing.
    payload = openai_payload({f"token_id:{YES_ID}": {"logprob": 1.5}})
    logits = extract_candidate_logits_from_openai_completion(
        payload, [YES_ID, 699], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-48.5, -58.5])


def test_extract_partial_floor_uses_weakest_present_candidate():
    payload = openai_payload(
        {f"token_id:{YES_ID}": {"logprob": 0.5}, f"token_id:{NO_ID}": {"logprob": -2.0}}
    )
    logits = extract_candidate_logits_from_openai_completion(
        payload, [YES_ID, NO_ID, 699], TOKENIZER, bias=50.0
    )
    assert logits == pytest.approx([-49.5, -52.0, -62.0])


def test_extract_zero_candidates_present_still_raises():
    payload = openai_payload({"token_id:699": {"logprob": -3.0}})
    with pytest.raises(ValueError, match="missing"):
        extract_candidate_logits_from_openai_completion(
            payload, [YES_ID, NO_ID], TOKENIZER, bias=50.0
        )


def test_extract_strict_mode_raises_on_partial_missing():
    payload = openai_payload({f"token_id:{YES_ID}": {"logprob": 1.5}})
    with pytest.raises(ValueError, match="missing"):
        extract_candidate_logits_from_openai_completion(
            payload, [YES_ID, 699], TOKENIZER, bias=50.0, allow_partial=False
        )


def test_extract_missing_logprobs_raises():
    with pytest.raises(ValueError, match="logprobs"):
        extract_candidate_logits_from_openai_completion(
            {"choices": [{"logprobs": None}]}, [YES_ID, NO_ID], TOKENIZER
        )
    with pytest.raises(ValueError, match="choices"):
        extract_candidate_logits_from_openai_completion({"choices": []}, [YES_ID, NO_ID], TOKENIZER)


# ---------------------------------------------------------------------------
# engine end-to-end over a mocked transport
# ---------------------------------------------------------------------------


def test_engine_candidate_logits_over_mock_transport():
    engine = make_engine()
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json=openai_payload(
                {
                    f"token_id:{YES_ID}": {"logprob": 1.5},
                    f"token_id:{NO_ID}": {"logprob": 0.5},
                }
            ),
        )

    engine.client = httpx.Client(
        base_url=engine.base_url, transport=httpx.MockTransport(handler)
    )
    try:
        logits = list(engine._candidate_logits(make_row()))
        assert logits == pytest.approx([-48.5, -49.5])
        assert requests[0].url.path.endswith("/completions")
        assert requests[0].read()  # a JSON body was sent
    finally:
        engine.close()


def test_engine_candidate_logits_with_llama_server_content_format():
    engine = make_engine()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": "yes",
                        "logprobs": {
                            "content": [
                                {
                                    "id": YES_ID,
                                    "token": "yes",
                                    "logprob": 1.5,
                                    "top_logprobs": [
                                        {"id": YES_ID, "token": "yes", "logprob": 1.5},
                                        {"id": NO_ID, "token": "no", "logprob": 0.5},
                                    ],
                                }
                            ]
                        },
                    }
                ]
            },
        )

    engine.client = httpx.Client(
        base_url=engine.base_url, transport=httpx.MockTransport(handler)
    )
    try:
        logits = list(engine._candidate_logits(make_row()))
        assert logits == pytest.approx([-48.5, -49.5])
    finally:
        engine.close()


def test_engine_candidate_logits_raises_when_no_candidate_present():
    engine = make_engine()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=openai_payload({"token_id:699": {"logprob": 1.5}}))

    engine.client = httpx.Client(
        base_url=engine.base_url, transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(ValueError, match="missing"):
            engine._candidate_logits(make_row())
    finally:
        engine.close()


def test_engine_recovers_partial_missing_candidate_over_transport():
    engine = make_engine()

    def handler(_request: httpx.Request) -> httpx.Response:
        # Pre-sampling server drops the rejected tail candidate from top-20.
        return httpx.Response(200, json=openai_payload({f"token_id:{YES_ID}": {"logprob": 1.5}}))

    engine.client = httpx.Client(
        base_url=engine.base_url, transport=httpx.MockTransport(handler)
    )
    try:
        logits = list(engine._candidate_logits(make_row()))
        assert logits == pytest.approx([-48.5, -58.5])
    finally:
        engine.close()


def test_engine_candidate_logits_raises_on_http_error():
    engine = make_engine()

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    engine.client = httpx.Client(
        base_url=engine.base_url, transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(httpx.HTTPStatusError):
            engine._candidate_logits(make_row())
    finally:
        engine.close()
