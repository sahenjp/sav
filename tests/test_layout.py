import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math

import pytest
from pydantic import ValidationError

from sav.engine.base import logits_to_answer, softmax_temperature
from sav.engine.llamacpp_engine import extract_candidate_logits_from_completion
from sav.engine.mock_engine import MockDecisionEngine, MockTokenizer
from sav.layout import DecisionLayout, annotate_indices, render_question, render_state
from sav.schema import ChoiceQuestion, ScoreQuestion, SystemOneRequest


def make_request(**overrides):
    payload = {
        "state": {"text": "a small state"},
        "questions": {
            "n": {"type": "noul", "instructions": "Is it correct?"},
            "c": {"type": "choice", "instructions": "Pick one.", "criteria": {"red": "Red", "blue": "Blue"}},
            "s": {
                "type": "score",
                "instructions": "Rate quality.",
                "criteria": {"0": "bad", "1": "good", "2": "great"},
            },
        },
    }
    payload.update(overrides)
    return SystemOneRequest(**payload)


def decode_rows(engine):
    rows, meta = engine.layout.compile_request(make_request())
    return rows, meta, [engine.tokenizer.decode(row.input_ids) for row in rows]


def test_annotate_indices_long_lists_and_nested_lists():
    value = {"items": [{"x": index} for index in range(8)], "nested": [[1] * 8, "ok"]}
    annotated = annotate_indices(value)
    assert annotated["items"][0] == {"_index": 0, "x": 0}
    assert annotated["items"][7]["_index"] == 7
    assert annotated["nested"][0][3] == {"_index": 3, "value": 1}
    assert annotated["nested"][1] == "ok"


def test_annotate_indices_leaves_short_lists_unannotated_and_render_state_string():
    assert annotate_indices({"items": [1, 2]}) == {"items": [1, 2]}
    assert render_state("already text") == "already text"
    assert '"_index"' in render_state({"items": list(range(8))})


def test_compile_all_primitives_and_candidate_counts():
    engine = MockDecisionEngine()
    rows, meta, _ = decode_rows(engine)
    assert [row.kind for row in rows] == ["noul", "choice", "score"]
    assert rows[0].option_keys == ["no", "yes"]
    assert rows[1].option_keys == ["red", "blue"]
    assert rows[2].option_keys == ["0", "1", "2"]
    assert rows[2].score_values == [0.0, 1.0, 2.0]
    assert all(len(row.candidate_ids) == len(row.option_keys) for row in rows)
    assert meta["input_tokens"] == sum(len(row.input_ids) for row in rows)


def test_header_lists_questions_before_context_and_decider_does_not():
    header_engine = MockDecisionEngine()
    _rows, _, texts = decode_rows(header_engine)
    listing = "Questions that will be asked about the context:\n- Is it correct?"
    assert texts[0].index(listing) < texts[0].index("Context:\n")

    request = make_request(layout="decider")
    decider_rows, _ = header_engine.layout.compile_request(request)
    decider_text = header_engine.tokenizer.decode(decider_rows[0].input_ids)
    assert "Questions that will be asked about the context:" not in decider_text
    assert decider_text.index("Context:\n") < decider_text.index("Question: Is it correct?")
    assert decider_text.endswith("Answer: (")


def test_repeat_modes_auto_always_never():
    engine = MockDecisionEngine(twice_max_tokens=10000)
    rows, _ = engine.layout.compile_request(make_request(repeat_mode="auto"))
    assert all(row.repeated for row in rows)

    rows, _ = engine.layout.compile_request(make_request(repeat_mode="always"))
    assert all(row.repeated for row in rows)

    rows, _ = engine.layout.compile_request(make_request(repeat_mode="never"))
    assert not any(row.repeated for row in rows)

    small_budget = MockDecisionEngine(twice_max_tokens=0)
    rows, _ = small_budget.layout.compile_request(make_request(repeat_mode="auto"))
    assert not any(row.repeated for row in rows)


def test_repeat_marker_is_present_exactly_when_repeated():
    engine = MockDecisionEngine(twice_max_tokens=10000)
    rows, _ = engine.layout.compile_request(make_request(repeat_mode="always"))
    text = engine.tokenizer.decode(rows[0].input_ids)
    marker = "\n\nRead the same input again before answering:\n"
    assert marker in text
    first_question_end = text.index("(B) yes")
    assert text.index(marker) > first_question_end
    assert text.index("Question: Is it correct?", text.index(marker)) > text.index(marker)

    rows, _ = engine.layout.compile_request(make_request(repeat_mode="never"))
    text = engine.tokenizer.decode(rows[0].input_ids)
    assert "Read the same input again" not in text


def test_repeat_auto_uses_request_wide_once_tokens():
    probe = MockDecisionEngine(twice_max_tokens=0)
    request = make_request(repeat_mode="never")
    _, meta = probe.layout.compile_request(request)
    once_tokens = meta["request_once_tokens"]

    below = MockDecisionEngine(twice_max_tokens=once_tokens - 1)
    rows, _ = below.layout.compile_request(make_request(repeat_mode="auto"))
    assert not any(row.repeated for row in rows)

    exact = MockDecisionEngine(twice_max_tokens=once_tokens)
    rows, _ = exact.layout.compile_request(make_request(repeat_mode="auto"))
    assert all(row.repeated for row in rows)


def test_choice_list_uses_option_strings_as_keys():
    request = SystemOneRequest(
        state="x",
        questions={"c": {"type": "choice", "criteria": ["red", "blue"]}},
    )
    rows, _ = DecisionLayout(MockTokenizer()).compile_request(request)
    assert rows[0].option_keys == ["red", "blue"]


def test_max_row_tokens_overflow_rejected():
    layout = DecisionLayout(MockTokenizer(), max_row_tokens=10)
    with pytest.raises(ValueError, match="exceeding max_row_tokens"):
        layout.compile_request(make_request(repeat_mode="never"))


def test_supervision_keys_rejected_anywhere_in_question_payload():
    for key in ["gold", "answers", "expected", "labels"]:
        with pytest.raises(ValidationError, match="supervision leakage"):
            SystemOneRequest(state="x", questions={"q": {"type": "noul", key: "leak"}})

    with pytest.raises(ValidationError, match="supervision leakage"):
        SystemOneRequest(
            state="x",
            questions={"q": {"type": "noul", "criteria": {"gold": "leak"}}},
        )


def test_score_values_numeric_keys_fallback_and_explicit_validation():
    numeric = ScoreQuestion(criteria={"0": "bad", "2.5": "good"})
    assert numeric.values == [0.0, 2.5]

    symbolic = ScoreQuestion(criteria=["low", "medium", "high"])
    assert symbolic.values == [0.0, 1.0, 2.0]

    request = SystemOneRequest(
        state="x",
        questions={"s": {"type": "score", "criteria": ["low", "high"]}},
    )
    rows, _ = DecisionLayout(MockTokenizer()).compile_request(request)
    assert rows[0].option_keys == ["0", "1"]

    explicit = ScoreQuestion(criteria=["low", "high"], values=[10.0, 20.0])
    assert explicit.values == [10.0, 20.0]

    with pytest.raises(ValidationError, match="same length"):
        ScoreQuestion(criteria=["low", "high"], values=[1.0])

    with pytest.raises(ValidationError, match="between 2 and 255"):
        ChoiceQuestion(criteria=["only"])


def test_labels_are_single_token_and_merge_safe_for_mock_tokenizer():
    layout = DecisionLayout(MockTokenizer())
    tokenizer = layout.tokenizer
    assert layout.labels[:10] == list("ABCDEFGHIJ")
    for label, label_id in zip(layout.labels, layout.label_ids, strict=True):
        assert tokenizer.encode(label) == [label_id]
        assert tokenizer.encode("Answer: (" + label) == tokenizer.encode("Answer: (") + [label_id]


def test_softmax_temperature_and_logits_to_score_answer_math():
    probabilities = softmax_temperature([1.0, 2.0, 3.0], temperature=1.0)
    assert math.isclose(sum(probabilities), 1.0)
    assert probabilities[2] > probabilities[1] > probabilities[0]

    engine = MockDecisionEngine()
    rows, _ = engine.layout.compile_request(
        SystemOneRequest(
            state="x",
            questions={
                "s": {
                    "type": "score",
                    "criteria": {"0": "bad", "1": "good"},
                    "values": [10.0, 20.0],
                }
            },
        )
    )
    answer = logits_to_answer(rows[0], [0.0, 0.0], temperature=1.0)
    assert answer.type == "score"
    assert answer.score == pytest.approx(15.0)
    assert answer.values == {"0": 10.0, "1": 20.0}
    assert answer.confidence == pytest.approx(0.5)


def test_extract_candidate_logits_from_completion_logprob_invariance():
    payload = {
        "completion_probabilities": [
            {
                "probs": [
                    {"id": 10, "logprob": 53.0},
                    {"id": 20, "logprob": 51.5},
                    {"id": 99, "logprob": -20.0},
                ]
            }
        ]
    }
    logits = extract_candidate_logits_from_completion(payload, [20, 10], bias=50.0)
    assert logits == pytest.approx([1.5, 3.0])
    assert logits[0] - logits[1] == pytest.approx(-1.5)


def test_extract_candidate_logits_from_completion_prob_fallback_and_missing_error():
    payload = {
        "completion_probabilities": [
            {"probs": [{"token_id": 7, "prob": math.e**52.0}, {"id": 8, "prob": math.e**51.0}]}
        ]
    }
    logits = extract_candidate_logits_from_completion(payload, [7, 8], bias=50.0)
    assert logits == pytest.approx([2.0, 1.0])

    modern_payload = {
        "completion_probabilities": [
            {"top_logprobs": [{"id": 7, "logprob": 52.0}, {"id": 8, "logprob": 51.0}]}
        ]
    }
    assert extract_candidate_logits_from_completion(modern_payload, [7, 8], bias=50.0) == pytest.approx(
        [2.0, 1.0]
    )

    with pytest.raises(ValueError, match="missing"):
        extract_candidate_logits_from_completion(payload, [7, 9], bias=50.0)


class CountingTokenizer(MockTokenizer):
    """Mock tokenizer that counts ``encode`` calls to detect redundant tokenization."""

    def __init__(self):
        super().__init__()
        self.encode_calls = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.encode_calls += 1
        return super().encode(text, add_special_tokens=add_special_tokens)


def test_repeat_auto_long_prompt_skips_second_state_tokenization():
    tokenizer = CountingTokenizer()
    layout = DecisionLayout(tokenizer, twice_max_tokens=10)
    long_state = {"text": "a fairly long state " * 40}

    before = tokenizer.encode_calls
    rows_never, meta_never = layout.compile_request(make_request(state=long_state, repeat_mode="never"))
    never_calls = tokenizer.encode_calls - before

    before = tokenizer.encode_calls
    rows_auto, meta_auto = layout.compile_request(make_request(state=long_state, repeat_mode="auto"))
    auto_calls = tokenizer.encode_calls - before

    assert auto_calls == never_calls
    assert not meta_auto["repeated"]
    assert not any(row.repeated for row in rows_auto)
    assert meta_auto["request_once_tokens"] == meta_never["request_once_tokens"]
    assert meta_auto["input_tokens"] == meta_never["input_tokens"]
    assert [row.input_ids for row in rows_auto] == [row.input_ids for row in rows_never]


def test_repeat_always_and_short_auto_tokenize_state_exactly_once_more():
    tokenizer = CountingTokenizer()
    layout = DecisionLayout(tokenizer, twice_max_tokens=1_000_000)
    request = make_request(repeat_mode="always")
    texts = [render_question(question)[0] for question in request.questions.values()]
    context_ids = layout.context(request.state, texts)
    again_ids = layout.again(request.state, texts)

    before = tokenizer.encode_calls
    rows_never, _ = layout.compile_request(make_request(repeat_mode="never"))
    never_calls = tokenizer.encode_calls - before

    before = tokenizer.encode_calls
    rows_always, meta_always = layout.compile_request(request)
    always_calls = tokenizer.encode_calls - before

    # one extra tokenization of the state, plus re-encoded question/options per row
    assert always_calls == never_calls + 1 + 2 * len(request.questions)
    assert meta_always["repeated"] and all(row.repeated for row in rows_always)
    tail_len = len(layout.tail) + len(layout.answer)
    for row_never, row_always in zip(rows_never, rows_always, strict=True):
        once_ids = row_never.input_ids[len(context_ids) : -tail_len]
        assert row_always.input_ids == (
            context_ids + once_ids + again_ids + once_ids + layout.tail + layout.answer
        )

    before = tokenizer.encode_calls
    rows_auto, meta_auto = layout.compile_request(make_request(repeat_mode="auto"))
    assert tokenizer.encode_calls - before == never_calls + 1 + 2 * len(request.questions)
    assert meta_auto["repeated"]
    assert [row.input_ids for row in rows_auto] == [row.input_ids for row in rows_always]


def test_repeat_auto_skips_when_any_twice_row_would_overflow_max_row_tokens():
    probe = DecisionLayout(MockTokenizer(), max_row_tokens=10**9, twice_max_tokens=10**9)
    rows_once, _ = probe.compile_request(make_request(repeat_mode="never"))
    rows_twice, _ = probe.compile_request(make_request(repeat_mode="always"))
    twice_len = max(len(row.input_ids) for row in rows_twice)
    assert twice_len > max(len(row.input_ids) for row in rows_once)

    layout = DecisionLayout(MockTokenizer(), max_row_tokens=twice_len - 1, twice_max_tokens=10**9)
    rows, meta = layout.compile_request(make_request(repeat_mode="auto"))
    assert not meta["repeated"]
    assert not any(row.repeated for row in rows)
    assert [row.input_ids for row in rows] == [row.input_ids for row in rows_once]
