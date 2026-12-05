"""Prompt-layout compiler for System One decision rows."""

from __future__ import annotations

import json
import string
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .schema import (
    ChoiceQuestion,
    NoulQuestion,
    QuestionSpec,
    ScoreQuestion,
    SystemOneRequest,
    criteria_entries,
    score_criteria_entries,
)

LETTERS = "ABCDEFGHIJ"
MAX_OPTIONS = 255
ANNOTATE_MIN = 8
NOUL_WITHOUT_INSTRUCTIONS = "Which answer fits the context?"
READ_AGAIN = "\n\nRead the same input again before answering:\n"
QUESTION_ECHO_HEAD = "\n\nRe-read the question and options before answering:"
QUESTIONS_HEAD = "Questions that will be asked about the context:\n"
QUESTIONS_ITEM = "- "
SENTINEL = "@@SAV_USER_CONTENT@@"
THINKING_BLOCKS = (
    ("<think>\n", "</think>\n\n"),
    ("<think>", "</think>\n\n"),
    ("<|channel>thought\n", "<channel|>"),
)


@dataclass(frozen=True)
class CompiledRow:
    question_id: str
    kind: Literal["noul", "choice", "score"]
    option_keys: list[str]
    score_values: list[float] | None
    candidate_ids: list[int]
    input_ids: list[int]
    repeated: bool


def annotate_indices(x: Any, min_len: int = ANNOTATE_MIN) -> Any:
    """Write each element's position into long arrays."""
    if isinstance(x, list):
        if len(x) >= min_len:
            return [
                {"_index": index, **annotate_indices(item, min_len)}
                if isinstance(item, dict)
                else {"_index": index, "value": annotate_indices(item, min_len)}
                for index, item in enumerate(x)
            ]
        return [annotate_indices(item, min_len) for item in x]
    if isinstance(x, dict):
        return {key: annotate_indices(value, min_len) for key, value in x.items()}
    return x


def render_state(state: Any) -> str:
    """Render request state as the exact string or deterministic annotated JSON."""
    if isinstance(state, str):
        return state
    return json.dumps(annotate_indices(state), ensure_ascii=False)


def _criterion_text(key: str, text: str | None) -> str:
    return key if text in (None, "") else f"{key}: {text}"


def _noul_option_text(criteria: dict[str | bool, str] | None, wanted: str) -> str:
    if not criteria:
        return wanted
    if wanted == "no":
        value = criteria.get("false", criteria.get(False, criteria.get("no")))
    else:
        value = criteria.get("true", criteria.get(True, criteria.get("yes")))
    return wanted if value in (None, "") else f"{wanted}: {value}"


def render_question(q: QuestionSpec) -> tuple[str, list[str], list[str], list[float] | None]:
    """Render one typed question into text, display options, keys, and score values."""
    if isinstance(q, NoulQuestion):
        question_text = q.instructions if q.instructions != "" else NOUL_WITHOUT_INSTRUCTIONS
        return question_text, [
            _noul_option_text(q.criteria, "no"),
            _noul_option_text(q.criteria, "yes"),
        ], ["no", "yes"], None

    if isinstance(q, ChoiceQuestion):
        entries = criteria_entries(q.criteria)
        return (
            q.instructions,
            [_criterion_text(key, text) for key, text in entries],
            [key for key, _ in entries],
            None,
        )

    if isinstance(q, ScoreQuestion):
        entries = score_criteria_entries(q.criteria)
        return (
            q.instructions,
            [_criterion_text(key, text) for key, text in entries],
            [key for key, _ in entries],
            list(q.values) if q.values is not None else None,
        )

    raise TypeError(f"unsupported question type: {type(q)!r}")


def encode_text(tokenizer: Any, text: str) -> list[int]:
    """Encode text while avoiding implementation-specific added special tokens when possible."""
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


class DecisionLayout:
    """Compile API requests into token-id rows ending at ``Answer: (``."""

    def __init__(
        self,
        tokenizer: Any,
        max_row_tokens: int = 32768,
        twice_max_tokens: int = 2048,
        echo_long_questions: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_row_tokens = max_row_tokens
        self.twice_max_tokens = twice_max_tokens
        self.echo_long_questions = echo_long_questions
        self.head_text, self.tail_text = self._build_chat_wrapper()
        self.head = self._enc(self.head_text)
        self.tail = self._enc(self.tail_text)
        self.answer = self._enc("Answer: (")
        self.open = self._enc("\n(")
        self.labels, self.label_ids = self._build_labels()

    def _enc(self, text: str) -> list[int]:
        return encode_text(self.tokenizer, text)

    def _build_chat_wrapper(self) -> tuple[str, str]:
        fallback = ("User:\n", "\nAssistant:\n")
        chat_template = getattr(self.tokenizer, "chat_template", None)
        if not chat_template:
            return fallback

        kwargs: dict[str, Any] = {}
        if "enable_thinking" in chat_template:
            kwargs["enable_thinking"] = False
        try:
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": SENTINEL}],
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
        except (TypeError, ValueError):
            try:
                rendered = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": SENTINEL}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:  # noqa: BLE001 - third-party tokenizers may raise nonstandard errors
                return fallback
        except Exception:  # noqa: BLE001 - fall back when apply_chat_template is unusable
            return fallback

        if not isinstance(rendered, str) or rendered.count(SENTINEL) != 1:
            return fallback
        head, tail = rendered.split(SENTINEL)
        for opened, closed in THINKING_BLOCKS:
            if tail.endswith(opened):
                tail += closed
        return head, tail

    @staticmethod
    def _label_stream() -> Sequence[str]:
        alphabet = string.ascii_uppercase
        return list(alphabet) + [first + second for first in alphabet for second in alphabet]

    def _verify_label_boundary(self, label: str, label_id: int) -> bool:
        return self._enc("Answer: (" + label) == self.answer + [label_id]

    def _build_labels(self) -> tuple[list[str], list[int]]:
        single: list[tuple[str, int]] = []
        seen_ids: set[int] = set()
        for label in self._label_stream():
            encoded = self._enc(label)
            if len(encoded) != 1:
                continue
            token_id = int(encoded[0])
            if token_id in seen_ids or not self._verify_label_boundary(label, token_id):
                continue
            seen_ids.add(token_id)
            single.append((label, token_id))
            if len(single) == MAX_OPTIONS:
                break

        labels = [label for label, _ in single]
        label_ids = [token_id for _, token_id in single]
        if len(label_ids) != MAX_OPTIONS:
            raise ValueError("the tokenizer does not have 255 distinct single-token labels")

        if labels[: len(LETTERS)] != list(LETTERS):
            raise ValueError("the tokenizer does not provide merge-safe single-token labels for A..J")
        if self._enc(self.tail_text + "Answer: (") != self.tail + self.answer:
            raise ValueError("the chat template tail merges with the answer slot")
        return labels, label_ids

    def render_chat(self, content: str) -> str:
        return self.head_text + content + self.tail_text

    @staticmethod
    def listing(texts: Sequence[str]) -> str:
        """Header listing of every request question, placed before the state."""
        return QUESTIONS_HEAD + "\n".join(QUESTIONS_ITEM + text for text in texts) + "\n\n"

    def context(self, state: Any, texts: Sequence[str] | None = None) -> list[int]:
        """Token ids from chat head through the first rendered context/state block."""
        ids = list(self.head)
        if texts is not None:
            ids += self._enc(self.listing(texts))
        return ids + self._enc("Context:\n" + render_state(state))

    def again(self, state: Any, texts: Sequence[str] | None = None) -> list[int]:
        """Token ids for the repeated user input through its state block."""
        repeated_listing = self.listing(texts) if texts is not None else ""
        return self._enc(READ_AGAIN + repeated_listing + "Context:\n" + render_state(state))

    def question(
        self,
        text: str,
        options: Sequence[str],
        again: Sequence[int] | None = None,
    ) -> list[int]:
        """Token ids for question/options, optional second read, tail, and answer slot."""
        ids = self._enc(f"\n\nQuestion: {text}\nOptions:")
        if len(options) <= len(LETTERS):
            ids += self._enc("".join(f"\n({LETTERS[index]}) {option}" for index, option in enumerate(options)))
        else:
            for index, option in enumerate(options):
                ids += self.open + [self.label_ids[index]] + self._enc(f") {option}")
        if again:
            ids = ids + list(again) + ids
        return ids + self.tail + self.answer

    def compile_request(self, req: SystemOneRequest) -> tuple[list[CompiledRow], dict[str, Any]]:
        question_views = {
            question_id: render_question(question) for question_id, question in req.questions.items()
        }
        texts = [view[0] for view in question_views.values()] if req.layout == "header" else None
        context_ids = self.context(req.state, texts)

        pieces: list[tuple[str, str, list[str], list[float] | None, list[int], str, list[str]]] = []
        for question_id, question in req.questions.items():
            question_text, option_texts, option_keys, score_values = question_views[question_id]
            once_ids = self.question(question_text, option_texts)
            pieces.append((question_id, question.type, option_keys, score_values, once_ids, question_text, option_texts))

        once_tokens = len(context_ids) + sum(len(piece[4]) for piece in pieces)
        if req.repeat_mode == "always":
            repeated = True
        elif req.repeat_mode == "auto":
            repeated = once_tokens <= self.twice_max_tokens
        else:
            repeated = False

        twice_ids: list[list[int] | None] = [None] * len(pieces)
        if repeated:
            # Tokenize the state a second time only once some row will actually repeat it.
            again_ids = self.again(req.state, texts)
            built_twice = [self.question(piece[5], piece[6], again_ids) for piece in pieces]
            if req.repeat_mode == "auto" and not all(
                len(context_ids) + len(row_twice_ids) <= self.max_row_tokens for row_twice_ids in built_twice
            ):
                repeated = False
            else:
                twice_ids = built_twice

        echo_requested = not repeated and (
            req.repeat_mode == "echo" or (req.repeat_mode == "auto" and self.echo_long_questions)
        )
        echo_header_ids = self._enc(QUESTION_ECHO_HEAD) if echo_requested else []
        tail_len = len(self.tail) + len(self.answer)

        rows: list[CompiledRow] = []
        echoed_rows = 0
        for piece, row_twice_ids in zip(pieces, twice_ids, strict=True):
            question_id, kind, option_keys, score_values, once_ids = piece[:5]
            echoed = False
            if repeated and row_twice_ids is not None:
                input_ids = list(context_ids) + row_twice_ids
            else:
                input_ids = list(context_ids) + once_ids
                if echo_requested:
                    body_ids = once_ids[:-tail_len]
                    echo_ids = list(context_ids) + body_ids + echo_header_ids + once_ids
                    if req.repeat_mode == "echo" or len(echo_ids) <= self.max_row_tokens:
                        input_ids = echo_ids
                        echoed = True
            if len(input_ids) > self.max_row_tokens:
                raise ValueError(
                    f"compiled row for question {question_id!r} has {len(input_ids)} tokens, "
                    f"exceeding max_row_tokens={self.max_row_tokens}"
                )
            echoed_rows += int(echoed)
            rows.append(
                CompiledRow(
                    question_id=question_id,
                    kind=kind,  # type: ignore[arg-type]
                    option_keys=list(option_keys),
                    score_values=list(score_values) if score_values is not None else None,
                    candidate_ids=list(self.label_ids[: len(option_keys)]),
                    input_ids=input_ids,
                    repeated=repeated,
                )
            )

        meta = {
            "layout": req.layout,
            "input_tokens": sum(len(row.input_ids) for row in rows),
            "request_once_tokens": once_tokens,
            "repeated": repeated,
            "repeated_rows": sum(1 for row in rows if row.repeated),
            "question_echo": echoed_rows > 0,
            "echoed_rows": echoed_rows,
        }
        return rows, meta
