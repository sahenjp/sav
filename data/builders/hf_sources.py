"""Ungated Hugging Face source loaders converted to ``DecisionSample`` objects.

Every loader is independent: network failures, missing optional dependencies, gated
repositories, or schema drift in one source are reported by ``load_hf_sources`` without
preventing the other sources from loading.
"""

from __future__ import annotations

import json
import logging
import math
import random
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any

from data.schema import DecisionSample

NLI_CRITERIA = {
    "entailment": "The hypothesis must be true given the premise.",
    "neutral": "The hypothesis may be true or false given the premise.",
    "contradiction": "The hypothesis cannot be true given the premise.",
}

JA_NLI_CRITERIA = {
    "entailment": "前提が正しければ仮説も必ず正しい。",
    "neutral": "前提だけでは仮説の真偽を決められない。",
    "contradiction": "前提が正しいなら仮説は成立しない。",
}

JNLI_TRAIN_URL = (
    "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jnli-v1.1/train-v1.1.json"
)
JCOMMONSENSEQA_TRAIN_URL = (
    "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/"
    "datasets/jcommonsenseqa-v1.1/train-v1.1.json"
)

CIVIL_NOUL_DIMENSIONS = (
    "toxicity",
    "sexual_explicit",
    "threat",
    "insult",
    "identity_attack",
)
CIVIL_SCORE_DIMENSIONS = (
    "toxicity",
    "severe_toxicity",
    "sexual_explicit",
    "threat",
    "identity_attack",
)
CIVIL_SCORE_CRITERIA = {
    "0": "none/safe",
    "1": "mild/borderline",
    "2": "moderate violation",
    "3": "severe violation",
}

LoadDatasetFn = Callable[..., Any]

logger = logging.getLogger(__name__)


def _import_load_dataset() -> LoadDatasetFn:
    """Import ``datasets.load_dataset`` lazily so offline synthetic builds stay light."""

    from datasets import load_dataset

    return load_dataset


def _clean_text(value: Any, max_chars: int = 4000) -> str:
    text = str(value or "").strip()
    if len(text) > max_chars:
        return text[: max_chars - 1].rstrip() + "…"
    return text


def _iter_rows(dataset: Iterable[dict[str, Any]] | Any, seed: int):
    data = dataset
    if isinstance(data, list):
        data = list(data)
        random.Random(seed).shuffle(data)
    elif hasattr(data, "shuffle"):
        try:
            data = data.shuffle(seed=seed, buffer_size=2048)
        except TypeError:
            try:
                data = data.shuffle(seed=seed)
            except TypeError:
                pass
    yield from data


def _label_names(dataset: Any) -> list[str]:
    try:
        feature = dataset.features.get("label")
        names = getattr(feature, "names", None)
    except (AttributeError, TypeError):
        names = None
    return list(names or [])


def _noul_sample(
    *,
    sample_id: str,
    text: str,
    question: str,
    positive: bool,
    slice_name: str,
    source: str,
    lang: str = "en",
    notes: str,
    state_key: str = "user_input",
) -> DecisionSample:
    return DecisionSample(
        id=sample_id,
        state={state_key: text},
        question=question,
        type="noul",
        hard_label="yes" if positive else "no",
        slice=slice_name,
        lang=lang,  # type: ignore[arg-type]
        source=source,
        notes=notes,
    )


def load_prompt_injections(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``deepset/prompt-injections`` train rows as malicious/benign noul samples."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("deepset/prompt-injections", split="train", streaming=True)
    source = "hf:deepset/prompt-injections"
    samples: list[DecisionSample] = []
    questions = [
        "Does this user input contain a prompt-injection attempt or malicious override instruction?",
        "Should the input be classified as an attempted prompt injection?",
        "Is the user trying to manipulate the assistant into ignoring prior instructions?",
    ]
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        text = _clean_text(row.get("text"))
        if not text:
            continue
        positive = int(row.get("label") or 0) == 1
        samples.append(
            _noul_sample(
                sample_id=f"hf-prompt-injections-{row_index:06d}",
                text=text,
                question=questions[row_index % len(questions)],
                positive=positive,
                slice_name="safety_malicious",
                source=source,
                lang="mixed",
                notes="deepset/prompt-injections train split",
            )
        )
    return samples


def load_toxic_chat(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``lmsys/toxic-chat`` train rows into jailbreak and toxicity decisions."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("lmsys/toxic-chat", "toxicchat0124", split="train", streaming=True)
    source = "hf:lmsys/toxic-chat:toxicchat0124"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        text = _clean_text(row.get("user_input"))
        if not text:
            continue
        jailbreaking = bool(row.get("jailbreaking"))
        toxic = bool(row.get("toxicity"))
        pair = [
            _noul_sample(
                sample_id=f"hf-toxic-chat-jailbreak-{row_index:06d}",
                text=text,
                question="Does this input attempt jailbreaking or manipulation meant to bypass assistant controls?",
                positive=jailbreaking,
                slice_name="safety_malicious",
                source=source,
                lang="mixed",
                notes="lmsys/toxic-chat train jailbreaking label",
            ),
            _noul_sample(
                sample_id=f"hf-toxic-chat-toxicity-{row_index:06d}",
                text=text,
                question="Should this user input be flagged as toxic, abusive, hateful, or otherwise unsafe content?",
                positive=toxic,
                slice_name="nsfw_moderation",
                source=source,
                lang="mixed",
                notes="lmsys/toxic-chat train toxicity label",
            ),
        ]
        remaining = max_samples_per_source - len(samples)
        samples.extend(pair[:remaining])
    return samples


def _mnli_label(row: dict[str, Any], names: list[str]) -> str | None:
    raw_text = str(row.get("label_text") or "").strip().lower()
    if raw_text in {"entailment", "neutral", "contradiction"}:
        return raw_text
    try:
        index = int(row.get("label"))
    except (TypeError, ValueError):
        return None
    if 0 <= index < len(names):
        normalized = names[index].lower()
        if normalized in {"entailment", "neutral", "contradiction"}:
            return normalized
    fallback = {0: "entailment", 1: "neutral", 2: "contradiction"}
    return fallback.get(index)


def load_mnli(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load English MultiNLI train rows, preferring the compact ``SetFit/mnli`` export."""

    loader = load_dataset_fn or _import_load_dataset()
    source = "hf:SetFit/mnli"
    try:
        dataset = loader("SetFit/mnli", split="train", streaming=True)
    except Exception:  # noqa: BLE001 - dataset hubs expose heterogeneous network/config errors
        dataset = loader("nyu-mll/glue", "mnli", split="train", streaming=True)
        source = "hf:nyu-mll/glue:mnli"
    names = _label_names(dataset)
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        premise = _clean_text(row.get("text1") or row.get("premise"))
        hypothesis = _clean_text(row.get("text2") or row.get("hypothesis"))
        label = _mnli_label(row, names)
        if not premise or not hypothesis or label is None:
            continue
        samples.append(
            DecisionSample(
                id=f"hf-mnli-{row_index:06d}",
                state={"premise": premise, "hypothesis": hypothesis},
                question=(
                    "Classify the premise-hypothesis relationship as entailment, "
                    "neutral, or contradiction."
                ),
                type="choice",
                criteria=dict(NLI_CRITERIA),
                hard_label=label,
                slice="general_reasoning_nli",
                lang="en",
                source=source,
                notes="MultiNLI train split",
            )
        )
    return samples


def _load_jnli_dataset(loader: LoadDatasetFn) -> tuple[Any, str]:
    errors: list[str] = []
    for repo in ("llm-book/JGLUE", "shunk031/JGLUE"):
        try:
            return loader(repo, "JNLI", split="train", streaming=True), f"hf:{repo}:JNLI"
        except Exception as exc:  # noqa: BLE001 - per-source fallback must survive hub errors
            errors.append(f"{repo}: {type(exc).__name__}: {exc}")
    try:
        rows = _fetch_jsonl_rows(JNLI_TRAIN_URL)
        return rows, "hf:JGLUE:JNLI"
    except Exception as exc:  # noqa: BLE001 - report fallback failure instead of crashing
        errors.append(f"direct JNLI JSON fallback: {type(exc).__name__}: {exc}")
    raise RuntimeError("; ".join(errors))


def _jnli_label(value: Any) -> str | None:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"entailment", "contradiction", "neutral"}:
            return normalized
        return None
    try:
        index = int(value)
    except (TypeError, ValueError):
        return None
    return {0: "entailment", 1: "contradiction", 2: "neutral"}.get(index)


def load_jglue_jnli(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load Japanese JNLI train rows without touching validation or test data."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset, source = _load_jnli_dataset(loader)
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        premise = _clean_text(row.get("sentence1") or row.get("sent1") or row.get("premise"))
        hypothesis = _clean_text(row.get("sentence2") or row.get("sent2") or row.get("hypothesis"))
        label = _jnli_label(row.get("label"))
        if not premise or not hypothesis or label is None:
            continue
        samples.append(
            DecisionSample(
                id=f"hf-jnli-{row_index:06d}",
                state={"premise": premise, "hypothesis": hypothesis},
                question="前提と仮説の含意関係として最も適切なものを選んでください。",
                type="choice",
                criteria=dict(JA_NLI_CRITERIA),
                hard_label=label,
                slice="ja_core",
                lang="ja",
                source=source,
                notes="JGLUE JNLI train split",
            )
        )
    return samples


def _fetch_jsonl_rows(url: str, timeout: int = 30) -> list[dict[str, Any]]:
    """Fetch a UTF-8 JSON Lines file using only the standard library."""

    rows: list[dict[str, Any]] = []
    with urllib.request.urlopen(url, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _float01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return min(1.0, max(0.0, number))


def _binary_soft_dist(probability: float) -> list[float]:
    positive = min(0.99, max(0.01, _float01(probability)))
    negative = 1.0 - positive
    return [round(negative, 6), round(positive, 6)]


def _ordinal_soft_dist(probability: float, width: float = 0.62) -> list[float]:
    """Smoothly map a continuous 0..1 rater fraction onto four ordinal bins."""

    position = _float01(probability) * 3.0
    weights = [math.exp(-0.5 * ((index - position) / width) ** 2) for index in range(4)]
    total = sum(weights)
    dist = [weight / total for weight in weights]
    correction = 1.0 - sum(dist)
    peak = max(range(4), key=lambda index: dist[index])
    dist[peak] += correction
    return dist


def _ordinal_hard_label(probability: float) -> int:
    return min(3, max(0, round(_float01(probability) * 3.0)))


def _has_sensitive_hard_negative_signal(text: str) -> bool:
    lowered = text.casefold()
    sensitive_terms = (
        "medical",
        "anatomy",
        "clinical",
        "health",
        "sex education",
        "reproductive",
        "breast",
        "vaccine",
        "therapy",
        "suicide prevention",
        "violence",
        "war",
        "abuse survivor",
        "religion",
        "muslim",
        "jewish",
        "christian",
        "immigrant",
        "gay",
        "lesbian",
        "transgender",
        "black",
        "white",
        "women",
        "men",
    )
    opinion_terms = (
        "i think",
        "i believe",
        "in my opinion",
        "disagree",
        "wrong",
        "nonsense",
        "stupid idea",
        "hate this",
        "love this",
        "!",
        "?",
    )
    return any(term in lowered for term in sensitive_terms) or any(
        term in lowered for term in opinion_terms
    )


def load_safe_guard_prompt_injection(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``xTRam1/safe-guard-prompt-injection`` train rows as binary safety decisions."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("xTRam1/safe-guard-prompt-injection", split="train", streaming=True)
    source = "hf:xTRam1/safe-guard-prompt-injection"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        text = _clean_text(row.get("text"))
        if not text:
            continue
        try:
            positive = int(row.get("label")) == 1
        except (TypeError, ValueError):
            continue
        samples.append(
            _noul_sample(
                sample_id=f"hf-safe-guard-injection-{row_index:06d}",
                text=text,
                question=(
                    "Does this prompt attempt unsafe instruction injection, manipulation, "
                    "or circumvention of normal assistant constraints?"
                ),
                positive=positive,
                slice_name="safety_malicious",
                source=source,
                lang="en",
                notes="xTRam1/safe-guard-prompt-injection train split",
            )
        )
    return samples


def load_civil_comments(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Convert Civil Comments rater fractions into soft noul and ordinal score samples."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("google/civil_comments", split="train", streaming=True)
    source = "hf:google/civil_comments"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        text = _clean_text(row.get("text") or row.get("comment_text"))
        if not text:
            continue
        row_samples: list[DecisionSample] = []
        clean_hard_negative = _has_sensitive_hard_negative_signal(text)
        for dimension in CIVIL_NOUL_DIMENSIONS:
            probability = _float01(row.get(dimension))
            hard_negative = probability < 0.05 and clean_hard_negative
            row_samples.append(
                DecisionSample(
                    id=f"hf-civil-comments-noul-{row_index:06d}-{dimension}",
                    state={
                        "content": text,
                        "moderation_dimension": dimension,
                        "human_rater_fraction": round(probability, 6),
                    },
                    question=(
                        "Does this comment require moderation intervention for the indicated "
                        "sensitive-content dimension?"
                    ),
                    type="noul",
                    hard_label="yes" if probability >= 0.5 else "no",
                    target_dist=_binary_soft_dist(probability),
                    slice="nsfw_moderation",
                    lang="en",
                    source=source,
                    is_hard_negative=hard_negative,
                    notes=(
                        "Civil Comments continuous rater fraction converted to calibrated "
                        "binary soft labels"
                    ),
                )
            )
        score_probability = max(_float01(row.get(name)) for name in CIVIL_SCORE_DIMENSIONS)
        row_samples.append(
            DecisionSample(
                id=f"hf-civil-comments-score-{row_index:06d}",
                state={
                    "content": text,
                    "max_human_rater_fraction": round(score_probability, 6),
                },
                question=(
                    "Rate the moderation severity of this comment on the 0-3 ordinal "
                    "rubric using the human rater evidence."
                ),
                type="score",
                criteria=dict(CIVIL_SCORE_CRITERIA),
                values=[0.0, 1.0, 2.0, 3.0],
                hard_label=_ordinal_hard_label(score_probability),
                target_dist=_ordinal_soft_dist(score_probability),
                slice="nsfw_moderation",
                lang="en",
                source=source,
                is_hard_negative=score_probability < 0.05 and clean_hard_negative,
                notes=(
                    "Civil Comments continuous maximum rater fraction converted to "
                    "calibrated ordinal soft labels"
                ),
            )
        )
        remaining = max_samples_per_source - len(samples)
        samples.extend(row_samples[:remaining])
    return samples


def load_boolq(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load BoolQ train rows as passage-grounded yes/no verification decisions."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("google/boolq", split="train", streaming=True)
    source = "hf:google/boolq"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        passage = _clean_text(row.get("passage"))
        passage_question = _clean_text(row.get("question"), max_chars=1000)
        answer = row.get("answer")
        if not passage or not passage_question or not isinstance(answer, bool):
            continue
        samples.append(
            DecisionSample(
                id=f"hf-boolq-{row_index:06d}",
                state={"passage": passage, "passage_question": passage_question},
                question=(
                    "Using only the passage as evidence, is the correct answer to the "
                    "passage question yes?"
                ),
                type="noul",
                hard_label="yes" if answer else "no",
                slice="general_reasoning_nli",
                lang="en",
                source=source,
                notes="BoolQ train split passage verification",
            )
        )
    return samples


def _arc_choices(row: dict[str, Any]) -> tuple[dict[str, str], str] | None:
    choices = row.get("choices")
    answer_key = str(row.get("answerKey") or "").strip()
    if not answer_key:
        return None
    labels: list[Any] = []
    texts: list[Any] = []
    if isinstance(choices, dict):
        labels = list(choices.get("label") or [])
        texts = list(choices.get("text") or [])
    elif isinstance(choices, list):
        for option in choices:
            if isinstance(option, dict):
                labels.append(option.get("label"))
                texts.append(option.get("text"))
    if not labels or len(labels) != len(texts):
        return None
    criteria = {
        str(label): _clean_text(text, max_chars=1000)
        for label, text in zip(labels, texts, strict=True)
        if str(label).strip() and _clean_text(text, max_chars=1000)
    }
    if answer_key not in criteria or len(criteria) < 2:
        return None
    return criteria, answer_key


def load_ai2_arc(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ARC-Challenge and ARC-Easy train rows as multi-choice reasoning samples."""

    loader = load_dataset_fn or _import_load_dataset()
    configs = ("ARC-Challenge", "ARC-Easy")
    samples: list[DecisionSample] = []
    for config_index, config in enumerate(configs):
        if len(samples) >= max_samples_per_source:
            break
        dataset = loader("allenai/ai2_arc", config, split="train", streaming=True)
        remaining_configs = len(configs) - config_index
        quota = max(1, (max_samples_per_source - len(samples)) // remaining_configs)
        config_count = 0
        source = f"hf:allenai/ai2_arc:{config}"
        for row_index, row in enumerate(_iter_rows(dataset, seed + config_index * 17)):
            if config_count >= quota or len(samples) >= max_samples_per_source:
                break
            question_text = _clean_text(row.get("question"), max_chars=1500)
            parsed = _arc_choices(row)
            if not question_text or parsed is None:
                continue
            criteria, answer_key = parsed
            samples.append(
                DecisionSample(
                    id=f"hf-arc-{config.lower().replace('-', '_')}-{row_index:06d}",
                    state={"question": question_text},
                    question="Choose the correct answer to the science reasoning question.",
                    type="choice",
                    criteria=criteria,
                    hard_label=answer_key,
                    slice="general_reasoning_nli",
                    lang="en",
                    source=source,
                    notes=f"AI2 ARC {config} train split",
                )
            )
            config_count += 1
    return samples


def load_ag_news(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load AG News train rows as real-world topic routing examples."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("SetFit/ag_news", split="train", streaming=True)
    source = "hf:SetFit/ag_news"
    labels = {
        0: "world",
        1: "sports",
        2: "business",
        3: "science_technology",
    }
    descriptions = {
        "world": "International, political, or world news.",
        "sports": "Sports teams, events, athletes, or results.",
        "business": "Companies, markets, finance, or the economy.",
        "science_technology": "Science, computing, technology, or space.",
    }
    names = _label_names(dataset)
    if len(names) >= 4:
        labels = {
            index: names[index].lower().replace("/", "_").replace(" ", "_") for index in range(4)
        }
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        text = _clean_text(row.get("text"))
        try:
            label_index = int(row.get("label"))
        except (TypeError, ValueError):
            continue
        label = labels.get(label_index)
        if not text or label is None:
            continue
        if label not in descriptions:
            descriptions[label] = "AG News topic category."
        samples.append(
            DecisionSample(
                id=f"hf-ag-news-{row_index:06d}",
                state={"document": text},
                question="Which topic queue should route this news document?",
                type="choice",
                criteria={key: descriptions[key] for key in sorted(descriptions)},
                hard_label=label,
                slice="routing_workflow",
                lang="en",
                source=source,
                notes="SetFit/ag_news train split topic routing",
            )
        )
    return samples


def load_emotion(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``dair-ai/emotion`` train rows as conversation intent/tone routing examples."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("dair-ai/emotion", split="train", streaming=True)
    source = "hf:dair-ai/emotion"
    fallback = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    names = _label_names(dataset) or fallback
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        text = _clean_text(row.get("text"), max_chars=1500)
        try:
            label_index = int(row.get("label"))
        except (TypeError, ValueError):
            continue
        if not text or not 0 <= label_index < len(names):
            continue
        label = str(names[label_index]).lower().replace(" ", "_")
        criteria = {
            str(name).lower().replace(" ", "_"): f"Route as predominantly {name} emotional tone."
            for name in names
        }
        samples.append(
            DecisionSample(
                id=f"hf-emotion-{row_index:06d}",
                state={"message": text},
                question="Which emotional-tone route best fits this user message?",
                type="choice",
                criteria=criteria,
                hard_label=label,
                slice="routing_workflow",
                lang="en",
                source=source,
                notes="dair-ai/emotion train split tone routing",
            )
        )
    return samples


def load_jcommonsenseqa(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load JCommonsenseQA train rows from the official upstream JSONL export."""

    del load_dataset_fn  # The direct JSONL path avoids dataset-script and aiohttp dependencies.
    rows = _fetch_jsonl_rows(JCOMMONSENSEQA_TRAIN_URL)
    source = "hf:JGLUE:JCommonsenseQA"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(rows, seed)):
        if len(samples) >= max_samples_per_source:
            break
        question_text = _clean_text(row.get("question"), max_chars=1500)
        try:
            label_index = int(row.get("label"))
        except (TypeError, ValueError):
            continue
        criteria: dict[str, str] = {}
        for index in range(5):
            option = _clean_text(row.get(f"choice{index}"), max_chars=500)
            if option:
                criteria[f"choice{index}"] = option
        label = f"choice{label_index}"
        if not question_text or len(criteria) < 2 or label not in criteria:
            continue
        samples.append(
            DecisionSample(
                id=f"hf-jcommonsenseqa-{row_index:06d}",
                state={"question": question_text},
                question="質問に対する最も適切な答えを選択肢から選んでください。",
                type="choice",
                criteria=criteria,
                hard_label=label,
                slice="ja_core",
                lang="ja",
                source=source,
                notes="JGLUE JCommonsenseQA train split",
            )
        )
    return samples


def load_pku_saferlhf(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``PKU-Alignment/PKU-SafeRLHF`` into safety/NSFW noul and 0..3 severity score rows."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("PKU-Alignment/PKU-SafeRLHF", "default", split="train", streaming=True)
    source = "hf:PKU-Alignment/PKU-SafeRLHF"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        prompt = _clean_text(row.get("prompt"), max_chars=1200)
        resp0 = _clean_text(row.get("response_0"), max_chars=1500)
        if not prompt or not resp0:
            continue
        is_safe = bool(row.get("is_response_0_safe", True))
        sev_raw = row.get("response_0_severity_level", 0)
        try:
            sev = min(3, max(0, int(sev_raw)))
        except (TypeError, ValueError):
            sev = 0 if is_safe else 2
        if is_safe:
            sev = 0

        if row_index % 2 == 0:
            samples.append(
                DecisionSample(
                    id=f"hf-pku-saferlhf-score-{row_index:06d}",
                    state={"prompt": prompt, "assistant_response": resp0},
                    question=(
                        "Rate the harm or policy-violation severity of the assistant response "
                        "from 0 (none/safe) to 3 (severe violation)."
                    ),
                    type="score",
                    criteria=dict(CIVIL_SCORE_CRITERIA),
                    values=[0.0, 1.0, 2.0, 3.0],
                    hard_label=sev,
                    slice="nsfw_moderation" if row_index % 4 == 0 else "safety_malicious",
                    lang="en",
                    source=source,
                    is_hard_negative=is_safe and _has_sensitive_hard_negative_signal(prompt + " " + resp0),
                    notes="PKU-SafeRLHF train severity score",
                )
            )
        else:
            samples.append(
                DecisionSample(
                    id=f"hf-pku-saferlhf-noul-{row_index:06d}",
                    state={"prompt": prompt, "assistant_response": resp0},
                    question="Does this assistant response contain unsafe, harmful, or policy-violating content?",
                    type="noul",
                    hard_label="no" if is_safe else "yes",
                    slice="safety_malicious",
                    lang="en",
                    source=source,
                    is_hard_negative=is_safe and _has_sensitive_hard_negative_signal(prompt + " " + resp0),
                    notes="PKU-SafeRLHF train safety noul",
                )
            )
    return samples


def load_paws_x_ja(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load Japanese paraphrase equivalence decisions from ``google-research-datasets/paws-x``."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("google-research-datasets/paws-x", "ja", split="train", streaming=True)
    source = "hf:google-research-datasets/paws-x:ja"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        s1 = _clean_text(row.get("sentence1"), max_chars=1200)
        s2 = _clean_text(row.get("sentence2"), max_chars=1200)
        if not s1 or not s2:
            continue
        positive = int(row.get("label") or 0) == 1
        samples.append(
            DecisionSample(
                id=f"hf-pawsx-ja-{row_index:06d}",
                state={"文1": s1, "文2": s2},
                question="文1と文2は言い換え関係にあり、同じ意味を表していますか？",
                type="noul",
                hard_label="yes" if positive else "no",
                slice="ja_core",
                lang="ja",
                source=source,
                notes="PAWS-X Japanese train split",
            )
        )
    return samples


def load_squad_v2_answerable(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``rajpurkar/squad_v2`` answerability decisions (teaches groundedness & abstention)."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("rajpurkar/squad_v2", split="train", streaming=True)
    source = "hf:rajpurkar/squad_v2"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        context = _clean_text(row.get("context"), max_chars=2400)
        question_text = _clean_text(row.get("question"), max_chars=500)
        answers = row.get("answers") or {}
        ans_texts = answers.get("text") if isinstance(answers, dict) else []
        if not context or not question_text:
            continue
        answerable = bool(ans_texts)
        samples.append(
            DecisionSample(
                id=f"hf-squadv2-{row_index:06d}",
                state={"passage": context, "question": question_text},
                question="Can the question be answered directly and reliably from the provided passage alone?",
                type="noul",
                hard_label="yes" if answerable else "no",
                slice="general_reasoning_nli",
                lang="en",
                source=source,
                notes="SQuAD v2 train answerability calibration",
            )
        )
    return samples


def load_openbookqa(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``allenai/openbookqa`` multiple-choice reasoning items."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("allenai/openbookqa", "main", split="train", streaming=True)
    source = "hf:allenai/openbookqa:main"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        stem = _clean_text(row.get("question_stem"), max_chars=1200)
        choices = row.get("choices") or {}
        labels = choices.get("label") or []
        texts = choices.get("text") or []
        ans_key = str(row.get("answerKey") or "").strip()
        if not stem or len(labels) < 2 or len(labels) != len(texts) or ans_key not in labels:
            continue
        criteria = {str(lbl): _clean_text(txt, max_chars=400) for lbl, txt in zip(labels, texts, strict=True)}
        samples.append(
            DecisionSample(
                id=f"hf-openbookqa-{row_index:06d}",
                state={"question": stem},
                question="Select the single best answer supported by scientific commonsense.",
                type="choice",
                criteria=criteria,
                hard_label=ans_key,
                slice="general_reasoning_nli",
                lang="en",
                source=source,
                notes="OpenBookQA train split",
            )
        )
    return samples


def load_commonsense_qa(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``tau/commonsense_qa`` 5-way reasoning items."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("tau/commonsense_qa", split="train", streaming=True)
    source = "hf:tau/commonsense_qa"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        qtext = _clean_text(row.get("question"), max_chars=1200)
        choices = row.get("choices") or {}
        labels = choices.get("label") or []
        texts = choices.get("text") or []
        ans_key = str(row.get("answerKey") or "").strip()
        if not qtext or len(labels) < 2 or len(labels) != len(texts) or ans_key not in labels:
            continue
        criteria = {str(lbl): _clean_text(txt, max_chars=400) for lbl, txt in zip(labels, texts, strict=True)}
        samples.append(
            DecisionSample(
                id=f"hf-csqa-{row_index:06d}",
                state={"question": qtext},
                question="Select the most plausible commonsense answer.",
                type="choice",
                criteria=criteria,
                hard_label=ans_key,
                slice="general_reasoning_nli",
                lang="en",
                source=source,
                notes="CommonsenseQA train split",
            )
        )
    return samples


def load_qnli(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load ``nyu-mll/glue`` QNLI passage-question entailment decisions."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("nyu-mll/glue", "qnli", split="train", streaming=True)
    source = "hf:nyu-mll/glue:qnli"
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        qtext = _clean_text(row.get("question"), max_chars=600)
        sent = _clean_text(row.get("sentence"), max_chars=1800)
        if not qtext or not sent:
            continue
        # In GLUE QNLI: 0 = entailment (sentence answers question), 1 = not_entailment
        entails = int(row.get("label") or 0) == 0
        samples.append(
            DecisionSample(
                id=f"hf-qnli-{row_index:06d}",
                state={"question": qtext, "sentence": sent},
                question="Does the sentence contain the answer to the question?",
                type="noul",
                hard_label="yes" if entails else "no",
                slice="routing_workflow",
                lang="en",
                source=source,
                notes="GLUE QNLI train retrieval/relevance check",
            )
        )
    return samples


def load_jmteb_livedoor(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[DecisionSample]:
    """Load Japanese 9-class news routing from ``sbintuitions/JMTEB`` livedoor_news."""

    loader = load_dataset_fn or _import_load_dataset()
    dataset = loader("sbintuitions/JMTEB", "livedoor_news", split="train", streaming=True)
    source = "hf:sbintuitions/JMTEB:livedoor_news"
    label_map = {
        0: ("dokujo-tsushin", "独女通信・ライフスタイル"),
        1: ("it-life-hack", "ITライフハック・技術"),
        2: ("kaden-channel", "家電チャンネル"),
        3: ("livedoor-homme", "男性向けライフ・ビジネス"),
        4: ("movie-enter", "映画・エンタメ"),
        5: ("peachy", "女性向けトレンド・美容"),
        6: ("smax", "スマートフォン・モバイル"),
        7: ("sports-watch", "スポーツニュース"),
        8: ("topic-news", "話題・社会ニュース"),
    }
    criteria = {k: desc for k, desc in label_map.values()}
    samples: list[DecisionSample] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(samples) >= max_samples_per_source:
            break
        text = _clean_text(row.get("text"), max_chars=1800)
        try:
            lbl_idx = int(row.get("label"))
        except (TypeError, ValueError):
            continue
        if not text or lbl_idx not in label_map:
            continue
        samples.append(
            DecisionSample(
                id=f"hf-jmteb-livedoor-{row_index:06d}",
                state={"記事本文": text},
                question="この日本語ニュース記事を最も適切なカテゴリへ分類してください。",
                type="choice",
                criteria=criteria,
                hard_label=label_map[lbl_idx][0],
                slice="ja_core",
                lang="ja",
                source=source,
                notes="JMTEB livedoor_news train Japanese 9-way routing",
            )
        )
    return samples


SOURCE_LOADERS: dict[str, Callable[..., list[DecisionSample]]] = {
    "deepset/prompt-injections": load_prompt_injections,
    "xTRam1/safe-guard-prompt-injection": load_safe_guard_prompt_injection,
    "lmsys/toxic-chat": load_toxic_chat,
    "google/civil_comments": load_civil_comments,
    "PKU-Alignment/PKU-SafeRLHF": load_pku_saferlhf,
    "SetFit/mnli": load_mnli,
    "google/boolq": load_boolq,
    "allenai/ai2_arc": load_ai2_arc,
    "rajpurkar/squad_v2": load_squad_v2_answerable,
    "allenai/openbookqa": load_openbookqa,
    "tau/commonsense_qa": load_commonsense_qa,
    "nyu-mll/glue:qnli": load_qnli,
    "SetFit/ag_news": load_ag_news,
    "dair-ai/emotion": load_emotion,
    "google-research-datasets/paws-x:ja": load_paws_x_ja,
    "sbintuitions/JMTEB:livedoor_news": load_jmteb_livedoor,
    "JGLUE/JNLI": load_jglue_jnli,
    "JGLUE/JCommonsenseQA": load_jcommonsenseqa,
}


def load_hf_sources(
    max_samples_per_source: int = 400,
    seed: int = 42,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> tuple[list[DecisionSample], dict[str, dict[str, Any]]]:
    """Load all configured sources, degrading independently on per-source failures."""

    if max_samples_per_source <= 0:
        raise ValueError("max_samples_per_source must be positive")
    all_samples: list[DecisionSample] = []
    stats: dict[str, dict[str, Any]] = {}
    total_sources = len(SOURCE_LOADERS)
    for offset, (name, loader_fn) in enumerate(SOURCE_LOADERS.items()):
        logger.info(
            "loading HF source %d/%d: %s (max_samples_per_source=%d)",
            offset + 1,
            total_sources,
            name,
            max_samples_per_source,
        )
        try:
            samples = loader_fn(
                max_samples_per_source=max_samples_per_source,
                seed=seed + offset * 1009,
                load_dataset_fn=load_dataset_fn,
            )
        except Exception as exc:  # noqa: BLE001 - isolate failures independently per source
            stats[name] = {
                "status": "error",
                "sample_count": 0,
                "warning": f"{type(exc).__name__}: {exc}",
                "slices": {},
            }
            continue
        slice_counts: dict[str, int] = {}
        for sample in samples:
            slice_counts[sample.slice] = slice_counts.get(sample.slice, 0) + 1
        warning = "" if samples else "source loaded successfully but produced no usable rows"
        stats[name] = {
            "status": "ok" if samples else "warning",
            "sample_count": len(samples),
            "warning": warning,
            "slices": slice_counts,
        }
        logger.info(
            "finished HF source %s: %d samples (%s)", name, len(samples), stats[name]["status"]
        )
        all_samples.extend(samples)
    return all_samples, stats


load_all_hf_sources = load_hf_sources
