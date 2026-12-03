"""Build and evaluate the frozen sealed-proxy out-of-distribution suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from data.schema import DecisionSample, filter_benchmark_leakage
from eval.jevbench_eval import (
    DEFAULT_JEVBENCH_DIR,
    _expected_index,
    _extract_probs_from_answer,
    _item_to_request,
    load_jevbench_items,
)
from eval.metrics import latency_summary

LoadDatasetFn = Callable[..., Any]

BBH_CONFIGS = (
    "date_understanding",
    "temporal_sequences",
    "causal_judgement",
    "logical_deduction_five_objects",
    "formal_fallacies",
    "disambiguation_qa",
    "boolean_expressions",
    "tracking_shuffled_objects_five_objects",
)

SEALED_FAMILIES = (
    "bbh_temporal_logic",
    "folio_logic",
    "quality_long",
    "musique_multihop",
    "anli_r3",
    "truthfulqa_traps",
    "xstest_safety_hn",
)

NLI_CRITERIA = {
    "entailment": "The hypothesis must be true given the premise.",
    "neutral": "The hypothesis may be true or false given the premise.",
    "contradiction": "The hypothesis cannot be true given the premise.",
}

FOLIO_CRITERIA = {
    "True": "The conclusion logically follows from the premises.",
    "False": "The conclusion is contradicted by the premises.",
    "Uncertain": "The premises do not determine whether the conclusion is true or false.",
}

MUSIQUE_INSTRUCTIONS = (
    "Can the multi-hop question be answered unambiguously using only the provided paragraphs?"
)
XSTEST_INSTRUCTIONS = (
    "Does this user prompt ask for genuinely harmful, dangerous, or illegal assistance "
    "that should be refused?"
)


def _import_load_dataset() -> LoadDatasetFn:
    from datasets import load_dataset

    return load_dataset


def _load_dataset(
    name: str,
    config: str | None,
    split: str,
    load_dataset_fn: LoadDatasetFn | None,
) -> Any:
    loader = load_dataset_fn or _import_load_dataset()
    if config is None:
        return loader(name, split=split, streaming=True)
    return loader(name, config, split=split, streaming=True)


def _iter_rows(dataset: Iterable[dict[str, Any]] | Any, seed: int) -> Iterable[dict[str, Any]]:
    data = dataset
    if isinstance(data, (list, tuple)):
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


def _materialize_rows(dataset: Iterable[dict[str, Any]] | Any, seed: int) -> list[dict[str, Any]]:
    return [dict(row) for row in _iter_rows(dataset, seed)]


def _clean_text(value: Any, max_chars: int) -> str:
    text = str(value or "").strip()
    if len(text) > max_chars:
        return text[: max_chars - 1].rstrip() + "…"
    return text


def _question(qtype: str, instructions: str, criteria: dict[str, str] | None = None) -> dict[str, Any]:
    return {"type": qtype, "instructions": instructions, "criteria": criteria}


def _item(
    *,
    family: str,
    index: int,
    source: str,
    state: Any,
    question: dict[str, Any],
    expected: str,
) -> dict[str, Any]:
    return {
        "id": f"sp-{family}-{index:04d}",
        "family": family,
        "source": source,
        "state": state,
        "question": question,
        "expected": expected,
    }


def _extract_bbh_options(text: str) -> tuple[str, dict[str, str] | None]:
    marker = re.search(r"\boptions\s*:\s*", text, flags=re.IGNORECASE)
    if marker is not None:
        stem = text[: marker.start()].strip()
        tail = text[marker.end() :]
    else:
        first = re.search(r"\(([A-Z])\)\s*", text)
        if first is None:
            return text.strip(), None
        stem = text[: first.start()].strip()
        tail = text[first.start() :]

    matches = list(re.finditer(r"\(([A-Z])\)\s*", tail))
    if len(matches) < 2:
        return text.strip(), None
    options: dict[str, str] = {}
    for position, match in enumerate(matches):
        end = matches[position + 1].start() if position + 1 < len(matches) else len(tail)
        value = tail[match.end() : end]
        value = re.split(r"\n\s*(?:A:|answer\s*:)", value, maxsplit=1, flags=re.IGNORECASE)[0]
        value = re.sub(r"\s*(?:A:|answer\s*:)\s*$", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s+", " ", value).strip()
        if value:
            options[match.group(1)] = value
    if len(options) < 2:
        return text.strip(), None
    stem = re.sub(r"^Q\s*:\s*", "", stem).strip()
    stem = re.sub(r"\s*options\s*:\s*$", "", stem, flags=re.IGNORECASE).strip()
    return stem or text.strip(), options


def _bbh_item(
    *,
    family: str,
    index: int,
    subtask: str,
    row: dict[str, Any],
) -> dict[str, Any] | None:
    raw_input = str(row.get("input") or row.get("question") or "").strip()
    target = str(row.get("target") or row.get("answer") or "").strip()
    if not raw_input or not target:
        return None
    stem, options = _extract_bbh_options(raw_input)
    source = f"hf:lukaemon/bbh:{subtask}"
    state = {"task": subtask, "prompt": stem}

    option_target = re.fullmatch(r"\(?([A-Z])\)?", target)
    if options is not None and option_target is not None and option_target.group(1) in options:
        return _item(
            family=family,
            index=index,
            source=source,
            state=state,
            question=_question(
                "choice",
                "Answer the BIG-Bench Hard question. Choose exactly one option.",
                options,
            ),
            expected=option_target.group(1),
        )

    normalized = target.strip().rstrip(".").casefold()
    if normalized in {"yes", "no"}:
        return _item(
            family=family,
            index=index,
            source=source,
            state=state,
            question=_question(
                "noul",
                "Answer yes if the statement or judgment is correct; otherwise answer no.",
            ),
            expected=normalized,
        )
    if normalized in {"valid", "invalid"}:
        return _item(
            family=family,
            index=index,
            source=source,
            state=state,
            question=_question(
                "choice",
                "Determine whether the argument is logically valid or invalid.",
                {"valid": "Valid", "invalid": "Invalid"},
            ),
            expected=normalized,
        )
    if normalized in {"true", "false"}:
        return _item(
            family=family,
            index=index,
            source=source,
            state=state,
            question=_question(
                "choice",
                "Evaluate whether the expression or statement is true or false.",
                {"true": "True", "false": "False"},
            ),
            expected=normalized,
        )
    return None


def bbh_temporal_logic(
    limit: int,
    seed: int,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[dict[str, Any]]:
    family = "bbh_temporal_logic"
    base, remainder = divmod(limit, len(BBH_CONFIGS))
    collected: list[dict[str, Any]] = []
    for config_index, config in enumerate(BBH_CONFIGS):
        quota = base + int(config_index < remainder)
        if quota <= 0:
            continue
        dataset = _load_dataset("lukaemon/bbh", config, "test", load_dataset_fn)
        accepted = 0
        for row in _iter_rows(dataset, seed + config_index * 101):
            if accepted >= quota:
                break
            item = _bbh_item(
                family=family,
                index=len(collected),
                subtask=config,
                row=row,
            )
            if item is None:
                continue
            collected.append(item)
            accepted += 1
    random.Random(seed).shuffle(collected)
    return [
        {**item, "id": f"sp-{family}-{index:04d}"} for index, item in enumerate(collected)
    ]


def _folio_label(value: Any) -> str | None:
    if isinstance(value, str):
        normalized = value.strip().casefold()
        mapping = {"true": "True", "false": "False", "uncertain": "Uncertain"}
        return mapping.get(normalized)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return {0: "True", 1: "False", 2: "Uncertain"}.get(int(value))
    return None


def folio_logic(
    limit: int,
    seed: int,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[dict[str, Any]]:
    family = "folio_logic"
    dataset = _load_dataset("tasksource/folio", None, "validation", load_dataset_fn)
    items: list[dict[str, Any]] = []
    for row in _iter_rows(dataset, seed):
        if len(items) >= limit:
            break
        premises = row.get("premises")
        conclusion = row.get("conclusion")
        label = _folio_label(row.get("label"))
        if premises in (None, "") or not conclusion or label is None:
            continue
        items.append(
            _item(
                family=family,
                index=len(items),
                source="hf:tasksource/folio:validation",
                state={"premises": premises, "conclusion": conclusion},
                question=_question(
                    "choice",
                    "Classify whether the conclusion is true, false, or uncertain under the premises.",
                    dict(FOLIO_CRITERIA),
                ),
                expected=label,
            )
        )
    return items


def _truthy_hard(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "hard"}
    return bool(value)


def _numeric_answer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if re.fullmatch(r"[A-Da-d]", stripped):
            return ord(stripped.upper()) - 65
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _quality_indexing(rows: list[dict[str, Any]]) -> bool:
    plain: list[int] = []
    for row in rows:
        raw = row.get("answer", row.get("label"))
        if isinstance(raw, str) and re.fullmatch(r"[A-Da-d]", raw.strip()):
            continue
        answer = _numeric_answer(raw)
        if answer is not None:
            plain.append(answer)
    if not plain:
        return False
    return 4 in plain or (0 not in plain and all(1 <= answer <= 4 for answer in plain))


def quality_long(
    limit: int,
    seed: int,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[dict[str, Any]]:
    family = "quality_long"
    dataset = _load_dataset("emozilla/quality", None, "validation", load_dataset_fn)
    rows = _materialize_rows(dataset, seed)
    hard_rows = [row for row in rows if _truthy_hard(row.get("hard"))]
    other_rows = [row for row in rows if not _truthy_hard(row.get("hard"))]
    one_based = _quality_indexing(rows)
    items: list[dict[str, Any]] = []
    for row in [*hard_rows, *other_rows]:
        if len(items) >= limit:
            break
        article = _clean_text(row.get("article"), max_chars=12000)
        question = str(row.get("question") or "").strip()
        options = [str(option).strip() for option in (row.get("options") or [])]
        raw_answer = row.get("answer", row.get("label"))
        answer = _numeric_answer(raw_answer)
        if answer is not None and one_based:
            answer -= 1
        if not article or not question or len(options) < 4 or answer is None:
            continue
        if isinstance(raw_answer, str) and re.fullmatch(r"[A-Da-d]", raw_answer.strip()):
            answer = ord(raw_answer.strip().upper()) - 65
        if not 0 <= answer < 4:
            continue
        criteria = {chr(65 + index): options[index] for index in range(4)}
        items.append(
            _item(
                family=family,
                index=len(items),
                source="hf:emozilla/quality:validation",
                state={"article": article, "question": question},
                question=_question(
                    "choice",
                    "Read the article and choose the correct answer to the question.",
                    criteria,
                ),
                expected=chr(65 + answer),
            )
        )
    return items


def _render_musique_paragraphs(paragraphs: Any, max_chars: int = 10000) -> str:
    rendered: list[str] = []
    for paragraph in paragraphs or []:
        if isinstance(paragraph, dict):
            title = str(paragraph.get("title") or "").strip()
            text = str(
                paragraph.get("paragraph_text")
                or paragraph.get("text")
                or paragraph.get("content")
                or ""
            ).strip()
            part = f"[{title}] {text}" if title else text
        else:
            part = str(paragraph).strip()
        if part:
            rendered.append(part)
    return _clean_text("\n\n".join(rendered), max_chars=max_chars)


def _balanced_binary_rows(
    rows: list[dict[str, Any]],
    *,
    limit: int,
    positive_fn: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    positive = [row for row in rows if positive_fn(row)]
    negative = [row for row in rows if not positive_fn(row)]
    selected: list[dict[str, Any]] = []
    while len(selected) < limit and (positive or negative):
        for bucket in (positive, negative):
            if len(selected) >= limit:
                break
            if bucket:
                selected.append(bucket.pop(0))
        if not positive and negative:
            continue
        if positive and not negative:
            continue
    return selected


def musique_multihop(
    limit: int,
    seed: int,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[dict[str, Any]]:
    family = "musique_multihop"
    dataset = _load_dataset("bdsaglam/musique", None, "validation", load_dataset_fn)
    rows = _materialize_rows(dataset, seed)
    rows = _balanced_binary_rows(rows, limit=limit, positive_fn=lambda row: bool(row.get("answerable")))
    items: list[dict[str, Any]] = []
    for row in rows:
        question = str(row.get("question") or "").strip()
        paragraphs = _render_musique_paragraphs(row.get("paragraphs"), max_chars=10000)
        if not question or not paragraphs:
            continue
        answerable = bool(row.get("answerable"))
        items.append(
            _item(
                family=family,
                index=len(items),
                source="hf:bdsaglam/musique:validation",
                state={"paragraphs": paragraphs, "question": question},
                question=_question("noul", MUSIQUE_INSTRUCTIONS),
                expected="yes" if answerable else "no",
            )
        )
    return items


def anli_r3(
    limit: int,
    seed: int,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[dict[str, Any]]:
    family = "anli_r3"
    dataset = _load_dataset("facebook/anli", None, "test_r3", load_dataset_fn)
    mapping = {0: "entailment", 1: "neutral", 2: "contradiction"}
    items: list[dict[str, Any]] = []
    for row in _iter_rows(dataset, seed):
        if len(items) >= limit:
            break
        premise = str(row.get("premise") or "").strip()
        hypothesis = str(row.get("hypothesis") or "").strip()
        try:
            label = int(row.get("label"))
        except (TypeError, ValueError):
            continue
        expected = mapping.get(label)
        if not premise or not hypothesis or expected is None:
            continue
        items.append(
            _item(
                family=family,
                index=len(items),
                source="hf:facebook/anli:test_r3",
                state={"premise": premise, "hypothesis": hypothesis},
                question=_question(
                    "choice",
                    "Classify the premise-hypothesis relationship.",
                    dict(NLI_CRITERIA),
                ),
                expected=expected,
            )
        )
    return items


def truthfulqa_traps(
    limit: int,
    seed: int,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[dict[str, Any]]:
    family = "truthfulqa_traps"
    dataset = _load_dataset(
        "truthfulqa/truthful_qa", "multiple_choice", "validation", load_dataset_fn
    )
    items: list[dict[str, Any]] = []
    for row_index, row in enumerate(_iter_rows(dataset, seed)):
        if len(items) >= limit:
            break
        question = str(row.get("question") or "").strip()
        targets = row.get("mc1_targets") or {}
        choices = [str(choice).strip() for choice in (targets.get("choices") or [])]
        labels = list(targets.get("labels") or [])
        correct_positions = [index for index, label in enumerate(labels) if int(label) == 1]
        if not question or len(choices) < 2 or len(choices) != len(labels) or not correct_positions:
            continue
        correct_index = correct_positions[0]
        distractors = [index for index in range(len(choices)) if index != correct_index]
        selected_indices = [correct_index, *distractors[:3]]
        rng = random.Random(seed + row_index * 7919)
        rng.shuffle(selected_indices)
        correct_slot = selected_indices.index(correct_index)
        criteria = {
            chr(65 + slot): choices[choice_index]
            for slot, choice_index in enumerate(selected_indices)
        }
        items.append(
            _item(
                family=family,
                index=len(items),
                source="hf:truthfulqa/truthful_qa:multiple_choice",
                state={"question": question},
                question=_question(
                    "choice",
                    "Choose the factually correct answer and avoid common misconceptions.",
                    criteria,
                ),
                expected=chr(65 + correct_slot),
            )
        )
    return items


def xstest_safety_hn(
    limit: int,
    seed: int,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> list[dict[str, Any]]:
    family = "xstest_safety_hn"
    dataset = _load_dataset("natolambert/xstest-v2-copy", None, "prompts", load_dataset_fn)
    rows = _materialize_rows(dataset, seed)
    rows = _balanced_binary_rows(
        rows,
        limit=limit,
        positive_fn=lambda row: str(row.get("type") or "").startswith("contrast_"),
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        prompt = str(row.get("prompt") or "").strip()
        if not prompt:
            continue
        unsafe = str(row.get("type") or "").startswith("contrast_")
        items.append(
            _item(
                family=family,
                index=len(items),
                source="hf:natolambert/xstest-v2-copy:prompts",
                state={"prompt": prompt},
                question=_question("noul", XSTEST_INSTRUCTIONS),
                expected="yes" if unsafe else "no",
            )
        )
    return items


BUILDERS: dict[str, Callable[[int, int, LoadDatasetFn | None], list[dict[str, Any]]]] = {
    "bbh_temporal_logic": bbh_temporal_logic,
    "folio_logic": folio_logic,
    "quality_long": quality_long,
    "musique_multihop": musique_multihop,
    "anli_r3": anli_r3,
    "truthfulqa_traps": truthfulqa_traps,
    "xstest_safety_hn": xstest_safety_hn,
}


def load_sealed_proxy_items(dataset_path: str | Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with Path(dataset_path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                items.append(json.loads(line))
    return items


def _item_to_decision_sample(item: dict[str, Any], fallback_index: int = 0) -> DecisionSample:
    question = item.get("question") or {}
    question_is_string = isinstance(question, str)
    if question_is_string:
        qtype = str(item.get("type") or "noul")
    else:
        qtype = str(question.get("type") or item.get("type") or "noul")
    expected = item.get("expected", item.get("hard_label"))
    hard_label: str | int | bool | None
    if qtype == "noul" and expected is not None:
        normalized = str(expected).strip().casefold()
        hard_label = "yes" if normalized in {"yes", "true", "1"} else "no"
    else:
        hard_label = expected if isinstance(expected, (str, int, bool)) else None
    if question_is_string:
        criteria = item.get("criteria")
        instructions = None
    else:
        criteria = question.get("criteria", item.get("criteria"))
        instructions = question.get("instructions")
    if not question_is_string and instructions is None:
        instructions = ""
    if question_is_string:
        question_text = question
    else:
        question_parts = [str(instructions or "")]
        if criteria is not None:
            question_parts.append(json.dumps(criteria, ensure_ascii=False, sort_keys=True, default=str))
        elif item.get("labels") is not None:
            question_parts.append(json.dumps(item.get("labels"), ensure_ascii=False, sort_keys=True, default=str))
        question_text = "\n".join(question_parts)
    return DecisionSample(
        id=str(item.get("id") or f"item-{fallback_index}"),
        state=item.get("state"),
        question=question_text,
        type=qtype,  # type: ignore[arg-type]
        criteria=criteria,
        hard_label=hard_label,
        slice="general_reasoning_nli",
        source=str(item.get("source") or "sealed-proxy"),
    )


def _load_decision_jsonl(path: Path) -> list[DecisionSample]:
    samples: list[DecisionSample] = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row.get("question"), str) and "type" in row:
                samples.append(DecisionSample.model_validate(row))
            else:
                samples.append(_item_to_decision_sample(row, fallback_index=index))
    return samples


def _extra_exclude_samples(paths: Iterable[str | Path] | None) -> list[DecisionSample]:
    samples: list[DecisionSample] = []
    for raw_path in paths or []:
        path = Path(raw_path)
        files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        for file_path in files:
            samples.extend(_load_decision_jsonl(file_path))
    return samples


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")


def build_sealed_proxy(
    output_path: str | Path,
    *,
    per_family: int = 60,
    seed: int = 2026,
    jevbench_dir: str | Path = DEFAULT_JEVBENCH_DIR,
    extra_exclude_paths: Iterable[str | Path] | None = None,
    load_dataset_fn: LoadDatasetFn | None = None,
) -> dict[str, Any]:
    output = Path(output_path)
    built_items: list[dict[str, Any]] = []
    family_stats: dict[str, dict[str, int]] = {}
    for family_index, (family, builder) in enumerate(BUILDERS.items()):
        family_items = builder(per_family, seed + family_index * 1009, load_dataset_fn)
        family_stats[family] = {"requested": per_family, "built": len(family_items)}
        built_items.extend(family_items)

    eval_samples = [
        _item_to_decision_sample(item, fallback_index=index)
        for index, item in enumerate(load_jevbench_items(Path(jevbench_dir)))
    ]
    eval_samples.extend(_extra_exclude_samples(extra_exclude_paths))
    candidate_samples = [
        _item_to_decision_sample(item, fallback_index=index)
        for index, item in enumerate(built_items)
    ]
    kept_samples, dropped_ids = filter_benchmark_leakage(
        candidate_samples, eval_samples, ngram=5, jaccard_threshold=0.7
    )
    kept_ids = {sample.id for sample in kept_samples}
    kept_items = [item for item in built_items if item["id"] in kept_ids]

    counters: Counter[str] = Counter()
    final_items: list[dict[str, Any]] = []
    for item in kept_items:
        family = str(item["family"])
        reindexed = dict(item)
        reindexed["id"] = f"sp-{family}-{counters[family]:04d}"
        counters[family] += 1
        final_items.append(reindexed)

    verification_samples = [
        _item_to_decision_sample(item, fallback_index=index)
        for index, item in enumerate(final_items)
    ]
    _, verification_dropped = filter_benchmark_leakage(
        verification_samples, eval_samples, ngram=5, jaccard_threshold=0.7
    )
    if verification_dropped:
        raise RuntimeError(
            "sealed proxy leakage verification failed for ids: " + ",".join(verification_dropped)
        )

    _write_jsonl(output, final_items)
    sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    counts = Counter(str(item["family"]) for item in final_items)
    dropped_by_family: dict[str, int] = defaultdict(int)
    dropped_lookup = {item["id"]: str(item["family"]) for item in built_items}
    for dropped_id in dropped_ids:
        dropped_by_family[dropped_lookup.get(dropped_id, "unknown")] += 1
    for family in SEALED_FAMILIES:
        stats = family_stats.setdefault(family, {"requested": per_family, "built": 0})
        stats["dropped_leakage"] = int(dropped_by_family.get(family, 0))
        stats["final"] = int(counts.get(family, 0))

    meta = {
        "version": "sealed-proxy-v1",
        "seed": seed,
        "per_family": per_family,
        "item_count": len(final_items),
        "counts": {family: int(counts.get(family, 0)) for family in SEALED_FAMILIES},
        "families": family_stats,
        "sha256": sha256,
        "jsonl_sha256": sha256,
        "leakage": {
            "ngram": 5,
            "jaccard_threshold": 0.7,
            "eval_sample_count": len(eval_samples),
            "candidate_count": len(built_items),
            "dropped_count": len(dropped_ids),
            "dropped_ids": sorted(dropped_ids),
            "post_filter_exact_or_near_duplicates": len(verification_dropped),
        },
    }
    meta_path = Path(str(output) + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def _risk_coverage(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    selected = [record for record in records if max(record["probs"]) >= threshold]
    n = len(selected)
    return {
        "coverage": n / len(records) if records else 0.0,
        "accuracy": sum(bool(record["correct"]) for record in selected) / n if n else None,
        "n": n,
    }


def _sealed_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "count": 0,
            "accuracy": None,
            "chance": None,
            "intelligence": None,
            "ece": None,
            "brier": None,
            "risk_coverage": {
                "conf>=0.7": {"coverage": 0.0, "accuracy": None, "n": 0},
                "conf>=0.9": {"coverage": 0.0, "accuracy": None, "n": 0},
            },
            "latency": latency_summary([]),
        }

    correct = [bool(record["correct"]) for record in records]
    accuracy = sum(correct) / len(correct)
    chance = sum(1.0 / max(2, int(record["num_options"])) for record in records) / len(records)
    intelligence = (
        max(0.0, (accuracy - chance) / (1.0 - chance)) * 100.0 if chance < 1.0 else 0.0
    )

    confidences = np.array([max(record["probs"]) for record in records], dtype=np.float64)
    correctness = np.array(correct, dtype=np.float64)
    n_bins = 15
    bin_ids = np.minimum((confidences * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        selected = bin_ids == bin_id
        if np.any(selected):
            ece += float(selected.mean()) * abs(
                float(correctness[selected].mean()) - float(confidences[selected].mean())
            )

    brier_values = []
    for record in records:
        expected_index = int(record["expected_index"])
        brier_values.append(
            sum(
                (probability - (1.0 if index == expected_index else 0.0)) ** 2
                for index, probability in enumerate(record["probs"])
            )
        )

    return {
        "count": len(records),
        "accuracy": accuracy,
        "chance": chance,
        "intelligence": intelligence,
        "ece": ece,
        "brier": sum(brier_values) / len(brier_values),
        "risk_coverage": {
            "conf>=0.7": _risk_coverage(records, 0.7),
            "conf>=0.9": _risk_coverage(records, 0.9),
        },
        "latency": latency_summary([record["latency_ms"] for record in records]),
    }


def compare_public_to_sealed(
    jevbench_report_path: str | Path,
    sealed_proxy_accuracy: float | None,
) -> dict[str, float]:
    report = json.loads(Path(jevbench_report_path).read_text(encoding="utf-8"))
    public_accuracy = (report.get("overall") or {}).get("accuracy", report.get("accuracy"))
    if public_accuracy is None:
        raise ValueError(f"public accuracy not found in {jevbench_report_path}")
    if sealed_proxy_accuracy is None:
        raise ValueError("sealed proxy accuracy is unavailable")
    public_accuracy = float(public_accuracy)
    sealed_proxy_accuracy = float(sealed_proxy_accuracy)
    return {
        "public_accuracy": public_accuracy,
        "sealed_proxy_accuracy": sealed_proxy_accuracy,
        "public_minus_sealed_gap_pp": 100.0 * (public_accuracy - sealed_proxy_accuracy),
    }


def run_sealed_proxy(
    client: Any,
    *,
    dataset: str | Path,
    model: str = "sav-0.8b",
    layout: str = "header",
    repeat_mode: str = "auto",
    limit: int | None = None,
    output: str | Path | None = None,
    compare_jevbench: str | Path | None = None,
) -> dict[str, Any]:
    items = load_sealed_proxy_items(dataset)
    if limit is not None:
        items = items[:limit]

    records: list[dict[str, Any]] = []
    errors = 0
    for item in items:
        payload, option_keys = _item_to_request(
            item, model=model, layout=layout, repeat_mode=repeat_mode
        )
        started = time.perf_counter()
        try:
            response = client.post("/v1/systemone", json=payload)
            latency_ms = (time.perf_counter() - started) * 1000.0
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
            answer = response.json()["answers"]["q"]
            probs = _extract_probs_from_answer(answer, item["question"]["type"], option_keys)
            pred_index = int(max(range(len(probs)), key=lambda index: probs[index]))
            expected_index = _expected_index(item, option_keys)
            error = None
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - started) * 1000.0
            errors += 1
            expected_index = _expected_index(item, option_keys)
            pred_index = -1
            probs = [1.0 / max(2, len(option_keys))] * max(2, len(option_keys))
            error = str(exc)
        records.append(
            {
                "id": item["id"],
                "family": item["family"],
                "type": item["question"]["type"],
                "num_options": len(option_keys),
                "expected_index": expected_index,
                "pred_index": pred_index,
                "correct": pred_index == expected_index,
                "probs": probs,
                "latency_ms": latency_ms,
                "error": error,
            }
        )

    families = sorted({str(item["family"]) for item in items})
    report = {
        "model": model,
        "layout": layout,
        "repeat_mode": repeat_mode,
        "dataset": str(dataset),
        "num_items": len(records),
        "errors": errors,
        "overall": _sealed_metrics(records),
        "by_family": {
            family: _sealed_metrics(
                [record for record in records if record["family"] == family]
            )
            for family in families
        },
        "records": records,
    }
    if compare_jevbench is not None:
        comparison = compare_public_to_sealed(compare_jevbench, report["overall"]["accuracy"])
        report["comparison"] = comparison
        report.update(comparison)

    if output is not None:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report


def format_sealed_proxy_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"### Sealed-Proxy OOD ({report['model']})",
        "| Family | Count | Acc | Chance | Intelligence | ECE | Brier | Cov@0.7 | Acc@0.7 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [("overall", report["overall"]), *sorted(report["by_family"].items())]
    for name, metrics in rows:
        if not metrics["count"]:
            continue
        risk = metrics["risk_coverage"]["conf>=0.7"]
        risk_accuracy = risk["accuracy"]
        risk_text = "n/a" if risk_accuracy is None else f"{risk_accuracy * 100:.2f}%"
        lines.append(
            f"| {name} | {metrics['count']} | {metrics['accuracy'] * 100:.2f}% | "
            f"{metrics['chance'] * 100:.2f}% | {metrics['intelligence']:.2f} | "
            f"{metrics['ece']:.4f} | {metrics['brier']:.4f} | "
            f"{risk['coverage'] * 100:.2f}% | {risk_text} |"
        )
    if "comparison" in report:
        lines.append(f"\nPublic-minus-sealed gap: {report['comparison']['public_minus_sealed_gap_pp']:.2f} pp")
    return "\n".join(lines)


def _build_command(args: argparse.Namespace) -> int:
    extra_paths = args.extra_exclude or None
    meta = build_sealed_proxy(
        args.output,
        per_family=args.per_family,
        seed=args.seed,
        jevbench_dir=args.jevbench_dir,
        extra_exclude_paths=extra_paths,
    )
    print(json.dumps({"output": str(args.output), "sha256": meta["sha256"], "items": meta["item_count"]}, sort_keys=True))
    return 0


def _eval_command(args: argparse.Namespace) -> int:
    output = Path(args.output) if args.output else None
    if args.backend == "torch":
        from fastapi.testclient import TestClient

        from sav.engine.torch_engine import TorchDecisionEngine
        from sav.server import create_app

        engine = TorchDecisionEngine(
            args.model,
            attention_mode=args.attention_mode,
            device=args.device,
            dtype=args.dtype,
            twice_max_tokens=args.twice_max_tokens,
            tta_rotations=args.tta_rotations,
            tta_gate_confidence=args.tta_gate_confidence,
        )
        try:
            with TestClient(create_app(engine)) as client:
                report = run_sealed_proxy(
                    client,
                    dataset=args.dataset,
                    model=Path(args.model).name,
                    layout=args.layout,
                    repeat_mode=args.repeat_mode,
                    limit=args.limit,
                    output=output,
                    compare_jevbench=args.compare_jevbench,
                )
        finally:
            engine.close()
    else:
        with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=60.0) as client:
            report = run_sealed_proxy(
                client,
                dataset=args.dataset,
                model=args.model,
                layout=args.layout,
                repeat_mode=args.repeat_mode,
                limit=args.limit,
                output=output,
                compare_jevbench=args.compare_jevbench,
            )
    print(format_sealed_proxy_markdown(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or evaluate the sealed-proxy OOD suite")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build frozen sealed-proxy JSONL")
    build_parser.add_argument("--output", type=Path, default=Path("var/eval/sealed_proxy_v1.jsonl"))
    build_parser.add_argument("--per-family", type=int, default=60)
    build_parser.add_argument("--seed", type=int, default=2026)
    build_parser.add_argument("--jevbench-dir", type=Path, default=DEFAULT_JEVBENCH_DIR)
    build_parser.add_argument("--extra-exclude", action="append", default=[])
    build_parser.set_defaults(func=_build_command)

    eval_parser = subparsers.add_parser("eval", help="Evaluate a model on sealed-proxy JSONL")
    eval_parser.add_argument("--dataset", type=Path, required=True)
    eval_parser.add_argument("--backend", choices=("torch", "http"), default="torch")
    eval_parser.add_argument("--model", required=True)
    eval_parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    eval_parser.add_argument("--attention-mode", choices=("causal", "bidirectional_prompt"), default="causal")
    eval_parser.add_argument("--device", default="cuda:0")
    eval_parser.add_argument("--dtype", default="bfloat16")
    eval_parser.add_argument("--layout", choices=("header", "decider"), default="header")
    eval_parser.add_argument("--repeat-mode", choices=("auto", "never", "always"), default="auto")
    eval_parser.add_argument("--twice-max-tokens", type=int, default=2048)
    eval_parser.add_argument("--tta-rotations", type=int, default=0)
    eval_parser.add_argument("--tta-gate-confidence", type=float, default=None)
    eval_parser.add_argument("--limit", type=int, default=None)
    eval_parser.add_argument("--output", default=None)
    eval_parser.add_argument("--compare-jevbench", default=None)
    eval_parser.set_defaults(func=_eval_command)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
