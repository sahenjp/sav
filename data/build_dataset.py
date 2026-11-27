"""Assemble leak-checked, stratified System-1 training and validation datasets."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from data.builders.hard_reasoning import build_hard_reasoning_samples
from data.builders.hf_sources import load_hf_sources
from data.builders.synthetic_slices import generate_synthetic_dataset
from data.schema import (
    DecisionSample,
    _char_ngrams,
    _jaccard,
    _normalized_pair,
    _normalized_text,
    _word_ngrams,
    filter_benchmark_leakage,
    save_jsonl,
)

DEFAULT_OUTPUT_DIR = "data/processed"
DEFAULT_EVAL_BENCHMARK = "eval/safety_ja_bench/dataset.jsonl"

logger = logging.getLogger(__name__)


def _normalize_component(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _normalized_key(sample: DecisionSample) -> tuple[str, str, str]:
    return (
        _normalize_component(sample.state),
        _normalize_component(sample.question),
        sample.type,
    )


def _deduplicate(samples: list[DecisionSample]) -> tuple[list[DecisionSample], list[str]]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[DecisionSample] = []
    duplicate_ids: list[str] = []
    for sample in samples:
        key = _normalized_key(sample)
        if key in seen:
            duplicate_ids.append(sample.id)
            continue
        seen.add(key)
        unique.append(sample)
    return unique, duplicate_ids


def _stratified_split(
    samples: list[DecisionSample], val_ratio: float, seed: int
) -> tuple[list[DecisionSample], list[DecisionSample]]:
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be in the interval [0, 1)")

    groups: dict[tuple[str, str], list[DecisionSample]] = defaultdict(list)
    ambiguous_cases: dict[tuple[str, str], dict[tuple[str, str], list[DecisionSample]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for sample in samples:
        stratum = (sample.slice, sample.type)
        if sample.source == "hard_reasoning:ambiguous_trap":
            scenario = re.sub(r"AT-\d+", "AT", sample.state["scenario"])
            ambiguous_cases[stratum][(scenario, sample.question)].append(sample)
        else:
            groups[stratum].append(sample)

    rng = random.Random(seed)
    train: list[DecisionSample] = []
    val: list[DecisionSample] = []
    for key in sorted(groups):
        group = list(groups[key])
        rng.shuffle(group)
        if len(group) < 2 or val_ratio == 0:
            val_count = 0
        else:
            val_count = max(1, round(len(group) * val_ratio))
            val_count = min(val_count, len(group) - 1)
        val.extend(group[:val_count])
        train.extend(group[val_count:])

    # Case serials vary between otherwise identical scenarios. Keep each such prompt together.
    for stratum in sorted(ambiguous_cases):
        cases = list(ambiguous_cases[stratum].values())
        rng.shuffle(cases)
        remaining = round(sum(map(len, cases)) * val_ratio)
        train.extend(cases.pop())
        for case in cases:
            if len(case) <= remaining:
                val.extend(case)
                remaining -= len(case)
            else:
                train.extend(case)

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _nested_counts(
    train: list[DecisionSample], val: list[DecisionSample]
) -> dict[str, dict[str, int]]:
    combined = train + val
    result: dict[str, dict[str, int]] = {}
    train_ids = {id(sample) for sample in train}
    for slice_name in sorted({sample.slice for sample in combined}):
        slice_samples = [sample for sample in combined if sample.slice == slice_name]
        result[slice_name] = {
            "total": len(slice_samples),
            "train": sum(id(sample) in train_ids for sample in slice_samples),
            "val": sum(id(sample) not in train_ids for sample in slice_samples),
            "hard_negatives": sum(sample.is_hard_negative for sample in slice_samples),
        }
    return result


def _assert_zero_benchmark_leakage(
    samples: list[DecisionSample],
    eval_samples: list[DecisionSample],
    *,
    ngram: int,
    jaccard_threshold: float,
) -> None:
    eval_pairs = {_normalized_pair(sample) for sample in eval_samples}
    eval_ngrams = []
    for eval_sample in eval_samples:
        eval_text = _normalized_text(eval_sample)
        eval_ngrams.append((_char_ngrams(eval_text, ngram), _word_ngrams(eval_text, ngram)))

    for sample in samples:
        if _normalized_pair(sample) in eval_pairs:
            raise AssertionError(f"benchmark leakage remains in {sample.id}")
        sample_text = _normalized_text(sample)
        sample_chars = _char_ngrams(sample_text, ngram)
        sample_words = _word_ngrams(sample_text, ngram)
        for eval_chars, eval_words in eval_ngrams:
            similarity = max(
                _jaccard(sample_chars, eval_chars),
                _jaccard(sample_words, eval_words),
            )
            if similarity >= jaccard_threshold:
                raise AssertionError(f"near-benchmark leakage remains in {sample.id}")


def _counter_dict(samples: list[DecisionSample], attr: str) -> dict[str, int]:
    counts = Counter(str(getattr(sample, attr)) for sample in samples)
    return dict(sorted(counts.items()))


def _resolve_eval_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    project_relative = Path(__file__).resolve().parents[1] / candidate
    return project_relative if project_relative.exists() else candidate


def _as_label_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _sanitize_criteria(value: Any) -> list[str] | dict[str, str | None] | None:
    if isinstance(value, dict):
        return {str(key): (None if item is None else str(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [str(item) for item in value]
    return None


def _jevbench_type(value: Any, labels: list[Any]) -> str:
    if value in {"noul", "choice", "score"}:
        return str(value)
    if len(labels) == 2 and {str(label).casefold() for label in labels} <= {
        "yes",
        "no",
        "true",
        "false",
    }:
        return "noul"
    return "choice"


def _convert_jevbench_item(item: dict[str, Any], path: Path, line_number: int) -> DecisionSample:
    """Convert public JevBench JSONL shape into the schema used by leakage checks."""

    question_obj = item.get("question", {})
    if isinstance(question_obj, dict):
        question = str(
            question_obj.get("instructions")
            or question_obj.get("question")
            or question_obj.get("prompt")
            or ""
        ).strip()
        raw_type = question_obj.get("type")
        criteria = _sanitize_criteria(question_obj.get("criteria"))
    else:
        question = str(question_obj or "").strip()
        raw_type = None
        criteria = None
    labels = item.get("labels") if isinstance(item.get("labels"), list) else []
    sample_type = _jevbench_type(raw_type, labels)
    expected = item.get("expected")
    if sample_type == "noul":
        normalized = str(expected).strip().casefold()
        if normalized in {"true", "yes", "1"}:
            expected = "yes"
        elif normalized in {"false", "no", "0"}:
            expected = "no"
        elif not isinstance(expected, bool):
            sample_type = "choice"
    if sample_type == "choice" and criteria is None and labels:
        criteria = {str(label): str(label) for label in labels}
    if not question:
        question = "Benchmark decision question."

    return DecisionSample(
        id=str(item.get("id") or f"{path.stem}-{line_number}"),
        state=item.get("state", ""),
        question=question,
        type=sample_type,  # type: ignore[arg-type]
        criteria=criteria,
        hard_label=expected,
        slice="general_reasoning_nli",
        lang="en",
        source=f"benchmark:{path.name}",
        notes=f"converted external benchmark item {path}:{line_number}",
    )


def load_benchmark_samples(path: str | Path) -> list[DecisionSample]:
    """Load either native ``DecisionSample`` JSONL or public JevBench-format JSONL."""

    benchmark_path = Path(path)
    samples: list[DecisionSample] = []
    with benchmark_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                native_sample = DecisionSample.model_validate_json(line)
            except (TypeError, ValueError):
                native_sample = None
            if native_sample is not None:
                samples.append(native_sample)
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise TypeError("benchmark line is not a JSON object")
                samples.append(_convert_jevbench_item(item, benchmark_path, line_number))
            except Exception as exc:
                raise ValueError(
                    f"{benchmark_path}:{line_number}: unsupported benchmark item"
                ) from exc
    return samples


def _resolve_eval_paths(
    eval_benchmark: str | Path | Sequence[str | Path],
    jevbench_dir: str | Path | None = None,
) -> list[Path]:
    if isinstance(eval_benchmark, (str, Path)):
        raw_paths: list[str | Path] = [eval_benchmark]
    else:
        raw_paths = list(eval_benchmark)
    if jevbench_dir is not None:
        directory = _resolve_eval_path(jevbench_dir)
        for name in ("easy.jsonl", "original.jsonl", "hard.jsonl"):
            candidate = directory / name
            if not candidate.exists():
                raise FileNotFoundError(f"JevBench public benchmark file missing: {candidate}")
            raw_paths.append(candidate)
    paths: list[Path] = []
    for raw_path in raw_paths:
        resolved = _resolve_eval_path(raw_path)
        if resolved not in paths:
            paths.append(resolved)
    if not paths:
        raise ValueError("at least one eval benchmark path is required")
    return paths


def build_dataset(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    eval_benchmark: str | Path | Sequence[str | Path] = DEFAULT_EVAL_BENCHMARK,
    synthetic_per_slice: int = 400,
    include_hf: bool = False,
    hf_per_source: int = 400,
    val_ratio: float = 0.1,
    seed: int = 42,
    jevbench_dir: str | Path | None = None,
    hard_reasoning_samples: int = 0,
) -> dict[str, Any]:
    """Build train/validation JSONL files and return their manifest statistics."""

    if synthetic_per_slice <= 0:
        raise ValueError("synthetic_per_slice must be positive")
    if hf_per_source <= 0:
        raise ValueError("hf_per_source must be positive")
    if hard_reasoning_samples < 0:
        raise ValueError("hard_reasoning_samples must be non-negative")

    eval_paths = _resolve_eval_paths(eval_benchmark, jevbench_dir=jevbench_dir)
    eval_samples = [
        sample for eval_path in eval_paths for sample in load_benchmark_samples(eval_path)
    ]

    samples = generate_synthetic_dataset(per_slice=synthetic_per_slice, seed=seed)
    if hard_reasoning_samples > 0:
        samples.extend(
            build_hard_reasoning_samples(count=hard_reasoning_samples, seed=seed + 7777)
        )
    hf_stats: dict[str, dict[str, Any]] = {}
    if include_hf:
        hf_samples, hf_stats = load_hf_sources(max_samples_per_source=hf_per_source, seed=seed)
        samples.extend(hf_samples)

    unique_samples, duplicate_ids = _deduplicate(samples)
    leak_free, dropped_leakage_ids = filter_benchmark_leakage(
        unique_samples,
        eval_samples,
        ngram=5,
        jaccard_threshold=0.7,
    )
    _assert_zero_benchmark_leakage(
        leak_free,
        eval_samples,
        ngram=5,
        jaccard_threshold=0.7,
    )

    train_samples, val_samples = _stratified_split(leak_free, val_ratio, seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    train_path = output_path / "train.jsonl"
    val_path = output_path / "val.jsonl"
    manifest_path = output_path / "manifest.json"
    save_jsonl(train_path, train_samples)
    save_jsonl(val_path, val_samples)

    combined = train_samples + val_samples
    hard_negative_by_slice = Counter(sample.slice for sample in combined if sample.is_hard_negative)
    manifest: dict[str, Any] = {
        "seed": seed,
        "parameters": {
            "synthetic_per_slice": synthetic_per_slice,
            "hard_reasoning_samples": hard_reasoning_samples,
            "include_hf": include_hf,
            "hf_per_source": hf_per_source,
            "val_ratio": val_ratio,
            "eval_benchmark": str(eval_paths[0]),
            "eval_benchmarks": [str(eval_path) for eval_path in eval_paths],
            "leakage_ngram": 5,
            "leakage_jaccard_threshold": 0.7,
        },
        "counts": {
            "generated": len(samples),
            "after_dedupe": len(unique_samples),
            "train": len(train_samples),
            "val": len(val_samples),
            "total": len(combined),
            "hard_negatives": sum(sample.is_hard_negative for sample in combined),
            "dropped_duplicates": len(duplicate_ids),
            "dropped_leakage": len(dropped_leakage_ids),
        },
        "slices": _nested_counts(train_samples, val_samples),
        "types": _counter_dict(combined, "type"),
        "languages": _counter_dict(combined, "lang"),
        "sources": _counter_dict(combined, "source"),
        "hard_negatives": {
            "total": sum(sample.is_hard_negative for sample in combined),
            "by_slice": dict(sorted(hard_negative_by_slice.items())),
        },
        "dropped_duplicate_ids": duplicate_ids,
        "dropped_leakage_ids": dropped_leakage_ids,
        "hf_stats": hf_stats,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "train_path": train_path,
        "val_path": val_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build leak-checked System-1 datasets")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--eval-benchmark", nargs="+", default=[DEFAULT_EVAL_BENCHMARK])
    parser.add_argument("--jevbench-dir", default=None)
    parser.add_argument("--synthetic-per-slice", type=int, default=400)
    parser.add_argument("--hard-reasoning-samples", type=int, default=0)
    parser.add_argument("--include-hf", action="store_true")
    parser.add_argument("--hf-per-source", type=int, default=400)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(levelname)s:%(name)s:%(message)s"
    )
    args = build_arg_parser().parse_args(argv)
    result = build_dataset(
        output_dir=args.output_dir,
        eval_benchmark=args.eval_benchmark,
        synthetic_per_slice=args.synthetic_per_slice,
        include_hf=args.include_hf,
        hf_per_source=args.hf_per_source,
        val_ratio=args.val_ratio,
        seed=args.seed,
        jevbench_dir=args.jevbench_dir,
        hard_reasoning_samples=args.hard_reasoning_samples,
    )
    print(
        json.dumps(
            {
                "train_count": result["train_count"],
                "val_count": result["val_count"],
                "manifest_path": str(result["manifest_path"]),
                "dropped_leakage": result["manifest"]["counts"]["dropped_leakage"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
