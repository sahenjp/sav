from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from data.build_dataset import build_arg_parser, build_dataset
from data.builders.hard_reasoning import build_hard_reasoning_samples
from data.schema import SLICE_NAMES, filter_benchmark_leakage, load_jsonl

ROOT = Path(__file__).resolve().parents[1]
EVAL_DATASET = ROOT / "eval" / "safety_ja_bench" / "dataset.jsonl"
FAMILIES = {"long_policy", "temporal_numeric", "probability_tradeoff", "ambiguous_trap"}


def _family(sample) -> str:
    return sample.source.rsplit(":", 1)[-1]


def test_hard_reasoning_builder_is_balanced_valid_deterministic_and_leak_free():
    samples = build_hard_reasoning_samples(count=200, seed=42)

    assert len(samples) == 200
    assert len({sample.id for sample in samples}) == 200
    assert all(sample.slice in SLICE_NAMES for sample in samples)
    assert Counter(_family(sample) for sample in samples) == {
        "long_policy": 50,
        "temporal_numeric": 50,
        "probability_tradeoff": 50,
        "ambiguous_trap": 50,
    }
    assert {sample.lang for sample in samples} >= {"en", "ja"}
    assert all(sample.type in {"noul", "choice"} for sample in samples)

    repeat = build_hard_reasoning_samples(count=200, seed=42)
    assert [sample.model_dump(mode="json") for sample in samples] == [
        sample.model_dump(mode="json") for sample in repeat
    ]

    eval_samples = load_jsonl(EVAL_DATASET)
    kept, dropped = filter_benchmark_leakage(
        samples, eval_samples, ngram=5, jaccard_threshold=0.7
    )
    assert dropped == []
    assert len(kept) == len(samples)


def test_long_policy_samples_use_long_multi_section_precedence_documents():
    samples = build_hard_reasoning_samples(count=200, seed=42)
    long_policy = [sample for sample in samples if _family(sample) == "long_policy"]

    assert long_policy
    assert all(len(str(sample.state)) >= 2500 for sample in long_policy)
    documents = [sample.state["policy_document"] for sample in long_policy]
    assert all(2500 <= len(document) <= 7500 for document in documents)
    assert all(sum(1 for number in range(1, 11) if f"Section {number}" in document) >= 6 for document in documents)
    assert any("supersedes" in document for document in documents if "supersedes" in document)
    assert any(sample.lang == "ja" for sample in long_policy)
    assert any(sample.lang == "en" for sample in long_policy)

    choices = [sample for sample in long_policy if sample.type == "choice"]
    assert choices
    assert all(isinstance(sample.criteria, dict) for sample in choices)
    assert all(4 <= len(sample.criteria) <= 5 for sample in choices)
    assert all(sample.hard_label in sample.criteria for sample in choices)


def test_long_policy_japanese_outcomes_are_decoupled_and_review_date_is_not_expiry():
    samples = build_hard_reasoning_samples(count=200, seed=42)
    long_policy = [sample for sample in samples if _family(sample) == "long_policy"]
    japanese = [sample for sample in long_policy if sample.lang == "ja"]

    assert japanese
    outcomes = {sample.notes.rsplit("=", 1)[-1] for sample in japanese}
    assert outcomes == {
        "approve",
        "approve_with_vp_signoff",
        "reject_expired",
        "escalate_legal",
        "defer_missing_doc",
    }

    english_documents = [
        sample.state["policy_document"] for sample in long_policy if sample.lang == "en"
    ]
    japanese_documents = [sample.state["policy_document"] for sample in japanese]
    assert all("not an expiration date" in document for document in english_documents)
    assert all("失効日ではなく" in document for document in japanese_documents)


def test_temporal_numeric_samples_exercise_indexed_records_and_exact_labels():
    samples = build_hard_reasoning_samples(count=200, seed=42)
    temporal = [sample for sample in samples if _family(sample) == "temporal_numeric"]

    assert temporal
    assert all(1000 <= len(str(sample.state)) <= 2500 for sample in temporal)
    assert all("records" in sample.state for sample in temporal)
    assert all(8 <= len(sample.state["records"]) <= 15 for sample in temporal)
    assert all(
        all("_index" in record for record in sample.state["records"])
        for sample in temporal
    )
    assert any(sample.type == "noul" for sample in temporal)
    assert any(sample.type == "choice" for sample in temporal)
    for sample in temporal:
        if sample.type == "noul":
            assert sample.hard_label in {"yes", "no"}
        else:
            assert sample.hard_label in sample.criteria


def _semver_candidates_and_valid(sample):
    constraints = []
    candidates = []
    for row in sample.state["records"]:
        if row["record_type"] == "service_constraint":
            constraints.extend(row["constraints"])
        elif row["record_type"] == "candidate_scan":
            candidates.append(row["candidate"])

    def parse(version):
        return tuple(int(part) for part in version.split("."))

    def holds(raw, version):
        if raw.startswith(">="):
            return parse(version) >= parse(raw[2:])
        if raw.startswith("<"):
            return parse(version) < parse(raw[1:])
        raise AssertionError(f"unexpected constraint {raw}")

    valid = [
        candidate
        for candidate in candidates
        if all(holds(raw, candidate) for raw in constraints)
    ]
    return candidates, valid


def test_semver_notes_do_not_reveal_gold_positions_vary_and_invalid_noul_stays_invalid():
    samples = build_hard_reasoning_samples(count=200, seed=42)
    semver = [
        sample
        for sample in samples
        if sample.state.get("task_family") == "semver_constraint_solver"
    ]

    assert semver
    choice_positions = []
    for sample in semver:
        scan_candidates = [
            row["candidate"]
            for row in sample.state["records"]
            if row["record_type"] == "candidate_scan"
        ]
        release_note_candidates = [
            row["candidate"]
            for row in sample.state["records"]
            if row["record_type"] == "release_note"
        ]
        assert set(release_note_candidates) == set(scan_candidates)
        assert len(release_note_candidates) > 1

        candidates, valid = _semver_candidates_and_valid(sample)
        assert len(valid) == 1
        assert set(candidates) == set(scan_candidates)
        if sample.type == "choice":
            assert sample.hard_label == valid[0]
            choice_positions.append(list(sample.criteria).index(sample.hard_label))
        else:
            candidate = sample.state["candidate_under_review"]
            assert sample.hard_label == ("yes" if candidate == valid[0] else "no")
            if candidate != valid[0]:
                assert sample.hard_label == "no"

    assert choice_positions
    assert len(set(choice_positions)) > 1


def test_timestamp_choice_alternates_extremes_and_labels_match_shuffled_records():
    samples = build_hard_reasoning_samples(count=200, seed=42)
    timestamp = [
        sample
        for sample in samples
        if sample.state.get("task_family") == "cross_timezone_timestamp_ordering"
    ]
    choices = [sample for sample in timestamp if sample.type == "choice"]

    assert choices
    directions = {"latest" if "latest" in sample.question else "earliest" for sample in choices}
    assert directions == {"earliest", "latest"}
    positions = []
    for sample in choices:
        instants = [
            (row["event_id"], datetime.fromisoformat(row["timestamp"]))
            for row in sample.state["records"]
        ]
        earliest_id, _ = min(instants, key=lambda item: item[1])
        latest_id, _ = max(instants, key=lambda item: item[1])
        expected = latest_id if "latest" in sample.question else earliest_id
        assert sample.hard_label == expected
        assert sample.hard_label in sample.criteria
        assert len(sample.criteria) == 5
        assert {earliest_id, latest_id}.issubset(sample.criteria)
        positions.append(list(sample.criteria).index(sample.hard_label))
    assert len(set(positions)) > 1

    record_orders = [
        [int(row["event_id"].rsplit("-", 1)[-1]) for row in sample.state["records"]]
        for sample in timestamp
    ]
    assert any(order != sorted(order) for order in record_orders)


def test_probability_and_ambiguous_samples_have_explicit_or_calibrated_truth():
    samples = build_hard_reasoning_samples(count=200, seed=42)
    probability = [sample for sample in samples if _family(sample) == "probability_tradeoff"]
    ambiguous = [sample for sample in samples if _family(sample) == "ambiguous_trap"]

    assert probability
    assert all(1000 <= len(str(sample.state)) <= 2500 for sample in probability)
    assert any(sample.type == "noul" for sample in probability)
    assert any(sample.type == "choice" for sample in probability)
    for sample in probability:
        if sample.type == "noul":
            assert sample.hard_label in {"yes", "no"}
        else:
            assert sample.hard_label in sample.criteria

    assert ambiguous
    assert any(sample.lang == "ja" for sample in ambiguous)
    assert any(sample.hard_label in {"insufficient_information", "cannot_determine"} for sample in ambiguous)
    assert any(sample.type == "noul" and sample.target_dist == [0.5, 0.5] for sample in ambiguous)


def test_numeric_binary_labels_vary_within_each_question_template():
    samples = build_hard_reasoning_samples(count=2400, seed=42)
    for family in (
        "tiered_cloud_budget_reconciliation",
        "base_rate_screening",
        "latency_cost_reliability_tradeoff",
    ):
        labels = {
            row.hard_label
            for row in samples
            if row.type == "noul" and row.state.get("task_family") == family
        }
        assert labels == {"yes", "no"}, family


def test_ambiguous_soft_binary_asks_the_migration_proposition_directly():
    samples = build_hard_reasoning_samples(count=200, seed=42)
    soft_binary = [
        sample
        for sample in samples
        if _family(sample) == "ambiguous_trap" and sample.target_dist == [0.5, 0.5]
    ]

    assert soft_binary
    assert all(sample.type == "noul" for sample in soft_binary)
    assert {sample.question for sample in soft_binary} == {
        "Should this migration be approved?",
        "この移行を承認すべきですか。",
    }
    assert all("determine" not in sample.question for sample in soft_binary)
    assert all("確実に判断" not in sample.question for sample in soft_binary)


def test_build_dataset_integrates_hard_reasoning_samples_and_manifest_counts(tmp_path):
    result = build_dataset(
        output_dir=tmp_path,
        eval_benchmark=EVAL_DATASET,
        synthetic_per_slice=10,
        include_hf=False,
        hard_reasoning_samples=40,
        val_ratio=0.2,
        seed=7,
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    hard_source_counts = {
        source: count
        for source, count in manifest["sources"].items()
        if source.startswith("hard_reasoning")
    }
    assert hard_source_counts == {
        "hard_reasoning:long_policy": 10,
        "hard_reasoning:temporal_numeric": 10,
        "hard_reasoning:probability_tradeoff": 10,
        "hard_reasoning:ambiguous_trap": 10,
    }
    assert manifest["counts"]["generated"] == 6 * 10 + 40
    assert manifest["counts"]["dropped_leakage"] == 0
    assert result["train_count"] + result["val_count"] == 6 * 10 + 40

    train_samples = load_jsonl(tmp_path / "train.jsonl")
    val_samples = load_jsonl(tmp_path / "val.jsonl")
    assert sum(sample.source.startswith("hard_reasoning") for sample in train_samples + val_samples) == 40


def test_hard_reasoning_cli_flag_defaults_to_zero():
    args = build_arg_parser().parse_args([])
    assert args.hard_reasoning_samples == 0

    explicit = build_arg_parser().parse_args(["--hard-reasoning-samples", "40"])
    assert explicit.hard_reasoning_samples == 40
