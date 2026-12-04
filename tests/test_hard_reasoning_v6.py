from __future__ import annotations

import gzip
import json
from collections import Counter
from datetime import date, datetime, timedelta
from fractions import Fraction
from pathlib import Path

from data.builders.hard_reasoning_v6 import (
    _business_add,
    _formal_logic_case,
    _long_policy_case,
    _numeric_case,
    _policy_rule,
    _roster_case,
    _timezone_case,
    _violation_count,
    _warranty_case,
    build_v6_samples,
    load_contract_nli_train,
    load_logiqa_train,
    load_proofwriter_train,
    main,
)
from data.schema import DecisionSample, filter_benchmark_leakage, load_jsonl
from sav.layout import render_question, render_state
from train.dataset import hard_label_index, sample_to_request


def _small_samples() -> list[DecisionSample]:
    return build_v6_samples(
        seed=2026,
        n_temporal=80,
        n_roster=80,
        n_warranty=70,
        n_numeric=90,
        n_long_policy=50,
        n_formal_logic=96,
    )


def test_build_v6_samples_are_valid_unique_and_deterministic():
    samples = _small_samples()
    repeat = _small_samples()

    assert len(samples) == 80 + 80 + 70 + 90 + 50 + 96
    assert len({sample.id for sample in samples}) == len(samples)
    assert all(isinstance(sample, DecisionSample) for sample in samples)
    assert [sample.model_dump(mode="json") for sample in samples] == [
        sample.model_dump(mode="json") for sample in repeat
    ]
    assert Counter(sample.source for sample in samples) == {
        "v6:temporal_timezone": 80,
        "v6:shift_roster": 80,
        "v6:warranty_deadline": 70,
        "v6:numeric_bayes_ev": 90,
        "v6:long_policy_amendment": 50,
        "v6:formal_logic_deduction": 96,
    }


def test_roster_score_labels_are_exact_and_balanced():
    rows = [_roster_case(case) for case in range(160)]
    scores = [row for row in rows if row.type == "score"]
    nouls = [row for row in rows if row.type == "noul"]

    assert Counter(row.hard_label for row in scores) == {0: 20, 1: 20, 2: 20, 3: 20}
    assert Counter(row.hard_label for row in nouls) == {"yes": 40, "no": 40}
    for row in scores:
        assert row.criteria == {
            "0": "none",
            "1": "one",
            "2": "two",
            "3": "three or more",
        }
        shifts = [
            {
                **item,
                "start": datetime.fromisoformat(item["start"]),
                "end": datetime.fromisoformat(item["end"]),
            }
            for item in row.state["roster_utc"]
        ]
        count, _ = _violation_count(shifts, row.state["rulebook"])
        assert row.hard_label == min(count, 3)


def test_every_v6_generator_hard_label_matches_training_option_keys():
    samples = _small_samples()

    assert {sample.source for sample in samples} == {
        "v6:temporal_timezone",
        "v6:shift_roster",
        "v6:warranty_deadline",
        "v6:numeric_bayes_ev",
        "v6:long_policy_amendment",
        "v6:formal_logic_deduction",
    }
    for sample in samples:
        request = sample_to_request(sample)
        _question_text, _option_texts, option_keys, _score_values = render_question(
            request.questions["q"]
        )
        hard_index = hard_label_index(sample, option_keys)
        assert hard_index is not None
        assert 0 <= hard_index < len(option_keys)


def test_timezone_samples_have_exact_instants_and_balanced_binary_labels():
    rows = [_timezone_case(case) for case in range(80)]
    nouls = [row for row in rows if row.type == "noul"]
    choices = [row for row in rows if row.type == "choice"]

    assert Counter(row.hard_label for row in nouls) == {"yes": 20, "no": 20}
    assert {row.hard_label for row in choices} >= {"within_window", "early"}
    assert any(row.state["calendar_properties"]["utc_offset_changes"] for row in rows)
    assert any(row.state["calendar_properties"]["crosses_utc_date"] for row in rows)
    assert len({row.state["timezone"] for row in rows}) >= 6
    assert any(row.state["base_order"]["tolerance_minutes"] >= 60 for row in rows)
    for row in rows:
        actual = datetime.fromisoformat(row.state["actual_event"]["local_time"])
        utc = datetime.fromisoformat(row.state["actual_event"]["utc_time"])
        assert actual.timestamp() == utc.timestamp()
        if row.type == "choice":
            assert row.hard_label in row.criteria


def test_numeric_bayes_and_ev_spot_checks_are_exact():
    bayes = _numeric_case(1)
    assert bayes.type == "choice"
    assert bayes.hard_label in bayes.criteria
    prevalence = float(Fraction(bayes.state["screening"]["population_prevalence"]))
    assert 0 < prevalence < 0.01

    ev_rows = [_numeric_case(case) for case in range(2, 90, 3)]
    assert Counter(row.hard_label for row in ev_rows) == {"yes": 15, "no": 15}
    first = ev_rows[0]
    benefit = float(first.state["proposal"]["success_benefit"])
    probability = float(first.state["proposal"]["success_probability"])
    cost = float(first.state["proposal"]["certain_cost"])
    cap = float(first.state["proposal"]["risk_cap"])
    expected = "yes" if benefit * probability - cost > 0 and cost <= cap else "no"
    assert first.hard_label == expected


def test_bayes_rows_never_leak_exact_posterior_into_state():
    for case in range(1, 90, 3):
        sample = _numeric_case(case)
        assert sample.type == "choice"
        assert sample.state["task_family"] == "bayes_base_rate"

        rendered = render_state(sample.state)
        assert "exact_posterior_fraction" not in rendered
        screening = sample.state["screening"]
        prevalence = Fraction(screening["population_prevalence"])
        sensitivity = Fraction(screening["sensitivity_given_condition"])
        false_positive = Fraction(screening["false_positive_rate_given_no_condition"])
        numerator = sensitivity * prevalence
        posterior = numerator / (numerator + false_positive * (1 - prevalence))
        # the raw exact posterior fraction must not appear in state or its rendering
        assert str(posterior) not in rendered
        assert str(posterior) not in str(sample.state)
        # the exact posterior stays in trainer-facing notes only
        assert f"posterior={posterior}" in sample.notes
        # the hard label is the exact posterior rounded to 0.1 percentage point
        assert sample.hard_label == f"{round(float(posterior * 100), 1)}%"
        assert sample.hard_label in sample.criteria


def _warranty_deadline(sample: DecisionSample) -> tuple[date, date]:
    """Independently recompute (final_deadline, report_date) from the certificate."""
    certificate = sample.state["certificate"]
    purchase = date.fromisoformat(certificate["purchase_date"])
    months = certificate["base_term_months"] + certificate["extension_rider_months"]
    end_year = purchase.year + (purchase.month - 1 + months) // 12
    end_month = (purchase.month - 1 + months) % 12 + 1
    end_day = min(purchase.day, (date(end_year, end_month % 12 + 1, 1) - timedelta(days=1)).day)
    base_expiry = date(end_year, end_month, end_day)
    holidays = {date.fromisoformat(day) for day in sample.state["corporate_holidays"]}
    if base_expiry.weekday() >= 5 or base_expiry in holidays:
        expiry = _business_add(base_expiry, 1, holidays)
    else:
        expiry = base_expiry
    final_deadline = _business_add(expiry, certificate["grace_business_days"], holidays)
    report = date.fromisoformat(sample.state["claim"]["report_date"])
    return final_deadline, report


def test_warranty_rows_carry_precedence_rule_and_exclusion_beats_late():
    exclusion_and_late = []
    late_without_exclusion = []
    for case in range(140):
        sample = _warranty_case(case)
        certificate = sample.state["certificate"]
        assert "precedence_rule" in certificate
        assert "exclusion" in certificate["precedence_rule"].lower()
        if sample.type != "choice":
            continue
        final_deadline, report = _warranty_deadline(sample)
        exclusion = case % 7 == 6
        late = report > final_deadline
        if exclusion and late:
            exclusion_and_late.append(sample)
        elif late:
            late_without_exclusion.append(sample)

    assert exclusion_and_late, "no choice row is both excluded and late"
    for sample in exclusion_and_late:
        assert sample.state["certificate"]["damage_type"] == "accidental immersion"
        # the exclusion denial wins even though the claim is also late
        assert sample.hard_label == "denied_exclusion"
        assert sample.hard_label in sample.criteria

    assert late_without_exclusion, "no choice row is late without an exclusion"
    for sample in late_without_exclusion:
        assert sample.hard_label == "denied_late"


def test_long_policy_rows_are_long_amended_and_exactly_balanced():
    samples = build_v6_samples(
        n_temporal=0,
        n_roster=0,
        n_warranty=0,
        n_numeric=0,
        n_long_policy=50,
        n_formal_logic=0,
    )
    rows = [row for row in samples if row.source == "v6:long_policy_amendment"]
    nouls = [row for row in rows if row.type == "noul"]
    choices = [row for row in rows if row.type == "choice"]

    assert all(len(row.state["policy_document"]) >= 6000 for row in rows)
    assert all("Amendment 2025-10-15" in row.state["policy_document"] for row in rows)
    assert all("Service Bulletin 2025-12-05" in row.state["policy_document"] for row in rows)
    assert all(sum(f"Section {number}" in row.state["policy_document"] for number in range(1, 13)) >= 12 for row in rows)
    assert Counter(row.hard_label for row in nouls) == {"yes": 13, "no": 12}
    assert len({row.hard_label for row in choices}) == 5


def test_policy_rule_carveout_director_approval_hinges_on_filing_date():
    terms = {
        "base_limit": 20_000,
        "director_limit": 50_000,
        "vp_limit": 100_000,
        "cfo_limit": 150_000,
        "carveout_limit": 70_000,
        "emergency_offset": 8_000,
    }

    def facts(**overrides):
        base = {
            "amount": 60_000,
            "emergency": False,
            "carveout": True,
            "excluded_activity": False,
            "missing_required_record": False,
            "outside_window": False,
        }
        base.update(overrides)
        return base

    # before the endorsement effective date the carveout stays in the VP band
    assert _policy_rule(facts(filing_date="2025-10-14"), terms) == "vp_approval"
    assert _policy_rule(facts(filing_date="2025-10-01"), terms) == "vp_approval"
    # on and after 2025-10-15 the endorsement holds the director band
    assert _policy_rule(facts(filing_date="2025-10-15"), terms) == "director_approval"
    assert _policy_rule(facts(filing_date="2025-11-02"), terms) == "director_approval"
    # the endorsement only helps carveouts within the carveout limit
    assert _policy_rule(facts(filing_date="2025-10-15", amount=80_000), terms) == "vp_approval"
    assert _policy_rule(facts(filing_date="2025-10-15", carveout=False), terms) == "vp_approval"


def test_long_policy_rows_span_both_sides_of_the_carveout_effective_date():
    carveout_rows = []
    for case in range(60):
        sample = _long_policy_case(case)
        record = sample.state["case_record"]
        assert "filing_date" in record
        if record["field_repair_carveout"]:
            carveout_rows.append(sample)
    assert carveout_rows

    pre = [
        row
        for row in carveout_rows
        if row.state["case_record"]["filing_date"] < "2025-10-15"
    ]
    post = [
        row
        for row in carveout_rows
        if row.state["case_record"]["filing_date"] >= "2025-10-15"
    ]
    assert pre and post
    # before the effective date the endorsement does not apply: VP approval
    assert all(row.hard_label == "vp_approval" for row in pre)
    # on or after the effective date the endorsement narrows to director approval
    assert all(row.hard_label == "director_approval" for row in post)
    # every row carries the endorsement text the labels depend on
    assert all(
        "effective for cases filed on or after 2025-10-15" in row.state["policy_document"]
        for row in carveout_rows
    )


def test_formal_logic_choice_and_binary_labels_are_balanced():
    rows = [_formal_logic_case(case) for case in range(96)]
    choices = [row for row in rows if row.type == "choice"]
    nouls = [row for row in rows if row.type == "noul"]

    assert Counter(row.hard_label for row in choices) == {
        "True": 16,
        "False": 16,
        "Uncertain": 16,
    }
    assert Counter(row.hard_label for row in nouls) == {"yes": 24, "no": 24}
    uncertain = [row for row in choices if row.hard_label == "Uncertain"]
    assert any("Some" in " ".join(row.state["premises"]) for row in uncertain)
    assert len({row.state["domain"] for row in rows}) >= 4


def test_formal_logic_variant0_premises_are_unrestricted_universals():
    variant_rows = []
    for case in range(96):
        sample = _formal_logic_case(case)
        if sample.notes.startswith("variant=0"):
            variant_rows.append(sample)
    assert len(variant_rows) >= 5

    for sample in variant_rows:
        logic = sample.state["machine_logic"]
        thing = logic["rules"][0]["if"][0][1]
        middle = logic["rules"][0]["then"][1]
        broad = logic["rules"][1]["then"][1]
        individual = logic["facts"][0][0]
        premises = sample.state["premises"]
        assert premises[0] == f"Every {thing} is a {middle}."
        assert premises[1] == f"Every {middle} is a {broad}."
        # the machine program stores the individual constant in lower case
        assert premises[2].lower() == f"{individual} is a {thing}."
        assert sample.state["statement"].lower() == f"{individual} is a {broad}."
        # no ungrounded domain restriction may narrow the universal chain
        assert all(" in the " not in premise for premise in premises)
        assert " in the " not in sample.state["statement"]
        assert sample.hard_label in ("True", "yes")


def test_hf_loaders_use_only_train_split_and_parse_injected_rows():
    calls = []

    def fake_loader(*args, **kwargs):
        calls.append((args, kwargs))
        name = args[0]
        if name == "lucasmccabe/logiqa":
            return [
                {
                    "context": "All red tokens are square. This token is red.",
                    "question": "What follows?",
                    "options": ["It is square", "It is blue", "Nothing follows", "It is round"],
                    "answer": 0,
                }
            ]
        if name == "tasksource/proofwriter":
            return [
                {
                    "theory": "All cats are mammals. Tom is a cat.",
                    "question": "Tom is a mammal.",
                    "answer": "True",
                }
            ]
        return [
            {
                "premise": "The vendor shall provide notice within ten days.",
                "hypothesis": "Notice is required.",
                "label": 1,
            }
        ]

    logiqa = load_logiqa_train(dataset_loader=fake_loader)
    proofwriter = load_proofwriter_train(dataset_loader=fake_loader)
    contract = load_contract_nli_train(dataset_loader=fake_loader)

    assert len(logiqa) == len(proofwriter) == len(contract) == 1
    assert all(kwargs.get("split") == "train" for _, kwargs in calls)
    assert logiqa[0].hard_label == "It is square"
    assert proofwriter[0].hard_label == "True"
    assert contract[0].hard_label == "Entailment"
    assert all("validation" not in str(kwargs) and "test" not in str(kwargs) for _, kwargs in calls)


def test_hf_loaders_skip_missing_sources_when_allowed():
    def failing_loader(*args, **kwargs):
        raise RuntimeError("offline")

    assert load_logiqa_train(dataset_loader=failing_loader, allow_missing=True) == []
    assert load_proofwriter_train(dataset_loader=failing_loader, allow_missing=True) == []
    assert load_contract_nli_train(dataset_loader=failing_loader, allow_missing=True) == []


def test_leakage_filter_drops_exact_overlap():
    samples = _small_samples()
    leaked = samples[0]
    kept, dropped = filter_benchmark_leakage(samples, [leaked])
    assert leaked.id in dropped
    assert len(kept) == len(samples) - len(dropped)


def test_cli_writes_plain_and_gzip_outputs(tmp_path: Path):
    plain = tmp_path / "v6.jsonl"
    compressed = tmp_path / "v6.jsonl.gz"
    args = [
        "--seed",
        "2026",
        "--n-temporal",
        "4",
        "--n-roster",
        "4",
        "--n-warranty",
        "4",
        "--n-numeric",
        "6",
        "--n-long-policy",
        "2",
        "--n-formal-logic",
        "4",
        "--jevbench-dir",
        str(tmp_path / "missing-jevbench"),
    ]
    assert main(args + ["--output", str(plain)]) == 0
    assert main(args + ["--output", str(compressed)]) == 0

    plain_rows = load_jsonl(plain)
    with gzip.open(compressed, "rt", encoding="utf-8") as handle:
        gzip_rows = [json.loads(line) for line in handle if line.strip()]
    assert len(plain_rows) == len(gzip_rows) == 24
    assert all(row["source"].startswith("v6:") for row in gzip_rows)
