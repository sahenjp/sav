"""Targeted deterministic hard-reasoning builders with exact programmatic labels."""
# ruff: noqa: ISC004

from __future__ import annotations

import argparse
import gzip
import json
import logging
import random
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from data.schema import DecisionSample, filter_benchmark_leakage, load_jsonl, save_jsonl

logger = logging.getLogger(__name__)

TIMEZONES = (
    "America/New_York",
    "Europe/Madrid",
    "Europe/London",
    "Asia/Tokyo",
    "Australia/Sydney",
    "America/Los_Angeles",
    "Asia/Kolkata",
    "UTC",
)
ROLES = ("nurse", "pilot", "plant operator", "logistics driver", "SRE on-call")
DOMAINS = (
    ("falcon", "bird", "animal", "wildlife reserve"),
    ("resident", "researcher", "academic", "university"),
    ("welder", "technician", "engineer", "fabrication team"),
    ("gardener", "volunteer", "member", "civic club"),
    ("novel", "book", "hardcover", "city library"),
    ("architect", "designer", "planner", "design studio"),
)


def _pick(values: tuple[Any, ...] | list[Any], index: int) -> Any:
    return values[index % len(values)]


def _rng(namespace: str, case: int) -> random.Random:
    return random.Random(f"v6:{namespace}:{case}")


def _sample(
    *,
    family: str,
    case: int,
    kind: str,
    state: Any,
    question: str,
    label: str | bool,
    slice_name: str = "general_reasoning_nli",
    criteria: dict[str, str] | list[str] | None = None,
    notes: str = "",
) -> DecisionSample:
    return DecisionSample(
        id=f"v6-{family.replace('_', '-')}-{case:06d}",
        state=state,
        question=question,
        type=kind,  # type: ignore[arg-type]
        criteria=criteria,
        hard_label=label,
        slice=slice_name,
        source=f"v6:{family}",
        notes=notes,
    )


def _money(value: Decimal | float) -> str:
    amount = Decimal(str(value)).quantize(Decimal("0.01"))
    return f"${amount:,.2f}"


# ---------------------------------------------------------------------------
# Temporal / timezone compliance


def _timezone_case(case: int) -> DecisionSample:
    zone_name = _pick(TIMEZONES, case)
    zone = ZoneInfo(zone_name)
    scenario = _pick(("medication", "sla", "flight", "cutoff"), case)
    base = datetime(2025, 1 + case % 12, 1 + (case * 7) % 27, 8 + case % 12, 10 + case % 45)
    dst_boundaries = {
        "America/New_York": datetime(2025, 3, 9, 1, 30),
        "Europe/Madrid": datetime(2025, 3, 30, 0, 30),
        "Europe/London": datetime(2025, 3, 30, 0, 30),
        "Australia/Sydney": datetime(2025, 4, 6, 1, 30),
    }
    if case % 4 == 1 and zone_name in dst_boundaries:
        base = dst_boundaries[zone_name]
    elif case % 4 == 3:
        # Late-evening references plus multi-hour intervals force local and UTC
        # calendar-date comparisons across the date line for several zones.
        base = base.replace(hour=22, minute=40)
    start_local = base.replace(tzinfo=zone)
    interval_hours = 8 + case % 17
    tolerance = timedelta(minutes=_pick((0, 15, 30, 45, 60, 120), case))
    scheduled = (start_local.astimezone(UTC) + timedelta(hours=interval_hours)).astimezone(zone)
    drift = timedelta(minutes=(-35 + (case % 8) * 10))
    actual = (scheduled.astimezone(UTC) + drift).astimezone(zone)
    compliant = abs((actual - scheduled).total_seconds()) <= tolerance.total_seconds()

    amendment_offset = timedelta(minutes=(30 if case % 2 else -30) * (1 + case % 2))
    amended = (scheduled.astimezone(UTC) + amendment_offset).astimezone(zone)
    if case % 5 == 4:
        # An amendment memo supersedes the base schedule. Recompute exact truth.
        compliant = abs((actual - amended).total_seconds()) <= tolerance.total_seconds()
        controlling = amended
        amendment_text = (
            f"Amendment A{case % 9}: the controlling time is moved to "
            f"{amended.isoformat()} ({zone_name}); all earlier schedule times are superseded."
        )
    else:
        controlling = scheduled
        amendment_text = (
            "Scheduling note: no amendment changes the original controlling time; "
            "operations chatter suggesting a different deadline is non-authoritative."
        )

    if case % 2 == 0:
        # Binary rows alternate compliant and non-compliant outcomes exactly.
        desired_compliant = (case // 2) % 2 == 0
        actual = controlling if desired_compliant else (controlling.astimezone(UTC) + tolerance + timedelta(minutes=5)).astimezone(zone)
        compliant = abs((actual - controlling).total_seconds()) <= tolerance.total_seconds()
    else:
        # Choice rows rotate through inside, early, and late outcomes.
        outcome_cycle = (case // 2) % 3
        if outcome_cycle == 0:
            actual = controlling
        elif outcome_cycle == 1:
            actual = (controlling.astimezone(UTC) - tolerance - timedelta(minutes=5)).astimezone(zone)
        else:
            actual = (controlling.astimezone(UTC) + tolerance + timedelta(minutes=5)).astimezone(zone)
        compliant = abs((actual - controlling).total_seconds()) <= tolerance.total_seconds()

    nouns = {
        "medication": ("dose administration", "medication window"),
        "sla": ("customer response", "service-level response window"),
        "flight": ("crew report", "flight duty reporting window"),
        "cutoff": ("payment submission", "same-day payment cutoff"),
    }
    event_name, window_name = nouns[scenario]
    state = {
        "task_family": "timezone_schedule_compliance",
        "timezone": zone_name,
        "scenario": scenario,
        "base_order": {
            "reference_event_utc": start_local.astimezone(UTC).isoformat(),
            "local_reference_time": start_local.isoformat(),
            "interval_hours": interval_hours,
            "tolerance_minutes": int(tolerance.total_seconds() // 60),
        },
        "actual_event": {
            "local_time": actual.isoformat(),
            "utc_time": actual.astimezone(UTC).isoformat(),
            "recorded_by": f"operations desk {1 + case % 8}",
        },
        "memos": [
            "General guidance: convert every timestamp to the same instant before comparison.",
            amendment_text,
            "Distractor note: a chat message mentions convenience rescheduling but has no authority.",
        ],
        "display_times_in_other_zones": [
            actual.astimezone(ZoneInfo(name)).isoformat() for name in TIMEZONES[:4]
        ],
        "calendar_properties": {
            "crosses_local_date": start_local.date() != actual.date(),
            "crosses_utc_date": start_local.astimezone(UTC).date() != actual.astimezone(UTC).date(),
            "utc_offset_changes": start_local.utcoffset() != actual.utcoffset(),
        },
    }
    if case % 2 == 0:
        return _sample(
            family="temporal_timezone",
            case=case,
            kind="noul",
            state=state,
            question=(
                f"Using the controlling amended schedule, was the {event_name} within the "
                f"permitted tolerance of the {window_name}?"
            ),
            label="yes" if compliant else "no",
            notes=f"controlling={controlling.isoformat()} actual={actual.isoformat()}",
        )
    status = "within_window" if compliant else ("early" if actual < controlling - tolerance else "late")
    criteria = {
        "within_window": "The event occurred within the permitted tolerance.",
        "early": "The event occurred before the earliest permitted instant.",
        "late": "The event occurred after the latest permitted instant.",
        "cannot_determine": "The evidence is insufficient even after timezone conversion.",
    }
    return _sample(
        family="temporal_timezone",
        case=case,
        kind="choice",
        state=state,
        question="Which temporal compliance outcome is exactly correct?",
        criteria=criteria,
        label=status,
        notes=f"controlling={controlling.isoformat()} actual={actual.isoformat()} status={status}",
    )


# ---------------------------------------------------------------------------
# Shift roster rule engine


def _violation_count(shifts: list[dict[str, Any]], rules: dict[str, int]) -> tuple[int, list[str]]:
    violations: list[str] = []
    sorted_shifts = sorted(shifts, key=lambda row: row["start"])
    for index, row in enumerate(sorted_shifts):
        hours = (row["end"] - row["start"]).total_seconds() / 3600
        if hours > rules["max_shift_hours"]:
            violations.append(f"shift length {row['id']}")
        if index:
            prior = sorted_shifts[index - 1]
            rest = (row["start"] - prior["end"]).total_seconds() / 3600
            if rest < rules["min_rest_hours"]:
                violations.append(f"rest before {row['id']}")
    for week in sorted({row["start"].isocalendar()[:2] for row in sorted_shifts}):
        week_hours = sum(
            (row["end"] - row["start"]).total_seconds() / 3600
            for row in sorted_shifts
            if row["start"].isocalendar()[:2] == week
        )
        if week_hours > rules["max_weekly_hours"]:
            violations.append(f"weekly hours {week[1]}")
    night_run = 0
    previous_day: date | None = None
    for row in sorted_shifts:
        day = row["start"].date()
        is_night = row["start"].hour >= 20 or row["end"].hour <= 7
        night_run = night_run + 1 if is_night and previous_day == day - timedelta(days=1) else int(is_night)
        if is_night and night_run > rules["max_consecutive_nights"]:
            violations.append(f"consecutive nights ending {row['id']}")
        previous_day = day
    return len(violations), violations


def _roster_case(case: int) -> DecisionSample:
    role = _pick(ROLES, case)
    if case % 2:  # noul rows alternate full compliance and one breach
        target_bucket = 0 if (case // 2) % 2 == 0 else 1
    else:  # score rows cycle 0, 1, 2, 3+ independent of type parity
        target_bucket = (case // 2) % 4
    rules = {
        "min_rest_hours": _pick((10, 11, 12), case),
        "max_shift_hours": _pick((10, 12), case + 1),
        "max_weekly_hours": 44,
        "max_consecutive_nights": 2,
        "mandatory_break_minutes": 30,
    }
    employee = f"{role.title()} {chr(65 + case % 20)}-{100 + case}"
    start_day = date(2026, 1, 5) + timedelta(weeks=case % 20)
    shifts: list[dict[str, Any]] = []
    cursor = datetime.combine(start_day, time(8, 0), tzinfo=UTC)
    for index in range(5):
        length = 7
        start = cursor + timedelta(days=index)
        end = start + timedelta(hours=length, minutes=rules["mandatory_break_minutes"])
        shifts.append({"id": f"S{index + 1}", "start": start, "end": end, "post": role})
    violations_added: list[str] = []
    if target_bucket == 1:
        selected = {
            ("shift_length", "short_rest", "consecutive_nights", "weekly_hours")[case % 4]
        }
    elif target_bucket == 2:
        selected = set(
            (
                ("shift_length", "short_rest"),
                ("shift_length", "weekly_hours"),
                ("shift_length", "consecutive_nights"),
                ("short_rest", "weekly_hours"),
                ("short_rest", "consecutive_nights"),
            )[case % 5]
        )
    elif target_bucket >= 3:
        # Alternate two independent three-violation mixtures. The weekly-hours
        # mixture and consecutive-night mixture are never combined because their
        # clock perturbations would intentionally overlap.
        selected = set(
            (
                ("shift_length", "short_rest", "weekly_hours"),
                ("shift_length", "short_rest", "consecutive_nights"),
            )[(case // 2) % 2]
        )
    else:
        selected = set()

    if "weekly_hours" in selected:
        # Start every shift 1.5h earlier. Each 9h elapsed shift remains below the
        # 10h/12h individual cap and every remaining rest gap is at least 15h,
        # while 5 x 9h exceeds the 44h weekly ceiling exactly once.
        for row in shifts:
            row["start"] -= timedelta(hours=1.5)
        violations_added.append("weekly hours")

    if "consecutive_nights" in selected:
        # Convert S2-S4 into three consecutive night shifts. Their spacing remains
        # legal, so exactly one excess-night violation appears on the third night.
        for index in (1, 2, 3):
            original = shifts[index]["start"]
            night_start = original.replace(hour=21, minute=0)
            duration = shifts[index]["end"] - shifts[index]["start"]
            shifts[index]["start"] = night_start
            shifts[index]["end"] = night_start + duration
        # Give the final day shift a legal recovery gap after the night block.
        # If the short-rest mutation is also selected, it will deliberately move
        # this final shift back later in the construction sequence.
        shifts[4]["start"] = shifts[3]["end"] + timedelta(
            hours=rules["min_rest_hours"] + 2
        )
        shifts[4]["end"] = shifts[4]["start"] + timedelta(hours=3)
        violations_added.append("consecutive nights")

    if "shift_length" in selected:
        # Extend the first shift backward. Because there is no prior shift, this
        # cannot create an additional rest violation.
        shifts[0]["start"] -= timedelta(hours=rules["max_shift_hours"] - 7)
        violations_added.append("extended shift")

    if "short_rest" in selected:
        # Move only the final shift closer to S4. With no following shift, this
        # produces exactly one short-rest violation and no cascade.
        shifts[4]["start"] = shifts[3]["end"] + timedelta(
            hours=max(1, rules["min_rest_hours"] - 2)
        )
        final_duration = 9 if "weekly_hours" in selected else 7.5
        shifts[4]["end"] = shifts[4]["start"] + timedelta(hours=final_duration)
        violations_added.append("short rest")

    count, violation_names = _violation_count(shifts, rules)
    score_label = min(count, 3)

    printable = [
        {
            **row,
            "start": row["start"].isoformat(),
            "end": row["end"].isoformat(),
            "break_minutes_paid_excluded": rules["mandatory_break_minutes"],
        }
        for row in shifts
    ]
    state = {
        "task_family": "shift_roster_rest_rules",
        "employee": employee,
        "occupation": role,
        "rulebook": {
            **rules,
            "interpretation": "Each rule breach is counted once; inspect every day in sequence.",
        },
        "roster_utc": printable,
        "planner_note": "All timestamps are UTC. Breaks are included in elapsed duty duration for this audit.",
    }
    if case % 2:
        return _sample(
            family="shift_roster",
            case=case,
            kind="noul",
            state=state,
            question="Does this roster fully comply with every stated rest and duty rule?",
            label="yes" if count == 0 else "no",
            notes=f"violations={count}",
        )
    return _sample(
        family="shift_roster",
        case=case,
        kind="score",
        state=state,
        question="How many distinct rule violations are present in the roster?",
        criteria={
            "0": "none",
            "1": "one",
            "2": "two",
            "3": "three or more",
        },
        label=score_label,
        notes=f"violations={count}: {'; '.join(violation_names)}",
    )


# ---------------------------------------------------------------------------
# Warranty/business-day compliance


def _business_add(day: date, count: int, holidays: set[date]) -> date:
    current = day
    remaining = count
    while remaining:
        current += timedelta(days=1)
        if current.weekday() < 5 and current not in holidays:
            remaining -= 1
    return current


def _warranty_case(case: int) -> DecisionSample:
    purchase = date(2024, 1 + case % 12, 1 + (case * 5) % 27)
    term_months = 12 + 12 * (case % 3)
    extension_months = 6 * (case % 3)
    # Month-count arithmetic with calendar exactness: use year rollover.
    end_year = purchase.year + (purchase.month - 1 + term_months + extension_months) // 12
    end_month = (purchase.month - 1 + term_months + extension_months) % 12 + 1
    end_day = min(purchase.day, (date(end_year, end_month % 12 + 1, 1) - timedelta(days=1)).day)
    base_expiry = date(end_year, end_month, end_day)
    holidays = {
        holiday
        for year in (base_expiry.year, base_expiry.year + 1)
        for holiday in (date(year, 1, 1), date(year, 7, 4), date(year, 12, 25))
    }
    grace_days = 3 + case % 5
    if base_expiry.weekday() >= 5 or base_expiry in holidays:
        expiry = _business_add(base_expiry, 1, holidays)
        rollover = True
    else:
        expiry = base_expiry
        rollover = False
    final_deadline = _business_add(expiry, grace_days, holidays)
    offset = [-2, -1, 0, 1, 2][case % 5]
    report = final_deadline + timedelta(days=offset)
    covered = report <= final_deadline and case % 7 != 6
    exclusion = case % 7 == 6
    state = {
        "task_family": "warranty_deadline",
        "certificate": {
            "purchase_date": purchase.isoformat(),
            "base_term_months": term_months,
            "extension_rider_months": extension_months,
            "grace_business_days": grace_days,
            "weekend_or_holiday_rule": "move expiry to the next business day",
            "exclusion": "accidental immersion damage is excluded",
            "damage_type": "accidental immersion" if exclusion else "manufacturing defect",
            "precedence_rule": "Policy exclusions take precedence over late-reporting denials.",
        },
        "corporate_holidays": sorted(day.isoformat() for day in holidays),
        "claim": {"report_date": report.isoformat(), "complete_documentation": True},
        "memo": "The extension rider is part of the certificate; ignore obsolete sales brochure terms.",
    }
    if case % 2 == 0:
        return _sample(
            family="warranty_deadline",
            case=case,
            kind="noul",
            state=state,
            question="Is the claim covered under the exact warranty deadline and exclusion rules?",
            label="yes" if covered else "no",
            notes=f"deadline={final_deadline.isoformat()} report={report.isoformat()} exclusion={exclusion}",
        )
    if exclusion:
        outcome = "denied_exclusion"
    elif report > final_deadline:
        outcome = "denied_late"
    elif rollover:
        outcome = "covered_after_rollover"
    else:
        outcome = "covered_standard"
    criteria = {
        "covered_standard": "Covered within the normal term and grace period.",
        "covered_after_rollover": "Covered after moving expiry for a weekend or holiday.",
        "denied_late": "Reported after the final business-day deadline.",
        "denied_exclusion": "The damage type is expressly excluded.",
    }
    return _sample(
        family="warranty_deadline",
        case=case,
        kind="choice",
        state=state,
        question="Which warranty disposition is correct?",
        criteria=criteria,
        label=outcome,
        notes=f"deadline={final_deadline.isoformat()} report={report.isoformat()} exclusion={exclusion}",
    )


# ---------------------------------------------------------------------------
# Numeric, Bayes, expected value


def _numeric_case(case: int) -> DecisionSample:
    family_case = case // 3
    variant = case % 3
    if variant == 0:
        usage = Decimal(9000 + family_case % 5000)
        tiers = [(Decimal(1000), Decimal("0.20")), (Decimal(4000), Decimal("0.14")), (Decimal("Infinity"), Decimal("0.09"))]
        discount = Decimal(5 + family_case % 12)
        remaining = usage
        total = Decimal(0)
        last = Decimal(0)
        previous_bound = Decimal(0)
        for cap, rate in tiers:
            width = cap - previous_bound if cap != Decimal("Infinity") else remaining
            qty = min(remaining, width)
            total += qty * rate
            remaining -= qty
            last = rate
            previous_bound = cap
            if remaining <= 0:
                break
        total = total * (Decimal(100) - discount) / Decimal(100)
        claim = (total.quantize(Decimal("0.01")) + Decimal((family_case % 3) - 1)).quantize(Decimal("0.01"))
        exact = total.quantize(Decimal("0.01"))
        state = {
            "task_family": "tiered_numeric_engine",
            "usage_units": str(usage),
            "tiers": [
                {"up_to_units": str(cap), "rate_per_unit": str(rate)} for cap, rate in tiers
            ],
            "invoice_wide_discount_percent": str(discount),
            "claim_total": str(claim),
            "rule": "Apply marginal tiers in order, then apply the invoice-wide discount once.",
        }
        return _sample(
            family="numeric_bayes_ev",
            case=case,
            kind="noul" if family_case % 2 else "choice",
            state=state,
            question=(
                "Is the claimed total exactly correct?"
                if family_case % 2
                else "What is the exact invoice total?"
            ),
            criteria=(
                None
                if family_case % 2
                else {
                    str(exact): "Exact marginal-tier calculation.",
                    str((exact + Decimal(5)).quantize(Decimal("0.01"))): "Discount omitted.",
                    str((usage * last).quantize(Decimal("0.01"))): "Flat final-tier rate error.",
                    "cannot_determine": "Insufficient pricing data.",
                }
            ),
            label=("yes" if claim == exact else "no") if family_case % 2 else str(exact),
            notes=f"exact={exact} claim={claim}",
        )
    if variant == 1:
        prevalence = Fraction(1 + family_case % 6, 1000)
        sensitivity = Fraction(88 + family_case % 10, 100)
        false_positive = Fraction(2 + family_case % 9, 100)
        numerator = sensitivity * prevalence
        posterior = numerator / (numerator + false_positive * (1 - prevalence))
        pct = float(posterior * 100)
        rounded = round(pct, 1)
        intuitive = round(float(sensitivity * 100), 1)
        state = {
            "task_family": "bayes_base_rate",
            "screening": {
                "population_prevalence": str(prevalence),
                "sensitivity_given_condition": str(sensitivity),
                "false_positive_rate_given_no_condition": str(false_positive),
            },
            "instruction": "Compute the Bayes posterior exactly, then round to the nearest 0.1 percentage point; do not equate sensitivity with posterior.",
        }
        values = {
            f"{rounded}%": "Correct posterior odds after applying the base rate.",
            f"{intuitive}%": "Confuses sensitivity with posterior probability.",
            f"{round(float(false_positive * 100), 1)}%": "Uses the false-positive rate alone.",
            f"{round(float(prevalence * 100), 2)}%": "Uses only the unconditional prevalence.",
        }
        correct = f"{rounded}%"
        return _sample(
            family="numeric_bayes_ev",
            case=case,
            kind="choice",
            state=state,
            question="Given a positive result, what is the posterior probability of the condition, rounded to the nearest 0.1 percentage point?",
            criteria=values,
            label=correct,
            notes=f"posterior={posterior}",
        )
    benefit = Decimal(12_000 + family_case % 9000)
    probability = Decimal(35 + family_case % 45) / Decimal(100)
    cost = Decimal(3500 + family_case % 5000)
    cap = Decimal(6000 + family_case % 3000)
    should_allow = family_case % 2 == 0
    if should_allow:
        affordable = benefit * probability - Decimal(100)
        cost = min(cap - Decimal(500), affordable)
        if cost < 0:
            cost = Decimal(100)
    else:
        cost = cap + Decimal(500)
    ev = benefit * probability - cost
    allowed = ev > 0 and cost <= cap
    state = {
        "task_family": "expected_value_risk_cap",
        "proposal": {
            "success_benefit": str(benefit),
            "success_probability": str(probability),
            "certain_cost": str(cost),
            "risk_cap": str(cap),
        },
        "rule": "Approve only when expected value is strictly positive and certain cost is within the risk cap.",
    }
    return _sample(
        family="numeric_bayes_ev",
        case=case,
        kind="noul",
        state=state,
        question="Should this proposal be approved under both the expected-value and risk-cap rules?",
        label="yes" if allowed else "no",
        notes=f"ev={ev} cost={cost} cap={cap}",
    )


# ---------------------------------------------------------------------------
# Long multi-amendment policy engine

POLICY_OUTCOMES = {
    "director_approval": "Director approval is required before commitment.",
    "vp_approval": "Vice-president approval is required before commitment.",
    "cfo_approval": "Finance executive approval is required before commitment.",
    "covered_no_exception": "Covered under the base policy without an exception.",
    "denied": "Denied under the controlling amended policy.",
}


def _policy_rule(facts: dict[str, Any], terms: dict[str, int]) -> str:
    """Exact rule tree mirrored in the generated policy and amendments."""

    if facts["excluded_activity"] or facts["missing_required_record"]:
        return "denied"
    if facts["outside_window"]:
        return "denied"
    amount = facts["amount"]
    if facts["emergency"]:
        amount = max(0, amount - terms["emergency_offset"])
    if amount <= terms["base_limit"]:
        return "covered_no_exception"
    if (
        facts["carveout"]
        and facts["filing_date"] >= "2025-10-15"
        and amount <= terms["carveout_limit"]
    ):
        return "director_approval"
    if amount <= terms["director_limit"]:
        return "director_approval"
    if amount <= terms["vp_limit"]:
        return "vp_approval"
    if amount <= terms["cfo_limit"]:
        return "cfo_approval"
    return "denied"


def _policy_text(terms: dict[str, int], case: int) -> str:
    base_sections = [
        (
            1,
            "Purpose, Scope, and Document Control",
            "This master operating policy governs procurement commitments, travel expense recovery, "
            "hardware service entitlements, chargeback response, security escalation, and service-credit "
            "eligibility. It is the controlling source. Training slides, team macros, legacy intake forms, "
            "and informal chat summaries are non-authoritative. The document is deliberately cumulative: "
            "a reader must apply the base sections together with every dated amendment that follows. "
            "Whenever a later amendment narrows or supersedes an earlier clause, the amendment controls "
            "only within the scope expressly stated in that amendment.",
        ),
        (
            2,
            "Procurement Approval Tiers",
            f"Base commitments through {_money(terms['base_limit'])} may proceed under ordinary manager "
            f"authority. Commitments above {_money(terms['base_limit'])} and through "
            f"{_money(terms['director_limit'])} require director approval. Commitments above that director "
            f"band and through {_money(terms['vp_limit'])} require vice-president approval. Commitments in "
            f"the next band through {_money(terms['cfo_limit'])} require finance-executive approval. "
            "Amounts above the finance-executive ceiling are denied rather than indefinitely escalated. "
            "Tax, freight, and integration charges count toward the commitment amount. Splitting a purchase "
            "into smaller invoices does not change the controlling amount.",
        ),
        (
            3,
            "Evidence and Intake Records",
            "A complete record must include the supplier quote, business justification, cost-center owner, "
            "delivery or service date, and a statement whether any exception applies. Missing required "
            "records ordinarily cause deferral in the legacy handbook, but this master policy treats them "
            "as a substantive defect for purposes of final disposition. A later upload can support an appeal; "
            "it does not cure the original determination. Verbal approval is not documentation. Screen captures "
            "without workflow identifiers are not sufficient records.",
        ),
        (
            4,
            "Travel, Expense, and Trip-Cancellation Coverage",
            "Reasonable nonrefundable travel expense may be recovered when the trip was required for approved "
            "company business and cancellation was outside the traveler's control. Personal extensions are "
            "excluded. The travel chapter does not expand procurement approval tiers, nor does a travel-manager "
            "annotation create procurement authority. Weather, medical, and carrier cancellation documentation "
            "must be attached when those causes are asserted.",
        ),
        (
            5,
            "Hardware Warranty and Service Bulletins",
            "Hardware service coverage is determined by serial family, purchase date, service bulletin status, "
            "and damage type. Accidental liquid damage is excluded unless a dated endorsement expressly expands "
            "coverage. Cosmetic wear and consumable batteries are not hardware failures. A service bulletin may "
            "extend labor coverage without extending parts coverage. Warranty statements in sales brochures are "
            "subordinate to the numbered policy text.",
        ),
        (
            6,
            "Cardholder Chargeback and Dispute Resolution",
            "A cardholder dispute must be filed within the issuer window and must identify the merchant, amount, "
            "posting date, and prior resolution attempt when required. Friendly-fraud narratives are not accepted. "
            "A duplicate charge may be disputed even when the merchant is otherwise trusted. Credits already "
            "received must be netted before escalation. Dispute rights do not alter procurement approval authority.",
        ),
        (
            7,
            "Security and Access Escalation",
            "Privileged-access emergencies require security-duty-officer notification, least-privilege scope, "
            "and post-event review. Security authorization for emergency access is not financial approval. "
            "A security exception cannot waive an excluded activity, missing evidence, or procurement ceiling. "
            "If a case touches both security and expenditure, each control is evaluated independently and the "
            "more restrictive outcome controls.",
        ),
        (
            8,
            "Service-Level Credit Eligibility",
            "Service credits require measured impact within the contractual measurement window. Maintenance "
            "windows excluded by contract do not count. Customer-reported symptoms are evidence but not a substitute "
            "for timestamped measurements. Credits are nontransferable and cannot be converted into procurement "
            "authority. The service-credit chapter is a distractor for purchase approval unless a case expressly "
            "requests a service credit.",
        ),
        (
            9,
            "Emergency Operational Provisions",
            f"When a documented operational emergency exists, {_money(terms['emergency_offset'])} of directly "
            "attributable emergency expense is netted before selecting the procurement approval band. The offset "
            "is not a reimbursement guarantee and does not apply to routine acceleration, convenience, or poor "
            "planning. Emergency facts must be documented in the incident record before the commitment. The "
            "emergency provision cannot authorize an excluded activity or override a missing record defect.",
        ),
        (
            10,
            "Timing and Filing Windows",
            "A covered or approvable request must be submitted within the operative filing window. Late filing "
            "may be excused only by an express amendment. A policy review date is not an expiration date. "
            "Holidays do not extend filing windows unless the text expressly says business days are used. "
            "The filing-date test is independent from the approval-band test.",
        ),
        (
            11,
            "Precedence and Conflict Resolution",
            "Apply controls in this order: excluded activity; missing required record; filing window; express "
            "amendment or endorsement; emergency netting; monetary approval band; residual base coverage. A "
            "higher-precedence denial cannot be cured by executive enthusiasm, partial documentation, or a "
            "non-authoritative summary. If two valid amendments conflict, the later dated amendment controls. "
            "If an amendment is silent, the base section remains in force.",
        ),
        (
            12,
            "Administrative Appendix and Distractor Clauses",
            "Teams should communicate respectfully, preserve original records, use consistent vendor names, and "
            "record regional holidays where relevant. These administrative instructions improve processing quality "
            "but do not create substantive coverage. The appendix also notes that legacy thresholds sometimes "
            "appear in copied spreadsheets. Those copied thresholds are non-controlling and must not be selected "
            "merely because they appear first in a case file.",
        ),
    ]
    pieces = []
    for number, title, body in base_sections:
        filler = (
            " Analysts must independently verify dates, amounts, roles, attachments, and amendment scope. "
            "The presence of several plausible clauses is intentional: section labels alone do not resolve "
            "the case, and the exact hierarchy in Section 11 must be applied after all operative facts are "
            "identified. No clause in this section is self-executing unless its express conditions are met."
        )
        pieces.append(f"Section {number}: {title}\n{body}{filler}")
    pieces.append(
        "Amendment 2025-10-15: Hardware and Operations Endorsement\n"
        f"For field-repair and fleet-maintenance carveouts only, commitments through {_money(terms['carveout_limit'])} "
        "remain in the director band even if the base Section 2 arithmetic would otherwise place them in "
        "the vice-president band. This endorsement narrows escalation; it does not approve excluded activity, "
        "late filings, or incomplete records. It is effective for cases filed on or after 2025-10-15."
    )
    pieces.append(
        "Amendment 2025-11-20: Procurement Clarification\n"
        "The emergency offset in Section 9 is applied before comparing the amount with approval bands. "
        "The amendment supersedes any earlier wording suggesting the offset is only a reimbursement item. "
        "It does not raise the finance-executive ceiling and does not validate undocumented emergencies."
    )
    pieces.append(
        "Service Bulletin 2025-12-05: Liquid Damage Exclusion\n"
        "Accidental liquid immersion, liquid corrosion, and condensation caused by user storage remain "
        "excluded. This bulletin overrides contrary legacy warranty summaries and applies across hardware, "
        "travel equipment, and procurement-funded replacement equipment. It is a substantive exclusion, "
        "not merely a documentation requirement."
    )
    text = "\n\n".join(pieces)
    # Add a bounded, relevant review appendix so documents consistently exercise long-context reading.
    appendix = (
        "\n\nSection 13: Cross-Functional Review Notes\n"
        "Reviewers should document why each nearby but non-controlling provision was rejected. For example, "
        "a service-credit dollar amount may resemble a procurement amount but follows a different rulebook; "
        "an access escalation may be urgent without being an emergency procurement; and a chargeback deadline "
        "does not extend the purchase filing period. Reviewers must cite the amendment date when relying on an "
        "override. If the ticket contains a concise summary inconsistent with the full policy, the full policy "
        "controls. These review notes are intentionally repetitive because operational audits often hide the "
        "decisive amendment after many plausible base clauses."
    )
    while len(text) < 7000:
        text += appendix
    return text


def _long_policy_case(case: int) -> DecisionSample:
    terms = {
        "base_limit": 18_000 + (case % 4) * 2500,
        "director_limit": 48_000 + (case % 3) * 4000,
        "vp_limit": 92_000 + (case % 3) * 6000,
        "cfo_limit": 145_000 + (case % 4) * 8000,
        "carveout_limit": 68_000 + (case % 4) * 3500,
        "emergency_offset": 8_000 + (case % 3) * 1500,
    }
    outcomes = list(POLICY_OUTCOMES)
    if case % 2:
        # Binary rows deliberately alternate approval/coverage and denial.
        target = "denied" if (case // 2) % 2 else outcomes[(case // 2) % 4]
    else:
        target = outcomes[(case // 2) % len(outcomes)]
    amount = terms["base_limit"] - 1500
    facts: dict[str, Any] = {
        "amount": amount,
        "emergency": False,
        "carveout": False,
        "excluded_activity": False,
        "missing_required_record": False,
        "outside_window": False,
    }
    if target == "director_approval":
        facts["carveout"] = case % 2 == 0
        if facts["carveout"]:
            amount = min(terms["carveout_limit"] - 1000, terms["director_limit"] + 5000)
        else:
            amount = terms["base_limit"] + 4000
    elif target == "vp_approval":
        amount = terms["director_limit"] + 6000
        facts["carveout"] = (case // 2) % 2 == 0
    elif target == "cfo_approval":
        amount = terms["vp_limit"] + 6000
    elif target == "denied":
        mode = case % 3
        if mode == 0:
            facts["excluded_activity"] = True
        elif mode == 1:
            facts["missing_required_record"] = True
        else:
            facts["outside_window"] = True
        amount = terms["base_limit"] + 2000
    if case % 5 == 2:
        facts["emergency"] = True
        amount += terms["emergency_offset"]
    facts["amount"] = amount
    filing_date = date(2025, 10, 15) + timedelta(days=(case % 7) - 3)
    if target == "vp_approval":
        if facts["carveout"]:
            filing_date = date(2025, 10, 5) + timedelta(days=case % 9)
        else:
            filing_date = date(2025, 10, 15) + timedelta(days=case % 5)
    elif target == "director_approval" and facts["carveout"]:
        filing_date = date(2025, 10, 15) + timedelta(days=case % 5)
    facts["filing_date"] = filing_date.isoformat()
    computed = _policy_rule(facts, terms)
    document = _policy_text(terms, case)
    record = {
        "case_id": f"POL-{630000 + case * 13}",
        "requestor": _pick(("Northwind Clinic", "Helio Transit", "Orion Foods", "Vector Works"), case),
        "amount": _money(amount),
        "documented_emergency": facts["emergency"],
        "field_repair_carveout": facts["carveout"],
        "accidental_liquid_exposure": facts["excluded_activity"],
        "missing_required_record": facts["missing_required_record"],
        "filed_after_window": facts["outside_window"],
        "filing_date": facts["filing_date"],
        "summary_note": "A supervisor says this is routine and should be fast-tracked, but summaries are not controlling.",
    }
    state = {"policy_document": document, "case_record": record}
    slice_name = _pick(("agent_harness", "routing_workflow", "general_reasoning_nli"), case)
    if case % 2 == 0:
        return _sample(
            family="long_policy_amendment",
            case=case,
            kind="choice",
            slice_name=slice_name,
            state=state,
            question="Applying the full policy and every dated amendment, what is the required disposition?",
            criteria=dict(POLICY_OUTCOMES),
            label=computed,
            notes=f"target={target} computed={computed}",
        )
    approvable = computed != "denied"
    return _sample(
        family="long_policy_amendment",
        case=case,
        kind="noul",
        slice_name=slice_name,
        state=state,
        question="Can the request receive any approval or coverage outcome rather than denial under the controlling amended policy?",
        label="yes" if approvable else "no",
        notes=f"target={target} computed={computed}",
    )


# ---------------------------------------------------------------------------
# Formal deductive logic


def _forward_chain(
    facts: set[tuple[str, str, bool]], rules: list[dict[str, Any]]
) -> set[tuple[str, str, bool]]:
    """Small exact forward-chaining solver for unary first-order rules.

    Atoms are ``(subject, predicate, sign)``. Rules use subject ``None`` as a
    universal variable. Every implication also contributes its contrapositive,
    which is required for propositional modus tollens and biconditional cases.
    Existential witness facts are ordinary facts about a fresh witness constant;
    they never transfer properties to the named individual unless a universal
    rule plus a fact about that individual licenses the inference.
    """

    expanded: list[dict[str, Any]] = []
    for rule in rules:
        expanded.append(rule)
        conditions = rule["if"]
        conclusion = rule["then"]
        if len(conditions) == 1:
            cond = conditions[0]
            expanded.append(
                {
                    "if": [(conclusion[0], conclusion[1], not conclusion[2])],
                    "then": (cond[0], cond[1], not cond[2]),
                    "contrapositive_of": rule,
                }
            )

    closure = set(facts)
    changed = True
    while changed:
        changed = False
        additions: set[tuple[str, str, bool]] = set()
        for rule in expanded:
            condition_sets: list[set[str]] = []
            for condition in rule["if"]:
                condition_sets.append(
                    {
                        fact[0]
                        for fact in closure
                        if fact[1] == condition[1]
                        and fact[2] == condition[2]
                        and (condition[0] is None or condition[0] == fact[0])
                    }
                )
            if not condition_sets or any(not subjects for subjects in condition_sets):
                continue
            subjects = set.intersection(*condition_sets)
            conclusion = rule["then"]
            for subject in subjects:
                additions.add(
                    (subject if conclusion[0] is None else conclusion[0], conclusion[1], conclusion[2])
                )
        if not additions <= closure:
            closure |= additions
            changed = True
    return closure


def _logic_program(variant: int, individual: str, thing: str, middle: str, broad: str, domain: str):
    """Return machine facts/rules/query mirroring each natural-language variant."""

    person = individual.lower()
    witness = f"witness-{individual.lower()}"
    positive_rules = [
        {"if": [(None, thing, True)], "then": (None, middle, True)},
        {"if": [(None, middle, True)], "then": (None, broad, True)},
    ]
    if variant == 0:
        facts = {(person, thing, True)}
        rules = positive_rules
        query = (person, broad, True)
    elif variant == 1:
        facts = {(person, middle, False)}
        rules = [{"if": [(None, thing, True)], "then": (None, middle, True)}]
        query = (person, thing, False)
    elif variant == 2:
        facts = {(person, thing, True)}
        rules = [{"if": [(None, thing, True)], "then": (None, broad, False)}]
        query = (person, broad, True)
    elif variant == 3:
        facts = {(person, middle, True)}
        rules = [{"if": [(None, thing, True)], "then": (None, middle, True)}]
        query = (person, thing, True)
    elif variant == 4:
        facts = {(witness, thing, True), (witness, middle, True), (person, thing, True)}
        rules = [{"if": [(None, middle, True)], "then": (None, broad, True)}]
        query = (person, broad, True)
    elif variant == 5:
        facts = {(person, thing, False)}
        rules = [{"if": [(None, thing, True)], "then": (None, middle, True)}]
        query = (person, middle, False)
    elif variant == 6:
        facts = {(person, "inspected", True), (person, "certified", True)}
        rules = [
            {
                "if": [(None, "inspected", True), (None, "certified", True)],
                "then": (None, f"admitted-{domain}", True),
            }
        ]
        query = (person, f"admitted-{domain}", True)
    elif variant == 7:
        facts = {(person, "documented", False)}
        rules = [
            {"if": [(None, f"admitted-{domain}", True)], "then": (None, "documented", True)},
            {"if": [(None, "documented", True)], "then": (None, f"admitted-{domain}", True)},
        ]
        query = (person, f"admitted-{domain}", True)
    elif variant == 8:
        facts = {(person, thing, True)}
        rules = [
            {"if": [(None, thing, True)], "then": (None, middle, True)},
            {"if": [(None, middle, True)], "then": (None, broad, True)},
            {"if": [(None, broad, True)], "then": (None, "tracked", True)},
            {"if": [(None, "tracked", True)], "then": (None, "documented", True)},
        ]
        query = (person, "documented", True)
    elif variant == 9:
        facts = {(person, thing, True)}
        rules = [{"if": [(None, thing, True)], "then": (None, middle, False)}]
        query = (person, middle, True)
    elif variant == 10:
        facts = {(person, "certified", True)}
        rules = [
            {"if": [(None, "inspected", True)], "then": (None, f"admitted-{domain}", True)},
            {"if": [(None, "certified", True)], "then": (None, f"admitted-{domain}", True)},
        ]
        query = (person, f"admitted-{domain}", True)
    else:
        # Clausal form of De Morgan: not(A or B) entails not A and not B.
        facts = {(person, "inspected", False), (person, "certified", False)}
        rules = []
        query = (person, "inspected", True)
    return facts, rules, query


def _solve_logic_program(
    facts: set[tuple[str, str, bool]], rules: list[dict[str, Any]], query: tuple[str, str, bool]
) -> str:
    closure = _forward_chain(facts, rules)
    positive = (query[0], query[1], True) in closure
    negative = (query[0], query[1], False) in closure
    if query[2]:
        if positive:
            return "True"
        if negative:
            return "False"
    else:
        if query in closure:
            return "True"
        if positive:
            return "False"
    return "Uncertain"


def _formal_logic_case(case: int) -> DecisionSample:
    thing, middle, broad, domain = _pick(DOMAINS, case)
    individual = _pick(("Aster", "Beryl", "Corin", "Dara", "Ember", "Fenn"), case)
    if case % 2 == 0:
        # Choice rows cycle exactly through True, False, and Uncertain; uncertain
        # cases rotate through affirming-the-consequent, existential-transfer,
        # and denying-the-antecedent fallacies.
        choice_index = case // 2
        truth_slot = choice_index % 3
        if truth_slot == 0:
            variant = (0, 1, 6, 8, 10)[(choice_index // 3) % 5]
        elif truth_slot == 1:
            variant = (2, 7, 9, 11)[(choice_index // 3) % 4]
        else:
            variant = (3, 4, 5)[(choice_index // 3) % 3]
    else:
        # Binary rows alternate entailment/non-entailment while rotating reasoning forms.
        if (case // 2) % 2 == 0:
            variant = (0, 1, 6, 8, 10)[(case // 4) % 5]
        else:
            variant = (2, 3, 4, 5, 7, 9, 11)[(case // 4) % 7]
    if variant == 0:  # universal chain, true
        premises = [
            f"Every {thing} is a {middle}.",
            f"Every {middle} is a {broad}.",
            f"{individual} is a {thing}.",
        ]
        query = f"{individual} is a {broad}."
    elif variant == 1:  # contrapositive, true
        premises = [
            f"If a record is a {thing}, then it is catalogued as a {middle}.",
            f"{individual} is not catalogued as a {middle}.",
        ]
        query = f"{individual} is not a {thing}."
    elif variant == 2:  # no X is Y, false query
        premises = [
            f"No {thing} is a {broad}.",
            f"{individual} is a {thing}.",
        ]
        query = f"{individual} is a {broad}."
    elif variant == 3:  # affirming consequent trap
        premises = [
            f"Every {thing} is a {middle}.",
            f"{individual} is a {middle}.",
        ]
        query = f"{individual} is a {thing}."
    elif variant == 4:  # existential non-transfer trap
        premises = [
            f"Some {thing}s are {middle}s.",
            f"Every {middle} is a {broad}.",
            f"{individual} is a {thing}.",
        ]
        query = f"{individual} is a {broad}."
    elif variant == 5:  # denying antecedent trap
        premises = [
            f"If a member is a {thing}, then the member is a {middle}.",
            f"{individual} is not a {thing}.",
        ]
        query = f"{individual} is not a {middle}."
    elif variant == 6:  # conjunction, true
        premises = [
            f"If a unit is inspected and certified, then it is admitted to the {domain}.",
            f"{individual} is inspected.",
            f"{individual} is certified.",
        ]
        query = f"{individual} is admitted to the {domain}."
    elif variant == 7:  # biconditional plus negated condition, so the positive claim is false
        premises = [
            f"{individual} is admitted to the {domain} if and only if {individual} is documented.",
            f"{individual} is not documented.",
        ]
        query = f"{individual} is admitted to the {domain}."
    elif variant == 8:  # four-hop transitive chain, true
        premises = [
            f"Every {thing} is a {middle}.",
            f"Every {middle} is a {broad}.",
            f"Every {broad} is tracked.",
            "Every tracked item is documented.",
            f"{individual} is a {thing}.",
        ]
        query = f"{individual} is documented."
    elif variant == 9:  # explicit none-of negative universal, false positive query
        premises = [
            f"None of the {thing}s are {middle}s.",
            f"{individual} is a {thing}.",
        ]
        query = f"{individual} is a {middle}."
    elif variant == 10:  # disjunctive antecedent, true
        premises = [
            f"If a unit is inspected or certified, then it is admitted to the {domain}.",
            f"{individual} is certified.",
        ]
        query = f"{individual} is admitted to the {domain}."
    else:  # De Morgan distribution of negation over disjunction, false
        premises = [
            f"It is not true that {individual} is inspected or certified.",
        ]
        query = f"{individual} is inspected."

    facts, rules, machine_query = _logic_program(variant, individual, thing, middle, broad, domain)
    truth = _solve_logic_program(facts, rules, machine_query)
    state = {
        "task_family": "formal_logic_deduction",
        "domain": domain,
        "premises": premises,
        "statement": query,
        "machine_logic": {
            "facts": sorted(list(fact) for fact in facts),
            "rules": [
                {
                    "if": [list(condition) for condition in rule["if"]],
                    "then": list(rule["then"]),
                }
                for rule in rules
            ],
            "query": list(machine_query),
        },
        "instruction": "Use deductive validity only; do not use unstated real-world assumptions.",
    }
    if case % 2 == 0:
        return _sample(
            family="formal_logic_deduction",
            case=case,
            kind="choice",
            state=state,
            question="Is the statement True, False, or Uncertain from the premises?",
            criteria={
                "True": "The premises logically entail the statement.",
                "False": "The premises logically entail that the statement is false.",
                "Uncertain": "The premises neither entail the statement nor its negation.",
            },
            label=truth,
            notes=f"variant={variant}",
        )
    # Binary form asks whether entailed. For False and Uncertain the answer is no.
    return _sample(
        family="formal_logic_deduction",
        case=case,
        kind="noul",
        state=state,
        question="Do the premises deductively entail the statement?",
        label="yes" if truth == "True" else "no",
        notes=f"variant={variant} truth={truth}",
    )


# ---------------------------------------------------------------------------
# Optional real-world train-split loaders

DatasetLoader = Callable[..., Any]


def _import_dataset_loader() -> DatasetLoader:
    from datasets import load_dataset

    return load_dataset


def _iter_limited(dataset: Any, limit: int, seed: int):
    rows = list(dataset) if isinstance(dataset, list) else dataset
    if hasattr(rows, "shuffle"):
        try:
            rows = rows.shuffle(seed=seed)
        except TypeError:
            pass
    for index, row in enumerate(rows):
        if index >= limit:
            break
        yield index, row


def load_logiqa_train(
    limit: int = 1000,
    seed: int = 2026,
    dataset_loader: DatasetLoader | None = None,
    allow_missing: bool = True,
) -> list[DecisionSample]:
    """Load LogiQA train rows as four-option choice samples."""

    try:
        loader = dataset_loader or _import_dataset_loader()
        data = loader("lucasmccabe/logiqa", split="train")
    except Exception as exc:
        if not allow_missing:
            raise
        logger.warning("skipping LogiQA train loader: %s", exc)
        return []
    samples: list[DecisionSample] = []
    for index, row in _iter_limited(data, limit, seed):
        options = [str(item) for item in row.get("options") or row.get("choices") or []]
        if len(options) != 4:
            continue
        answer = row.get("answer", row.get("correct_option", row.get("label", 0)))
        if isinstance(answer, str) and answer.isdigit():
            answer = int(answer)
        if isinstance(answer, str) and len(answer) == 1 and answer.lower() in "abcd":
            answer = "abcd".index(answer.lower())
        if not isinstance(answer, int) or not 0 <= answer < 4:
            continue
        correct = options[answer]
        samples.append(
            DecisionSample(
                id=f"hf-logiqa-train-{index:06d}",
                state={"passage": str(row.get("context") or row.get("text") or "")},
                question=str(row.get("question") or row.get("query") or "Which option follows logically?"),
                type="choice",
                criteria={option: f"Candidate answer {chr(65 + pos)}" for pos, option in enumerate(options)},
                hard_label=correct,
                slice="general_reasoning_nli",
                source="hf:lucasmccabe/logiqa:train",
                notes="LogiQA train split",
            )
        )
    return samples


def load_proofwriter_train(
    limit: int = 1000,
    seed: int = 2026,
    dataset_loader: DatasetLoader | None = None,
    allow_missing: bool = True,
) -> list[DecisionSample]:
    """Load ProofWriter train rows, skipping cleanly if unavailable or gated."""

    try:
        loader = dataset_loader or _import_dataset_loader()
        data = loader("tasksource/proofwriter", split="train")
    except Exception as exc:
        if not allow_missing:
            raise
        logger.warning("skipping ProofWriter train loader: %s", exc)
        return []
    labels = ["True", "False", "Unknown"]
    samples: list[DecisionSample] = []
    for index, row in _iter_limited(data, limit, seed):
        theory = str(row.get("theory") or row.get("context") or "")
        question = str(row.get("question") or row.get("hypothesis") or "")
        answer = row.get("answer", row.get("label"))
        if isinstance(answer, str):
            normalized = answer.strip().capitalize()
        elif isinstance(answer, int) and 0 <= answer < 3:
            normalized = labels[answer]
        else:
            continue
        if normalized not in labels or not theory or not question:
            continue
        samples.append(
            DecisionSample(
                id=f"hf-proofwriter-train-{index:06d}",
                state={"rules_and_facts": theory},
                question=f"Is this statement true, false, or unknown: {question}",
                type="choice",
                criteria={
                    "True": "Entailed by the facts and rules.",
                    "False": "Contradicted by the facts and rules.",
                    "Unknown": "Neither entailed nor contradicted.",
                },
                hard_label=normalized,
                slice="general_reasoning_nli",
                source="hf:tasksource/proofwriter:train",
                notes="ProofWriter train split",
            )
        )
    return samples


def load_contract_nli_train(
    limit: int = 1000,
    seed: int = 2026,
    dataset_loader: DatasetLoader | None = None,
    allow_missing: bool = True,
) -> list[DecisionSample]:
    """Load ContractNLI train rows as three-way contract entailment decisions."""

    try:
        loader = dataset_loader or _import_dataset_loader()
        data = loader("kiddothe2b/contract-nli", "contractnli_b", split="train")
    except Exception as exc:
        if not allow_missing:
            raise
        logger.warning("skipping ContractNLI train loader: %s", exc)
        return []
    # HF ClassLabel order is contradiction, entailment, neutral.
    mapping = {0: "Contradiction", 1: "Entailment", 2: "NotMentioned"}
    samples: list[DecisionSample] = []
    for index, row in _iter_limited(data, limit, seed):
        premise = str(row.get("premise") or row.get("contract") or "")
        hypothesis = str(row.get("hypothesis") or "")
        raw_label = row.get("label")
        if isinstance(raw_label, str):
            normalized = raw_label.replace(" ", "").replace("_", "").lower()
            label = {
                "entailment": "Entailment",
                "contradiction": "Contradiction",
                "notmentioned": "NotMentioned",
                "neutral": "NotMentioned",
            }.get(normalized)
        else:
            label = mapping.get(raw_label)
        if not premise or not hypothesis or label is None:
            continue
        samples.append(
            DecisionSample(
                id=f"hf-contractnli-train-{index:06d}",
                state={"contract_excerpt": premise},
                question=f"Does the contract excerpt entail or contradict this hypothesis: {hypothesis}",
                type="choice",
                criteria={
                    "Entailment": "The contract requires the hypothesis to be true.",
                    "Contradiction": "The contract requires the hypothesis to be false.",
                    "NotMentioned": "The contract does not resolve the hypothesis.",
                },
                hard_label=label,
                slice="general_reasoning_nli",
                source="hf:kiddothe2b/contract-nli:contractnli_b:train",
                notes="ContractNLI train split",
            )
        )
    return samples


# ---------------------------------------------------------------------------
# Dataset assembly, leakage filtering, CLI


def build_v6_samples(
    *,
    seed: int = 2026,
    n_temporal: int = 2000,
    n_roster: int = 1500,
    n_warranty: int = 1000,
    n_numeric: int = 1500,
    n_long_policy: int = 3000,
    n_formal_logic: int = 3000,
    include_hf: bool = False,
    hf_limit: int = 1000,
) -> list[DecisionSample]:
    """Build the complete deterministic v6 corpus.

    ``seed`` is part of the deterministic namespace; every per-family generator is
    indexed rather than dependent on global random consumption order.
    """

    samples: list[DecisionSample] = []
    for case in range(n_temporal):
        samples.append(_timezone_case(case))
    for case in range(n_roster):
        samples.append(_roster_case(case))
    for case in range(n_warranty):
        samples.append(_warranty_case(case))
    for case in range(n_numeric):
        samples.append(_numeric_case(case))
    for case in range(n_long_policy):
        samples.append(_long_policy_case(case))
    for case in range(n_formal_logic):
        samples.append(_formal_logic_case(case))
    if include_hf:
        samples.extend(load_logiqa_train(limit=hf_limit, seed=seed))
        samples.extend(load_proofwriter_train(limit=hf_limit, seed=seed))
        samples.extend(load_contract_nli_train(limit=hf_limit, seed=seed))
    random.Random(seed).shuffle(samples)
    return samples


def _read_eval_file(path: Path) -> list[DecisionSample]:
    if not path.exists():
        logger.warning("leakage reference does not exist: %s", path)
        return []
    try:
        return load_jsonl(path)
    except (OSError, ValueError):
        try:
            from data.build_dataset import load_benchmark_samples

            return load_benchmark_samples(path)
        except (OSError, TypeError, ValueError) as exc:
            logger.warning(
                "could not parse leakage reference %s as benchmark JSONL: %s", path, exc
            )
            return []


def _read_jevbench_dir(path: Path) -> list[DecisionSample]:
    """Read direct DecisionSample-compatible JSONL files under a benchmark directory."""

    rows: list[DecisionSample] = []
    if not path.exists():
        logger.warning("JevBench directory does not exist: %s", path)
        return rows
    for file in sorted(path.rglob("*.jsonl")):
        rows.extend(_read_eval_file(file))
    return rows


def _save_output(path: Path, samples: list[DecisionSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(json.dumps(sample.model_dump(mode="json"), ensure_ascii=False) + "\n")
    else:
        save_jsonl(path, samples)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n-temporal", type=int, default=2000)
    parser.add_argument("--n-roster", type=int, default=1500)
    parser.add_argument("--n-warranty", type=int, default=1000)
    parser.add_argument("--n-numeric", type=int, default=1500)
    parser.add_argument("--n-long-policy", type=int, default=3000)
    parser.add_argument("--n-formal-logic", type=int, default=3000)
    parser.add_argument("--include-hf", action="store_true")
    parser.add_argument("--exclude-jsonl", nargs="*", type=Path, default=[])
    parser.add_argument("--jevbench-dir", type=Path, default=Path("var/jevbench/datasets/public"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    samples = build_v6_samples(
        seed=args.seed,
        n_temporal=args.n_temporal,
        n_roster=args.n_roster,
        n_warranty=args.n_warranty,
        n_numeric=args.n_numeric,
        n_long_policy=args.n_long_policy,
        n_formal_logic=args.n_formal_logic,
        include_hf=args.include_hf,
    )

    eval_rows = _read_jevbench_dir(args.jevbench_dir)
    for path in args.exclude_jsonl:
        eval_rows.extend(_read_eval_file(path))
    before = len(samples)
    if eval_rows:
        samples, dropped = filter_benchmark_leakage(samples, eval_rows)
    else:
        dropped = []
    counts = Counter(sample.source for sample in samples)
    print(f"built={before} kept={len(samples)} dropped_leakage={len(dropped)}")
    for source in sorted(counts):
        print(f"source {source}: {counts[source]}")
    _save_output(args.output, samples)
    print(f"wrote {len(samples)} samples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
