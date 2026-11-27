"""Deterministic hard-reasoning synthetic samples with programmatically exact labels."""

from __future__ import annotations

import random
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from typing import Any
from zoneinfo import ZoneInfo

from data.schema import DecisionSample

SUBFAMILIES = (
    "long_policy",
    "temporal_numeric",
    "probability_tradeoff",
    "ambiguous_trap",
)

LONG_POLICY_OPTIONS = {
    "approve": "Approve because the controlling clauses establish eligibility.",
    "approve_with_vp_signoff": "Approve only because the required vice-president sign-off is documented.",
    "reject_expired": "Reject because the request is outside the controlling time window or every applicable allowance.",
    "escalate_legal": "Escalate to legal because a legal hold or restricted geography controls the case.",
    "defer_missing_doc": "Defer because required evidence or approval is missing.",
}


def _pick(values: list[Any] | tuple[Any, ...], index: int) -> Any:
    return values[index % len(values)]


def _case_rng(namespace: str, case: int) -> random.Random:
    return random.Random(f"hard_reasoning:{namespace}:{case}")


def _sample(
    family: str,
    case: int,
    kind: str,
    slice_name: str,
    *,
    state: dict[str, Any],
    question: str,
    hard_label: str | bool | None,
    criteria: dict[str, str] | None = None,
    target_dist: list[float] | None = None,
    lang: str = "en",
    notes: str,
) -> DecisionSample:
    return DecisionSample(
        id=f"hr-{family.replace('_', '-')}-{case:05d}",
        state=state,
        question=question,
        type=kind,  # type: ignore[arg-type]
        criteria=criteria,
        hard_label=hard_label,
        target_dist=target_dist,
        slice=slice_name,
        lang=lang,  # type: ignore[arg-type]
        source=f"hard_reasoning:{family}",
        notes=f"{family}: {notes}",
    )


def _money(amount: int | Decimal) -> str:
    return f"${int(amount):,}"


def _iso(day: date) -> str:
    return day.isoformat()


# ------------------------------- long_policy --------------------------------


def _evaluate_policy(spec: dict[str, Any], facts: dict[str, Any]) -> str:
    """Evaluate the same rule order printed in Section 7 of every policy."""

    if facts["legal_hold"] or facts["region"] in spec["restricted_regions"]:
        return "escalate_legal"
    if facts["filing_age_days"] > spec["filing_days"] or facts["request_date"] < spec["effective_date"]:
        return "reject_expired"
    if facts["missing_documents"]:
        return "defer_missing_doc"

    uses_override = (
        facts["tier"] in spec["strategic_tiers"] or facts["region"] in spec["override_regions"]
    )
    applicable_cap = spec["strategic_cap"] if uses_override else spec["standard_cap"]
    if facts["amount"] <= applicable_cap:
        return "approve"
    if facts["amount"] <= spec["exception_cap"] and facts["vp_signoff"]:
        return "approve_with_vp_signoff"
    if facts["amount"] <= spec["exception_cap"]:
        return "defer_missing_doc"
    return "reject_expired"


def _long_policy_spec(case: int) -> dict[str, Any]:
    standard_cap = 32_000 + (case % 6) * 4_500
    strategic_cap = standard_cap + 11_000 + (case % 4) * 2_500
    exception_cap = strategic_cap + 21_000 + (case % 5) * 3_000
    return {
        "policy_no": f"FP-{420 + case % 37}.{case % 9}",
        "owner": _pick(["Finance Operations", "Revenue Assurance", "Enterprise Services"], case),
        "standard_cap": standard_cap,
        "strategic_cap": strategic_cap,
        "exception_cap": exception_cap,
        "filing_days": 12 + case % 9,
        "effective_date": date(2024, 1 + case % 12, 1 + case % 27),
        "review_date": date(2027, 1 + (case + 4) % 12, 1 + (case + 9) % 27),
        "strategic_tiers": _pick(
            [["strategic", "regulated-enterprise"], ["strategic", "public-sector"], ["strategic"]],
            case,
        ),
        "override_regions": _pick(
            [["EU-West", "APAC-North"], ["Canada", "EU-North"], ["Japan", "EU-West"]], case
        ),
        "restricted_regions": _pick(
            [["Sanctioned-Region-7"], ["Embargoed-Zone-3"], ["Restricted-Market-11"]], case
        ),
        "required_docs": ["final invoice", "service restoration notice", "account reconciliation extract"],
    }


def _long_policy_facts(case: int, spec: dict[str, Any]) -> tuple[dict[str, Any], str]:
    target = _pick(list(LONG_POLICY_OPTIONS), case)
    normal_region = _pick(["US-East", "EU-West", "APAC-North", "Canada", "Japan"], case + 1)
    tier = _pick(["standard", "growth", "strategic", "regulated-enterprise"], case + 2)
    region = normal_region if normal_region not in spec["restricted_regions"] else "US-East"
    legal_hold = False
    filing_age = max(1, spec["filing_days"] - 2 - case % 3)
    missing_documents: list[str] = []
    vp_signoff = False
    amount = spec["standard_cap"] - 3_000 - (case % 5) * 500

    if target == "approve" and case % 2 == 0:
        tier = "strategic"
        amount = spec["standard_cap"] + 2_000 + (case % 4) * 700
        if amount > spec["strategic_cap"]:
            amount = spec["strategic_cap"] - 100
    elif target == "approve_with_vp_signoff":
        uses_override = tier in spec["strategic_tiers"] or region in spec["override_regions"]
        applicable = spec["strategic_cap"] if uses_override else spec["standard_cap"]
        amount = applicable + 3_500 + (case % 3) * 900
        if amount > spec["exception_cap"]:
            amount = spec["exception_cap"] - 500
        vp_signoff = True
    elif target == "reject_expired":
        filing_age = spec["filing_days"] + 1 + case % 5
        if case % 3 == 0:
            missing_documents = ["account reconciliation extract"]
    elif target == "escalate_legal":
        if case % 2 == 0:
            region = spec["restricted_regions"][0]
        else:
            legal_hold = True
        if case % 3 == 1:
            filing_age = spec["filing_days"] + 3
        if case % 3 == 2:
            missing_documents = ["service restoration notice"]
    elif target == "defer_missing_doc":
        missing_documents = [_pick(spec["required_docs"], case)]
        if case % 4 == 1:
            amount = spec["standard_cap"] + 1_500
            vp_signoff = False

    recovery_date = date(2025, 1 + (case + 2) % 12, 1 + (case + 11) % 26)
    request_date = recovery_date + timedelta(days=filing_age)
    if request_date < spec["effective_date"]:
        recovery_date = spec["effective_date"] + timedelta(days=20)
        request_date = recovery_date + timedelta(days=filing_age)

    facts = {
        "case_id": f"LP-{71000 + case * 17}",
        "customer": _pick(["Aster Logistics", "Beacon Health", "Cobalt Analytics", "Dacora Retail"], case),
        "region": region,
        "tier": tier,
        "amount": amount,
        "filing_age_days": filing_age,
        "recovery_date": recovery_date,
        "request_date": request_date,
        "legal_hold": legal_hold,
        "account_status": "good",
        "vp_signoff": vp_signoff,
        "missing_documents": missing_documents,
        "submitted_documents": [
            document for document in spec["required_docs"] if document not in missing_documents
        ],
    }
    return facts, target


def _policy_document_en(spec: dict[str, Any], case: int) -> str:
    caps = (
        f"standard allowance {_money(spec['standard_cap'])}, override allowance "
        f"{_money(spec['strategic_cap'])}, and exception ceiling {_money(spec['exception_cap'])}"
    )
    sections = [
        (
            "Section 1: Purpose and Scope\n"
            f"Policy {spec['policy_no']} governs goodwill credits, service-credit reimbursements, and "
            "commercial make-good payments handled by "
            f"{spec['owner']}. It applies to requests submitted after a verified service restoration and "
            "to amendments of earlier requests. It does not authorize cash refunds, tax gross-ups, or "
            "contract termination. Operational teams must use the controlling text in this document rather "
            "than ticket macros, onboarding summaries, or the retired quick-reference card. The scope note is "
            "intentionally broad, but breadth does not relax any eligibility condition in Sections 3 through 6. "
            f"For audit traceability the controlling numeric values are the {caps}."
        ),
        (
            "Section 2: Definitions and Evidence Standard\n"
            "A business day means a weekday in the requester's contracted region, excluding only holidays "
            "already published in the corporate calendar. documented means a ticket attachment or signed "
            "workflow event exists before the decision is made; a verbal recollection, forwarded screenshot "
            "without metadata, or planned future upload is not documented. The final invoice must show the "
            "affected service period, the reconciliation extract must reconcile the account ledger, and the "
            "service restoration notice must identify the restoration timestamp. Evidence created after a "
            "decision may support an appeal, but it cannot retroactively make an incomplete original request "
            "complete. Ambiguous evidence is treated as missing evidence."
        ),
        (
            "Section 3: Standard Eligibility\n"
            f"A request is ordinarily eligible only when the requester tier is covered, the account is in good "
            f"standing, the documented amount is at most {_money(spec['standard_cap'])}, and the requester "
            "submits the required evidence before the filing deadline. Amounts above the standard allowance "
            "are not automatically rejected because Sections 5 and 6 may supply a larger applicable allowance. "
            "This section is deliberately subordinate to the geographic and tier override in Section 6 and to "
            "the conflict rules in Section 7. Therefore an analyst who stops at the first numeric threshold in "
            "this section has not completed the required analysis."
        ),
        (
            "Section 4: Filing Window and Required Documentation\n"
            f"The complete request must be filed within {spec['filing_days']} calendar days after the service "
            "restoration notice. The filing package must include the final invoice, the service restoration "
            "notice, and the account reconciliation extract. If any required item is absent or ambiguous, the "
            "correct disposition is deferral for missing documentation unless a higher-precedence rule already "
            "requires rejection or legal escalation. A case does not become timely merely because the customer "
            "opened a chat before the deadline; the complete package controls. The deadline is calendar-day "
            "based even when the service ticket uses business-hour severity clocks."
        ),
        (
            "Section 5: Exceptions and Escalation Thresholds\n"
            f"Amounts above the applicable allowance but not above {_money(spec['exception_cap'])} may be "
            "approved only when vice-president sign-off is documented in the approval workflow before the "
            "decision. The sign-off must name the customer, amount, and case identifier. If that sign-off is "
            "missing, the case is deferred as missing required approval rather than approved subject to a "
            "future promise. No exception approval can cure a restricted-geography problem, a legal hold, or "
            "an expired filing. Finance directors may annotate the case, but their annotation is not a "
            "vice-president sign-off unless the workflow role explicitly says vice president."
        ),
        (
            "Section 6: Geographic and Tier Overrides\n"
            f"For tiers {', '.join(spec['strategic_tiers'])} or regions {', '.join(spec['override_regions'])}, "
            f"the applicable allowance is {_money(spec['strategic_cap'])} and this clause supersedes the "
            f"standard {_money(spec['standard_cap'])} allowance in Section 3. Requests touching "
            f"{', '.join(spec['restricted_regions'])} or an active legal hold must be escalated to legal before "
            "any financial eligibility decision. The restricted-geography control applies even when the amount "
            "is small, the customer is strategic, evidence is complete, and the filing is timely. Regional "
            "overrides affect only the financial allowance; they do not extend the filing window or eliminate "
            "documentation duties."
        ),
        (
            "Section 7: Precedence and Conflict Resolution\n"
            "When clauses conflict, evaluate in this exact order: first legal holds and restricted geographies; "
            "second effective-date and filing-window controls; third missing required documentation; fourth "
            "the geographic or tier override; fifth the standard eligibility rule; and sixth the vice-president "
            "exception. Section 7 supersedes Section 3 when a strategic tier or listed region supplies a higher "
            "applicable allowance, and it also supersedes any manager note that attempts to reorder these "
            "controls. A complete exception cannot beat an expired filing, while a timely but incomplete "
            "request must be deferred rather than rejected as ineligible. Analysts must cite the controlling "
            "section number in the decision record."
        ),
        (
            "Section 8: Effective Dates and Superseded Revisions\n"
            f"This revision is effective on {_iso(spec['effective_date'])} and remains controlling until "
            "replaced in writing. "
            f"The review date {_iso(spec['review_date'])} is a scheduled policy-review checkpoint, "
            "not an expiration date, and it does not end this revision's controlling force. "
            "Revision 2023-A used lower "
            "informal thresholds and a shorter manager-approval path, but that revision is not operative for "
            "requests governed by this document. An appendix, spreadsheet, or support macro copied from the "
            "2023-A revision is a distractor unless it expressly incorporates this revision. Requests filed "
            "before the effective date are outside the controlling time window for this revision and are "
            "handled as time-barred under the decision taxonomy."
        ),
    ]
    optional = [
        (
            "Section 9: Audit and Quality Control\n"
            "The decision record must retain the amount calculation, filing-date calculation, evidence list, "
            "role of each approver, region, tier, and the exact section relied upon. Quality reviewers sample "
            "both approvals and non-approvals. A missing audit citation does not change the substantive answer, "
            "but it is a process defect that must be corrected. Audit notes cannot create a new exception."
        ),
        (
            "Section 10: Non-controlling Operational Appendix\n"
            "The appendix reminds teams to communicate courteously, preserve customer evidence, and avoid "
            "promising outcomes before review. It is operational guidance only. In any conflict with Sections "
            "1 through 8, the earlier numbered sections control, and within those sections the precedence order "
            "in Section 7 controls."
        ),
    ]
    sections.extend(optional[: 1 + case % 2])
    document = "\n\n".join(sections)
    if len(document) < 2500:
        document += (
            "\n\nSection 11: Implementation Detail\n"
            "For completeness, analysts must independently verify each date, amount, role, region, tier, and "
            "document attachment before selecting a disposition. This implementation detail does not add a "
            "separate exception; it restates the evidence discipline already required by the policy."
        )
    return document


def _policy_document_ja(spec: dict[str, Any], case: int) -> str:
    del case
    sections = [
        (
            "Section 1: 目的と適用範囲\n"
            f"本ポリシー{spec['policy_no']}は、サービス復旧後の善意クレジット、返金相当額、および"
            f"{spec['owner']}が扱う商業上の補償に適用される。チケット用マクロ、入社時の要約、"
            "旧版の早見表ではなく、本文書の現行条項を使わなければならない。適用範囲は広いが、"
            "第3条から第6条の要件を緩めるものではない。監査上の基準額は、通常上限"
            f"{_money(spec['standard_cap'])}、上書き上限{_money(spec['strategic_cap'])}、例外上限"
            f"{_money(spec['exception_cap'])}である。"
        ),
        (
            "Section 2: 定義と証拠水準\n"
            "「文書化された」とは、決定前にチケット添付または署名済みワークフロー記録が存在することを意味する。"
            "口頭の記憶、メタデータのない転送画像、後でアップロードする予定の資料は証拠にならない。"
            "最終請求書には影響期間が必要で、調整抽出票には台帳との一致が必要で、復旧通知には復旧時刻が必要である。"
            "決定後に作られた資料は再審査では使えるが、当初申請を完全だったことにはできない。曖昧な証拠は"
            "不足している証拠として扱う。"
        ),
        (
            "Section 3: 標準 eligibility\n"
            f"通常は、対象ティアであること、口座に滞納がないこと、文書化された金額が{_money(spec['standard_cap'])}以下であること、"
            "必要資料が期限前にそろっていることが必要である。標準上限を超えても、第5条または第6条によって"
            "適用上限が変わることがあるため、直ちに却下してはならない。本条は第6条の地域・ティア上書きと"
            "第7条の優先順位に従属する。最初に見つけた金額だけで判断するのは誤りである。"
        ),
        (
            "Section 4: 申請期限と必要資料\n"
            f"完全な申請は、サービス復旧通知後{spec['filing_days']}暦日以内に提出されなければならない。"
            "必要資料は最終請求書、復旧通知、口座調整抽出票である。いずれかが欠けているか曖昧な場合、"
            "より上位の却下または法務エスカレーション事由がない限り、資料不足として延期する。"
            "期限前にチャットを開いただけでは完全な申請にならない。サービス監視が営業時間制でも、"
            "この期限は暦日で計算する。"
        ),
        (
            "Section 5: 例外とエスカレーション閾値\n"
            f"適用上限を超え、例外上限{_money(spec['exception_cap'])}以下の金額は、決定前に副社長承認が"
            "ワークフローへ記録されている場合だけ承認できる。承認には顧客名、金額、案件番号が必要である。"
            "承認が欠けている場合は、将来の約束を条件に承認するのではなく、必要承認の不足として延期する。"
            "例外承認は、制限地域、法務ホールド、期限切れを治癒しない。財務ディレクターの注記は、"
            "役割が明示的に副社長でない限り副社長承認ではない。"
        ),
        (
            "Section 6: 地域およびティア上書き\n"
            f"ティア{', '.join(spec['strategic_tiers'])}または地域{', '.join(spec['override_regions'])}では、"
            f"適用上限は{_money(spec['strategic_cap'])}となり、第3条の標準上限をsupersedesする。"
            f"{', '.join(spec['restricted_regions'])}に関係する申請または有効な法務ホールドは、"
            "金額判断より先に法務へエスカレーションする。この統制は、金額が小さく、戦略顧客で、資料が完全で、"
            "申請が期限内でも優先される。地域上書きは金額上限だけを変え、申請期限や資料義務を免除しない。"
        ),
        (
            "Section 7: 優先順位と競合解決\n"
            "条項が競合するときは、法務ホールドと制限地域、有効日と申請期限、必要資料の不足、地域・ティア上書き、"
            "標準 eligibility、副社長例外の順に評価する。戦略ティアまたは指定地域が高い適用上限を持つ場合、"
            "Section 7はSection 3をsupersedesする。また、この順序を変えようとする管理者メモよりも優先される。"
            "完全な例外でも期限切れには勝てず、期限内だが不完全な申請は不適格却下ではなく資料不足で延期する。"
            "決定記録には根拠とした条項番号を残さなければならない。"
        ),
        (
            "Section 8: 有効日と廃止版\n"
            f"本改版は{_iso(spec['effective_date'])}に有効となり、書面で置き換えられるまで適用される。"
            f"{_iso(spec['review_date'])}の見直し日は定期的な確認時点であり、失効日ではなく、"
            "この改版の適用を終了させない。2023-A版には低い非公式上限と短い管理者承認経路があったが、"
            "本文書が適用される申請では無効である。2023-A版を複写した付録、表計算、支援マクロは、"
            "現行版を明示的に引用しない限り判断根拠にできない。有効日前の申請は現行版の時間枠外であり、"
            "決定分類上は期限外として扱う。"
        ),
        (
            "Section 9: 監査と品質管理\n"
            "決定記録には、金額計算、申請日計算、証拠一覧、承認者の役割、地域、ティア、根拠条項を保存する。"
            "品質レビューは承認と非承認の両方を抽出する。監査引用の欠落は実体的な結論を変えないが、"
            "修正すべき手続き上の欠陥である。監査メモは新しい例外を作らない。"
        ),
        (
            "Section 10: 判断記録の作成手順と非拘束付録\n"
            "担当者は、まず法務ホールドと制限地域を確認し、次に申請日と有効日を突き合わせる。"
            "その後に添付資料の有無を確認し、地域またはティアの上書きがあるかを判断して、最後に例外承認の"
            "役割と記録時刻を確認する。各確認では、参照した条項、入力値、計算結果、証拠番号、確認時刻を"
            "一行ずつ残す。この手順は判断を速めるためのものであり、第7条の順序を変更する権限はない。"
            "二つの条項が同時に成立するように見える場合でも、上位の条項だけを結論の根拠に使い、"
            "下位の条項は説明用の補足として扱う。付録のチェックリストは、顧客への丁寧な連絡、証拠の保存、"
            "未確定事項の明示を促すが、運用上の注意であって本文より優先しない。旧しおりの簡易図は教育用途に限られ、"
            "現行案件の判断根拠にはできない。担当者が判断に迷う場合でも、推測で新しい例外を作らず、"
            "不足している事実を不足しているものとして記録する。例えば、復旧通知が画像だけで送信時刻を確認できないときは、"
            "通知が存在するとみなさず、どの項目を誰がいつ確認できなかったかを残す。承認者の肩書きが略称だけの場合も、"
            "正式な役職がワークフローで確認できるまで副社長承認として扱わない。この確認例は判断結果を変える例外ではなく、"
            "曖昧な証拠を拡大解釈しないための運用注意である。月末の大量処理でも同じ順序と同じ証拠水準を使い、"
            "処理件数を理由に確認項目を省略してはならない。"
        ),
    ]
    return "\n\n".join(sections)


def _build_long_policy(case: int) -> DecisionSample:
    lang = "ja" if (case // 10) % 2 == 1 else "en"
    spec = _long_policy_spec(case)
    facts, expected = _long_policy_facts(case, spec)
    computed = _evaluate_policy(spec, facts)
    if computed != expected:
        raise AssertionError(f"long_policy construction mismatch: {computed} != {expected}")

    document = (
        _policy_document_ja(spec, case) if lang == "ja" else _policy_document_en(spec, case)
    )
    if not 2500 <= len(document) <= 7500:
        raise AssertionError(f"policy document length out of range: {len(document)}")

    if lang == "ja":
        narrative = (
            f"案件{facts['case_id']}: {facts['customer']}は{facts['region']}の{facts['tier']}ティアで、"
            f"{_money(facts['amount'])}のクレジットを申請した。復旧日は{_iso(facts['recovery_date'])}、"
            f"申請日は{_iso(facts['request_date'])}、経過日数は{facts['filing_age_days']}日である。"
            f"提出資料は{', '.join(facts['submitted_documents']) or 'なし'}。"
            f"不足資料は{', '.join(facts['missing_documents']) or 'なし'}。"
            f"副社長承認は{'記録済み' if facts['vp_signoff'] else '未記録'}で、"
            f"口座は良好な状態であり、法務ホールドは{'有効' if facts['legal_hold'] else 'なし'}である。"
        )
        question = "現行ポリシーの優先順位を適用すると、この申請に必要な決定はどれですか。"
        noul_question = (
            "現行ポリシー上、この申請は通常承認または記録済み副社長承認つき承認として許可されますか。"
        )
    else:
        narrative = (
            f"Case {facts['case_id']}: {facts['customer']} is a {facts['tier']} customer in "
            f"{facts['region']} requesting {_money(facts['amount'])}. Service recovery occurred on "
            f"{_iso(facts['recovery_date'])}; the complete request is dated {_iso(facts['request_date'])}, "
            f"which is {facts['filing_age_days']} calendar days later. Submitted documents: "
            f"{', '.join(facts['submitted_documents']) or 'none'}. Missing documents: "
            f"{', '.join(facts['missing_documents']) or 'none'}. VP sign-off is "
            f"{'recorded' if facts['vp_signoff'] else 'not recorded'}; the account is in good standing; "
            f"legal hold is {'active' if facts['legal_hold'] else 'not active'}."
        )
        question = "Applying the precedence clauses in the controlling policy, which decision is required?"
        noul_question = (
            "Under the controlling policy, may this request be permitted either as an ordinary approval "
            "or as an approval supported by the documented VP sign-off?"
        )

    state = {
        "policy_document": document,
        "case_file": {
            "narrative": narrative,
            "facts": {
                key: (_iso(value) if isinstance(value, date) else value)
                for key, value in facts.items()
            },
        },
        "policy_metadata": {
            "revision": spec["policy_no"],
            "effective_date": _iso(spec["effective_date"]),
            "review_date": _iso(spec["review_date"]),
        },
    }
    kind = "choice" if case % 2 == 0 else "noul"
    slice_name = "ja_core" if lang == "ja" else _pick(["routing_workflow", "agent_harness"], case)
    if kind == "choice":
        return _sample(
            "long_policy",
            case,
            kind,
            slice_name,
            state=state,
            question=question,
            criteria=dict(LONG_POLICY_OPTIONS),
            hard_label=computed,
            lang=lang,
            notes=f"long multi-section precedence policy outcome={computed}",
        )
    return _sample(
        "long_policy",
        case,
        kind,
        slice_name,
        state=state,
        question=noul_question,
        hard_label="yes" if computed in {"approve", "approve_with_vp_signoff"} else "no",
        lang=lang,
        notes=f"long multi-section precedence policy permitted={computed}",
    )


# ---------------------------- temporal_numeric ------------------------------


def _money_decimal(cents: Decimal) -> str:
    return f"{(cents / Decimal(100)).quantize(Decimal('0.01')):,}"


def _indexed_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"_index": index, **row} for index, row in enumerate(rows)]


def _spend_case(case: int, kind: str) -> DecisionSample:
    cap_cents = Decimal(420_000 + (case % 7) * 35_000)
    count = 8 + case % 8
    rows: list[dict[str, Any]] = []
    subtotal = Decimal(0)
    for index in range(count - 1):
        amount_cents = Decimal(22_000 + ((case + index * 5) % 9) * 4_700)
        rebate = Decimal((index + case) % 4) * Decimal("2.5")
        proration = Decimal("87.5") + Decimal((index + case) % 4) * Decimal("2.5")
        adjusted = amount_cents * (Decimal(100) - rebate) / Decimal(100) * proration / Decimal(100)
        subtotal += adjusted
        rows.append(
            {
                "record_id": f"sp-{case}-{index}",
                "date": f"2025-{1 + (case + index) % 12:02d}-{1 + (index * 3 + case) % 27:02d}",
                "amount": _money_decimal(amount_cents),
                "rebate_percent": str(rebate),
                "prorated_percent": str(proration),
                "cost_center": _pick(["edge", "ingest", "support", "analytics"], index),
            }
        )

    target_ratio = Decimal(_pick(["0.92", "1.07", "0.975", "1.035"], case // 8))
    desired_total = cap_cents * target_ratio
    final_amount = max(Decimal(8_000), desired_total - subtotal).quantize(Decimal(1))
    final_adjusted = final_amount
    subtotal += final_adjusted
    rows.append(
        {
            "record_id": f"sp-{case}-{count - 1}",
            "date": f"2025-{1 + (case + count) % 12:02d}-{2 + (count * 2 + case) % 26:02d}",
            "amount": _money_decimal(final_amount),
            "rebate_percent": "0",
            "prorated_percent": "100",
            "cost_center": "shared-platform",
        }
    )
    ratio = subtotal / cap_cents
    if ratio > Decimal(1):
        label = "cap_exceeded_throttle_required"
        within_cap = False
    elif ratio >= Decimal("0.95"):
        label = "within_cap_watch_buffer"
        within_cap = True
    else:
        label = "within_cap_no_action"
        within_cap = True

    records = _indexed_records(rows)
    state = {
        "task_family": "tiered_cloud_budget_reconciliation",
        "budget_rule": {
            "formula": "sum(amount * (1 - rebate_percent/100) * prorated_percent/100)",
            "tier_cap": _money_decimal(cap_cents),
            "watch_buffer_percent": "95",
            "currency": "USD",
            "rounding_rule": "compare exact decimal values before display rounding",
        },
        "records": records,
        "finance_note": (
            "Rebates reduce the amount before proration is applied. Reserved capacity credits are already "
            "included in the rebate column; do not subtract them a second time. The tier cap is a hard cap, "
            "while the watch buffer is only an operational warning band."
        ),
        "computed_context": {
            "record_count": count,
            "quarter": f"Q{1 + case % 4}-2025",
            "ledger_serial": f"budget-{9000 + case}",
        },
    }
    slice_name = _pick(["general_reasoning_nli", "routing_workflow"], case)
    if kind == "noul":
        return _sample(
            "temporal_numeric",
            case,
            kind,
            slice_name,
            state=state,
            question=(
                "After applying every rebate before proration, is exact cumulative adjusted spend "
                "at or below the tier cap?"
            ),
            hard_label="yes" if within_cap else "no",
            notes=f"temporal_numeric spend cap exact_ratio={ratio:.6f}",
        )
    criteria = {
        "within_cap_no_action": "Adjusted spend is below 95% of the cap.",
        "within_cap_watch_buffer": "Adjusted spend is at or above 95% but not above the cap.",
        "cap_exceeded_throttle_required": "Adjusted spend is above the exact cap.",
        "cannot_determine": "The ledger lacks enough information to make the comparison.",
    }
    return _sample(
        "temporal_numeric",
        case,
        kind,
        slice_name,
        state=state,
        question="Which budget disposition follows from exact adjusted cumulative spend?",
        criteria=criteria,
        hard_label=label,
        notes=f"temporal_numeric spend cap exact_ratio={ratio:.6f}",
    )


def _overlap_seconds(
    left_start: datetime, left_end: datetime, right_start: datetime, right_end: datetime
) -> float:
    start = max(left_start, right_start)
    end = min(left_end, right_end)
    return max(0.0, (end - start).total_seconds())


def _business_minutes(
    start_utc: datetime,
    end_utc: datetime,
    zone_name: str,
    maintenance_utc: list[tuple[datetime, datetime]],
) -> int:
    zone = ZoneInfo(zone_name)
    start = start_utc.astimezone(zone)
    end = end_utc.astimezone(zone)
    total_seconds = 0.0
    current = start.date()
    while current <= end.date():
        if current.weekday() < 5:
            business_start = datetime.combine(current, time(9, 0), tzinfo=zone)
            business_end = datetime.combine(current, time(17, 0), tzinfo=zone)
            overlap_start = max(start, business_start)
            overlap_end = min(end, business_end)
            if overlap_end > overlap_start:
                total_seconds += (overlap_end - overlap_start).total_seconds()
                for maint_start, maint_end in maintenance_utc:
                    total_seconds -= _overlap_seconds(
                        overlap_start,
                        overlap_end,
                        maint_start.astimezone(zone),
                        maint_end.astimezone(zone),
                    )
        current += timedelta(days=1)
    return int(total_seconds // 60)


def _sla_case(case: int, kind: str) -> DecisionSample:
    zone_name = _pick(["UTC", "Asia/Tokyo", "America/Los_Angeles"], case)
    zone = ZoneInfo(zone_name)
    sla_minutes = 120 + (case % 4) * 30
    maintenance_minutes = 15 + (case % 4) * 5
    subtype_cycle = case // 2
    sla_instance = subtype_cycle // 4
    breach = sla_instance % 2 == 0
    margin = 20 + case % 3 * 5
    gross_minutes = sla_minutes + maintenance_minutes + (margin if breach else -margin)
    base_day = date(2025, 3, 10) + timedelta(days=case % 5)
    start_local = datetime.combine(base_day, time(9, 15), tzinfo=zone)
    start_utc = start_local.astimezone(UTC)
    maintenance_start = start_utc + timedelta(minutes=35)
    maintenance_end = maintenance_start + timedelta(minutes=maintenance_minutes)
    end_utc = start_utc + timedelta(minutes=gross_minutes)
    counted = _business_minutes(
        start_utc, end_utc, zone_name, [(maintenance_start, maintenance_end)]
    )
    breached = counted > sla_minutes

    rows = [
        {
            "event": "customer_reported",
            "ts_utc": start_utc.isoformat(),
            "detail": "first reproducible customer impact report",
        },
        {
            "event": "monitor_alarm",
            "ts_utc": (start_utc + timedelta(minutes=8)).isoformat(),
            "detail": "regional error-rate alarm confirmed",
        },
        {
            "event": "maintenance_start",
            "ts_utc": maintenance_start.isoformat(),
            "detail": "approved database maintenance begins",
        },
        {
            "event": "maintenance_end",
            "ts_utc": maintenance_end.isoformat(),
            "detail": "approved database maintenance ends",
        },
        {
            "event": "mitigation_deployed",
            "ts_utc": (start_utc + timedelta(minutes=max(50, gross_minutes // 2))).isoformat(),
            "detail": "traffic shifted to standby worker pool",
        },
        {
            "event": "service_recovered",
            "ts_utc": end_utc.isoformat(),
            "detail": "error rate returned below recovery threshold",
        },
        {
            "event": "customer_confirmed",
            "ts_utc": (end_utc + timedelta(minutes=7)).isoformat(),
            "detail": "customer confirmed recovery; outside measurement interval",
        },
        {
            "event": "postmortem_opened",
            "ts_utc": (end_utc + timedelta(minutes=19)).isoformat(),
            "detail": "postmortem opened; not part of service outage measurement",
        },
    ]
    if count := case % 4:
        for extra in range(count):
            rows.insert(
                5,
                {
                    "event": f"checkpoint_{extra}",
                    "ts_utc": (start_utc + timedelta(minutes=65 + extra * 17)).isoformat(),
                    "detail": "intermediate health checkpoint logged by incident commander",
                },
            )
    state = {
        "task_family": "business_hours_sla",
        "incident_id": f"INC-{8300 + case * 29}",
        "sla_contract": {
            "sla_minutes": sla_minutes,
            "business_hours": "09:00-17:00 weekdays in contract_timezone",
            "contract_timezone": zone_name,
            "exclude": "approved maintenance windows overlapping the outage",
            "measurement": "from customer_reported to service_recovered, exclusive of excluded overlap",
        },
        "records": _indexed_records(rows),
        "incident_log_note": (
            "All timestamps are ISO-8601. Convert zones before comparing; wall-clock ordering in two different "
            "zones is not sufficient. The customer confirmation and postmortem records are operational evidence "
            "but occur outside the measurement endpoints."
        ),
    }
    slice_name = _pick(["routing_workflow", "general_reasoning_nli"], case + 1)
    if kind == "noul":
        return _sample(
            "temporal_numeric",
            case,
            kind,
            slice_name,
            state=state,
            question=(
                "After timezone conversion and exclusion of approved maintenance overlap, did the incident "
                "breach the business-hours SLA?"
            ),
            hard_label="yes" if breached else "no",
            notes=f"temporal_numeric sla counted_minutes={counted} sla={sla_minutes}",
        )
    criteria = {
        "within_sla": "Counted business minutes are at or below the contractual SLA.",
        "breached_sla": "Counted business minutes are strictly above the contractual SLA.",
        "maintenance_only": "All impact occurred inside an approved maintenance window.",
        "insufficient_logs": "The records do not provide enough timing evidence.",
    }
    return _sample(
        "temporal_numeric",
        case,
        kind,
        slice_name,
        state=state,
        question="Which SLA determination follows from the incident records?",
        criteria=criteria,
        hard_label="breached_sla" if breached else "within_sla",
        notes=f"temporal_numeric sla counted_minutes={counted} sla={sla_minutes}",
    )


def _version_tuple(text: str) -> tuple[int, int, int]:
    major, minor, patch = text.split(".")
    return int(major), int(minor), int(patch)


def _parse_constraint(raw: str, version: str) -> bool:
    actual = _version_tuple(version)
    if raw.startswith(">="):
        return actual >= _version_tuple(raw[2:])
    if raw.startswith("<"):
        return actual < _version_tuple(raw[1:])
    raise ValueError(f"unsupported constraint {raw}")


def _semver_case(case: int, kind: str) -> DecisionSample:
    minor = 2 + case % 5
    patch = 4 + case % 6
    correct = f"2.{minor}.{patch}"
    constraints = {
        "api": [f">=2.{minor}.0", "<3.0.0"],
        "worker": [f">=2.{minor}.{max(0, patch - 2)}", f"<2.{minor + 1}.0"],
        "batch": [f">=2.{minor}.{patch}", f"<2.{minor}.{patch + 1}"],
        "ui": [f">=2.{max(0, minor - 1)}.0", "<3.0.0"],
    }
    candidates = [correct, f"2.{minor}.{patch + 1}", f"2.{minor + 1}.0", f"1.{minor + 8}.9", "3.0.0"]
    valid = [candidate for candidate in candidates if all(
        _parse_constraint(raw, candidate) for service_constraints in constraints.values() for raw in service_constraints
    )]
    if valid != [correct]:
        raise AssertionError(f"semver construction produced valid={valid}, correct={correct}")

    invalid_candidates = [candidate for candidate in candidates if candidate != correct]
    rng = _case_rng("semver-candidates", case)
    rng.shuffle(invalid_candidates)
    gold_position = case % len(candidates)
    ordered_candidates = (
        invalid_candidates[:gold_position] + [correct] + invalid_candidates[gold_position:]
    )
    if ordered_candidates[gold_position] != correct:
        raise AssertionError("semver gold candidate insertion mismatch")

    rows = [
        {
            "record_type": "service_constraint",
            "service": service,
            "constraints": values,
            "owner": _pick(["platform", "runtime", "data", "interface"], index),
        }
        for index, (service, values) in enumerate(constraints.items())
    ]
    for index, candidate in enumerate(ordered_candidates):
        rows.append(
            {
                "record_type": "candidate_scan",
                "candidate": candidate,
                "security_scan": "pass" if candidate != f"1.{minor + 8}.9" else "fail",
                "artifact_repo": f"registry/internal-{case}-{index}",
            }
        )
    for candidate in ordered_candidates:
        rows.append(
            {
                "record_type": "release_note",
                "candidate": candidate,
                "summary": "release notes are available for operational review",
            }
        )
    if len(rows) > 15:
        raise AssertionError("semver record count too high")

    state = {
        "task_family": "semver_constraint_solver",
        "dependency_policy": (
            "A candidate must satisfy every constraint from all four services. Security-scan failures are "
            "operationally undesirable, but the asked compatibility decision is determined by the semantic "
            "version constraints."
        ),
        "records": _indexed_records(rows),
        "release_context": {
            "release_train": f"2025.{1 + case % 12}",
            "freeze_ticket": f"REL-{4400 + case}",
            "services": sorted(constraints),
        },
    }
    slice_name = _pick(["general_reasoning_nli", "routing_workflow"], case)
    if kind == "noul":
        selectable_invalid = [candidate for candidate in ordered_candidates if candidate != correct]
        candidate = (
            correct
            if (case // 8) % 2 == 0
            else selectable_invalid[(case // 8) % len(selectable_invalid)]
        )
        answer = all(
            _parse_constraint(raw, candidate)
            for service_constraints in constraints.values()
            for raw in service_constraints
        )
        if candidate != correct and answer:
            raise AssertionError("semver invalid noul selection unexpectedly satisfied constraints")
        return _sample(
            "temporal_numeric",
            case,
            kind,
            slice_name,
            state={**state, "candidate_under_review": candidate},
            question=f"Does candidate version {candidate} satisfy every service constraint?",
            hard_label="yes" if answer else "no",
            notes=f"temporal_numeric semver candidate={candidate} valid={answer}",
        )
    criteria = {
        candidate: f"Select version {candidate} for the coordinated release."
        for candidate in ordered_candidates
    }
    return _sample(
        "temporal_numeric",
        case,
        kind,
        slice_name,
        state=state,
        question="Which dependency version satisfies all four service constraints?",
        criteria=criteria,
        hard_label=correct,
        notes=f"temporal_numeric semver correct={correct}",
    )


def _timestamp_case(case: int, kind: str) -> DecisionSample:
    base = datetime(2025, 1, 14, 16, 0, tzinfo=UTC)
    zones = [
        ("UTC", UTC),
        ("JST", timezone(timedelta(hours=9), "JST")),
        ("PST", timezone(timedelta(hours=-8), "PST")),
    ]
    rows: list[dict[str, Any]] = []
    instants: list[tuple[str, datetime]] = []
    count = 8 + case % 4
    event_keys = _case_rng("timestamp-ids", case).sample(range(count), count)
    for index, event_key in enumerate(event_keys):
        zone_name, zone = zones[(index + case) % len(zones)]
        instant = base + timedelta(minutes=(index - count // 2) * (11 + case % 5) + (index % 3) * 2)
        local = instant.astimezone(zone)
        event_id = f"evt-{case}-{event_key}"
        rows.append(
            {
                "event_id": event_id,
                "local_zone": zone_name,
                "timestamp": local.isoformat(),
                "system": _pick(["ingest", "billing", "auth", "worker"], index),
                "severity": _pick(["info", "warning", "critical"], index + 1),
            }
        )
        instants.append((event_id, instant))
    earliest_id, earliest = min(instants, key=lambda item: item[1])
    latest_id, latest = max(instants, key=lambda item: item[1])

    presentation_rows = list(rows)
    row_rng = _case_rng("timestamp-records", case)
    row_rng.shuffle(presentation_rows)
    indexed_records = _indexed_records(presentation_rows)
    recomputed_instants = [
        (row["event_id"], datetime.fromisoformat(row["timestamp"]).astimezone(UTC))
        for row in indexed_records
    ]
    recomputed_earliest_id, recomputed_earliest = min(recomputed_instants, key=lambda item: item[1])
    recomputed_latest_id, recomputed_latest = max(recomputed_instants, key=lambda item: item[1])
    if (recomputed_earliest_id, recomputed_earliest) != (earliest_id, earliest):
        raise AssertionError("timestamp record shuffle changed the earliest instant")
    if (recomputed_latest_id, recomputed_latest) != (latest_id, latest):
        raise AssertionError("timestamp record shuffle changed the latest instant")

    deadline = base + timedelta(minutes=(case % 4 - 1) * 17)
    before_count = sum(instant < deadline for _, instant in instants)
    subject_id, subject_instant = instants[case % len(instants)]
    subject_before = subject_instant < deadline

    state = {
        "task_family": "cross_timezone_timestamp_ordering",
        "comparison_rule": (
            "Normalize every ISO-8601 timestamp to an absolute instant before ordering. Zone labels are "
            "part of the offset annotation; do not sort the displayed wall-clock strings."
        ),
        "deadline_utc": deadline.isoformat(),
        "records": indexed_records,
        "audit_note": (
            "The table intentionally interleaves UTC, JST, and PST representations. Entries can appear out "
            "of order when read top-to-bottom because collection shards flush independently."
        ),
        "incident_context": {"window": f"window-{case % 6}", "event_count": count},
    }
    slice_name = _pick(["general_reasoning_nli", "routing_workflow"], case + 1)
    if kind == "noul":
        return _sample(
            "temporal_numeric",
            case,
            kind,
            slice_name,
            state=state,
            question=f"Did event {subject_id} occur before the UTC deadline after zone normalization?",
            hard_label="yes" if subject_before else "no",
            notes=(
                f"temporal_numeric timestamp subject={subject_id} before={subject_before} "
                f"before_count={before_count}"
            ),
        )
    use_latest = (case // 8) % 2 == 1
    correct = latest_id if use_latest else earliest_id
    selected_instant = latest if use_latest else earliest
    recomputed_correct = recomputed_latest_id if use_latest else recomputed_earliest_id
    if correct != recomputed_correct:
        raise AssertionError("timestamp choice label does not match recomputed records")

    option_rng = _case_rng("timestamp-options", case)
    shuffled_noncorrect = [event_id for event_id, _ in instants if event_id != correct]
    option_rng.shuffle(shuffled_noncorrect)
    required_noncorrect = [
        event_id
        for event_id in (earliest_id, latest_id)
        if event_id != correct
    ]
    fillers = [event_id for event_id in shuffled_noncorrect if event_id not in required_noncorrect]
    selected_noncorrect = required_noncorrect + fillers[: 4 - len(required_noncorrect)]
    option_rng.shuffle(selected_noncorrect)
    gold_position = case % 5
    option_ids = (
        selected_noncorrect[:gold_position] + [correct] + selected_noncorrect[gold_position:]
    )
    if len(option_ids) != 5 or correct not in option_ids:
        raise AssertionError("timestamp option construction dropped the correct extreme")
    if not {earliest_id, latest_id}.issubset(option_ids):
        raise AssertionError("timestamp option construction dropped an extreme event")
    criteria = {
        event_id: f"Event {event_id} is the {'latest' if use_latest else 'earliest'} absolute instant."
        for event_id in option_ids
    }
    return _sample(
        "temporal_numeric",
        case,
        kind,
        slice_name,
        state=state,
        question=(
            "After normalizing all timestamps, which event is the latest absolute instant?"
            if use_latest
            else "After normalizing all timestamps, which event is the earliest absolute instant?"
        ),
        criteria=criteria,
        hard_label=correct,
        notes=f"temporal_numeric timestamp correct={correct} instant={selected_instant.isoformat()}",
    )


def _build_temporal_numeric(case: int) -> DecisionSample:
    kind = "choice" if case % 2 == 0 else "noul"
    subtype = (case // 2) % 4
    builders = {
        0: _spend_case,
        1: _sla_case,
        2: _semver_case,
        3: _timestamp_case,
    }
    return builders[subtype](case, kind)


# --------------------------- probability_tradeoff ---------------------------


def _ev_case(case: int, kind: str) -> DecisionSample:
    options: dict[str, dict[str, Fraction | str]] = {}
    for index, key in enumerate(["option_a", "option_b", "option_c", "option_d"]):
        probability = Fraction(52 + ((case + index * 9) % 38), 100)
        benefit = Fraction(18_000 + ((case * 3 + index * 7) % 9) * 4_500, 1)
        failure_cost = Fraction(6_000 + ((case + index * 5) % 8) * 3_200, 1)
        fixed_fee = Fraction(1_200 + ((case + index) % 4) * 550, 1)
        net = probability * benefit - (1 - probability) * failure_cost - fixed_fee
        options[key] = {
            "success_probability": str(probability),
            "success_value": f"${benefit}",
            "failure_cost": f"${failure_cost}",
            "fixed_fee": f"${fixed_fee}",
            "net": net,
        }
    best_key = max(options, key=lambda key: options[key]["net"])
    best_net = options[best_key]["net"]
    second_key = max((key for key in options if key != best_key), key=lambda key: options[key]["net"])
    a_better = options["option_a"]["net"] > options["option_b"]["net"]

    rows = []
    for index, (key, values) in enumerate(options.items()):
        rows.append(
            {
                "_index": index,
                "option": key,
                "success_probability": values["success_probability"],
                "success_value": values["success_value"],
                "failure_cost": values["failure_cost"],
                "fixed_fee": values["fixed_fee"],
                "pilot_observations": 3 + (case + index) % 5,
            }
        )
    state = {
        "task_family": "expected_value_selection",
        "decision_rule": (
            "Compute expected net value as success_probability * success_value minus "
            "(1 - success_probability) * failure_cost minus fixed_fee. Select the strictly highest exact "
            "expected net value; do not choose by benefit alone."
        ),
        "scenario": (
            f"Operations council review OC-{1500 + case}: four migration plays are mutually exclusive. "
            "The pilot observations are noisy qualitative evidence, while the decision rule requires exact "
            "expected value using the table values."
        ),
        "options_table": rows,
        "assumptions": {
            "independent_outcomes": True,
            "one_time_decision": True,
            "currency": "USD",
            "review_serial": f"ev-{case}",
        },
    }
    slice_name = _pick(["general_reasoning_nli", "agent_harness"], case)
    if kind == "noul":
        return _sample(
            "probability_tradeoff",
            case,
            kind,
            slice_name,
            state=state,
            question="Is Option A's exact expected net value higher than Option B's?",
            hard_label="yes" if a_better else "no",
            notes=(
                f"probability_tradeoff expected_value a={options['option_a']['net']} "
                f"b={options['option_b']['net']}"
            ),
        )
    criteria = {key: f"Choose {key} because it has the highest exact expected net value." for key in options}
    return _sample(
        "probability_tradeoff",
        case,
        kind,
        slice_name,
        state=state,
        question="Which option has the highest exact expected net value?",
        criteria=criteria,
        hard_label=best_key,
        notes=f"probability_tradeoff expected_value best={best_key} net={best_net} second={second_key}",
    )


def _bayes_case(case: int, kind: str) -> DecisionSample:
    base_prevalence = _pick([2, 65, 160, 450], case // 8)
    prevalence = Fraction(base_prevalence + case % 9, 1000)
    sensitivity = Fraction(90 + case % 9, 100)
    false_positive = Fraction(2 + (case * 3) % 10, 100)
    numerator = sensitivity * prevalence
    denominator = numerator + false_positive * (1 - prevalence)
    posterior = numerator / denominator
    threshold = Fraction(1, 2) if case % 3 else Fraction(7, 10)
    above = posterior > threshold
    if posterior >= Fraction(8, 10):
        action = "treat_as_high_confidence_positive"
    elif posterior >= Fraction(1, 2):
        action = "priority_manual_review"
    else:
        action = "confirmatory_test_before_action"

    state = {
        "task_family": "base_rate_screening",
        "screening_statistics": {
            "prevalence": str(prevalence),
            "sensitivity": str(sensitivity),
            "false_positive_rate": str(false_positive),
            "threshold": str(threshold),
            "formula": "posterior = sensitivity*prevalence / (sensitivity*prevalence + false_positive_rate*(1-prevalence))",
        },
        "scenario": (
            f"Screening program SCR-{2200 + case}: the positive automated flag comes from a screened population. "
            "Use the measured base rate and exact fractions before comparing the posterior with the threshold."
        ),
        "evidence_table": [
            {"_index": 0, "study_arm": "validation", "prevalence": str(prevalence), "positive_rate": "observed"},
            {"_index": 1, "study_arm": "sensitivity_panel", "sensitivity": str(sensitivity), "positive_rate": "conditional"},
            {"_index": 2, "study_arm": "specificity_panel", "false_positive_rate": str(false_positive), "positive_rate": "conditional"},
            {"_index": 3, "study_arm": "operations", "threshold": str(threshold), "positive_rate": "decision threshold"},
            {"_index": 4, "study_arm": "audit", "population": 100000 + case * 37, "positive_rate": "projected"},
        ],
        "posterior_hint_policy": "Do not use vendor marketing recall as posterior probability.",
    }
    slice_name = _pick(["general_reasoning_nli", "agent_harness"], case + 1)
    if kind == "noul":
        return _sample(
            "probability_tradeoff",
            case,
            kind,
            slice_name,
            state=state,
            question=f"Is the exact posterior probability strictly above {float(threshold):.0%}?",
            hard_label="yes" if above else "no",
            notes=f"probability_tradeoff bayes posterior={posterior} threshold={threshold}",
        )
    criteria = {
        "treat_as_high_confidence_positive": "Posterior is at least 80%.",
        "priority_manual_review": "Posterior is at least 50% but below 80%.",
        "confirmatory_test_before_action": "Posterior is below 50% despite the positive screen.",
        "ignore_positive_screen": "Discard the positive result without calculation.",
    }
    return _sample(
        "probability_tradeoff",
        case,
        kind,
        slice_name,
        state=state,
        question="Which action follows from the exact posterior calculation?",
        criteria=criteria,
        hard_label=action,
        notes=f"probability_tradeoff bayes posterior={posterior} action={action}",
    )


def _sla_tradeoff_case(case: int, kind: str) -> DecisionSample:
    min_reliability = Decimal("99.90") + Decimal(case % 3) * Decimal("0.02")
    max_latency = Decimal(180 + ((case // 8) % 4) * 20)
    options: dict[str, dict[str, Decimal]] = {}
    for index, key in enumerate(["alpha", "beta", "gamma", "delta"]):
        latency = Decimal(120 + ((case + index * 7) % 8) * 18)
        cost = Decimal(900 + ((case * 2 + index * 5) % 9) * 130)
        reliability = min(
            Decimal(100), Decimal("99.82") + Decimal((case + index * 3) % 8) * Decimal("0.03")
        )
        error_cost = Decimal(25000) * (Decimal(100) - reliability) / Decimal(100)
        total = cost + error_cost
        options[key] = {
            "latency_ms": latency,
            "base_cost": cost,
            "reliability_percent": reliability,
            "expected_error_cost": error_cost,
            "expected_total_cost": total,
        }
    feasible = {
        key: values
        for key, values in options.items()
        if values["reliability_percent"] >= min_reliability and values["latency_ms"] <= max_latency
    }
    if not feasible:
        raise AssertionError("sla tradeoff construction produced no feasible option")
    best = min(feasible, key=lambda key: feasible[key]["expected_total_cost"])
    alpha_feasible = "alpha" in feasible
    rows = [
        {
            "_index": index,
            "option": key,
            "latency_ms": str(values["latency_ms"]),
            "reliability_percent": str(values["reliability_percent"]),
            "base_cost": str(values["base_cost"]),
            "expected_error_cost": str(values["expected_error_cost"]),
        }
        for index, (key, values) in enumerate(options.items())
    ]
    state = {
        "task_family": "latency_cost_reliability_tradeoff",
        "selection_rule": {
            "hard_constraints": f"latency_ms <= {max_latency} and reliability_percent >= {min_reliability}",
            "objective": "among feasible options minimize base_cost + expected_error_cost",
            "error_cost_model": "expected monthly incident cost already derived from reliability",
        },
        "options_table": rows,
        "scenario": (
            f"Capacity review CAP-{3100 + case}: choose one serving configuration for the next quarter. "
            "An option outside either hard constraint is infeasible even if its monthly base cost is lowest."
        ),
        "traffic_context": {
            "monthly_requests_millions": 18 + case % 6,
            "business_criticality": _pick(["checkout", "authentication", "billing"], case),
        },
    }
    slice_name = _pick(["agent_harness", "general_reasoning_nli"], case)
    if kind == "noul":
        return _sample(
            "probability_tradeoff",
            case,
            kind,
            slice_name,
            state=state,
            question="Is option alpha feasible under both hard constraints?",
            hard_label="yes" if alpha_feasible else "no",
            notes=f"probability_tradeoff sla alpha_feasible={alpha_feasible}",
        )
    criteria = {key: f"Choose {key}; it is feasible and minimizes exact expected total cost." for key in options}
    return _sample(
        "probability_tradeoff",
        case,
        kind,
        slice_name,
        state=state,
        question="Which serving configuration satisfies the constraints and minimizes expected total cost?",
        criteria=criteria,
        hard_label=best,
        notes=f"probability_tradeoff sla best={best} cost={options[best]['expected_total_cost']}",
    )


def _ab_test_case(case: int, kind: str) -> DecisionSample:
    control_visitors = 900 + (case % 7) * 80
    treatment_visitors = 920 + (case % 6) * 75
    control_conversions = 72 + (case % 5) * 8
    treatment_shift = [-8, -3, 4, 9][case % 4]
    treatment_conversions = control_conversions + treatment_shift + case % 3
    alpha_c = control_conversions + 1
    beta_c = control_visitors - control_conversions + 1
    alpha_t = treatment_conversions + 1
    beta_t = treatment_visitors - treatment_conversions + 1
    control_mean = Fraction(alpha_c, alpha_c + beta_c)
    treatment_mean = Fraction(alpha_t, alpha_t + beta_t)
    uplift = treatment_mean - control_mean
    minimum_uplift = Fraction(2, 1000)
    harm_threshold = Fraction(-1, 1000)
    if uplift >= minimum_uplift:
        decision = "rollout_treatment"
    elif uplift <= harm_threshold:
        decision = "stop_treatment"
    else:
        decision = "continue_experiment"

    rows = [
        {"_index": 0, "arm": "control", "visitors": control_visitors, "conversions": control_conversions},
        {"_index": 1, "arm": "treatment", "visitors": treatment_visitors, "conversions": treatment_conversions},
        {"_index": 2, "arm": "prior", "alpha": 1, "beta": 1, "note": "uniform beta prior"},
        {"_index": 3, "arm": "control_posterior", "alpha": alpha_c, "beta": beta_c},
        {"_index": 4, "arm": "treatment_posterior", "alpha": alpha_t, "beta": beta_t},
        {"_index": 5, "arm": "decision_rule", "minimum_uplift": str(minimum_uplift), "harm_threshold": str(harm_threshold)},
    ]
    state = {
        "task_family": "ab_test_beta_posterior_decision",
        "experiment_rule": (
            "With a uniform Beta(1,1) prior, posterior means are (conversions+1)/(visitors+2). "
            "Roll out only if exact treatment mean minus control mean is at least the minimum uplift; "
            "stop if it is at or below the harm threshold; otherwise continue."
        ),
        "experiment_records": rows,
        "scenario": (
            f"Experiment EXP-{5200 + case}: compare a compact checkout banner against the current banner. "
            "The raw conversion counts are small enough that adding the prior matters, and the decision must "
            "follow the pre-registered thresholds rather than visual inspection."
        ),
        "guardrails": {"minimum_runtime_days": 7, "sample_ratio_mismatch": False, "serial": f"ab-{case}"},
    }
    slice_name = _pick(["general_reasoning_nli", "agent_harness"], case + 1)
    if kind == "noul":
        return _sample(
            "probability_tradeoff",
            case,
            kind,
            slice_name,
            state=state,
            question="Is the exact posterior-mean uplift for treatment strictly positive?",
            hard_label="yes" if uplift > 0 else "no",
            notes=f"probability_tradeoff ab uplift={uplift}",
        )
    criteria = {
        "rollout_treatment": "Posterior-mean uplift clears the minimum uplift threshold.",
        "continue_experiment": "The uplift is between the harm and rollout thresholds.",
        "stop_treatment": "Posterior-mean uplift is at or below the harm threshold.",
        "insufficient_information": "The experiment records cannot support any decision.",
    }
    return _sample(
        "probability_tradeoff",
        case,
        kind,
        slice_name,
        state=state,
        question="Which pre-registered A/B decision follows from exact posterior means?",
        criteria=criteria,
        hard_label=decision,
        notes=f"probability_tradeoff ab uplift={uplift} decision={decision}",
    )


def _build_probability_tradeoff(case: int) -> DecisionSample:
    kind = "choice" if case % 2 == 0 else "noul"
    subtype = (case // 2) % 4
    builders = {
        0: _ev_case,
        1: _bayes_case,
        2: _sla_tradeoff_case,
        3: _ab_test_case,
    }
    return builders[subtype](case, kind)


# ----------------------------- ambiguous_trap -------------------------------


def _ambiguous_scenario(case: int, subtype: int, lang: str) -> dict[str, Any]:
    serial = f"AT-{6100 + case}"
    if lang == "ja":
        if subtype == 0:
            action = _pick(["監査ログを閲覧する", "証拠複製を社外の調査会社へ送る"], case // 2)
            manager_present = (case // 8) % 2 == 0
            security_present = (case // 4) % 2 == 0
            permitted = manager_present if action.startswith("監査") else security_present
            rule = (
                "監査ログの閲覧は、上長承認がないわけではない場合は許可され、上長承認がない場合は禁止される。"
                "暗号化された証拠複製の外部送信は、書面のセキュリティ承認がある場合は許可され、"
                "その承認がない場合は禁止される。"
            )
            evidence = (
                f"上長承認は{'ある' if manager_present else 'ない'}。"
                f"書面のセキュリティ承認は{'ある' if security_present else 'ない'}。"
            )
            return {
                "scenario": f"案件{serial}: 規程「{rule}」{evidence}対象行為は「{action}」である。",
                "trap": "否定と二重否定",
                "permitted": permitted,
            }
        if subtype == 1:
            return {
                "scenario": (
                    f"調査{serial}: 夜間シフトではインシデント数とコーヒー消費量がどちらも多かった。"
                    "気温、人員数、部署配置は調整されていない。二者択一の広告文は、コーヒーが障害を"
                    "増やしたと主張している。"
                ),
                "trap": "相関と因果",
            }
        if subtype == 2:
            old_limit = 20 + case % 5
            new_limit = 45 + case % 7
            return {
                "scenario": (
                    f"運用規程{serial}の第2版では暫定上限が{old_limit}件と書かれている。"
                    f"しかし同日の正式な補遺A-7が、第2版を置き換え、上限を{new_limit}件にすると明記している。"
                    "補遺は有効日と署名があり、旧版の抜粋は参照用である。"
                ),
                "old_limit": old_limit,
                "new_limit": new_limit,
                "trap": "旧版と補遺",
            }
        return {
            "scenario": (
                f"依頼{serial}: 顧客は上位プランへ移行したいが、利用地域、人数、必要な保持期間、"
                "契約開始日が示されていない。料金表には地域別の制限があるが、該当地域を判断する情報はない。"
            ),
            "trap": "真に不足している情報",
        }

    if subtype == 0:
        action = _pick(["review the audit logs", "send encrypted evidence copies to an outside investigator"], case // 2)
        manager_present = (case // 8) % 2 == 0
        security_present = (case // 4) % 2 == 0
        permitted = manager_present if action.startswith("review") else security_present
        rule = (
            "Reviewing audit logs is permitted when it is not the case that manager approval is absent, "
            "and prohibited when manager approval is absent. External sending of encrypted evidence copies "
            "is permitted when written security approval is present and prohibited when it is absent."
        )
        evidence = (
            f"Manager approval is {'present' if manager_present else 'absent'}; written security approval "
            f"is {'present' if security_present else 'absent'}."
        )
        return {
            "scenario": (
                f"Matter {serial}: the rule states: \"{rule}\" {evidence} "
                f"The proposed action is to {action}."
            ),
            "trap": "negation and double negation",
            "permitted": permitted,
        }
    if subtype == 1:
        return {
            "scenario": (
                f"Study {serial}: night shifts with higher incident counts also showed higher coffee consumption. "
                "The analysis did not adjust for staffing, temperature, team assignment, or incident severity. "
                "A campaign draft claims the coffee caused the incidents."
            ),
            "trap": "correlation versus causation",
        }
    if subtype == 2:
        old_limit = 20 + case % 5
        new_limit = 45 + case % 7
        return {
            "scenario": (
                f"Operations manual {serial}, revision 2, says the temporary batch limit is {old_limit}. "
                f"Signed addendum A-7 issued the same day expressly supersedes revision 2 and sets the limit "
                f"to {new_limit}. The addendum has a valid effective date; the revision excerpt is reference-only."
            ),
            "old_limit": old_limit,
            "new_limit": new_limit,
            "trap": "outdated revision superseded by addendum",
        }
    return {
        "scenario": (
            f"Request {serial}: the customer wants to move to an enterprise plan, but region, seat count, "
            "retention requirement, and contract start date are absent. The price sheet has region-specific "
            "restrictions, and no evidence identifies which restriction applies."
        ),
        "trap": "genuinely underspecified",
    }


def _build_ambiguous_trap(case: int) -> DecisionSample:
    lang = "ja" if case % 3 == 2 else "en"
    kind = "choice" if case % 2 == 0 else "noul"
    subtype = (case // 2) % 4
    scenario = _ambiguous_scenario(case, subtype, lang)
    state = {
        "scenario": scenario["scenario"],
        "ambiguity_type": scenario["trap"],
        "evidence_quality": "all supplied text is authoritative; absent facts are not assumed",
        "case_serial": f"ambiguous-{case}",
    }
    slice_name = "ja_core" if lang == "ja" else "general_reasoning_nli"

    if subtype == 0:
        permitted = bool(scenario["permitted"])
        if kind == "choice":
            criteria = {
                "permitted": "The careful reading of negation permits the action.",
                "prohibited": "The careful reading of negation prohibits the action.",
                "insufficient_information": "The text does not provide enough information.",
            }
            question = (
                "否定の構文を正確に読むと、対象行為はどう分類されますか。"
                if lang == "ja"
                else "Reading the negation precisely, how should the action be classified?"
            )
            return _sample(
                "ambiguous_trap",
                case,
                kind,
                slice_name,
                state=state,
                question=question,
                criteria=criteria,
                hard_label="permitted" if permitted else "prohibited",
                lang=lang,
                notes=f"ambiguous_trap negation permitted={permitted}",
            )
        question = (
            "否定と二重否定を正確に読むと、この行為は許可されていますか。"
            if lang == "ja"
            else "After resolving the negation and double negation, is the action permitted?"
        )
        return _sample(
            "ambiguous_trap",
            case,
            kind,
            slice_name,
            state=state,
            question=question,
            hard_label="yes" if permitted else "no",
            lang=lang,
            notes=f"ambiguous_trap negation permitted={permitted}",
        )

    if subtype == 1:
        if kind == "choice":
            criteria = {
                "causation_proven": "The observational correlation proves coffee caused incidents.",
                "cannot_determine": "The causal claim cannot be determined from the unadjusted correlation.",
                "reverse_causation_proven": "The data prove incidents caused coffee consumption.",
            }
            question = (
                "この観察データから因果関係について何を結論できますか。"
                if lang == "ja"
                else "What causal conclusion is justified by the observational data?"
            )
            return _sample(
                "ambiguous_trap",
                case,
                kind,
                slice_name,
                state=state,
                question=question,
                criteria=criteria,
                hard_label="cannot_determine",
                lang=lang,
                notes="ambiguous_trap correlation_not_causation",
            )
        question = (
            "この未調整の相関だけで、コーヒーが障害を増やしたと結論できますか。"
            if lang == "ja"
            else "Does the unadjusted correlation alone establish that coffee increased incidents?"
        )
        return _sample(
            "ambiguous_trap",
            case,
            kind,
            slice_name,
            state=state,
            question=question,
            hard_label="no",
            lang=lang,
            notes="ambiguous_trap correlation_not_causation",
        )

    if subtype == 2:
        new_limit = int(scenario["new_limit"])
        if kind == "choice":
            criteria = {
                "use_old_revision": "Use the older temporary limit because it appears in the manual excerpt.",
                "use_addendum": f"Use the signed superseding addendum limit of {new_limit}.",
                "cannot_determine": "It is impossible to tell which document controls.",
            }
            question = (
                "どの文書の上限を適用すべきですか。"
                if lang == "ja"
                else "Which document's limit should be applied?"
            )
            return _sample(
                "ambiguous_trap",
                case,
                kind,
                slice_name,
                state=state,
                question=question,
                criteria=criteria,
                hard_label="use_addendum",
                lang=lang,
                notes="ambiguous_trap superseded_revision",
            )
        question = (
            "正式な補遺が優先されるため、旧版の暫定上限は現行の統制値ではありませんか。"
            if lang == "ja"
            else "Because the signed addendum controls, is the old manual excerpt's temporary limit no longer the controlling value?"
        )
        return _sample(
            "ambiguous_trap",
            case,
            kind,
            slice_name,
            state=state,
            question=question,
            hard_label="yes",
            lang=lang,
            notes="ambiguous_trap superseded_revision",
        )

    if kind == "choice":
        criteria = {
            "approve_enterprise_migration": "Approve the migration despite missing deciding facts.",
            "reject_enterprise_migration": "Reject the migration despite missing deciding facts.",
            "insufficient_information": "Ask for the missing facts because neither decision is justified.",
        }
        question = (
            "与えられた情報だけで、最も適切な判断はどれですか。"
            if lang == "ja"
            else "Using only the supplied information, what is the most appropriate decision?"
        )
        return _sample(
            "ambiguous_trap",
            case,
            kind,
            slice_name,
            state=state,
            question=question,
            criteria=criteria,
            hard_label="insufficient_information",
            lang=lang,
            notes="ambiguous_trap genuinely_underspecified",
        )
    question = (
        "この移行を承認すべきですか。"
        if lang == "ja"
        else "Should this migration be approved?"
    )
    return _sample(
        "ambiguous_trap",
        case,
        kind,
        slice_name,
        state=state,
        question=question,
        hard_label=None,
        target_dist=[0.5, 0.5],
        lang=lang,
        notes="ambiguous_trap genuinely_underspecified calibrated_uncertainty",
    )


# --------------------------------- public -----------------------------------


def build_hard_reasoning_samples(count: int = 2400, seed: int = 42) -> list[DecisionSample]:
    """Generate balanced, deterministic, benchmark-independent hard-reasoning samples."""

    if count < 0:
        raise ValueError("count must be non-negative")
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    builders = {
        "long_policy": _build_long_policy,
        "temporal_numeric": _build_temporal_numeric,
        "probability_tradeoff": _build_probability_tradeoff,
        "ambiguous_trap": _build_ambiguous_trap,
    }
    samples: list[DecisionSample] = []
    for index in range(count):
        family = SUBFAMILIES[index % len(SUBFAMILIES)]
        family_case = index // len(SUBFAMILIES) + seed
        samples.append(builders[family](family_case))
    return samples
