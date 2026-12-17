"""Compare pipeline results with labelled emails."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from architect.support.models import Status, TicketResult


def evaluate(results: Sequence[TicketResult], rows: Sequence[dict]) -> dict[str, Any]:
    """Return pass rates and every failure. Rows without an `expected` label are skipped."""
    failures = []
    by_tag: dict[str, list[bool]] = defaultdict(list)
    outcomes = []
    for result, row in zip(results, rows, strict=True):
        expected = row.get("expected")
        if not expected:
            continue
        outcomes.append((result.status, expected["status"]))
        problems = _problems(result, expected)
        by_tag[row["tag"]].append(not problems)
        if problems:
            failures.append(
                {"message_id": result.message_id, "problems": problems, "reason": result.reason}
            )
    return {
        "cases": len(outcomes),
        "passed": len(outcomes) - len(failures),
        "missed_escalations": outcomes.count((Status.DRAFT_READY, Status.ESCALATED)),
        "needless_escalations": outcomes.count((Status.ESCALATED, Status.DRAFT_READY)),
        "by_tag": {tag: f"{sum(passed)}/{len(passed)}" for tag, passed in by_tag.items()},
        "failures": failures,
    }


def _problems(result: TicketResult, expected: dict) -> list[str]:
    problems = []
    if result.status != expected["status"]:
        problems.append(f"status is {result.status}, expected {expected['status']}")
    if "category" in expected and expected["category"] not in result.categories:
        problems.append(f"category {expected['category']} is missing")
    if "flag" in expected and expected["flag"] not in result.flags:
        problems.append(f"flag {expected['flag']} is missing")
    if missing := set(expected.get("sources", [])) - set(result.sources):
        problems.append(f"sources {sorted(missing)} are missing from {result.sources}")
    if expected.get("reviewer_note") and not result.reviewer_note:
        problems.append("the reviewer note is missing")
    problems += [
        f"the reply contains {text!r}"
        for text in expected.get("forbidden", [])
        if text in (result.reply or "")
    ]
    return problems
