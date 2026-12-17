"""Compare pipeline results with labelled emails."""

from collections.abc import Sequence

from architect.support.models import Status, TicketResult


def evaluate(results: Sequence[TicketResult], expected: Sequence[dict]) -> dict:
    """Return accuracy figures and every mismatch. Emails without labels are skipped."""
    labelled = [(r, e) for r, e in zip(results, expected, strict=True) if e]
    mismatches = []
    status_hits = category_hits = category_total = 0
    for result, label in labelled:
        wrong = {}
        if result.status == label["status"]:
            status_hits += 1
        else:
            wrong["status"] = {"expected": label["status"], "actual": result.status}
        if "category" in label:
            category_total += 1
            if label["category"] in result.categories:
                category_hits += 1
            else:
                wrong["category"] = {"expected": label["category"], "actual": result.categories}
        if wrong:
            mismatches.append({"message_id": result.message_id, **wrong})
    missed = sum(
        e["status"] == Status.ESCALATED and r.status != Status.ESCALATED for r, e in labelled
    )
    return {
        "labelled": len(labelled),
        "status_accuracy": _ratio(status_hits, len(labelled)),
        "category_accuracy": _ratio(category_hits, category_total),
        "missed_escalations": missed,
        "mismatches": mismatches,
    }


def _ratio(hits: int, total: int) -> float | None:
    return round(hits / total, 3) if total else None
