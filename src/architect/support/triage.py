"""Deterministic escalation rules. They run first and need no model."""

import re
import unicodedata

from architect.support.models import CriticalIssue, Email, Flag

REPEAT_CONTACT_LIMIT = 3
REPEAT_CONTACT_DAYS = 7

_DATA = r"(?:data|files?|notes?|documents?|work|records?|everything)"
_GONE = r"(?:lost|gone|missing|disappeared|vanished|deleted|wiped|erased)"

# Deliberately broad: a needless escalation costs minutes, a missed one can cost a customer.
_PATTERNS = {
    Flag.DATA_LOSS: [
        r"\bdata[ -]?loss\b",
        rf"\b(?:lost|losing|lose|deleted|wiped|erased)\s+(?:\w+\s+){{0,3}}{_DATA}\b",
        rf"\b{_DATA}\s+(?:\w+\s+){{0,4}}{_GONE}\b",
    ],
    Flag.SERVICE_OUTAGE: [
        r"\boutages?\b",
        r"\b(?:service|site|website|app|server|system|platform)s?\s+(?:\w+\s+){0,2}"
        r"(?:down|offline|unavailable)\b",
        r"\bdown for (?:everyone|all|us)\b",
    ],
    Flag.SECURITY_BREACH: [
        r"\bbreach(?:e[sd])?\b",
        r"\bhack(?:ed|er|ers|ing)\b",
        r"\bunauthori[sz]ed\s+(?:\w+\s+)?(?:access|login|log-in|sign-in|user)\b",
        r"\b(?:compromised|leaked|data leak)\b",
        r"\bsecurity (?:incident|vulnerability|hole|flaw)\b",
    ],
}
_RULES = {
    flag: re.compile("|".join(patterns), re.IGNORECASE) for flag, patterns in _PATTERNS.items()
}
_REFUND = re.compile(
    r"\brefund\w*|\breimburse\w*|\bmoney[ -]back\b|\bmoney returned\b|\bchargebacks?\b"
    r"|\bget (?:\w+ ){0,2}money back\b",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).replace("’", "'").split())


def find_flags(email: Email, contacts_in_window: int) -> list[Flag]:
    """Return the escalation flags for an email.

    `contacts_in_window` includes this email, so the fourth email in seven days is the first
    one that is "more than 3".
    """
    text = _normalize(email.text)
    flags = [flag for flag, pattern in _RULES.items() if pattern.search(text)]
    if contacts_in_window > REPEAT_CONTACT_LIMIT:
        flags.append(Flag.REPEAT_CONTACT)
    return flags


def merge_flags(flags: list[Flag], issues: list[CriticalIssue]) -> list[Flag]:
    """Add the model's findings to the rule flags. The model can add a flag, never remove one."""
    return list(dict.fromkeys([*flags, *(Flag(issue.value) for issue in issues)]))


def mentions_refund(text: str) -> bool:
    return bool(_REFUND.search(_normalize(text)))
