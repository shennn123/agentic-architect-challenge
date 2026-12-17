"""Checks that a drafted reply says only what its sources say."""

import re

from architect.common.retrieval import Chunk
from architect.support.models import Category, Draft
from architect.support.triage import mentions_refund

_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)


def check_draft(draft: Draft, evidence: list[Chunk], categories: list[Category]) -> list[str]:
    """Return the problems found by exact checks. An empty list means the draft passed."""
    sources = {chunk.id: chunk for chunk in evidence}
    problems = []

    if not draft.body.strip():
        problems.append("The reply is empty.")
    if not draft.citations and categories[0] is not Category.FEEDBACK:
        problems.append("The reply cites no source.")
    for citation in draft.citations:
        chunk = sources.get(citation.chunk_id)
        if chunk is None:
            problems.append(f"Unknown source id: {citation.chunk_id}.")
        elif not _squash(citation.quote) or _squash(citation.quote) not in _squash(chunk.text):
            problems.append(f"The quote for {citation.chunk_id} is not in that section.")

    cited = " ".join(
        f"{sources[c.chunk_id].title} {sources[c.chunk_id].text}"
        for c in draft.citations
        if c.chunk_id in sources
    )
    known_numbers = set(_NUMBER.findall(cited))
    body_numbers = _NUMBER.findall(_LIST_MARKER.sub("", draft.body))
    if unknown := [number for number in body_numbers if number not in known_numbers]:
        problems.append(f"Numbers that are not in the cited sections: {', '.join(unknown)}.")

    if mentions_refund(draft.body):
        problems.append("The reply mentions refunds. Remove that; refunds are handled separately.")
    return problems


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def render_refund_reply(clauses: list[Chunk]) -> str:
    """Build a refund reply from fixed wording and verbatim policy text. No model is involved."""
    policy = "\n\n".join(f'{clause.title}\n"{clause.text}"' for clause in clauses)
    return (
        "Hello,\n\n"
        "Thank you for contacting us about a refund. This is what our refund policy says:\n\n"
        f"{policy}\n\n"
        "A billing specialist will review your request against this policy and confirm the "
        "outcome. This message is not an approval or a refusal.\n\n"
        "Kind regards,\nNorthwind Notes Support"
    )
