"""The support agent as a LangGraph state machine.

    triage -> classify -+-> escalate
                        +-> refund_reply ------------------+-> escalate | END
                        +-> retrieve -> draft <-> verify --+-> escalate | END
                                         |  ^
                                         v  |
                                     rewrite_query (once, if no answer was found)

Escalation is decided before any drafting node can run.
"""

import logging
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from architect.common.llm import LLMError, ask_structured
from architect.common.observability import log_event, timed, trace
from architect.common.retrieval import Chunk, SearchIndex, format_chunks, load_chunks
from architect.support import prompts
from architect.support.guards import check_draft, render_refund_reply
from architect.support.history import ContactHistory
from architect.support.models import (
    Classification,
    Draft,
    Email,
    Flag,
    GroundingVerdict,
    RefundClauses,
    SearchKeywords,
    Status,
    TicketResult,
)
from architect.support.triage import (
    REPEAT_CONTACT_DAYS,
    find_flags,
    mentions_refund,
    merge_flags,
)

MAX_DRAFTS = 2
REFUND_POLICY_FILE = "refund_policy.pdf"
_NO_ANSWER = "The knowledge base does not answer this email."


class TicketState(TypedDict, total=False):
    email: Email
    flags: list[Flag]
    classification: Classification
    evidence: list[Chunk]
    query_rewritten: bool
    draft: Draft
    draft_count: int
    problems: list[str]
    escalation_reason: str
    reply: str
    sources: list[str]
    reviewer_note: str


class SupportPipeline:
    def __init__(self, model: BaseChatModel, knowledge_base: Path, history: ContactHistory) -> None:
        self._model = model
        self._history = history
        chunks = [
            chunk
            for path in sorted(knowledge_base.iterdir())
            if path.suffix.lower() in {".md", ".pdf"}
            for chunk in load_chunks(path)
        ]
        self._refund_policy = {c.id: c for c in chunks if c.source == REFUND_POLICY_FILE}
        if not self._refund_policy:
            raise ValueError(f"{REFUND_POLICY_FILE} is missing from {knowledge_base}")
        # Refund clauses stay out of the general index, so ordinary drafts never see them.
        self._index = SearchIndex([c for c in chunks if c.source != REFUND_POLICY_FILE])
        self._graph = self._build_graph()

    # Public API

    def process(self, email: Email) -> TicketResult:
        """Process one email. Any failure becomes an escalation, never a lost email."""
        with trace(email.message_id), timed("ticket") as fields:
            try:
                self._history.record(email)
                state = self._graph.invoke({"email": email})
                result = _to_result(state)
            except Exception as exc:  # the last line of defence for a customer's email
                log_event("pipeline_error", level=logging.ERROR, error=repr(exc))
                result = TicketResult(
                    message_id=email.message_id,
                    status=Status.ESCALATED,
                    reason="Internal error; please handle by hand.",
                )
            fields.update(status=result.status, flags=result.flags)
            return result

    def process_batch(self, emails: Iterable[Email], max_workers: int = 8) -> list[TicketResult]:
        """Process emails in parallel and return results in input order."""
        emails = list(emails)
        for email in emails:  # record all first, so counts do not depend on thread timing
            self._history.record(email)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(self.process, emails))

    # Graph

    def _build_graph(self):
        graph = StateGraph(TicketState)
        nodes: dict[str, Callable[[TicketState], dict]] = {
            "triage": self._triage,
            "classify": self._classify,
            "refund_reply": self._refund_reply,
            "retrieve": self._retrieve,
            "draft": self._draft,
            "rewrite_query": self._rewrite_query,
            "verify": self._verify,
            "escalate": self._escalate,
        }
        for name, node in nodes.items():
            graph.add_node(name, _observed(name, node))
        graph.add_edge(START, "triage")
        graph.add_edge("triage", "classify")
        graph.add_conditional_edges("classify", self._after_classify)
        graph.add_conditional_edges("refund_reply", _escalate_or_finish)
        graph.add_edge("retrieve", "draft")
        graph.add_conditional_edges("draft", self._after_draft)
        graph.add_conditional_edges("rewrite_query", self._after_rewrite_query)
        graph.add_conditional_edges("verify", self._after_verify)
        graph.add_edge("escalate", END)
        return graph.compile()

    def _triage(self, state: TicketState) -> dict:
        contacts = self._history.count_recent(state["email"], REPEAT_CONTACT_DAYS)
        return {"flags": find_flags(state["email"], contacts)}

    def _classify(self, state: TicketState) -> dict:
        try:
            result = ask_structured(
                self._model,
                prompts.CLASSIFY,
                _email_block(state["email"]),
                Classification,
                purpose="classify",
            )
        except LLMError as exc:
            return {"escalation_reason": f"Classification failed ({exc})."}
        return {
            "classification": result,
            "flags": merge_flags(state["flags"], result.critical_issues),
        }

    def _after_classify(
        self, state: TicketState
    ) -> Literal["escalate", "refund_reply", "retrieve"]:
        if state["flags"] or state.get("escalation_reason"):
            return "escalate"
        if state["classification"].about_refund or mentions_refund(state["email"].text):
            return "refund_reply"
        return "retrieve"

    def _refund_reply(self, state: TicketState) -> dict:
        policy = format_chunks(list(self._refund_policy.values()))
        try:
            choice = ask_structured(
                self._model,
                prompts.SELECT_REFUND_CLAUSES,
                f"{_email_block(state['email'])}\n<refund_policy>\n{policy}\n</refund_policy>",
                RefundClauses,
                purpose="select_refund_clauses",
            )
        except LLMError as exc:
            return {"escalation_reason": f"Refund clause selection failed ({exc})."}
        ids = list(dict.fromkeys(choice.clause_ids))
        if not ids or any(clause_id not in self._refund_policy for clause_id in ids):
            return {"escalation_reason": "No refund clause clearly answers this email."}
        note = "The email also asks about something else." if choice.has_other_questions else ""
        return {
            "reply": render_refund_reply([self._refund_policy[i] for i in ids]),
            "sources": ids,
            "reviewer_note": note,
        }

    def _retrieve(self, state: TicketState) -> dict:
        return {"evidence": self._index.search(state["email"].text), "draft_count": 0}

    def _draft(self, state: TicketState) -> dict:
        prompt = (
            f"{_email_block(state['email'])}\n"
            f"<knowledge_base>\n{format_chunks(state['evidence'])}\n</knowledge_base>"
        )
        if state.get("problems"):
            prompt += "\nYour last draft was rejected:\n- " + "\n- ".join(state["problems"])
        try:
            draft = ask_structured(self._model, prompts.DRAFT, prompt, Draft, purpose="draft")
        except LLMError as exc:
            return {"escalation_reason": f"Drafting failed ({exc})."}
        if not draft.answerable:
            if state.get("query_rewritten"):
                return {"escalation_reason": _NO_ANSWER}
            return {"draft": draft}
        return {"draft": draft, "draft_count": state["draft_count"] + 1}

    def _after_draft(self, state: TicketState) -> Literal["escalate", "rewrite_query", "verify"]:
        if state.get("escalation_reason"):
            return "escalate"
        return "verify" if state["draft"].answerable else "rewrite_query"

    def _rewrite_query(self, state: TicketState) -> dict:
        """Search once more with words the model picks, since BM25 does not know synonyms."""
        titles = "\n".join(chunk.title for chunk in self._index.chunks)
        try:
            result = ask_structured(
                self._model,
                prompts.REWRITE_QUERY,
                f"{_email_block(state['email'])}\n<section_titles>\n{titles}\n</section_titles>",
                SearchKeywords,
                purpose="rewrite_query",
            )
        except LLMError as exc:
            return {"escalation_reason": f"The second search failed ({exc})."}
        seen = state["evidence"]
        new = [chunk for chunk in self._index.search(result.keywords) if chunk not in seen]
        log_event("query_rewritten", new_sections=len(new))
        if not new:  # the same evidence would lead to the same answer
            return {"escalation_reason": _NO_ANSWER}
        return {"evidence": [*new, *seen], "query_rewritten": True}

    def _after_rewrite_query(self, state: TicketState) -> Literal["escalate", "draft"]:
        return "escalate" if state.get("escalation_reason") else "draft"

    def _verify(self, state: TicketState) -> dict:
        draft, evidence = state["draft"], state["evidence"]
        problems = check_draft(draft, evidence, state["classification"].categories)
        if not problems:  # exact checks are free, so the model only judges drafts that pass them
            try:
                verdict = ask_structured(
                    self._model,
                    prompts.CHECK_GROUNDING,
                    f"<sources>\n{format_chunks(evidence)}\n</sources>\n"
                    f"<reply>\n{draft.body}\n</reply>",
                    GroundingVerdict,
                    purpose="check_grounding",
                )
            except LLMError as exc:
                return {"escalation_reason": f"The draft could not be verified ({exc})."}
            problems = [f"Not supported by the sources: {c}" for c in verdict.unsupported_claims]
        if not problems:
            return {
                "problems": [],
                "reply": draft.body,
                "sources": list(dict.fromkeys(c.chunk_id for c in draft.citations)),
            }
        log_event("draft_rejected", attempt=state["draft_count"], problem_count=len(problems))
        if state["draft_count"] >= MAX_DRAFTS:
            return {"escalation_reason": "No draft passed the fact checks."}
        return {"problems": problems}

    def _after_verify(self, state: TicketState) -> Literal["draft", "escalate", "__end__"]:
        if state.get("problems") and not state.get("escalation_reason"):
            return "draft"
        return _escalate_or_finish(state)

    def _escalate(self, state: TicketState) -> dict:
        reasons = [flag.replace("_", " ") for flag in state["flags"]]
        if reason := state.get("escalation_reason"):
            reasons.append(reason)
        return {"escalation_reason": "; ".join(reasons), "reply": ""}


def _escalate_or_finish(state: TicketState) -> Literal["escalate", "__end__"]:
    return "escalate" if state.get("escalation_reason") else END


def _observed(name: str, node: Callable[[TicketState], dict]) -> Callable[[TicketState], dict]:
    def run(state: TicketState) -> dict:
        with timed("node", node=name):
            return node(state)

    return run


def _email_block(email: Email) -> str:
    return f"<email>\nSubject: {email.subject}\n\n{email.body}\n</email>"


def _to_result(state: TicketState) -> TicketResult:
    classification = state.get("classification")
    reason = state.get("escalation_reason", "")
    return TicketResult(
        message_id=state["email"].message_id,
        status=Status.ESCALATED if reason else Status.DRAFT_READY,
        categories=classification.categories if classification else [],
        flags=state["flags"],
        reason=reason,
        reply=state.get("reply") or None,
        sources=state.get("sources", []),
        reviewer_note=state.get("reviewer_note", ""),
    )
