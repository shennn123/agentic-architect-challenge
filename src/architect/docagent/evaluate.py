"""Run labelled conversations and check the last answer and the tools used for it."""

import uuid
from collections.abc import Sequence
from typing import Any

from architect.common.llm import LLMError
from architect.docagent.agent import AgentReply, DocumentAgent


def evaluate(agent: DocumentAgent, cases: Sequence[dict]) -> dict[str, Any]:
    failures = []
    for case in cases:
        thread_id = uuid.uuid4().hex
        try:
            reply = [agent.ask(turn, thread_id) for turn in case["turns"]][-1]
        except LLMError as exc:
            failures.append({"id": case["id"], "problems": [str(exc)]})
            continue
        if problems := find_problems(reply, case):
            failures.append({"id": case["id"], "problems": problems, "answer": reply.text})
    return {"cases": len(cases), "passed": len(cases) - len(failures), "failures": failures}


def find_problems(reply: AgentReply, case: dict) -> list[str]:
    """`tools` must match exactly, because an unneeded call is a mistake too."""
    text = reply.text.replace(",", "").lower()
    problems = []
    if "tools" in case and set(reply.tools) != set(case["tools"]):
        problems.append(f"used tools {sorted(set(reply.tools))}, expected {case['tools']}")
    problems += [f"lacks {w!r}" for w in case.get("contains", []) if w.lower() not in text]
    if "any_of" in case and not any(w.lower() in text for w in case["any_of"]):
        problems.append(f"lacks all of {case['any_of']}")
    return problems
