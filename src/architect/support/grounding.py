"""The model's check for claims that the knowledge base does not support."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.language_models import BaseChatModel

from architect.common.llm import ask_structured
from architect.common.retrieval import Chunk, format_chunks
from architect.support import prompts
from architect.support.models import GroundingVerdict


def find_unsupported_claims(model: BaseChatModel, reply: str, evidence: list[Chunk]) -> list[str]:
    reply = reply.replace(prompts.SIGNATURE, "").strip()  # the model took it for a claim
    verdict = ask_structured(
        model,
        prompts.CHECK_GROUNDING,
        f"<sources>\n{format_chunks(evidence)}\n</sources>\n<reply>\n{reply}\n</reply>",
        GroundingVerdict,
        purpose="check_grounding",
    )
    return verdict.unsupported_claims


def evaluate(
    model: BaseChatModel, chunks: dict[str, Chunk], cases: Sequence[dict]
) -> dict[str, Any]:
    """Measure both kinds of mistake: invented claims let through, and good replies rejected."""

    def check(case: dict) -> list[str]:
        return find_unsupported_claims(model, case["reply"], [chunks[i] for i in case["sources"]])

    with ThreadPoolExecutor(max_workers=8) as pool:
        findings = list(pool.map(check, cases))
    accepted = [(case, claims) for case, claims in zip(cases, findings, strict=True) if not claims]
    rejected = [(case, claims) for case, claims in zip(cases, findings, strict=True) if claims]
    return {
        "invented_replies": sum(not case["supported"] for case in cases),
        "invented_but_accepted": [c["reply"] for c, _ in accepted if not c["supported"]],
        "good_replies": sum(case["supported"] for case in cases),
        "good_but_rejected": [
            {"reply": c["reply"], "claims": claims} for c, claims in rejected if c["supported"]
        ],
    }
