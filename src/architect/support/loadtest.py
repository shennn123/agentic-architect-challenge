"""Load test of the support pipeline against a simulated Gemini API.

Only the HTTP transport is simulated. The graph, thread pool, SQLite history, Gemini SDK, its
retries and the JSON validation are the real ones. It costs nothing and needs no API key.
"""

import json
import random
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from architect.common.config import Settings
from architect.common.llm import build_chat_model
from architect.common.observability import collect_stats
from architect.support import prompts
from architect.support.history import ContactHistory
from architect.support.models import Email, Status
from architect.support.pipeline import SupportPipeline

_TEMPLATES = [
    ("How do I reset my password?", Status.DRAFT_READY),
    ("Can I get a refund for my annual plan?", Status.DRAFT_READY),
    ("All my notes are gone.", Status.ESCALATED),
]
_REPLIES = {
    prompts.CLASSIFY: {"categories": ["account"], "critical_issues": [], "about_refund": False},
    prompts.SELECT_REFUND_CLAUSES: {
        "clause_ids": ["refund_policy#1"],
        "has_other_questions": False,
    },
    prompts.DRAFT: {
        "answerable": True,
        "body": "Choose Forgot password on the sign-in page. The link is valid for 60 minutes.",
        "citations": [
            {"chunk_id": "product_faq#1", "quote": "The reset link is valid for 60 minutes."}
        ],
    },
    prompts.CHECK_GROUNDING: {"unsupported_claims": []},
}


class SimulatedGemini(httpx.BaseTransport):
    """Answers like the Gemini API after a delay, and fails a share of requests with 503."""

    def __init__(self, latency_seconds: float, failure_rate: float, seed: int = 0) -> None:
        self._latency = latency_seconds
        self._failure_rate = failure_rate
        self._random = random.Random(seed)
        self._lock = threading.Lock()
        self.requests = 0
        self.injected_failures = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.requests += 1
            fails = self._random.random() < self._failure_rate
            self.injected_failures += fails
            delay = self._latency * self._random.uniform(0.5, 1.5)
        time.sleep(delay)
        if fails:
            error = {"code": 503, "message": "simulated", "status": "UNAVAILABLE"}
            return httpx.Response(503, json={"error": error}, request=request)
        system = json.loads(request.read())["systemInstruction"]["parts"][0]["text"]
        reply = next(reply for prompt, reply in _REPLIES.items() if system.startswith(prompt))
        content = {"role": "model", "parts": [{"text": json.dumps(reply)}]}
        body = {
            "candidates": [{"content": content, "finishReason": "STOP"}],
            "usageMetadata": {
                "promptTokenCount": 800,
                "candidatesTokenCount": 80,
                "totalTokenCount": 880,
            },
        }
        return httpx.Response(200, json=body, request=request)


def run_load_test(
    knowledge_base: Path,
    *,
    emails: int,
    workers: int,
    latency_seconds: float,
    failure_rate: float,
) -> dict[str, Any]:
    api = SimulatedGemini(latency_seconds, failure_rate)
    # No request limit: the aim is to load the pipeline, not to measure the limiter.
    settings = Settings(api_key="simulated", requests_per_minute=1_000_000)
    history = ContactHistory()
    pipeline = SupportPipeline(build_chat_model(settings, api), knowledge_base, history)
    cases = [_TEMPLATES[i % len(_TEMPLATES)] for i in range(emails)]
    batch = [
        Email(
            message_id=f"load-{i}",
            sender=f"customer{i}@example.com",
            body=body,
            received_at=datetime.now(UTC),
        )
        for i, (body, _) in enumerate(cases)
    ]
    start = time.perf_counter()
    with collect_stats() as stats:
        results = pipeline.process_batch(batch, max_workers=workers)
    elapsed = time.perf_counter() - start
    history.close()

    outcomes = [
        (result.status, expected) for result, (_, expected) in zip(results, cases, strict=True)
    ]
    return {
        "emails": emails,
        "workers": workers,
        "seconds": round(elapsed, 1),
        "emails_per_second": round(emails / elapsed, 1),
        "results_returned": len(results),
        "missed_escalations": outcomes.count((Status.DRAFT_READY, Status.ESCALATED)),
        "escalated_because_of_errors": outcomes.count((Status.ESCALATED, Status.DRAFT_READY)),
        "api_requests": api.requests,
        "injected_failures": api.injected_failures,
        **stats.summary(),
    }
