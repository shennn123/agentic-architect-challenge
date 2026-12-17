"""Command line entry point for all three parts."""

import argparse
import json
import logging
import sys
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from architect.common.config import DATA_DIR, VAR_DIR, ConfigError, Settings
from architect.common.llm import LLMError, build_chat_model
from architect.common.observability import collect_stats, configure_logging, log_event

KNOWLEDGE_BASE = DATA_DIR / "knowledge_base"


def main() -> int:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        stream.reconfigure(encoding="utf-8")
    args = _parse_args()
    configure_logging()
    try:
        return args.run(args)
    except KeyboardInterrupt:
        return 130
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="architect")
    commands = parser.add_subparsers(required=True)

    support = commands.add_parser("support", help="Part 1: process support emails (JSONL)")
    support.add_argument("emails", type=Path, nargs="?", default=DATA_DIR / "emails.jsonl")
    support.add_argument("--workers", type=int, default=8)
    support.set_defaults(run=_run_support)

    evaluate = commands.add_parser("evaluate", help="Measure quality on labelled cases")
    evaluate.add_argument("part", choices=["support", "chat", "grounding"])
    evaluate.set_defaults(run=_run_evaluate)

    loadtest = commands.add_parser("loadtest", help="Load test Part 1 with a simulated API")
    loadtest.add_argument("--emails", type=int, default=300)
    loadtest.add_argument("--workers", type=int, default=32)
    loadtest.add_argument("--latency-ms", type=int, default=800)
    loadtest.add_argument("--failure-rate", type=float, default=0.05)
    loadtest.set_defaults(run=_run_loadtest)

    summarize = commands.add_parser("summarize", help="Part 2: summarize a web page")
    summarize.add_argument("url")
    summarize.add_argument("--max-words", type=int, default=150)
    summarize.set_defaults(run=_run_summarize)

    chat = commands.add_parser("chat", help="Part 3: ask questions about a document")
    chat.add_argument("--document", type=Path, default=DATA_DIR / "expense_policy.md")
    chat.add_argument("--thread", default="default", help="conversation to continue")
    chat.set_defaults(run=_run_chat)
    return parser.parse_args()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _run_support(args: argparse.Namespace) -> int:
    from architect.support.history import ContactHistory
    from architect.support.models import Email
    from architect.support.pipeline import SupportPipeline

    model = build_chat_model(Settings.from_env())
    history = ContactHistory(VAR_DIR / "support.db")
    pipeline = SupportPipeline(model, KNOWLEDGE_BASE, history)
    emails = [Email.model_validate(row) for row in _read_jsonl(args.emails)]
    for result in pipeline.process_batch(emails, max_workers=args.workers):
        print(result.model_dump_json(indent=2))
    return 0


def _run_evaluate(args: argparse.Namespace) -> int:
    evaluate = {
        "support": _evaluate_support,
        "chat": _evaluate_chat,
        "grounding": _evaluate_grounding,
    }[args.part]
    with collect_stats() as stats:
        report = evaluate(build_chat_model(Settings.from_env()))
    print(json.dumps(report | {"stats": stats.summary()}, indent=2, ensure_ascii=False))
    return 0


def _evaluate_support(model: BaseChatModel) -> dict:
    from architect.support.evaluate import evaluate
    from architect.support.history import ContactHistory
    from architect.support.models import Email
    from architect.support.pipeline import SupportPipeline

    rows = _read_jsonl(DATA_DIR / "eval" / "support.jsonl")
    # A fresh history, so the result does not depend on earlier runs.
    pipeline = SupportPipeline(model, KNOWLEDGE_BASE, ContactHistory())
    return evaluate(pipeline.process_batch(Email.model_validate(row) for row in rows), rows)


def _evaluate_grounding(model: BaseChatModel) -> dict:
    from architect.common.retrieval import load_chunks
    from architect.support.grounding import evaluate

    chunks = {chunk.id: chunk for chunk in load_chunks(KNOWLEDGE_BASE / "product_faq.md")}
    return evaluate(model, chunks, _read_jsonl(DATA_DIR / "eval" / "grounding.jsonl"))


def _evaluate_chat(model: BaseChatModel) -> dict:
    from langgraph.checkpoint.memory import InMemorySaver

    from architect.docagent.agent import DocumentAgent
    from architect.docagent.evaluate import evaluate

    agent = DocumentAgent(model, DATA_DIR / "expense_policy.md", InMemorySaver())
    return evaluate(agent, _read_jsonl(DATA_DIR / "eval" / "chat.jsonl"))


def _run_loadtest(args: argparse.Namespace) -> int:
    from architect.support.loadtest import run_load_test

    report = run_load_test(
        KNOWLEDGE_BASE,
        emails=args.emails,
        workers=args.workers,
        latency_seconds=args.latency_ms / 1000,
        failure_rate=args.failure_rate,
    )
    print(json.dumps(report, indent=2))
    return 0


def _run_summarize(args: argparse.Namespace) -> int:
    from architect.scraper.fetch import FetchError
    from architect.scraper.summarize import summarize_url

    model = build_chat_model(Settings.from_env())
    try:
        summary = summarize_url(args.url, model, args.max_words)
    except (FetchError, LLMError, ValueError) as exc:
        print(f"Could not summarize the page: {exc}", file=sys.stderr)
        return 1
    print(summary.model_dump_json(indent=2))
    return 0


def _run_chat(args: argparse.Namespace) -> int:
    from architect.docagent.agent import DocumentAgent, open_memory

    model = build_chat_model(Settings.from_env())
    agent = DocumentAgent(model, args.document, open_memory(VAR_DIR / "conversations.db"))
    print(f'Ask about {args.document.name}. Type "exit" to leave.')
    while True:
        try:
            question = input("\nYou: ").strip()
        except EOFError:
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if not question:
            continue
        try:
            print(f"\nAgent: {agent.ask(question, args.thread).text}")
        except LLMError as exc:
            log_event("chat_turn_failed", level=logging.ERROR, error=str(exc))
            print("\nAgent: Sorry, I could not reach the model. Please try again.")


if __name__ == "__main__":
    sys.exit(main())
