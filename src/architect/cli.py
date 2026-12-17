"""Command line entry point for all three parts."""

import argparse
import json
import logging
import sys
from pathlib import Path

from architect.common.config import DATA_DIR, VAR_DIR, ConfigError, Settings
from architect.common.llm import LLMError, build_chat_model
from architect.common.observability import configure_logging, log_event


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
    support.add_argument("--evaluate", action="store_true", help="compare with expected labels")
    support.add_argument("--workers", type=int, default=8)
    support.set_defaults(run=_run_support)

    summarize = commands.add_parser("summarize", help="Part 2: summarize a web page")
    summarize.add_argument("url")
    summarize.add_argument("--max-words", type=int, default=150)
    summarize.set_defaults(run=_run_summarize)

    chat = commands.add_parser("chat", help="Part 3: ask questions about a document")
    chat.add_argument("--document", type=Path, default=DATA_DIR / "expense_policy.md")
    chat.add_argument("--thread", default="default", help="conversation to continue")
    chat.set_defaults(run=_run_chat)
    return parser.parse_args()


def _run_support(args: argparse.Namespace) -> int:
    from architect.support.evaluate import evaluate
    from architect.support.history import ContactHistory
    from architect.support.models import Email
    from architect.support.pipeline import SupportPipeline

    lines = args.emails.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    # Evaluation must not depend on what earlier runs stored.
    history = ContactHistory(":memory:" if args.evaluate else VAR_DIR / "support.db")
    pipeline = SupportPipeline(
        build_chat_model(Settings.from_env()), DATA_DIR / "knowledge_base", history
    )
    emails = [Email.model_validate(row) for row in rows]
    results = pipeline.process_batch(emails, max_workers=args.workers)
    for result in results:
        print(result.model_dump_json(indent=2))
    if args.evaluate:
        report = evaluate(results, [row.get("expected") for row in rows])
        print(json.dumps(report, indent=2, ensure_ascii=False))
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
            print(f"\nAgent: {agent.ask(question, args.thread)}")
        except LLMError as exc:
            log_event("chat_turn_failed", level=logging.ERROR, error=str(exc))
            print("\nAgent: Sorry, I could not reach the model. Please try again.")


if __name__ == "__main__":
    sys.exit(main())
