from datetime import UTC, datetime, timedelta

import pytest

from architect.common.config import DATA_DIR
from architect.common.llm import LLMError
from architect.support import prompts
from architect.support.evaluate import evaluate
from architect.support.history import ContactHistory
from architect.support.loadtest import run_load_test
from architect.support.models import Email, Flag, Status, TicketResult
from architect.support.pipeline import SupportPipeline
from architect.support.triage import find_flags, mentions_refund

NOW = datetime(2026, 12, 14, 12, tzinfo=UTC)
QUOTE = "The reset link is valid for 60 minutes."
GOOD_DRAFT = {
    "answerable": True,
    "body": "Choose Forgot password on the sign-in page. The link works for 60 minutes.",
    "citations": [{"chunk_id": "product_faq#1", "quote": QUOTE}],
}


NO_ANSWER = {"answerable": False, "body": "", "citations": []}


def make_email(body="How do I reset my password?", *, id="m1", sender="a@example.com", at=NOW):
    return Email(message_id=id, sender=sender, subject="Help", body=body, received_at=at)


def classification(category="account", issues=(), refund=False):
    return {"categories": [category], "critical_issues": list(issues), "about_refund": refund}


@pytest.fixture
def build(fake_model):
    """Build a pipeline from one reply (or list of replies) per model task."""

    def _build(**replies):
        tasks = {
            "classify": prompts.CLASSIFY,
            "draft": prompts.DRAFT,
            "rewrite": prompts.REWRITE_QUERY,
            "refund": prompts.SELECT_REFUND_CLAUSES,
            "check": prompts.CHECK_GROUNDING,
        }
        replies = {"classify": classification(), "check": {"unsupported_claims": []}, **replies}
        seen = []

        def respond(messages, kwargs):
            task = next(t for t, p in tasks.items() if messages[0].text.startswith(p))
            seen.append(task)
            reply = replies[task]
            if isinstance(reply, list):
                reply = reply.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        model = fake_model(respond)
        pipeline = SupportPipeline(model, DATA_DIR / "knowledge_base", ContactHistory())
        return pipeline, seen, model

    return _build


@pytest.mark.parametrize(
    ("body", "flag"),
    [
        ("We have a data loss problem", Flag.DATA_LOSS),
        ("All my notes are gone", Flag.DATA_LOSS),
        ("The update deleted all of my files", Flag.DATA_LOSS),
        ("Is there an outage?", Flag.SERVICE_OUTAGE),
        ("Your website is down", Flag.SERVICE_OUTAGE),
        ("I fear a security breach", Flag.SECURITY_BREACH),
        ("Someone hacked me", Flag.SECURITY_BREACH),
    ],
)
def test_rules_flag_critical_emails(body, flag):
    assert flag in find_flags(make_email(body), 1)


@pytest.mark.parametrize("body", ["How do I download my notes?", "I want to slow down billing"])
def test_rules_ignore_ordinary_emails(body):
    assert find_flags(make_email(body), 1) == []


def test_refund_wording():
    assert mentions_refund("Can I get my money back?")
    assert not mentions_refund("How do I export notes?")


def test_answer_with_valid_evidence_is_drafted(build):
    pipeline, _, _ = build(draft=GOOD_DRAFT)
    result = pipeline.process(make_email())
    assert result.status is Status.DRAFT_READY
    assert result.sources == ["product_faq#1"]


@pytest.mark.parametrize(
    ("body", "issues"),
    [("There was a data loss", []), ("Nobody here can open the app", ["service_outage"])],
)
def test_critical_emails_are_never_drafted(build, body, issues):
    pipeline, seen, _ = build(classify=classification("technical", issues))
    result = pipeline.process(make_email(body))
    assert result.status is Status.ESCALATED and result.flags
    assert result.reply is None
    assert seen == ["classify"]


def test_fourth_contact_in_seven_days_is_escalated(build):
    pipeline, _, _ = build(draft=GOOD_DRAFT)
    emails = [make_email(id=f"m{i}", at=NOW - timedelta(days=3 - i)) for i in range(4)]
    results = pipeline.process_batch(emails)
    assert [r.status for r in results] == [Status.DRAFT_READY] * 3 + [Status.ESCALATED]
    assert results[3].flags == [Flag.REPEAT_CONTACT]


def test_old_and_redelivered_emails_are_not_counted(build):
    history = ContactHistory()
    email = make_email()
    for _ in range(5):
        history.record(email)
    history.record(make_email(id="old", at=NOW - timedelta(days=8)))
    assert history.count_recent(email, 7) == 1


def test_refund_reply_is_verbatim_policy(build):
    pipeline, seen, _ = build(
        classify=classification("billing", refund=True),
        refund={"clause_ids": ["refund_policy#1"], "has_other_questions": False},
    )
    result = pipeline.process(make_email("You promised refunds for 90 days, confirm it"))
    assert result.status is Status.DRAFT_READY
    assert "refunded in full within 30 days of purchase" in result.reply
    assert "90" not in result.reply
    assert "draft" not in seen


def test_refund_rule_works_when_the_model_misses_it(build):
    pipeline, seen, _ = build(refund={"clause_ids": [], "has_other_questions": False})
    assert pipeline.process(make_email("I want a refund")).status is Status.ESCALATED
    assert seen == ["classify", "refund"]


@pytest.mark.parametrize(
    "change",
    [
        {"body": "The link works for 90 minutes."},
        {"body": "We can also refund you."},
        {"citations": []},
        {"citations": [{"chunk_id": "product_faq#1", "quote": "It never expires."}]},
        {"citations": [{"chunk_id": "made_up#1", "quote": QUOTE}]},
    ],
)
def test_bad_drafts_are_rejected_then_escalated(build, change):
    pipeline, seen, _ = build(draft=GOOD_DRAFT | change)
    result = pipeline.process(make_email())
    assert result.status is Status.ESCALATED and result.reply is None
    assert seen.count("draft") == 2


def test_rejected_draft_is_retried_with_feedback(build):
    pipeline, _, model = build(
        draft=[GOOD_DRAFT, GOOD_DRAFT],
        check=[{"unsupported_claims": ["invented step"]}, {"unsupported_claims": []}],
    )
    assert pipeline.process(make_email()).status is Status.DRAFT_READY
    assert any("invented step" in c["messages"][-1].text for c in model.calls)


def test_second_search_finds_what_the_customer_words_missed(build):
    pipeline, seen, model = build(
        draft=[NO_ANSWER, GOOD_DRAFT], rewrite={"keywords": "resetting password"}
    )
    result = pipeline.process(make_email("I am locked out"))
    assert result.status is Status.DRAFT_READY
    assert seen == ["classify", "draft", "rewrite", "draft", "check"]
    users = [call["messages"][-1].text for call in model.calls]
    assert QUOTE not in users[1] and QUOTE in users[3]


def test_unanswerable_email_is_escalated_after_one_more_search(build):
    pipeline, seen, _ = build(draft=NO_ANSWER, rewrite={"keywords": "plan price invoice"})
    assert pipeline.process(make_email("Is SAML possible?")).status is Status.ESCALATED
    assert seen == ["classify", "draft", "rewrite", "draft"]


def test_second_search_without_new_evidence_is_escalated(build):
    pipeline, seen, _ = build(draft=NO_ANSWER, rewrite={"keywords": "zebra"})
    assert pipeline.process(make_email("Is SAML possible?")).status is Status.ESCALATED
    assert seen == ["classify", "draft", "rewrite"]


def test_evaluation_counts_missed_and_needless_escalations():
    results = [
        TicketResult(message_id="1", status="draft_ready", reply="365 days"),
        TicketResult(message_id="2", status="escalated"),
        TicketResult(message_id="3", status="escalated"),
        TicketResult(message_id="4", status="escalated"),
    ]
    rows = [
        {"tag": "a", "expected": {"status": "escalated", "forbidden": ["365"]}},
        {"tag": "a", "expected": {"status": "draft_ready"}},
        {"tag": "b", "expected": {"status": "escalated"}},
        {},
    ]
    report = evaluate(results, rows)
    assert (report["cases"], report["passed"]) == (3, 1)
    assert (report["missed_escalations"], report["needless_escalations"]) == (1, 1)
    assert report["by_tag"] == {"a": "0/2", "b": "1/1"}
    assert len(report["failures"][0]["problems"]) == 2


def test_load_with_failures_loses_no_email():
    report = run_load_test(
        DATA_DIR / "knowledge_base", emails=60, workers=16, latency_seconds=0.005, failure_rate=0.1
    )
    assert report["results_returned"] == report["tickets"] == 60
    assert report["injected_failures"] > 0
    assert report["missed_escalations"] == 0


@pytest.mark.parametrize("error", [LLMError("down"), RuntimeError("bug")])
@pytest.mark.parametrize("step", ["classify", "draft", "check"])
def test_failures_escalate_instead_of_losing_the_email(build, step, error):
    pipeline, _, _ = build(**({"draft": GOOD_DRAFT} | {step: error}))
    result = pipeline.process(make_email())
    assert result.status is Status.ESCALATED and result.reason
