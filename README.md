# Agentic Architect Challenge

[![test](https://github.com/shennn123/agentic-architect-challenge/actions/workflows/test.yml/badge.svg)](https://github.com/shennn123/agentic-architect-challenge/actions/workflows/test.yml)

Three small programs that share one model client, one search index and one logging module.

| Part | What it does | Code |
|---|---|---|
| 1 | Classifies support emails, escalates critical ones, drafts sourced replies | `src/architect/support` |
| 2 | Summarizes long or JavaScript-heavy web pages within a word limit | `src/architect/scraper` |
| 3 | Answers questions about a document, with memory and tools | `src/architect/docagent` |

The one-page architecture document is [docs/architecture.pdf](docs/architecture.pdf).

## Setup

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/) and a
[Gemini API key](https://aistudio.google.com/apikey).

```
uv sync
cp .env.example .env
```

Put your key in `.env` as `GEMINI_API_KEY`. The other settings in that file are optional.

Requests are limited to 10 per minute after a short burst, to suit a free key. The evaluations below
therefore take several minutes. On a paid plan, raise `LLM_REQUESTS_PER_MINUTE`.

The free tier also allows only 500 requests per day for this model, and one support evaluation uses
about 140. If `llm_failures` in a report is not 0, the quota ran out and the scores mean nothing.

Part 2 uses a browser for pages that need JavaScript. It finds an installed Edge or Chrome by
itself. If you have neither, run `uv run playwright install chromium`.

## Run

```
uv run architect support                 # process data/emails.jsonl
uv run architect summarize https://en.wikipedia.org/wiki/Web_scraping --max-words 100
uv run architect chat                    # ask about data/expense_policy.md
```

Things to try in `chat`:

1. `Hi, I'm Li Wei` (no tool needed)
2. `What is the hotel limit in Tokyo?` (searches the document)
3. `What can I claim for 3 nights there plus meals?` (searches, then calculates)
4. `What is my name?` (memory; also works after a restart)

Results go to stdout and JSON logs go to stderr. Set `LOG_LEVEL=ERROR` to hide the logs.

## Test

```
uv run pytest
uv run ruff check .
```

The tests need no API key or internet access. They use a fake model, so they prove the control
flow, the guardrails and the request format. They do not measure answer quality.

## Evaluate and load test

```
uv run architect evaluate support        # 47 emails, real model
uv run architect evaluate chat           # 14 conversations, real model
uv run architect evaluate grounding      # 26 replies for the fact check, real model
uv run architect loadtest                # 300 emails, simulated API, no key needed
```

Results with `gemini-3.1-flash-lite` on 18 December 2026:

| Set | Passed | Missed escalations | Needless escalations |
|---|---|---|---|
| Support emails | 44 of 45 | 0 | 1 |
| Chat | 14 of 14 | - | - |

The one failure sent an answerable email to a human, because its draft failed the fact checks twice.
An earlier run passed 40 of 45, with no missed escalation. Four of its five failures were good drafts
that the model's fact check rejected, so that check was revised. Measured on 14 replies with an
invented claim and 12 good ones:

| Fact check | Invented replies caught | Good replies rejected |
|---|---|---|
| Before (2 runs) | 28 of 28 | 6 of 24 |
| After (3 runs) | 42 of 42 | 1 of 36 |

I wrote the cases myself and the model's answers vary between runs, so treat these as regression
checks, not as an accuracy estimate. Two of the 47 emails have no label.

The load test replaces only the network. With 0.8 s of simulated latency per call:

| Workers | Failing API requests | Emails per second | p50 / p95 per email | Lost emails | Missed escalations |
|---|---|---|---|---|---|
| 8 | 5% | 4.0 | 1.6 s / 4.9 s | 0 | 0 |
| 32 | 5% | 13.3 | 1.7 s / 4.4 s | 0 | 0 |
| 32 | 30% | 7.7 | 2.6 s / 11.3 s | 0 | 0 |

At 30% failures, 3 of 300 emails ran out of retries and went to a human. In real use the API quota
is the limit, not this code: an email needs 1 to 7 calls.

## Part 1: support emails

```
triage -> classify -+-> escalate
                    +-> refund_reply -------------------> draft ready | escalate
                    +-> retrieve -> draft <-> verify ---> draft ready | escalate
                                    |  ^
                                    v  |
                               rewrite_query (once)
```

- **Escalation comes first.** Rules catch data loss, outages, security breaches and repeat
  contact. The model can add a flag for indirect wording, but cannot remove one.
- **Repeat contact** means more than 3 emails in 7 days, counting the current one. The fourth
  email is escalated.
- **Refund replies contain no generated text.** The model only picks policy clauses; code inserts
  them word for word. Any other draft that mentions refunds is rejected.
- **A failed search gets a second try.** If the sections found do not answer the email, the model
  picks new keywords from the section titles. This covers synonyms and other languages.
- **Other drafts are checked twice.** Code checks the quotes, source ids and numbers, then the
  model looks for unsupported claims. A draft gets one retry, then goes to a human.
- **Nothing is sent.** The output is a draft for a human to approve. Any error escalates the email.

## Part 2: web summarizer

The assessment asks candidates to write the hypothetical script themselves. `original_broken.py`
is that script: the usual naive version, which fails in the ways the brief describes. The fixes
below refer to it.

| Problem | Fix |
|---|---|
| **Bottleneck:** the whole page goes into one prompt | Split into chunks, condense in parallel, then combine |
| Pages built with JavaScript come back empty | Fall back to a headless browser when little text is found |
| Menus and scripts pollute the text | Extract the main content only |
| No timeout, retry or status check | Timeouts, backoff on 429 and 5xx, size and type limits |
| Nothing limits the summary | Count words, ask for up to 2 rewrites, then cut at a sentence |

The word limit is enforced by code, so it holds even if the model ignores it.

## Part 3: document agent

A LangGraph loop in which the model chooses after each step to search, calculate or answer.

- **Memory** is stored in SQLite per `--thread`. Old turns are folded into a summary, so the prompt
  stays small and facts such as the user's name are kept.
- **Limits:** at most 5 tool rounds per question. The calculator parses arithmetic and never runs
  code.

## Known limits

- Search matches keywords. The model bridges synonyms by reading all section titles, which works for
  a small knowledge base. A large one needs embeddings.
- If an email asks about a refund and something else, the reply covers the refund and a note tells
  the reviewer about the rest.
- The browser starts only if plain HTTP finds under 500 characters, so a page that loads part of its
  text with JavaScript can be summarized incompletely.
- The escalation patterns are English. Other languages rely on the model's classification.
- Emails come from a file. A real deployment needs a mailbox connector and a durable queue.
- The summarizer does not read robots.txt or block internal addresses. Add both before exposing it
  as a service.
