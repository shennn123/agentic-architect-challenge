# Agentic Architect Challenge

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

Requests are limited to 10 per minute after a short burst, to suit a free key. The evaluation below
therefore takes a few minutes. On a paid plan, raise `LLM_REQUESTS_PER_MINUTE`.

Part 2 uses a browser for pages that need JavaScript. It finds an installed Edge or Chrome by
itself. If you have neither, run `uv run playwright install chromium`.

## Run

```
uv run architect support                 # process data/emails.jsonl
uv run architect support --evaluate      # also compare with the expected labels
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
flow, the guardrails and the request format. They do not measure answer quality;
`support --evaluate` does that with the real model.

## Part 1: support emails

```
triage -> classify -+-> escalate
                    +-> refund_reply -------------------> draft ready | escalate
                    +-> retrieve -> draft <-> verify ---> draft ready | escalate
```

- **Escalation comes first.** Rules catch data loss, outages, security breaches and repeat
  contact. The model can add a flag for indirect wording, but cannot remove one.
- **Repeat contact** means more than 3 emails in 7 days, counting the current one. The fourth
  email is escalated.
- **Refund replies contain no generated text.** The model only picks policy clauses; code inserts
  them word for word. Any other draft that mentions refunds is rejected.
- **Other drafts are checked twice.** Code checks the quotes, source ids and numbers, then the
  model looks for unsupported claims. A draft gets one retry, then goes to a human.
- **Nothing is sent.** The output is a draft for a human to approve. Any error escalates the email.

## Part 2: web summarizer

The brief mentions a script, but none was attached. `original_broken.py` is my reconstruction of
the usual naive version, and the fixes below refer to it.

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

- Search matches keywords. It misses synonyms, and questions in another language than the knowledge
  base usually escalate. Embeddings would fix this for a larger knowledge base.
- The escalation patterns are English. Other languages rely on the model's classification.
- Emails come from a file. A real deployment needs a mailbox connector and a durable queue.
- The summarizer does not read robots.txt or block internal addresses. Add both before exposing it
  as a service.
