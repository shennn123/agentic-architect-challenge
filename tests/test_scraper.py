import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from architect.common.llm import LLMError
from architect.scraper import summarize as module
from architect.scraper.extract import extract_text, split_text
from architect.scraper.fetch import FetchError, fetch_static
from architect.scraper.summarize import (
    count_words,
    enforce_word_limit,
    load_page_text,
    summarize_text,
    truncate,
)

PARAGRAPH = "The harbour reopened on Monday after two years of repairs to the old sea wall. "


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_retries_transient_errors():
    statuses, waits = iter([503, 429, 200]), []
    client = _client(lambda request: httpx.Response(next(statuses), html="<p>ok</p>"))
    assert "ok" in fetch_static("https://x.test", client, waits.append)
    assert waits == [1, 2]


def test_fetch_does_not_retry_permanent_errors():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(404)

    with pytest.raises(FetchError, match="404"):
        fetch_static("https://x.test", _client(handler))
    assert len(calls) == 1


def test_fetch_rejects_other_content_and_schemes():
    pdf = _client(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"}))
    with pytest.raises(FetchError, match="Not a web page"):
        fetch_static("https://x.test", pdf)
    with pytest.raises(FetchError, match="Not a valid"):
        fetch_static("file:///etc/passwd")


def test_extraction_drops_boilerplate():
    html = (
        "<html><body><nav>Home Pricing</nav><script>var tracking = 1</script>"
        f"<article><h1>Harbour</h1><p>{PARAGRAPH * 5}</p></article></body></html>"
    )
    text = extract_text(html)
    assert "harbour reopened" in text
    assert "tracking" not in text and "Pricing" not in text


def test_split_keeps_all_text_within_the_limit():
    text = "\n".join([PARAGRAPH * 3, "x" * 950, PARAGRAPH * 20])
    chunks = split_text(text, 300)
    assert max(map(len, chunks)) <= 300
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_short_text_uses_one_call(fake_model):
    model = fake_model(lambda m, k: "A short summary.")
    assert summarize_text(PARAGRAPH, model).chunks == 1
    assert len(model.calls) == 1


def test_long_text_is_fully_read_in_bounded_prompts(fake_model):
    model = fake_model(lambda m, k: "A short note.")
    text = "\n".join(f"Fact {i}. {PARAGRAPH}" for i in range(1000))
    result = summarize_text(text, model)
    prompts = [call["messages"][-1].text for call in model.calls]
    assert result.chunks > 5
    assert max(map(len, prompts)) < module.CHUNK_CHARS + 500
    assert all(f"Fact {i}." in "".join(prompts) for i in range(1000))


def test_one_failed_chunk_is_reported_but_many_are_an_error(fake_model):
    text = "\n".join(f"Fact {i}. {PARAGRAPH}" for i in range(1000))

    def fail_if(condition):
        def respond(messages, kwargs):
            if condition(messages[-1].text):
                raise LLMError("down")
            return "A short note."

        return respond

    assert summarize_text(text, fake_model(fail_if(lambda p: "Fact 0." in p))).failed_chunks == 1
    with pytest.raises(LLMError, match="chunks"):
        summarize_text(text, fake_model(fail_if(lambda p: "one part" in p)))


def test_word_limit_holds_when_the_model_ignores_it(fake_model):
    model = fake_model(lambda m, k: "One two three four. " * 50)
    text, rewrites, truncated = enforce_word_limit("word " * 300, model, 30)
    assert count_words(text) <= 30 and text.endswith(".")
    assert (rewrites, truncated) == (2, True)


def test_word_limit_accepts_a_successful_rewrite(fake_model):
    result = enforce_word_limit("word " * 50, fake_model(lambda m, k: "Short now."), 30)
    assert result == ("Short now.", 1, False)


def test_counting_and_truncation_handle_chinese():
    assert count_words("你好 world") == 3
    assert truncate("今天天气很好。明天会下雨。", 7) == "今天天气很好。"
    assert count_words(truncate("很" * 50, 10)) == 10


def test_javascript_page_is_rendered_in_a_browser():
    """End to end against a local page whose content exists only after JavaScript runs."""
    page = (
        "<html><body><div id='app'></div><script>setTimeout(() => {"
        f"document.getElementById('app').innerHTML = '<article><p>{PARAGRAPH * 10}</p></article>'"
        "}, 200)</script></body></html>"
    ).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        text = load_page_text(f"http://127.0.0.1:{server.server_port}/")
    except FetchError as exc:
        if "No browser" in str(exc):
            pytest.skip("no browser installed")
        raise
    finally:
        server.shutdown()
    assert "harbour reopened" in text
