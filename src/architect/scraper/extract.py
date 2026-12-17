"""Turn HTML into readable text and split it into chunks."""

import re

import trafilatura
from bs4 import BeautifulSoup

_NOISE_TAGS = ["script", "style", "noscript", "template", "svg", "nav", "header", "footer", "aside"]
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")


def extract_text(html: str) -> str:
    """Return the main content without menus, scripts and other boilerplate."""
    text = trafilatura.extract(html, include_comments=False, include_tables=True) if html else None
    if text:
        return text.strip()
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_NOISE_TAGS):
        tag.decompose()
    return "\n".join(line for line in soup.get_text("\n", strip=True).splitlines() if line)


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(text) if part and part.strip()]


def split_text(text: str, max_chars: int) -> list[str]:
    """Split on paragraphs, then sentences, then characters, so every chunk fits."""
    pieces: list[str] = []
    for paragraph in filter(None, (line.strip() for line in text.splitlines())):
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        for sentence in split_sentences(paragraph):
            pieces += [sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars)]

    chunks: list[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + 1 + len(piece) <= max_chars:
            chunks[-1] += "\n" + piece
        else:
            chunks.append(piece)
    return chunks
