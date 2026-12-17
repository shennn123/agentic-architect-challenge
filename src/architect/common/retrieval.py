"""Document loading, section chunking and BM25 search.

Keyword search needs no embedding service, is deterministic, and is easy to inspect. It is
enough for a small knowledge base; swap `SearchIndex` for a hybrid index as the corpus grows.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+)$")
_NUMBERED_HEADING = re.compile(r"^\d+\.\s+([A-Z].+)$")
_STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in is "
    "it its me my no not of on or our please so that the their them then there they this to us was "
    "we were what when where which who why will with would you your".split()
)


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+", text.lower())
    return [_singular(word) for word in words if word not in _STOPWORDS]


def _singular(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def load_chunks(path: Path) -> list[Chunk]:
    """Split a Markdown or PDF file into one chunk per headed section."""
    if path.suffix.lower() == ".pdf":
        lines = "\n".join(page.extract_text() for page in PdfReader(path).pages).splitlines()
        heading = _NUMBERED_HEADING
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
        heading = _MARKDOWN_HEADING

    sections: list[tuple[str, list[str]]] = [(path.stem, [])]
    for line in lines:
        if match := heading.match(line.strip()):
            sections.append((match.group(1).strip(), []))
        else:
            sections[-1][1].append(line)

    if path.suffix.lower() == ".pdf" and len(sections) > 1:
        sections = sections[1:]  # the text before the first PDF heading is the document title

    chunks = []
    for title, body in sections:
        text = " ".join(" ".join(body).split())
        if text:
            chunks.append(Chunk(f"{path.stem}#{len(chunks) + 1}", path.name, title, text))
    return chunks


class SearchIndex:
    """In-memory BM25 index."""

    _K1 = 1.5
    _B = 0.75

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty document set")
        self.chunks = chunks
        self._terms = [Counter(tokenize(f"{chunk.title} {chunk.text}")) for chunk in chunks]
        self._lengths = [sum(terms.values()) for terms in self._terms]
        self._average_length = sum(self._lengths) / len(chunks)
        document_frequency = Counter(term for terms in self._terms for term in terms)
        self._idf = {
            term: math.log(1 + (len(chunks) - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def search(self, query: str, limit: int = 4) -> list[Chunk]:
        """Return the best matches, best first. Chunks sharing no term are left out."""
        query_terms = set(tokenize(query))
        scored = [(self._score(query_terms, i), i) for i in range(len(self.chunks))]
        ranked = sorted((item for item in scored if item[0] > 0), key=lambda item: -item[0])
        return [self.chunks[i] for _, i in ranked[:limit]]

    def _score(self, query_terms: set[str], index: int) -> float:
        terms = self._terms[index]
        norm = self._K1 * (1 - self._B + self._B * self._lengths[index] / self._average_length)
        return sum(
            self._idf[term] * terms[term] * (self._K1 + 1) / (terms[term] + norm)
            for term in query_terms
            if term in terms
        )


def format_chunks(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{chunk.id}] {chunk.title}\n{chunk.text}" for chunk in chunks)
